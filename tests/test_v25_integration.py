"""V25 cross-branch integration tests covering all cross-module seams & glue.

Verifies:
1. ``evolver.run_evolver`` forwards ``incumbent_template_score=inc_tpl_score`` into BOTH
   ``ensemble.version_diversity(...)`` AND ``render_crossover_brief(...)``, and
   ``_rank_crossover_pairwise_rows`` keeps ``template_direct`` rows strictly on template scale
   (matching ``ensemble.version_diversity``'s ``incumbent_ref_score`` / ``excess_over_incumbent``).
2. ``evolver._is_locally_degraded_smoke`` IS the canonical ``relay.is_locally_degraded_smoke``
   (deduplicated import) and ``EvolverTools.check_candidate`` enforces the exact same local
   smoke degradation predicate as ``relay.select_local_finalists``.
3. ``judge.report_of`` ``model_tool_device_used`` / ``model_tool_devices_used`` flow seamlessly
   end-to-end into:
   - ``loop._fast_track_templates`` fast-track episode entries,
   - ``loop._episode`` & ``loop._log_evolver_finished`` ledger/round records,
   - ``evolver.EvolverTools._judge_template`` / ``_check_candidate_locked`` smoke /
     ``model_telemetry_summary`` / ``run_evolver`` session telemetry (even when only a non-first
     task invokes a GPU model tool).
4. ``tabular_features.build_tabular_train_dataset`` -> ``evolver.EvolverTools._prepare_standalone_train_data``
   -> ``broker.ModelBroker.train_standalone`` -> ``worker_main._save_standalone_artifact`` /
   ``_per_series_embargo_split`` threads ``series_slices`` end-to-end so every task contributes
   to both train and embargoed validation sets.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits, Run, report_of, save_predictions
from ecogym.episodes.models import MAX_STAGE_STANDALONE
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import tabular_features as tf_mod
from ecogym.episodes.models import worker_main as worker_main_mod
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation, Genome
from ecogym.evolution import evolver, relay
from ecogym.evolution import loop as loop_mod
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _aggregate_smoke_model_telemetry,
    _is_locally_degraded_smoke,
    _rank_crossover_pairwise_rows,
    copy_tree,
    run_evolver,
)
from ecogym.evolution.loop import Evolution, EvolveConfig, Snapshot
from ecogym.harness import Harness, normalize, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(folder: Path, *, tag: str, extra_code: str = "") -> Harness:
    folder.mkdir(parents=True, exist_ok=True)
    copy_tree(seed().root, folder)
    pred = folder / "template" / "predictor.py"
    pred.write_text(
        pred.read_text(encoding="utf-8") + f"\n# variant {tag}\n{extra_code}\n",
        encoding="utf-8",
    )
    normalize(folder, name=tag, parent="", author="test")
    h = Harness.load(folder)
    store(h)
    return h


def _eval_with_error(stage: Any, err_vec: np.ndarray, *, solver: str) -> Evaluation:
    obs = np.asarray(stage.observed, dtype=np.float64)
    predicted = obs - np.asarray(err_vec, dtype=np.float64)
    return Evaluation(Genome(solver, {}), stage, predicted, np.zeros(len(stage.cells), dtype=int))


def _fake_gateway() -> SimpleNamespace:
    return SimpleNamespace(
        deadline=clock.now() + 600.0,
        token_budget=100_000,
        has_search=False,
        has_free_search=False,
        has_deepseek=False,
        search_enabled=False,
        usage=lambda: {},
        effective_deadline=None,
        on_call=None,
        close=lambda: None,
    )


def _fake_runtime(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        python=Path(sys.executable),
        python_roots=(),
        home=root / "home",
        sandbox=None,
        dsh=Path("/bin/true"),
        node_root=root / "node",
    )


def _fake_session() -> SimpleNamespace:
    return SimpleNamespace(
        status="finished",
        activity={"tool_calls": {}},
        to_dict=lambda: {"status": "finished", "seconds": 1.0, "activity": {}, "final_text": ""},
    )


class TestV25CrossoverScaleGlue(unittest.TestCase):
    """Glue 1: evolver -> ensemble.version_diversity(incumbent_template_score=...) + ranking."""

    def test_run_evolver_forwards_incumbent_template_score_and_ranks_template_direct_same_scale(
        self,
    ) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v25.cross@1", dataset="ds_x"),
            frame=synthetic_frame(days=20, seed=25),
        )
        stage = bench.stage(SCORED_STAGE)
        obs = np.asarray(stage.observed, dtype=np.float64)
        naive_err = obs - np.asarray(stage.baseline, dtype=np.float64)
        suite = SuiteSpec(
            id="v25.cross", title="v25", train=(bench.task.id,), holdout=(), gates=SuiteGates()
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                store(h_seed)
                h_inc = _make_harness(root / "inc", tag="g5a")
                h_t1 = _make_harness(root / "t1", tag="g6a")
                h_t2 = _make_harness(root / "t2", tag="g6b")

                # Two complementary template_direct candidates whose 50/50 blend cancels error
                # (scores far above incumbent_template_score=0.15, though below agent score=0.55)
                ev_t1 = _eval_with_error(stage, naive_err * 0.80 + 0.08, solver="t1")
                ev_t2 = _eval_with_error(stage, naive_err * 0.80 - 0.08, solver="t2")
                p_t1 = root / "preds" / "t1.npz"
                p_t2 = root / "preds" / "t2.npz"
                p_t1.parent.mkdir(parents=True, exist_ok=True)
                save_predictions(p_t1, bench, ev_t1)
                save_predictions(p_t2, bench, ev_t2)

                ledger_path = root / "ledger.sqlite3"
                with Ledger(ledger_path):
                    pass

                view = {
                    "run_id": "evo:v25cross",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "adoptions": [{"generation": 5, "name": "a", "digest": h_inc.digest}],
                    "rounds": [
                        {
                            "generation": 6,
                            "finished": True,
                            "incumbent": h_inc.digest,
                            "candidates": [
                                {"name": "a", "digest": h_t1.digest, "parent": h_inc.digest},
                                {"name": "b", "digest": h_t2.digest, "parent": h_inc.digest},
                            ],
                            "episodes": [
                                {
                                    "task": bench.task.id,
                                    "harness": h_t1.digest,
                                    "role": "candidate",
                                    "candidate": "a",
                                    "status": "finished",
                                    "score": ev_t1.score(),
                                    "scored_start": True,
                                    "score_status": "ok",
                                    "predictions": str(p_t1),
                                },
                                {
                                    "task": bench.task.id,
                                    "harness": h_t2.digest,
                                    "role": "candidate",
                                    "candidate": "b",
                                    "status": "finished",
                                    "score": ev_t2.score(),
                                    "scored_start": True,
                                    "score_status": "ok",
                                    "predictions": str(p_t2),
                                },
                            ],
                        }
                    ],
                }

                captured_div_calls: list[dict[str, Any]] = []
                captured_div_results: list[dict[str, Any]] = []

                def _spy_version_diversity(*args: Any, **kwargs: Any) -> dict[str, Any]:
                    captured_div_calls.append(dict(kwargs))
                    out = version_diversity(*args, **kwargs)
                    captured_div_results.append(out)
                    return out

                fake_abs = {
                    h_inc.digest: {"score": 0.55, "template_score": 0.15},
                    h_t1.digest: {"score": ev_t1.score(), "template_score": ev_t1.score()},
                    h_t2.digest: {"score": ev_t2.score(), "template_score": ev_t2.score()},
                }

                with (
                    patch.object(evolver, "discover_runtime", return_value=_fake_runtime(root)),
                    patch.object(evolver, "make_gateway", return_value=_fake_gateway()),
                    patch.object(evolver, "run_agent", return_value=_fake_session()),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, False)),
                    patch.object(evolver, "extract_absolute_scores", return_value=fake_abs),
                    patch.object(evolver, "version_diversity", side_effect=_spy_version_diversity),
                    patch.object(
                        evolver,
                        "write_evidence",
                        side_effect=lambda d, **_k: (d.mkdir(parents=True, exist_ok=True) or {}),
                    ),
                    patch.object(evolver, "ensemble_scores", return_value={}),
                    patch.object(EvolverTools, "collect", return_value=[]),
                ):
                    run_evolver(
                        run_id="evo:v25cross",
                        generation=7,
                        incumbent=h_inc,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=5.0, candidates=2),
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model=None,
                        limits=Limits(),
                        allow_discovery=False,
                        method_research="internal",
                        use_prior_runs=False,
                    )

                self.assertEqual(len(captured_div_calls), 1)
                self.assertAlmostEqual(captured_div_calls[0]["incumbent_score"], 0.55, places=6)
                self.assertAlmostEqual(
                    captured_div_calls[0]["incumbent_template_score"], 0.15, places=6
                )

                pw = captured_div_results[0]["pairwise"]
                self.assertEqual(len(pw), 1)
                tpl_row = pw[0]
                self.assertEqual(tpl_row["eval_basis"], "template_direct")
                self.assertAlmostEqual(tpl_row["incumbent_ref_score"], 0.15, places=6)
                self.assertGreater(tpl_row["excess_over_incumbent"], 0.0)

                # Now rank that template_direct row against a negative-synergy agent-episode row
                # whose blend_score (0.50) > template blend_score (~0.20) yet falls below agent 0.55.
                agent_row = {
                    "a": h_t1.digest,
                    "b": h_inc.digest,
                    "eval_basis": "episode",
                    "tasks": 1,
                    "blend_score": 0.50,
                    "incumbent_ref_score": 0.55,
                    "excess_over_incumbent": -0.05,
                    "synergy": 0.002,
                    "err_corr": 0.85,
                }
                ranked = _rank_crossover_pairwise_rows(
                    [agent_row, tpl_row],
                    incumbent_score=0.55,
                    incumbent_template_score=0.15,
                )
                self.assertEqual(ranked[0]["eval_basis"], "template_direct")


class TestV25CanonicalLocalSmokeDegradedGlue(unittest.TestCase):
    """Glue 2: evolver deduplicates _is_locally_degraded_smoke by importing relay.is_locally_degraded_smoke."""

    def test_evolver_imports_canonical_relay_predicate_and_check_candidate_matches_relay(self) -> None:
        self.assertIs(_is_locally_degraded_smoke, relay.is_locally_degraded_smoke)
        self.assertIs(evolver.is_locally_degraded_smoke, relay.is_locally_degraded_smoke)

        benches = [
            synthetic_bench(
                task=synthetic_task(id=f"v25.smoke{i}@1", dataset=f"ds_{i}"),
                frame=synthetic_frame(days=20, seed=100 + i),
            )
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_dir = root / "inc"
            copy_tree(seed().root, inc_dir)
            (inc_dir / "template" / "predictor.py").write_text(
                "# inc baseline\nclass Predictor:\n    pass\n", encoding="utf-8"
            )
            normalize(inc_dir, name="g9a", parent="", author="test")
            h_inc = Harness.load(inc_dir)

            evo_root = root / "evo_smoke"
            work = evo_root / "work"
            copy_tree(h_inc.root, work / "incumbent")
            copy_tree(h_inc.root, work / "candidates" / "a")
            copy_tree(h_inc.root, work / "candidates" / "b")
            (work / "proposals").mkdir(parents=True, exist_ok=True)
            (work / "proposals" / "a.md").write_text(
                "---\nhypothesis: degraded candidate\n---\nTesting canonical smoke gate.\n",
                encoding="utf-8",
            )
            (work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "# cand a degraded\nclass Predictor:\n    def fit(self, x):\n        return None\n",
                encoding="utf-8",
            )

            tools = EvolverTools(
                root=evo_root,
                incumbent=h_inc,
                names=("a", "b"),
                tag="g10",
                smoke=benches[0],
                others=benches[1:],
                runtime=_fake_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                generation=10,
                cancel=None,
                pinned=False,
                archived={},
                known=set(),
                workers=1,
            )
            inc_scores = [0.25, 0.25, 0.25, 0.25]
            # Run #4 G10 g10b pattern: +0.001 on 1/4 tasks, mean_delta = -0.0115
            cand_deltas = [0.001, -0.015, -0.016, -0.016]
            inc_reps = {
                b.task.id: {
                    "status": "ok",
                    "score": sc,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.1,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
                for b, sc in zip(benches, inc_scores, strict=True)
            }
            cand_reps = {
                b.task.id: {
                    "status": "ok",
                    "score": sc + d,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.1,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
                for b, sc, d in zip(benches, inc_scores, cand_deltas, strict=True)
            }
            self.assertTrue(
                relay.is_locally_degraded_smoke(
                    sum(cand_deltas) / len(cand_deltas),
                    sum(1 for d in cand_deltas if d > 0),
                    len(cand_deltas),
                )
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reps),
            ):
                res = tools.check_candidate("a")
            # V31 Pillar 2: canonical relay predicate is still shared and sets smoke["local_smoke_degraded"]
            # + advisory warning (demoted from hard blocker so outer Judge decides cross-split value).
            self.assertTrue(res["ok"], res.get("problems"))
            self.assertTrue(res["smoke"].get("local_smoke_degraded"))
            self.assertTrue(
                any("local_smoke_degraded" in w or "偏弱" in w for w in res.get("warnings", [])),
                f"expected local smoke degradation warning, got: {res}",
            )


class TestV25DeviceUsedEndToEndPipeline(unittest.TestCase):
    """Glue 3: judge.report_of -> loop (fast-track, episode, evolver_finished) & evolver telemetry."""

    def test_judge_report_device_used_flows_to_loop_fast_track_and_evolver_telemetry(self) -> None:
        b1 = synthetic_bench(
            task=synthetic_task(id="v25.dev1@1", dataset="ds_d1"),
            frame=synthetic_frame(days=20, seed=31),
        )
        b2 = synthetic_bench(
            task=synthetic_task(id="v25.dev2@1", dataset="ds_d2"),
            frame=synthetic_frame(days=20, seed=32),
        )
        stage1 = b1.stage(SCORED_STAGE)
        ev1 = _eval_with_error(stage1, np.zeros_like(stage1.observed), solver="gpu_tpl")
        run_gpu = Run(
            predicted=ev1.predicted,
            status="ok",
            errors=[],
            fit_seconds=0.3,
            seconds=2.5,
            stderr="",
            model_tool_seconds=1.8,
            python_seconds=0.7,
            model_cache_hits=5,
            model_cache_misses=2,
            model_tool_error_count=0,
            model_tool_device_used="cuda",
            model_tool_devices_used=["cpu", "cuda"],
        )
        rep_gpu = report_of(b1, ev1, run_gpu)
        self.assertEqual(rep_gpu["model_tool_device_used"], "cuda")
        self.assertEqual(rep_gpu["model_tool_devices_used"], ["cpu", "cuda"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_cand = _make_harness(root / "cand_gpu", tag="g2a")
                suite = SimpleNamespace(
                    id="v25.dev",
                    title="v25",
                    train=[b1.task.id],
                    holdout=[],
                    digest="sd_v25dev",
                    gates=SuiteGates(),
                    tasks=lambda _: [b1.task],
                )
                ledger_path = root / "ledger.sqlite3"
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(EvolveConfig(suite="v25.dev", repeats=1), ledger_path)
                evo.benches = {b1.task.id: b1}
                snap = Snapshot(0, {b1.task.id: None})

                # 1) judge.report_of -> loop._fast_track_templates
                with (
                    patch("ecogym.evolution.loop.discover_runtime", return_value=_fake_runtime(root)),
                    patch("ecogym.evolution.loop.ecogym_home", return_value=root / "home"),
                    patch("ecogym.evolution.loop.scratch_root", return_value=root),
                    patch.object(evo, "_ensure_model_context", return_value=object()),
                    patch("ecogym.evolution.loop.judge_steady", return_value=(rep_gpu, ev1)),
                ):
                    ft_entries = evo._fast_track_templates(
                        "evo:v25dev", 2, [(h_cand, "candidate", "a")], snap, "plan_dev_1234", notify=False
                    )
                self.assertEqual(len(ft_entries), 1)
                self.assertEqual(ft_entries[0]["model_tool_device_used"], "cuda")
                self.assertEqual(ft_entries[0]["model_tool_devices_used"], ["cpu", "cuda"])
                self.assertAlmostEqual(ft_entries[0]["model_tool_seconds"], 1.8, places=3)

                # 2) judge.report_of -> evolver._judge_template & _check_candidate_locked smoke
                #    (even when task 0 has no model keys and only task 1 used cuda!)
                evo_root = root / "evo_dev"
                work = evo_root / "work"
                copy_tree(h_cand.root, work / "incumbent")
                copy_tree(h_cand.root, work / "candidates" / "a")
                (work / "proposals").mkdir(parents=True, exist_ok=True)
                (work / "proposals" / "a.md").write_text(
                    "---\nhypothesis: gpu check\n---\nCheck device propagation.\n", encoding="utf-8"
                )
                (work / "candidates" / "a" / "template" / "predictor.py").write_text(
                    h_cand.root.joinpath("template/predictor.py").read_text(encoding="utf-8")
                    + "\n# gpu tweak\n",
                    encoding="utf-8",
                )
                rep_no_mt = {
                    "status": "ok",
                    "score": 0.40,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.5,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
                tools = EvolverTools(
                    root=evo_root,
                    incumbent=h_cand,
                    names=("a",),
                    tag="g3",
                    smoke=b1,
                    others=[b2],
                    runtime=_fake_runtime(root),
                    limits=Limits(),
                    forbidden=(),
                    deadline=clock.now() + 600.0,
                    usage=lambda: {},
                    event=lambda _k, _b: None,
                    generation=3,
                    cancel=None,
                    pinned=False,
                    archived={},
                    known=set(),
                    workers=1,
                    model_context=SimpleNamespace(
                        enabled=True,
                        digest="v25-mctx",
                        allowed_models=(),
                        artifacts=None,
                        is_model_allowed=lambda _m: True,
                        config=SimpleNamespace(model_device="cuda", model_training_enabled=True),
                    ),
                )
                call_idx = {"n": 0}

                def _judge_side_effect(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], Any]:
                    idx = call_idx["n"]
                    call_idx["n"] += 1
                    return (rep_no_mt, None) if idx == 0 else (rep_gpu, ev1)

                with (
                    patch.object(evolver, "judge_program", side_effect=_judge_side_effect),
                    patch.object(
                        tools,
                        "incumbent_smoke",
                        return_value={b1.task.id: rep_no_mt, b2.task.id: rep_no_mt},
                    ),
                ):
                    chk = tools.check_candidate("a")
                self.assertEqual(chk["smoke"]["model_tool_device_used"], "cuda")
                self.assertEqual(chk["smoke"]["model_tool_devices_used"], ["cpu", "cuda"])
                tel = tools.model_telemetry_summary()
                self.assertEqual(tel["device_used"], "cuda")
                self.assertEqual(tel["devices_used"], ["cpu", "cuda"])

                # 3) run_evolver session/outcome -> loop._log_evolver_finished ledger record
                evo._log_evolver_finished(
                    "evo:v25dev",
                    3,
                    {
                        "session": {
                            "status": "finished",
                            "seconds": 10.0,
                            "tokens": 100,
                            "metered_tokens": 100,
                            "llm_calls": 1,
                            "answered_calls": 1,
                            "failed_calls": 0,
                            "trajectory": {},
                            "activity": {
                                "model_tool_seconds": 1.8,
                                "device_used": "cuda",
                                "devices_used": ["cpu", "cuda"],
                                "model_tool_device_used": "cuda",
                                "model_tool_devices_used": ["cpu", "cuda"],
                            },
                            "final_text": "done",
                        },
                        "candidates": [],
                        "model_tool_seconds": 1.8,
                        "device_used": "cuda",
                        "devices_used": ["cpu", "cuda"],
                        "model_tool_device_used": "cuda",
                        "model_tool_devices_used": ["cpu", "cuda"],
                    },
                )
                with Ledger(ledger_path) as db:
                    ev_rows = [e.body for e in db.events("evo:v25dev") if e.kind == "evolver_finished"]
                self.assertEqual(len(ev_rows), 1)
                self.assertEqual(ev_rows[0]["model_tool_device_used"], "cuda")
                self.assertEqual(ev_rows[0]["model_tool_devices_used"], ["cpu", "cuda"])
                self.assertEqual(ev_rows[0]["device_used"], "cuda")

    def test_episode_retry_clears_stale_device_telemetry_and_guards_str_and_empty_outcome(self) -> None:
        b1 = synthetic_bench(
            task=synthetic_task(id="v25.retry1@1", dataset="ds_r1"),
            frame=synthetic_frame(days=20, seed=41),
        )
        stage1 = b1.stage(SCORED_STAGE)
        ev1 = _eval_with_error(stage1, np.zeros_like(stage1.observed), solver="retry_tpl")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_cand = _make_harness(root / "cand_retry", tag="g2r")
                pred_path = root / "pred_retry.npz"
                save_predictions(pred_path, b1, ev1)
                pred_dig = loop_mod.file_digest(pred_path)
                suite = SimpleNamespace(
                    id="v25.retry",
                    title="v25",
                    train=[b1.task.id],
                    holdout=[],
                    digest="sd_v25retry",
                    gates=SuiteGates(),
                    tasks=lambda _: [b1.task],
                )
                ledger_path = root / "ledger.sqlite3"
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(EvolveConfig(suite="v25.retry", repeats=1, retries=1), ledger_path)
                evo.benches = {b1.task.id: b1}
                snap = Snapshot(0, {b1.task.id: None})

                # 1) Attempt 0 uses CUDA & triggers degenerate retry; attempt 1 finishes without model tools
                #    -> stale GPU telemetry from attempt 0 MUST be cleared from returned entry.
                attempt_results = [
                    {
                        "episode": "ep:deg0",
                        "status": "timeout",
                        "exit_code": 124,
                        "score": 0.0,
                        "predictions": str(pred_path),
                        "scored": {"status": "ok", "score": 0.0, "predictions_digest": pred_dig},
                        "tokens": 100,
                        "metered_tokens": 100,
                        "seconds": 300.0,
                        "local_evaluations": 0,
                        "submissions": 0,
                        "model_tool_device_used": "cuda",
                        "model_tool_devices_used": ["cpu", "cuda"],
                    },
                    {
                        "episode": "ep:ok1",
                        "status": "finished",
                        "score": 0.42,
                        "predictions": str(pred_path),
                        "scored": {"status": "ok", "score": 0.42, "predictions_digest": pred_dig},
                        "tokens": 120,
                        "metered_tokens": 120,
                        "seconds": 40.0,
                        "local_evaluations": 2,
                        "submissions": 1,
                    },
                ]
                with (
                    patch.object(evo, "_gate", return_value=None),
                    patch.object(evo, "_ensure_model_context", return_value=None),
                    patch.object(evo, "_notify"),
                    patch("ecogym.evolution.loop.run_episode", side_effect=attempt_results),
                ):
                    entry_clean = evo._episode(
                        "evo:v25retry", 1, h_cand, "candidate", "a", b1.task, 0, snap, "plan1", 0
                    )
                self.assertEqual(entry_clean["episode"], "ep:ok1")
                self.assertEqual(entry_clean["attempt"], 1)
                self.assertNotIn("model_tool_device_used", entry_clean)
                self.assertNotIn("model_tool_devices_used", entry_clean)

                # 2) Attempt 0 uses CUDA & triggers degenerate retry; attempt 1 raises and exhausts retries
                #    -> stale GPU telemetry from attempt 0 MUST also be cleared on error path.
                with (
                    patch.object(evo, "_gate", return_value=None),
                    patch.object(evo, "_ensure_model_context", return_value=None),
                    patch.object(evo, "_notify"),
                    patch(
                        "ecogym.evolution.loop.run_episode",
                        side_effect=[attempt_results[0], RuntimeError("boom1"), RuntimeError("boom2")],
                    ),
                ):
                    entry_err = evo._episode(
                        "evo:v25retry", 1, h_cand, "candidate", "a", b1.task, 0, snap, "plan1", 0
                    )
                self.assertEqual(entry_err["status"], "error")
                self.assertNotIn("model_tool_device_used", entry_err)
                self.assertNotIn("model_tool_devices_used", entry_err)

                # 3) Bare string in model_tool_devices_used must NOT split into chars in _episode/_recover_episodes
                str_dev_res = {
                    **attempt_results[1],
                    "episode": "ep:strdev",
                    "model_tool_device_used": "cuda",
                    "model_tool_devices_used": "cuda",
                }
                with (
                    patch.object(evo, "_gate", return_value=None),
                    patch.object(evo, "_ensure_model_context", return_value=None),
                    patch.object(evo, "_notify"),
                    patch("ecogym.evolution.loop.run_episode", return_value=str_dev_res),
                ):
                    entry_str = evo._episode(
                        "evo:v25retry", 1, h_cand, "candidate", "a", b1.task, 0, snap, "plan1", 0
                    )
                self.assertEqual(entry_str["model_tool_devices_used"], ["cuda"])

                ctx = {
                    "evolution": "evo:v25rec",
                    "generation": 1,
                    "role": "candidate",
                    "candidate": "a",
                    "replicate": 0,
                    "attempt": 0,
                    "round_plan": "plan_rec",
                }
                with Ledger(ledger_path) as led:
                    led.append(
                        "ep:rec_str",
                        "episode_started",
                        {
                            "task_id": b1.task.id,
                            "harness": {"digest": h_cand.digest},
                            "context": ctx,
                            "minutes": 5.0,
                            "limits": asdict(evo.config.limits),
                        },
                    )
                    led.append(
                        "ep:rec_str",
                        "episode_scored",
                        {
                            "status": "ok",
                            "score": 0.42,
                            "start": False,
                            "digest": "p_rec",
                            "predictions": pred_path.name,
                            "predictions_digest": pred_dig,
                        },
                    )
                    led.append(
                        "ep:rec_str",
                        "episode_finished",
                        {
                            "status": "finished",
                            "seconds": 30.0,
                            "tokens": 100,
                            "metered_tokens": 100,
                            "submissions": 1,
                            "local_evaluations": 1,
                            "score": 0.42,
                            "model_tool_device_used": "cuda",
                            "model_tool_devices_used": "cuda",
                            "trajectory": {"dir": str(root)},
                        },
                    )
                rec, _ = evo._recover_episodes("evo:v25rec", 1, "plan_rec", snap)
                resumed = next(iter(rec.values()))
                self.assertEqual(resumed["model_tool_device_used"], "cuda")
                self.assertEqual(resumed["model_tool_devices_used"], ["cuda"])

                # 4) _log_evolver_finished falls back to session when outcome maps telemetry keys to None/""/[]
                #    while preserving numeric 0.0 on outcome.
                base_sess = {
                    "status": "finished",
                    "seconds": 10.0,
                    "tokens": 100,
                    "metered_tokens": 100,
                    "llm_calls": 1,
                    "answered_calls": 1,
                    "failed_calls": 0,
                    "trajectory": {},
                    "activity": {},
                    "final_text": "done",
                    "model_tool_seconds": 2.5,
                    "device_used": "cuda",
                    "devices_used": ["cpu", "cuda"],
                    "model_tool_device_used": "cuda",
                    "model_tool_devices_used": ["cpu", "cuda"],
                }
                evo._log_evolver_finished(
                    "evo:v25fb",
                    1,
                    {
                        "session": base_sess,
                        "candidates": [],
                        "model_tool_seconds": None,
                        "device_used": "",
                        "devices_used": [],
                        "model_tool_device_used": None,
                        "model_tool_devices_used": [],
                    },
                )
                evo._log_evolver_finished(
                    "evo:v25zero",
                    1,
                    {
                        "session": {**base_sess, "model_tool_seconds": 9.9},
                        "candidates": [],
                        "model_tool_seconds": 0.0,
                    },
                )
                with Ledger(ledger_path) as db:
                    fb_rows = [e.body for e in db.events("evo:v25fb") if e.kind == "evolver_finished"]
                    z_rows = [e.body for e in db.events("evo:v25zero") if e.kind == "evolver_finished"]
                self.assertEqual(fb_rows[0]["model_tool_seconds"], 2.5)
                self.assertEqual(fb_rows[0]["device_used"], "cuda")
                self.assertEqual(fb_rows[0]["devices_used"], ["cpu", "cuda"])
                self.assertEqual(fb_rows[0]["model_tool_device_used"], "cuda")
                self.assertEqual(fb_rows[0]["model_tool_devices_used"], ["cpu", "cuda"])
                self.assertEqual(z_rows[0]["model_tool_seconds"], 0.0)

                # 5) _aggregate_smoke_model_telemetry ignores non-Mapping entries in reports
                agg = _aggregate_smoke_model_telemetry({
                    "bad_none": None,
                    "bad_str": "not-a-dict",
                    "t_gpu": {
                        "model_tool_seconds": 1.25,
                        "model_cache_hits": 3,
                        "model_cache_misses": 1,
                        "model_tool_device_used": "cuda",
                        "model_tool_devices_used": ["cpu", "cuda"],
                    },
                })
                self.assertEqual(agg["model_tool_seconds"], 1.25)
                self.assertEqual(agg["model_cache_hits"], 3)
                self.assertEqual(agg["model_cache_misses"], 1)
                self.assertEqual(agg["model_tool_device_used"], "cuda")
                self.assertEqual(agg["model_tool_devices_used"], ["cpu", "cuda"])

                # 6) _extract_model_tool_device_fields falls back when primary has whitespace-only values
                dev_fb, devs_fb = loop_mod._extract_model_tool_device_fields(
                    {"model_tool_device_used": "   ", "model_tool_devices_used": ["  "]},
                    {"model_tool_device_used": "cuda", "model_tool_devices_used": "cuda"},
                )
                self.assertEqual(dev_fb, "cuda")
                self.assertEqual(devs_fb, ["cuda"])

                # 7) _extract_fast_track_model_telemetry normalizes bare string & frozenset devices
                ft_str = loop_mod._extract_fast_track_model_telemetry({"model_tool_devices_used": "cuda"})
                self.assertEqual(ft_str["model_tool_devices_used"], ["cuda"])
                ft_set = loop_mod._extract_fast_track_model_telemetry(
                    {"model_tool_devices_used": frozenset({"cuda", "cpu"})}
                )
                self.assertEqual(ft_set["model_tool_devices_used"], ["cpu", "cuda"])
                self.assertEqual(
                    loop_mod._extract_fast_track_model_telemetry(
                        {"model_tool_device_used": "   ", "model_tool_devices_used": ["  "]}
                    ),
                    {},
                )

                # 8) _log_evolver_finished falls back on whitespace-only outcome devices & normalizes bare string
                evo._log_evolver_finished(
                    "evo:v25ws",
                    1,
                    {
                        "session": {**base_sess, "devices_used": "cuda", "model_tool_devices_used": "cuda"},
                        "candidates": [],
                        "device_used": "   ",
                        "devices_used": ["  "],
                        "model_tool_device_used": "  ",
                        "model_tool_devices_used": "  ",
                    },
                )
                with Ledger(ledger_path) as db:
                    ws_rows = [e.body for e in db.events("evo:v25ws") if e.kind == "evolver_finished"]
                self.assertEqual(ws_rows[0]["device_used"], "cuda")
                self.assertEqual(ws_rows[0]["devices_used"], ["cuda"])
                self.assertEqual(ws_rows[0]["model_tool_device_used"], "cuda")
                self.assertEqual(ws_rows[0]["model_tool_devices_used"], ["cuda"])


class TestV25TabularSeriesSlicesPipeline(unittest.TestCase):
    """Glue 4: tabular_features -> evolver -> broker.train_standalone -> worker_main per-series split."""

    def test_series_slices_end_to_end_from_tabular_features_through_broker_into_worker_main(
        self,
    ) -> None:
        rng = np.random.default_rng(2525)
        n_tasks = 4
        n_steps = 80
        prefix_items: list[dict[str, Any]] = []
        for tid in range(n_tasks):
            t_idx = np.arange(n_steps, dtype=np.float64)
            y = 10.0 * (tid + 1) + 0.05 * t_idx + rng.normal(0.0, 0.2, size=n_steps)
            act = rng.normal(0.0, 1.0, size=n_steps)
            env = np.sin(t_idx / 8.0) + tid
            vals = np.column_stack([y, act, env])
            prefix_items.append({
                "task_id": f"task_{tid}",
                "stage": MAX_STAGE_STANDALONE,
                "columns": ["y", "u_act", "e_env"],
                "values": vals,
                "spec": {
                    "task": f"task_{tid}",
                    "targets": ["y"],
                    "horizons": [1, 6],
                    "step": "1h",
                    "columns": [
                        {"name": "y", "role": "target"},
                        {"name": "u_act", "role": "action"},
                        {"name": "e_env", "role": "environment"},
                    ],
                },
            })

        # Step 1: evolver._prepare_standalone_train_data delegates to tabular_features.build_tabular_train_dataset
        train_data, channel_indep, resolved_schema = EvolverTools._prepare_standalone_train_data(
            prefix_items,
            is_sequence=False,
            feature_schema={},
        )
        self.assertTrue(channel_indep)
        self.assertIn("series_slices", resolved_schema)
        slices = resolved_schema["series_slices"]
        # 4 tasks * 1 target * 2 horizons = 8 contiguous slices covering every row
        self.assertEqual(len(slices), n_tasks * 2)
        self.assertEqual(slices[0][0], 0)
        self.assertEqual(slices[-1][1], train_data["X_train"].shape[0])

        # Also cross-check direct tabular_features output matches
        x_direct, y_direct, direct_schema = tf_mod.build_tabular_train_dataset(prefix_items)
        self.assertEqual(slices, direct_schema["series_slices"])
        self.assertEqual(train_data["X_train"].shape, x_direct.shape)
        self.assertEqual(train_data["y_train"].shape, y_direct.shape)

        # Step 2 -> 3: broker.train_standalone forwards series_slices to worker_main,
        # and worker_main._per_series_embargo_split populates val across EVERY task slice!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "artifacts"),
            )
            observed_splits: list[tuple[np.ndarray, np.ndarray]] = []
            captured_meta: list[dict[str, Any]] = []

            def _inproc_worker_call(
                op: str, meta: dict[str, Any], arrays: dict[str, np.ndarray], **_kw: Any
            ) -> tuple[dict[str, Any], dict[str, Any]]:
                captured_meta.append({"op": op, **meta})
                raw_slices = meta.get("series_slices")
                tr_idx, va_idx = worker_main_mod._per_series_embargo_split(
                    arrays["X_train"].shape[0],
                    series_slices=raw_slices,
                    val_frac=0.15,
                )
                observed_splits.append((tr_idx, va_idx))
                out_dir = Path(meta["output_dir"])
                wpath = out_dir / "weights.safetensors"
                worker_main_mod._save_safetensors(
                    wpath,
                    {
                        "constant_values": np.array([float(np.mean(arrays["y_train"][tr_idx]))], dtype=np.float64),
                        "was_1d": np.array([1], dtype=np.int64),
                    },
                    metadata={"trainer": "tabm", "kind": "constant_tabular"},
                )
                return (
                    {
                        "weights_path": str(wpath),
                        "weights_filename": wpath.name,
                        "config": dict(meta.get("config") or {}),
                        "metrics": {"device_used": "cpu"},
                        "backend": "pytorch_tabm:cpu",
                        "device_used": "cpu",
                    },
                    {},
                )

            try:
                with patch.object(broker, "_worker_call_with_arrays", side_effect=_inproc_worker_call):
                    broker.train_standalone(
                        name="v25_tabm_int",
                        kind="tabular_regressor",
                        trainer="tabm",
                        train_data=train_data,
                        feature_schema=resolved_schema,
                        config={"epochs": 2},
                        train_tasks=[f"task_{tid}" for tid in range(n_tasks)],
                    )
            finally:
                broker.close()

            self.assertEqual(len(captured_meta), 1)
            self.assertEqual(captured_meta[0]["series_slices"], slices)
            tr_idx, va_idx = observed_splits[0]
            self.assertEqual(len(set(tr_idx.tolist()) & set(va_idx.tolist())), 0)
            # Every single slice [start, end, h] MUST contribute to both train and val with >= h embargo gap!
            for start, end, h in slices:
                sl_tr = tr_idx[(tr_idx >= start) & (tr_idx < end)]
                sl_va = va_idx[(va_idx >= start) & (va_idx < end)]
                self.assertGreater(sl_tr.size, 0, f"slice {(start, end, h)} missing train rows")
                self.assertGreater(sl_va.size, 0, f"slice {(start, end, h)} missing val rows")
                self.assertGreaterEqual(
                    int(sl_va.min()) - int(sl_tr.max()),
                    int(h) + 1,
                    f"slice {(start, end, h)} violated causal h-step embargo",
                )


if __name__ == "__main__":
    unittest.main()
