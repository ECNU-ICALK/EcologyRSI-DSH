"""V36 WS-3 comprehensive tests for Evolver Mode B guardrails, unified wall-clock/timeout_retry,
_verified_runtime_speedup <-> Relay <-> Outer ZVP integrity, false Relay fast-track fix,
Two-Tier Relay screening, voi_reprobe canonical probe gate, model_tool_seconds aggregation,
analytical wave-math admission, multi-replicate verify_holdout(..., repeats=2), and Colab V36 sync.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits, file_digest, save_predictions
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import verify as verify_mod
from ecogym.evolution.evolver import (
    CHECK_CANDIDATE_RESERVE_SECONDS,
    EvolverSettings,
    EvolverTools,
    _evaluate_standalone_artifact_ood_gate,
    _proportional_screen_variant_timeout,
    brief,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _aggregate_entries_model_tool_seconds,
    _auto_fast_track_status,
    _extract_episode_model_tool_seconds,
    _is_verified_runtime_speedup,
    _recent_template_keep_rate,
    _relay_template_keep_rate,
    compute_holdout_verify_reserve_seconds,
    estimate_upcoming_round_seconds,
)
from ecogym.evolution.records import EpisodeKind
from ecogym.harness import Harness
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_harness(root: Path, *, name: str = "inc", code: str = "class Predictor:\n    pass\n") -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "template" / "predictor.py").write_text(code, encoding="utf-8")
    (root / "instructions.md").write_text("Follow instructions cleanly.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Lessons\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name} summary"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(root)


def _make_stage_eval(stage, target_skill: float, *, seed: int = 0, name: str = "m") -> Evaluation:
    rng = np.random.default_rng(seed)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    raw_target = max(0.05, 1.0 - float(target_skill))
    jitter = rng.normal(0.0, 0.002, size=stage.size)
    mult = np.clip(raw_target + jitter, 0.05, 2.0)
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - target_skill) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome(name, {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str = "inc",
    role: str = "candidate",
    candidate: str | None = "r1a",
    status: str = "finished",
    scored_start: bool = False,
    fast_track: bool = False,
    extra: dict | None = None,
) -> dict:
    rec = {
        "episode": ep_id,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": 0,
        "status": status,
        "score": score,
        "score_status": "ok",
        "score_rejudged": False,
        "scored_start": scored_start,
        "fast_track": fast_track,
        "predictions": f"/tmp/{ep_id}.npz",
        "predictions_digest": f"pd:{ep_id}",
        "score_stage": "model_selection",
        "judge_protocol": JUDGE_PROTOCOL,
    }
    if extra:
        rec.update(extra)
    return rec


def _make_evolver_tools(
    root: Path,
    bench,
    incumbent: Harness,
    *,
    model_context: ModelToolsContext | None = None,
    suite_gates: SuiteGates | None = None,
    deadline_offset: float = 1800.0,
    episode_minutes: float = 35.0,
    stage_budget_seconds: float | None = None,
    others=(),
) -> EvolverTools:
    work = root / "work"
    (work / "candidates" / "a").mkdir(parents=True, exist_ok=True)
    shutil.copytree(incumbent.root, work / "candidates" / "a", dirs_exist_ok=True)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    return EvolverTools(
        root=root,
        incumbent=incumbent,
        names=("a",),
        tag="t",
        smoke=bench,
        others=others,
        runtime=None,  # type: ignore[arg-type]
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + deadline_offset,
        usage=lambda: {},
        event=lambda _k, _b: None,
        generation=1,
        model_context=model_context,
        suite_gates=suite_gates,
        episode_minutes=episode_minutes,
        stage_budget_seconds=stage_budget_seconds if stage_budget_seconds is not None else deadline_offset,
    )


class TestV36ModeBEvolverGuardrails(unittest.TestCase):
    def test_train_standalone_model_fail_fast_rejects_missing_action_policy_on_probe_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = synthetic_frame(160, seed=11)
            probe = {
                "name": "u_to_y",
                "control": "u",
                "target": "y",
                "delta": 1.0,
                "direction": "negative",
                "horizons": [1],
            }
            task = synthetic_task(
                id="syn:ctrl0",
                dataset="d_ctrl",
                horizons=(1,),
                probes=(probe,),
            )
            bench = synthetic_bench(frame=frame, task=task)
            inc = _make_harness(root / "inc")
            art_store = ArtifactStore(root / "artifacts")
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_device="cpu",
                model_max_trains_per_gen=4,
            )
            mctx = ModelToolsContext(config=cfg, artifacts=art_store, train_budget_remaining=4)
            tools = _make_evolver_tools(
                root / "ev",
                bench,
                inc,
                model_context=mctx,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )
            with self.assertRaises(ToolError) as ctx:
                tools.train_standalone_model("unconstrained_tab", "tabular_regressor", "lightgbm")
            self.assertIn("action_policy", str(ctx.exception))
            self.assertEqual(mctx.train_budget_remaining, 4)

            # Explicit config={"action_monotonicity": ...} must NOT be falsely rejected by fail-fast!
            broker_seen: dict = {}

            class _FakeMonoBroker:
                def train_standalone(self, **kwargs):
                    broker_seen.update(kwargs)
                    info = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"w": np.zeros((2, 2), dtype=np.float32)},
                        config=kwargs["config"],
                        feature_schema=kwargs["feature_schema"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        metrics={"device_used": "cpu"},
                    )
                    return {
                        "artifact_digest": info["digest"],
                        "manifest": info,
                        "device_used": "cpu",
                        "action_policy_enforced": True,
                    }

            mctx.broker = _FakeMonoBroker()
            # Also verify OOD gate coalesces None keys in eval_result/eval_metrics cleanly:
            # eval_result has blend_w=None (falls back to eval_metrics or None) and pre_mean=0.40 / mean=0.25
            # while eval_metrics carries None for calibration_pre_mean/calibration_uq_mean (falls back to eval_result).
            fake_mono_eval = {
                "status": "ok",
                "scope": "fast",
                "mean": 0.25,
                "pre_mean": 0.40,
                "blend_w": 0.50,
                "blend_uq_gain": 0.02,
                "probes": {"pass_rate": 1.0, "passed": True},
                "blend_probe_safe": True,
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=fake_mono_eval):
                mono_out = tools.train_standalone_model(
                    "mono_cfg_tab",
                    "tabular_regressor",
                    "lightgbm",
                    config={"action_monotonicity": -1},
                )
            self.assertTrue(mono_out["ok"])
            self.assertEqual(broker_seen["config"]["action_monotonicity"], -1)
            self.assertAlmostEqual(mono_out["pre_to_uq_drop"], 0.15, places=3)
            self.assertAlmostEqual(mono_out["recommended_blend_w"], 0.25, places=3)
            self.assertIn("adapt_artifact_on_history", mono_out["ood_overfit_warning"])

    def test_train_standalone_model_sequence_panel_preflight_reject_and_autoclamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = synthetic_frame(160, seed=12)
            task = synthetic_task(id="syn:seq0", dataset="d_seq", horizons=(1, 2))
            bench = synthetic_bench(frame=frame, task=task)
            inc = _make_harness(root / "inc")
            art_store = ArtifactStore(root / "artifacts")
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_device="cpu",
                model_max_trains_per_gen=4,
            )
            mctx = ModelToolsContext(config=cfg, artifacts=art_store, train_budget_remaining=4)
            tools = _make_evolver_tools(root / "ev", bench, inc, model_context=mctx)

            # 1) Infeasible short segmented panel -> rejected upfront before broker/GPU training
            infeasible_mod = SimpleNamespace(
                check_sequence_panel_feasibility=lambda prefix_items, *, lookback, horizons: {
                    "feasible": False,
                    "effective_lookback": 0,
                    "median_segment_len": 12.0,
                    "p90_segment_len": 12.0,
                    "usable_windows": 10,
                    "reason": "short_segmented_panel",
                }
            )
            with (
                patch.object(evolver_mod, "_import_sequence_features_module", return_value=infeasible_mod),
                self.assertRaises(ToolError) as ctx,
            ):
                tools.train_standalone_model(
                    "short_seq",
                    "sequence_forecaster",
                    "dlinear_revin",
                    config={"lookback": 24},
                    control_blind=True,
                )
            self.assertIn("short_segmented_panel", str(ctx.exception))
            self.assertEqual(mctx.train_budget_remaining, 4)

            # 2) Clampable panel -> lookback auto-clamped from 24 to 7 before broker.train_standalone
            captured: dict = {}

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    captured.update(kwargs)
                    info = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"w": np.zeros((2, 2), dtype=np.float32)},
                        config=kwargs["config"],
                        feature_schema=kwargs["feature_schema"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        metrics={"device_used": "cpu"},
                    )
                    return {"artifact_digest": info["digest"], "manifest": info, "device_used": "cpu"}

            mctx.broker = _FakeBroker()
            clamp_mod = SimpleNamespace(
                check_sequence_panel_feasibility=lambda prefix_items, *, lookback, horizons: {
                    "feasible": True,
                    "effective_lookback": 7,
                    "median_segment_len": 12.0,
                    "p90_segment_len": 12.0,
                    "usable_windows": 120,
                    "reason": "clamped_lookback",
                },
                build_sequence_train_payload=lambda items, *, feature_schema, stage: (
                    {"stage": stage, "X": np.zeros((4, 7, 1))},
                    True,
                    dict(feature_schema),
                ),
            )
            fake_eval = {
                "status": "ok",
                "scope": "fast",
                "mean": 0.22,
                # pre - uq = 0.13 > 0.08 triggers ood_overfit_warning & caps recommended_blend_w <= 0.25
                "pre_mean": 0.35,
                "blend_w": 0.55,
                "blend_uq_gain": 0.02,
                "blend_probe_safe": True,
            }
            eval_calls: list[dict] = []

            def _capture_eval(tpl_dir, **ev_kw):
                eval_calls.append(dict(ev_kw))
                return dict(fake_eval)

            with (
                patch.object(evolver_mod, "_import_sequence_features_module", return_value=clamp_mod),
                patch.object(tools, "_evaluate_probe_template", side_effect=_capture_eval),
            ):
                out = tools.train_standalone_model(
                    "clamped_seq",
                    "sequence_forecaster",
                    "dlinear_revin",
                    config={"lookback": 24},
                    control_blind=True,
                )
            self.assertTrue(out["ok"])
            self.assertEqual(captured["config"]["lookback"], 7)
            self.assertEqual(captured["feature_schema"]["lookback"], 7)
            self.assertIn("24->7", out["lookback_clamped_warning"])
            self.assertTrue(out["safe_for_inference"])
            self.assertAlmostEqual(out["recommended_blend_w"], 0.25)
            self.assertIn("adapt_artifact_on_history", out["ood_overfit_warning"])
            self.assertIn("adapt_artifact_on_history", out["online_calibration_snippet"])
            # V44 PF2-2: builtin sequence models with OOD warning also execute online-adaptation eval
            self.assertEqual(len(eval_calls), 2)
            self.assertTrue(str(eval_calls[1].get("label") or "").endswith(":online_adapt"))
            self.assertIsNotNone(eval_calls[0].get("wall_deadline"))
            self.assertIsNotNone(eval_calls[1].get("wall_deadline"))

    def test_standalone_artifact_ood_gate_and_online_calibration_guidance(self) -> None:
        # 1) Gate truth table: requires (action_policy_enforced or control_blind) AND blend_uq_gain > 0 AND probe_passed
        g_ok = _evaluate_standalone_artifact_ood_gate(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.015,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.28,
            calibration_uq_mean=0.25,
            blend_w=0.40,
        )
        self.assertTrue(g_ok["safe_for_inference"])
        self.assertEqual(g_ok["ood_overfit_warning"], "")
        self.assertAlmostEqual(g_ok["recommended_blend_w"], 0.40)

        # Unenforced & not control_blind -> unsafe
        g_nopol = _evaluate_standalone_artifact_ood_gate(
            action_policy_enforced=False,
            control_blind=False,
            blend_uq_gain=0.02,
            probe_passed=True,
            tasks_have_probes=True,
        )
        self.assertFalse(g_nopol["safe_for_inference"])

        # Non-positive blend_uq_gain -> unsafe
        g_neg = _evaluate_standalone_artifact_ood_gate(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.0,
            probe_passed=True,
            tasks_have_probes=True,
        )
        self.assertFalse(g_neg["safe_for_inference"])

        # Failed probe -> unsafe
        g_bad_probe = _evaluate_standalone_artifact_ood_gate(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.03,
            probe_passed=False,
            tasks_have_probes=True,
        )
        self.assertFalse(g_bad_probe["safe_for_inference"])

        # OOD pre->uq drop > 0.08 caps recommended_blend_w <= 0.25 & surfaces adapt_artifact_on_history
        g_ood = _evaluate_standalone_artifact_ood_gate(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.02,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.40,
            calibration_uq_mean=0.26,
            blend_w=0.60,
        )
        self.assertTrue(g_ood["safe_for_inference"])
        self.assertAlmostEqual(g_ood["recommended_blend_w"], 0.25)
        self.assertIn("adapt_artifact_on_history", g_ood["ood_overfit_warning"])
        self.assertGreater(g_ood["pre_to_uq_drop"], 0.08)

        # Mode B brief() also surfaces adapt_artifact_on_history guidance
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench(frame=synthetic_frame(120, seed=13), task=synthetic_task(id="syn:b0"))
            inc = _make_harness(root / "inc")
            mctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                artifacts=ArtifactStore(root / "arts"),
            )
            suite = SimpleNamespace(
                id="syn",
                title="Synthetic",
                gates=SuiteGates(),
                train=["syn:b0"],
            )
            md = brief(
                generation=1,
                suite=suite,
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=("a",),
                repeats=2,
                episode_minutes=35.0,
                episode_tokens=100000,
                model="deepseek-v4-pro",
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=45.0,
                tokens=100000,
                deadline=clock.now() + 2700.0,
                model_context=mctx,
            )
            self.assertIn("adapt_artifact_on_history", md)
            self.assertIn("apply_artifact_calibration", md)


class TestV36WallClockReserveAndTimeoutRetry(unittest.TestCase):
    def test_wall_deadline_forwarded_and_proportional_screen_timeout(self) -> None:
        # Proportional screen timeout math
        self.assertEqual(_proportional_screen_variant_timeout(480.0, 2250.0), 480.0)
        self.assertEqual(_proportional_screen_variant_timeout(480.0, 1200.0), 300.0)
        self.assertEqual(_proportional_screen_variant_timeout(300.0, 400.0), 100.0)
        self.assertEqual(_proportional_screen_variant_timeout(300.0, 120.0), 60.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench(frame=synthetic_frame(140, seed=21), task=synthetic_task(id="syn:w0"))
            inc = _make_harness(root / "inc", code="class Predictor:\n    def fit(self, h, future=None): pass\n")
            tools = _make_evolver_tools(
                root / "ev",
                bench,
                inc,
                deadline_offset=600.0,
                episode_minutes=10.0,
                stage_budget_seconds=600.0,
            )
            seen_deadlines: list[float | None] = []
            ev_obj = _make_stage_eval(bench.stage("calibration_uq"), 0.25, seed=1)

            def _fake_judge(
                b, program, stage, runtime, *, limits=None, cancel=None,
                check_runtime_diagnostics=False, wall_deadline=None, **kw,
            ):
                seen_deadlines.append(wall_deadline)
                return (
                    {
                        "status": "ok",
                        "score": 0.25,
                        "coverage": 1.0,
                        "fit_seconds": 0.2,
                        "seconds": 1.0,
                        "errors": [],
                        "stderr": "",
                        "cells": [],
                    },
                    ev_obj,
                )

            # Copy variant with edit
            var_dir = tools.work / "variants" / "v1"
            shutil.copytree(inc.root / "template", var_dir)
            (var_dir / "predictor.py").write_text(
                "class Predictor:\n    x = 1\n    def fit(self, h, future=None): pass\n", encoding="utf-8"
            )
            t_before = time.monotonic()
            with patch.object(evolver_mod, "judge_program", side_effect=_fake_judge):
                scr = tools.screen_templates(["v1"], scope="full")
            self.assertEqual(scr["variants"][0]["status"], "ok")
            # At least one call from screen_templates forwarded monotonic wall_deadline honoring finalize reserve
            scr_dls = [d for d in seen_deadlines if d is not None]
            self.assertTrue(scr_dls)
            # With 600s stage budget, proportional cap = max(60, 0.25*600) = 150s, so deadline <= t_before + 160s
            self.assertLessEqual(scr_dls[-1], t_before + 160.0)
            self.assertGreater(scr_dls[-1], t_before + 10.0)

            # check_candidate forwards wall_deadline reserving CHECK_CANDIDATE_RESERVE_SECONDS (15s)
            seen_deadlines.clear()
            (tools.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "class Predictor:\n    x = 2\n    def fit(self, h, future=None): pass\n", encoding="utf-8"
            )
            t_chk = time.monotonic()
            with patch.object(evolver_mod, "judge_program", side_effect=_fake_judge):
                tools.check_candidate("a")
            chk_dls = [d for d in seen_deadlines if d is not None]
            self.assertTrue(chk_dls)
            # Remaining ~600s minus 15s reserve -> ~t_chk + 585s (strictly below t_chk + 600 - 10)
            self.assertLessEqual(chk_dls[-1], t_chk + 600.0 - CHECK_CANDIDATE_RESERVE_SECONDS + 5.0)
            self.assertGreater(chk_dls[-1], t_chk + 500.0)

            # _evaluate_probe_template forwards wall_deadline into frontier & working blend-reference warming
            ref_h = _make_harness(root / "ref_h", name="ref_h", code="class Predictor:\n    x = 9\n")
            tools.archived = {"g1a": ref_h}
            pre_bench_ev = _make_stage_eval(bench.stage("calibration_uq"), 0.30, seed=2)
            fwd_uq_dls: list[float | None] = []
            fwd_pre_dls: list[float | None] = []

            def _rec_judge_tpl(*args, wall_deadline=None, **kw):
                fwd_uq_dls.append(wall_deadline)
                return {
                    bench.task.id: {
                        "status": "ok",
                        "score": 0.30,
                        "coverage": 1.0,
                        "seconds": 1.0,
                        "errors": [],
                        "stderr": "",
                        "cells": [],
                    }
                }

            def _rec_judge_pre(*args, wall_deadline=None, **kw):
                fwd_pre_dls.append(wall_deadline)
                return {
                    bench.task.id: {
                        "status": "ok",
                        "score": 0.31,
                        "coverage": 1.0,
                        "seconds": 1.0,
                        "errors": [],
                        "stderr": "",
                        "cells": [],
                    }
                }

            probe_wd = time.monotonic() + 180.0
            probe_tpl = root / "probe_tpl"
            probe_tpl.mkdir(parents=True)
            (probe_tpl / "predictor.py").write_text("class Predictor:\n    x = 77\n", encoding="utf-8")
            naive_ref = {bench.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0}}
            with (
                patch.object(tools, "incumbent_smoke", return_value=naive_ref),
                patch.object(tools, "incumbent_pre_smoke", return_value=naive_ref),
                patch.object(tools, "_judge_template", side_effect=_rec_judge_tpl),
                patch.object(tools, "_judge_template_pre", side_effect=_rec_judge_pre),
                patch.object(tools, "_get_cached_evals", side_effect=lambda st, td, bs, **kw: (
                    {} if st == evolver_mod.PRE_LOCAL_STAGE else {bench.task.id: pre_bench_ev}
                )),
            ):
                # 1) Frontier blend reference warming receives probe_wd
                tools._evaluate_probe_template(probe_tpl, label="p_front", scope="full", wall_deadline=probe_wd)
                self.assertGreaterEqual(len(fwd_uq_dls), 2)
                self.assertTrue(all(d == probe_wd for d in fwd_uq_dls))
                self.assertTrue(fwd_pre_dls)
                self.assertTrue(all(d == probe_wd for d in fwd_pre_dls))

                # 2) Working blend reference warming (no archived frontier) also receives probe_wd
                tools.archived = {}
                fwd_uq_dls.clear()
                fwd_pre_dls.clear()
                tools._evaluate_probe_template(probe_tpl, label="p_work", scope="full", wall_deadline=probe_wd)
                self.assertGreaterEqual(len(fwd_uq_dls), 2)
                self.assertTrue(all(d == probe_wd for d in fwd_uq_dls))
                self.assertTrue(fwd_pre_dls)
                self.assertTrue(all(d == probe_wd for d in fwd_pre_dls))

    def test_slow_no_warmup_template_fast_failed_while_dense_warmup_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench0 = synthetic_bench(frame=synthetic_frame(140, seed=22), task=synthetic_task(id="syn:s0"))
            bench1 = synthetic_bench(frame=synthetic_frame(140, seed=23), task=synthetic_task(id="syn:s1"))
            inc = _make_harness(root / "inc")
            mctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                artifacts=ArtifactStore(root / "arts"),
            )
            # Mode B (episode_minutes=8.0 -> 0.15 * 480s = 72s cap; below Mode A 90s hard_cap)
            tools_b = _make_evolver_tools(
                root / "ev_b", bench0, inc, others=(bench1,), model_context=mctx, episode_minutes=8.0
            )
            # 1) Mode B >72s with model-tool latency (tot-py=70s) & 0 dense warmup hits -> blocked!
            blks_no_wu, _ = tools_b._validate_template_runtime_and_quadratic_blockers({
                "syn:s0": {"status": "ok", "seconds": 80.0, "python_seconds": 10.0, "model_cache_hits": 0}
            })
            self.assertTrue(any("密集缓存预热" in b for b in blks_no_wu), blks_no_wu)
            # 2) Mode B >72s WITH dense warmup hit (model_cache_hits=42) -> NOT blocked by dense warmup!
            blks_with_wu, _ = tools_b._validate_template_runtime_and_quadratic_blockers({
                "syn:s0": {"status": "ok", "seconds": 80.0, "python_seconds": 10.0, "model_cache_hits": 42}
            })
            self.assertEqual(blks_with_wu, [])
            # 3) Mode B pure-Python template (model_tool_seconds=0.0) -> NOT blocked by Mode B dense warmup!
            blks_pure_py, _ = tools_b._validate_template_runtime_and_quadratic_blockers({
                "syn:s0": {
                    "status": "ok",
                    "seconds": 80.0,
                    "python_seconds": 80.0,
                    "model_tool_seconds": 0.0,
                    "model_cache_hits": 0,
                }
            })
            self.assertEqual(blks_pure_py, [])

            # 4) Mode A (model_tools_enabled=False): pure-CPU 80s (>72s share, <90s Mode A hard_cap)
            # MUST NOT block or leak Mode B advice!
            tools_a = _make_evolver_tools(
                root / "ev_a", bench0, inc, others=(bench1,), model_context=None, episode_minutes=8.0
            )
            blks_mode_a, _ = tools_a._validate_template_runtime_and_quadratic_blockers({
                "syn:s0": {"status": "ok", "seconds": 80.0, "python_seconds": 80.0}
            })
            self.assertEqual(blks_mode_a, [])
            self.assertFalse(any("mask_future_columns" in b or "密集缓存预热" in b for b in blks_mode_a))

            # 5) _judge_template_stage fast-fails in Mode B on slow uncached model latency, NOT in Mode A
            ev0 = _make_stage_eval(bench0.stage("calibration_uq"), 0.25, seed=1)
            ev1 = _make_stage_eval(bench1.stage("calibration_uq"), 0.25, seed=2)
            evals_map = {"syn:s0": ev0, "syn:s1": ev1}

            def _slow_mode_b_judge(b, program, stage, runtime, **kw):
                return (
                    {
                        "status": "ok",
                        "score": 0.25,
                        "coverage": 1.0,
                        "fit_seconds": 1.0,
                        "seconds": 80.0,
                        "python_seconds": 10.0,
                        "model_tool_seconds": 70.0,
                        "model_cache_hits": 0,
                        "errors": [],
                        "stderr": "",
                        "cells": [],
                    },
                    evals_map[b.task.id],
                )

            def _slow_mode_a_judge(b, program, stage, runtime, **kw):
                return (
                    {
                        "status": "ok",
                        "score": 0.25,
                        "coverage": 1.0,
                        "fit_seconds": 1.0,
                        "seconds": 80.0,
                        "python_seconds": 80.0,
                        "errors": [],
                        "stderr": "",
                        "cells": [],
                    },
                    evals_map[b.task.id],
                )

            tools_b.workers = 1
            with patch.object(evolver_mod, "judge_program", side_effect=_slow_mode_b_judge):
                reps_b = tools_b._judge_template(
                    inc.root / "template", root / "chk_b", benches=[bench0, bench1], run_probes=False
                )
            self.assertEqual(reps_b["syn:s0"]["status"], "ok")
            self.assertEqual(reps_b["syn:s1"]["status"], "budget_capped")

            tools_a.workers = 1
            with patch.object(evolver_mod, "judge_program", side_effect=_slow_mode_a_judge):
                reps_a = tools_a._judge_template(
                    inc.root / "template", root / "chk_a", benches=[bench0, bench1], run_probes=False
                )
            self.assertEqual(reps_a["syn:s0"]["status"], "ok")
            self.assertEqual(reps_a["syn:s1"]["status"], "ok")

    def test_tool_latency_timeout_suppresses_retry_and_salvages_clean_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            task = synthetic_task(id="syn:t0", dataset="d0")
            bench = synthetic_bench(frame=synthetic_frame(140, seed=25), task=task)
            suite = SimpleNamespace(
                id="syn_to", title="syn_to", train=[task.id], holdout=[], digest="sd_to",
                gates=SuiteGates(), tasks=lambda kind="train": [task] if kind == "train" else [],
            )
            inc = _make_harness(root / "inc", name="inc", code="class Predictor:\n    v = 0\n")
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="syn_to", evolver_minutes=30.0), lp)
            evo.benches = {task.id: bench}
            snap = Snapshot(until=0, guidance={task.id: None})
            settings = EvolverSettings(minutes=30.0, tokens=100000, model="deepseek-v4-pro", reasoning_effort="high")

            # Case A: tool/GPU latency timeout (model_tool_seconds + screen_seconds >= 0.35 * 1800 = 630s)
            calls_a: list[str] = []

            def _fake_ev_tool_timeout(**kw):
                calls_a.append(kw["settings"].reasoning_effort)
                return {
                    "session": {
                        "status": "timeout",
                        "seconds": 1800.0,
                        "model_tool_seconds": 420.0,
                        "screen_seconds": 300.0,
                        "failed_calls": 0,
                        "stalled_seconds": 0.0,
                        "reasoning_effort": kw["settings"].reasoning_effort,
                    },
                    "model_tool_seconds": 420.0,
                    "screen_seconds": 300.0,
                    "candidates": [],
                    "drafts": [],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_ev_tool_timeout),
                patch.object(evo, "_log"),
                patch.object(evo, "_ensure_model_context", return_value=None),
            ):
                out_a = evo._run_evolver_session("evo:a", 1, inc, {"rounds": []}, snap, settings=settings)
            self.assertEqual(calls_a, ["high"])  # NO high->low retry!
            self.assertEqual(out_a["session"].get("timeout_retry_suppressed_reason"), "tool_gpu_latency_timeout")

            # Case B: pure reasoning timeout (low tool latency) -> retries once high -> low
            calls_b: list[str] = []

            def _fake_ev_reason_timeout(**kw):
                calls_b.append(kw["settings"].reasoning_effort)
                return {
                    "session": {
                        "status": "timeout" if len(calls_b) == 1 else "finished",
                        "seconds": 1800.0,
                        "model_tool_seconds": 30.0,
                        "screen_seconds": 60.0,
                        "failed_calls": 0,
                        "stalled_seconds": 0.0,
                        "reasoning_effort": kw["settings"].reasoning_effort,
                    },
                    "candidates": [],
                    "drafts": [],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_ev_reason_timeout),
                patch.object(evo, "_log"),
                patch.object(evo, "_ensure_model_context", return_value=None),
            ):
                evo._run_evolver_session("evo:b", 1, inc, {"rounds": []}, snap, settings=settings)
            self.assertEqual(calls_b, ["high", "low"])

            # Case C: timed-out session with clean screened template on disk -> replaces failed slot "a" (no duplicate!)
            clean_tpl = root / "clean_screen_tpl"
            clean_tpl.mkdir(parents=True)
            (clean_tpl / "predictor.py").write_text("class Predictor:\n    v = 42\n", encoding="utf-8")
            calls_c: list[str] = []

            def _fake_ev_with_clean_draft(**kw):
                calls_c.append(kw["settings"].reasoning_effort)
                return {
                    "session": {
                        "status": "timeout",
                        "seconds": 1800.0,
                        "model_tool_seconds": 100.0,
                        "screen_seconds": 200.0,
                        "failed_calls": 0,
                        "stalled_seconds": 0.0,
                    },
                    "candidates": [{"name": "a", "ok": False, "status": "unchanged", "problems": ["unchanged"]}],
                    "salvaged_candidates": [
                        {
                            "label": "screen_clean_v1",
                            "template_dir": str(clean_tpl),
                            "local_score": 0.31,
                            "blockers": [],
                            "probe_passed": True,
                        }
                    ],
                    "drafts": [],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_ev_with_clean_draft),
                patch("ecogym.evolution.loop.store", side_effect=lambda h: h),
                patch.object(evo, "_log"),
                patch.object(evo, "_ensure_model_context", return_value=None),
            ):
                out_c = evo._run_evolver_session("evo:c", 1, inc, {"rounds": []}, snap, settings=settings)
            self.assertEqual(calls_c, ["high"])  # Salvaged cleanly without wasted retry!
            proposed_c = [c for c in out_c["candidates"] if c.get("status") == "proposed"]
            self.assertEqual(len(proposed_c), 1)
            self.assertEqual([c.get("name") for c in out_c["candidates"]], ["a"])  # Replaced, NOT duplicated!
            self.assertTrue(proposed_c[0].get("salvaged_on_timeout"))

            # Case D: fail-closed salvage guards on probe-bearing strict suite & quarantined/adoptable=False drafts
            suite_strict_p = SimpleNamespace(
                id="syn_to_p", title="syn_to_p", train=[task.id], holdout=[], digest="sd_top",
                gates=SuiteGates(require_probes=True, min_probe_pass_rate=None),
                tasks=lambda kind="train": [task] if kind == "train" else [],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite_strict_p):
                evo_strict = Evolution(EvolveConfig(suite="syn_to_p", evolver_minutes=30.0), root / "l_strict.sqlite3")
            evo_strict.benches = {task.id: bench}
            # 1) Quarantined draft (even with probe_passed=True) -> MUST NOT promote
            self.assertIsNone(
                evo_strict._salvage_clean_timed_out_candidate(
                    {
                        "drafts": [{
                            "label": "q_draft", "template_dir": str(clean_tpl), "local_score": 0.4,
                            "blockers": [], "probe_passed": True, "quarantined": True, "adoptable": False,
                        }]
                    },
                    incumbent=inc, generation=1,
                )
            )
            # 2) Unverified draft (probe_pass_rate=None, no probe_passed) on require_probes -> MUST NOT promote
            self.assertIsNone(
                evo_strict._salvage_clean_timed_out_candidate(
                    {
                        "salvaged_candidates": [{
                            "label": "unverified", "template_dir": str(clean_tpl), "local_score": 0.4,
                            "blockers": [], "probe_pass_rate": None,
                        }]
                    },
                    incumbent=inc, generation=1,
                )
            )
            # 3) Partial probe pass (0.80 < 1.0 on strict min_probe_pass_rate=None suite) -> MUST NOT promote
            self.assertIsNone(
                evo_strict._salvage_clean_timed_out_candidate(
                    {
                        "salvaged_candidates": [{
                            "label": "partial_p", "template_dir": str(clean_tpl), "local_score": 0.4,
                            "blockers": [], "probe_pass_rate": 0.80,
                        }]
                    },
                    incumbent=inc, generation=1,
                )
            )
            # 4) Verified 1.0 probe pass, non-quarantined -> cleanly salvaged
            with patch("ecogym.evolution.loop.store", side_effect=lambda h: h):
                ok_strict = evo_strict._salvage_clean_timed_out_candidate(
                    {
                        "salvaged_candidates": [{
                            "label": "clean_100", "template_dir": str(clean_tpl), "local_score": 0.4,
                            "blockers": [], "probe_pass_rate": 1.0, "probe_passed": True,
                        }]
                    },
                    incumbent=inc, generation=1,
                )
            self.assertIsNotNone(ok_strict)
            assert ok_strict is not None
            self.assertEqual(ok_strict["status"], "proposed")


class TestV36Repro5SpeedupZvpRelayVoiVerify(unittest.TestCase):
    def test_verified_speedup_not_zvp_clamped_and_non_speedup_noop_rejected_pre_relay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = synthetic_frame(140, seed=31)
            t0 = synthetic_task(id="syn:z0", dataset="d0")
            t1 = synthetic_task(id="syn:z1", dataset="d0")
            b0 = synthetic_bench(frame=frame, task=t0)
            b1 = synthetic_bench(frame=frame, task=t1)
            inc = _make_harness(root / "inc", name="inc", code="class Predictor:\n    v = 1\n")
            fast_h = _make_harness(root / "fast", name="fast", code="class Predictor:\n    v = 1  # fast\n")
            noop_h = _make_harness(root / "noop", name="noop", code="class Predictor:\n    v = 1  # noop\n")
            diff_h = _make_harness(root / "diff", name="diff", code="class Predictor:\n    v = 2\n")

            # 1) Verify evolver._inspect tags verified >=2x speedup with runtime_speedup metadata
            tools = _make_evolver_tools(root / "ev", b0, inc, others=(b1,))
            (tools.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "class Predictor:\n    v = 1  # vectorized fast\n", encoding="utf-8"
            )
            ev0 = _make_stage_eval(b0.stage("calibration_uq"), 0.25, seed=1)
            ev1 = _make_stage_eval(b1.stage("calibration_uq"), 0.25, seed=2)
            inc_reports = {
                "syn:z0": {"status": "ok", "score": 0.25, "coverage": 1.0, "fit_seconds": 1.0,
                           "seconds": 30.0, "errors": [], "stderr": "", "cells": [], "forecast_digest": "fd0"},
                "syn:z1": {"status": "ok", "score": 0.25, "coverage": 1.0, "fit_seconds": 1.0,
                           "seconds": 30.0, "errors": [], "stderr": "", "cells": [], "forecast_digest": "fd1"},
            }
            cand_reports = {
                "syn:z0": {"status": "ok", "score": 0.25, "coverage": 1.0, "fit_seconds": 0.2,
                           "seconds": 8.0, "errors": [], "stderr": "", "cells": [], "forecast_digest": "fd0"},
                "syn:z1": {"status": "ok", "score": 0.25, "coverage": 1.0, "fit_seconds": 0.2,
                           "seconds": 8.0, "errors": [], "stderr": "", "cells": [], "forecast_digest": "fd1"},
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "_judge_template", return_value=cand_reports),
                patch.object(tools, "_get_cached_evals", return_value={"syn:z0": ev0, "syn:z1": ev1}),
            ):
                insp_res, *_ = tools._inspect("a")
            self.assertTrue(insp_res["ok"], insp_res)
            self.assertTrue(_is_verified_runtime_speedup(insp_res))
            self.assertGreaterEqual(insp_res["runtime_speedup"]["ratio"], 2.0)

            # 2) Verify loop ZVP skips verified speedup, while pre-Relay rejects non-speedup bit-identical no-op!
            lp = root / "ledger.sqlite3"
            suite = SimpleNamespace(
                id="syn_z", title="syn_z", train=["syn:z0", "syn:z1"], holdout=[], digest="sd_z",
                gates=SuiteGates(), tasks=lambda kind="train": [t0, t1] if kind == "train" else [],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="syn_z"), lp)
            evo.benches = {"syn:z0": b0, "syn:z1": b1}

            cand_speedup = {
                "name": "r1a", "digest": fast_h.digest, "harness": fast_h, "template_only": True,
                "runtime_speedup": {"verified": True, "ratio": 3.75},
            }
            cand_noop = {"name": "r1b", "digest": noop_h.digest, "harness": noop_h, "template_only": True}
            cand_diff = {"name": "r1c", "digest": diff_h.digest, "harness": diff_h, "template_only": True}

            def _fake_local_fp(h_obj, t_obj, smoke=None):
                return f"local-diff-{t_obj.id}" if h_obj.digest == diff_h.digest else f"local-same-{t_obj.id}"

            def _fake_scored_fp(h_obj, t_obj, view, meas):
                fd = f"scored-diff-{t_obj.id}" if h_obj.digest == diff_h.digest else f"scored-same-{t_obj.id}"
                return {"status": "ok", "forecast_digest": fd, "program_digest": h_obj.digest, "score": 0.25}

            with (
                patch.object(evo, "_local_template_fingerprint", side_effect=_fake_local_fp),
                patch.object(evo, "_scored_template_fingerprint", side_effect=_fake_scored_fp),
            ):
                zvp_map = evo._identify_zero_variance_paired_tasks(
                    "evo:z", 1, inc, [cand_speedup, cand_noop, cand_diff], {}, "m0", tasks=[t0, t1]
                )
                # Verified speedup is NEVER ZVP-clamped; non-speedup noop IS identified; diff is NOT!
                self.assertNotIn(("r1a", "syn:z0"), zvp_map)
                self.assertNotIn(("r1a", "syn:z1"), zvp_map)
                self.assertIn(("r1b", "syn:z0"), zvp_map)
                self.assertIn(("r1b", "syn:z1"), zvp_map)
                self.assertNotIn(("r1c", "syn:z0"), zvp_map)

                kept, rejected = evo._filter_pre_relay_zvp_noops(
                    "evo:z", 1, inc, [cand_speedup, cand_noop, cand_diff], {}, "m0", tasks=[t0, t1]
                )
            self.assertEqual([c["name"] for c in kept], ["r1a", "r1c"])
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0]["name"], "r1b")
            self.assertEqual(rejected[0]["status"], "pre_relay_zvp_noop")

    def test_timeout_scored_start_yields_zero_keep_rate_in_relay_and_recent(self) -> None:
        # Exact Run 4 g3_r1 failure mode: 11/12 timeout scored_start=True + 1/12 finished scored_start=True
        stage_eps = [
            _make_ep(f"ep:to{i}", f"t{i % 4}", 0.20, status="timeout", scored_start=True)
            for i in range(11)
        ] + [_make_ep("ep:ok0", "t0", 0.22, status="finished", scored_start=True)]
        completed_stages = [{
            "stage": 1,
            "candidates": [{"name": "r1a", "template_only": True}],
            "episodes": stage_eps,
        }]
        self.assertEqual(_relay_template_keep_rate(completed_stages), 0.0)

        # Also check _recent_template_keep_rate excludes timeout & tool_loop_aborted fallbacks
        view_to = {
            "incumbent": "inc",
            "rounds": [{
                "generation": 1,
                "finished": True,
                "episodes": [
                    _make_ep(f"ep:rto{i}", f"t{i % 4}", 0.20, harness="inc", role="incumbent",
                             candidate=None, status="timeout", scored_start=True)
                    for i in range(10)
                ] + [
                    _make_ep("ep:rtla", "t0", 0.20, harness="inc", role="incumbent",
                             candidate=None, status="tool_loop_aborted", scored_start=True),
                    _make_ep("ep:rok", "t1", 0.25, harness="inc", role="incumbent",
                             candidate=None, status="finished", scored_start=True),
                ],
            }],
        }
        self.assertEqual(_recent_template_keep_rate(view_to), 0.0)

        # Healthy stage with 10/12 finished scored_start=True still returns 10/12 > 0.75
        healthy_eps = [
            _make_ep(f"ep:fin{i}", f"t{i % 4}", 0.25, status="finished", scored_start=(i < 10))
            for i in range(12)
        ]
        self.assertAlmostEqual(
            _relay_template_keep_rate([{"stage": 1, "candidates": [{"name": "r1a", "template_only": True}],
                                        "episodes": healthy_eps}]),
            10.0 / 12.0,
        )

    def test_two_tier_relay_screening_vs_shell_edit_and_outer_stochastic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "l.sqlite3"
            tasks = [synthetic_task(id=f"syn:t{i}", dataset="d0") for i in range(4)]
            suite = SimpleNamespace(
                id="syn_2tier", title="syn_2tier", train=[t.id for t in tasks], holdout=[], digest="sd_2t",
                gates=SuiteGates(min_delta=0.005), tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="syn_2tier", auto_fast_track=True, relay_stages=2), lp)

            # View where incumbent has non-naive template (0.25 > 0.05), YET inner agents add +0.04 VOI!
            # Outer _auto_fast_track_status MUST stay False (full repeats=2 stochastic agent episodes)!
            inc_eps = [
                _make_ep(f"ep:i{i}", tasks[i % 4].id, 0.29, harness="inc_strong", role="incumbent",
                         candidate=None, status="finished", scored_start=False)
                for i in range(8)
            ]
            view_voi = {
                "incumbent": "inc_strong",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": "inc_strong",
                    "episodes": inc_eps,
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "inc_strong",
                                "tasks": {
                                    t.id: {
                                        "template": {"status": "ok", "score": 0.25},
                                        "episode_mean": 0.29,
                                        "episode_over_template": 0.04,
                                        "n_episodes": 2,
                                        "keep_rate": 0.0,
                                    }
                                    for t in tasks
                                },
                            }
                        }
                    },
                }],
            }
            outer_ft, _ = _auto_fast_track_status(view_voi, min_delta=0.005)
            self.assertFalse(outer_ft)  # Outer adoption gate stays full stochastic repeats=2!

            # Template-only Relay stage fast-tracks (True, True) for non-naive incumbent template!
            tpl_cands = [{"name": "r1a", "template_only": True}, {"name": "r1b", "template_only": True}]
            stage_ft, inc_ft = evo._relay_stage_fast_track(
                2, tpl_cands, [], view_voi, stage_tasks=tasks[:2],
                incumbent_baseline={t.id: 0.29 for t in tasks},
            )
            self.assertEqual((stage_ft, inc_ft), (True, True))

            # Shell-edit candidate in Relay stays stochastic (False, False)!
            shell_cands = [
                {"name": "r1a", "template_only": True},
                {"name": "r1b", "template_only": False, "trivial_doc_edit": False},
            ]
            sh_ft, sh_inc = evo._relay_stage_fast_track(
                2, shell_cands, [], view_voi, stage_tasks=tasks[:2],
                incumbent_baseline={t.id: 0.29 for t in tasks},
            )
            self.assertEqual((sh_ft, sh_inc), (False, False))

            # Naive incumbent template AND missing incumbent_baseline MUST NOT return (True, False)
            # even if completed_stages had 100% template keep rate!
            view_naive = {"incumbent": "seed_naive", "rounds": []}
            high_keep_stage = [{
                "stage": 1,
                "candidates": [{"name": "r1a", "template_only": True}],
                "episodes": [
                    _make_ep(f"ep:hk{i}", tasks[i % 2].id, 0.25, status="finished", scored_start=True)
                    for i in range(4)
                ],
            }]
            nb_ft, nb_inc = evo._relay_stage_fast_track(
                2, tpl_cands, high_keep_stage, view_naive, stage_tasks=tasks[2:],
                incumbent_baseline={tasks[0].id: 0.20},  # missing tasks[2:]!
            )
            self.assertEqual((nb_ft, nb_inc), (False, False))

    def test_voi_reprobe_delegates_to_canonical_probe_gate(self) -> None:
        p_decl = (SimpleNamespace(name="ctrl_p"),)
        t0 = SimpleNamespace(id="syn:p0", dataset="g0", probes=p_decl, diagnostics=())
        t1 = SimpleNamespace(id="syn:p1", dataset="g1", probes=p_decl, diagnostics=())
        # Case 1: Calibrated policy (min_probe_pass_rate=0.70) where overall rate is 0.80 >= 0.70,
        # YET active_control_pass_rate collapsed to 0.40 on both tasks -> canonical GatePolicy MUST fail!
        suite_cal = SimpleNamespace(
            id="s_voi_cal", title="s_voi_cal", train=["syn:p0", "syn:p1"], holdout=[], digest="sd_vc",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda kind="train": [t0, t1] if kind == "train" else [],
        )
        # Case 2: Strict policy (min_probe_pass_rate=None) where 1/2 tasks fails a probe -> MUST fail!
        suite_strict = SimpleNamespace(
            id="s_voi_strict", title="s_voi_strict", train=["syn:p0", "syn:p1"], holdout=[], digest="sd_vs",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=None),
            tasks=lambda kind="train": [t0, t1] if kind == "train" else [],
        )
        for suite_obj, probes_by_tid, expect_healthy in (
            (
                suite_cal,
                {
                    "syn:p0": {"probe_status": "failed", "probe_pass_rate": 0.80, "probe_passed": False,
                               "active_control_pass_rate": 0.40, "active_control_total": 10},
                    "syn:p1": {"probe_status": "failed", "probe_pass_rate": 0.80, "probe_passed": False,
                               "active_control_pass_rate": 0.40, "active_control_total": 10},
                },
                False,
            ),
            (
                suite_strict,
                {
                    "syn:p0": {"probe_status": "passed", "probe_pass_rate": 1.0, "probe_passed": True},
                    "syn:p1": {"probe_status": "failed", "probe_pass_rate": 0.50, "probe_passed": False,
                               "failed_probes": ["ctrl_p"]},
                },
                False,
            ),
            (
                suite_cal,
                {
                    "syn:p0": {"probe_status": "passed", "probe_pass_rate": 0.90, "probe_passed": True,
                               "active_control_pass_rate": 0.90, "active_control_total": 10},
                    "syn:p1": {"probe_status": "passed", "probe_pass_rate": 0.90, "probe_passed": True,
                               "active_control_pass_rate": 0.90, "active_control_total": 10},
                },
                True,
            ),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                lp = Path(tmp) / "l.sqlite3"
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite_obj):
                    evo = Evolution(EvolveConfig(suite=suite_obj.id), lp)
                evo.benches = {"syn:p0": object(), "syn:p1": object()}
                inc = _make_harness(Path(tmp) / "inc", name="inc_v")
                eps = [
                    _make_ep("ep:v0", "syn:p0", 0.35, harness=inc.digest, role="incumbent", candidate=None),
                    _make_ep("ep:v1", "syn:p1", 0.35, harness=inc.digest, role="incumbent", candidate=None),
                ]

                def _fake_pf(_r, _g, _c, entries, _pm=probes_by_tid, **_kw):
                    for e in entries:
                        e["probes"] = dict(_pm[e["task"]])
                    return {}

                view = {
                    "rounds": [{
                        "generation": 0,
                        "finished": True,
                        "template_attribution": {
                            "arms": {
                                "incumbent": {
                                    "harness": inc.digest,
                                    "tasks": {
                                        "syn:p0": {"template": {"status": "ok", "score": 0.25}},
                                        "syn:p1": {"template": {"status": "ok", "score": 0.25}},
                                    },
                                }
                            }
                        },
                    }]
                }
                with (
                    patch.object(evo, "_recover_episodes", return_value=({}, {})),
                    patch.object(evo, "_run_episode_pool", return_value=eps),
                    patch.object(evo, "_prefetch_round_v2_metadata", side_effect=_fake_pf),
                    patch.object(evo, "_log"),
                ):
                    rec = evo._run_incumbent_voi_probe(
                        "evo:voi", 2, inc, view, Snapshot(0, {"syn:p0": None, "syn:p1": None}), "m0"
                    )
                assert rec is not None
                self.assertEqual(rec["probes_healthy"], expect_healthy, rec)
                self.assertEqual(rec["positive_voi"], expect_healthy, rec)

    def test_model_tool_seconds_extraction_and_aggregation(self) -> None:
        ext = _extract_episode_model_tool_seconds(
            {"model_tool_seconds": 120.5, "local_model_tool_seconds": 45.2, "scored_model_tool_seconds": 75.3},
            {"model_tool_seconds": 75.3},
        )
        self.assertEqual(ext["model_tool_seconds"], 120.5)
        self.assertEqual(ext["local_model_tool_seconds"], 45.2)
        self.assertEqual(ext["scored_model_tool_seconds"], 75.3)

        agg = _aggregate_entries_model_tool_seconds([
            {"model_tool_seconds": 100.0, "local_model_tool_seconds": 30.0, "scored_model_tool_seconds": 70.0},
            {
                "stats": {
                    "model_tool_seconds": 50.0,
                    "local_model_tool_seconds": 10.0,
                    "scored_model_tool_seconds": 40.0,
                }
            },
            {"model_tool_seconds": 999.0, "reused": True},
            {"model_tool_seconds": 888.0, "episode_kind": EpisodeKind.ZVP_COMPUTE_SKIP.value},
        ])
        self.assertEqual(agg["model_tool_seconds"], 150.0)
        self.assertEqual(agg["local_model_tool_seconds"], 40.0)
        self.assertEqual(agg["scored_model_tool_seconds"], 110.0)

    def test_estimate_upcoming_round_seconds_analytical_wave_floor(self) -> None:
        cfg = EvolveConfig(
            suite="syn_8t",
            evolver_minutes=75.0,
            minutes=35.0,
            repeats=2,
            concurrency=8,
            relay_stages=2,
            beam_width=2,
            candidates=2,
            reuse_incumbent=True,
        )
        # Artificially short trailing round (1800s = 30m) must NOT under-estimate 8-task relay wave floor!
        view_short = {
            "suite": {"train": [f"t{i}" for i in range(8)]},
            "rounds": [{
                "generation": 1,
                "finished": True,
                "started_at": "2026-12-26T00:00:00+00:00",
                "finished_at": "2026-12-26T00:30:00+00:00",
                "plan": {"fast_track": False},
                "episodes": [_make_ep("ep:s1", "t0", 0.25)],
            }],
        }
        est_stoch_relay = estimate_upcoming_round_seconds(
            view_short, cfg, generation=2, fast_track_expected=False, n_tasks=8, stage_fast=False
        )
        est_fast_relay = estimate_upcoming_round_seconds(
            view_short, cfg, generation=2, fast_track_expected=False, n_tasks=8, stage_fast=True
        )
        # Stochastic relay: ev(4500) + 2*ceil(12/8)*2100(8400) + ceil(16/8)*2100(4200) = 17100s
        self.assertGreaterEqual(est_stoch_relay, 17100.0)
        # Fast relay: ev(4500) + 2*160(320) + 4200 = 9020s
        self.assertGreaterEqual(est_fast_relay, 9000.0)
        self.assertGreater(est_stoch_relay, est_fast_relay)

    def test_verify_holdout_repeats_2_aggregates_replicates_and_reserve_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            run_id = "evo:hrep2"
            frame = synthetic_frame(140, seed=41)
            htask = synthetic_task(id="syn:h0", dataset="dh")
            hbench = synthetic_bench(frame=frame, task=htask)
            stage = hbench.stage("model_selection")
            cfg = EvolveConfig(
                suite="syn_h",
                model="deepseek-v4-flash",
                minutes=10.0,
                tokens=3000,
                repeats=2,
                concurrency=4,
                auto_verify_on_finish=True,
                holdout_verify_reserve_seconds=2400.0,
            )
            suite = SimpleNamespace(
                id="syn_h",
                digest="sd_h",
                gates=SuiteGates(),
                tasks=lambda side: [htask] if side == "holdout" else [],
            )
            with Ledger(lp) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": "seed_h"},
                    "suite": {"digest": "sd_h", "holdout": ["syn:h0"]},
                    "config": cfg.to_dict(),
                })
                db.append(run_id, "evolve_finished", {"final": "final_h"})

            # Reserve accounting accounts for holdout_reps = min(repeats, 2) = 2
            cfg_low_c = EvolveConfig(
                suite="syn_h", minutes=20.0, repeats=2, concurrency=2,
                auto_verify_on_finish=True, holdout_verify_reserve_seconds=1000.0,
            )
            # 2 arms * 1 task * 2 reps = 4 eps -> ceil(4/2) = 2 waves -> 2*1200 + 900 = 3300s
            self.assertEqual(
                compute_holdout_verify_reserve_seconds(
                    cfg_low_c, {"suite": {"holdout": ["syn:h0"]}}, assume_two_arms=True
                ),
                3300.0,
            )

            run_calls: list[tuple[str, int]] = []
            scores_by_arm = {
                "seed_h": [0.20, 0.30, 0.20, 0.30],
                "final_h": [0.40, 0.50, 0.40, 0.50],
            }
            evals_by_path: dict[str, Evaluation] = {}

            def _fake_run_ep(ep_cfg, ledger_path, **kw):
                rep_i = int(ep_cfg.context.get("replicate", 0))
                run_calls.append((ep_cfg.harness, rep_i))
                sc = scores_by_arm[ep_cfg.harness][rep_i]
                ep_id = f"ep:{ep_cfg.harness}:r{rep_i}"
                ev_obj = _make_stage_eval(stage, sc, seed=100 + rep_i + (0 if ep_cfg.harness == "seed_h" else 10))
                pp = root / f"{ep_cfg.harness}_r{rep_i}.npz"
                save_predictions(pp, hbench, ev_obj)
                pd = file_digest(pp)
                evals_by_path[str(pp)] = ev_obj
                with Ledger(ledger_path) as db:
                    db.append(ep_id, "episode_started", {
                        "task_id": ep_cfg.task,
                        "harness": {"digest": ep_cfg.harness},
                        "model": ep_cfg.model,
                        "minutes": ep_cfg.minutes,
                        "tokens": ep_cfg.tokens,
                        "local_selection": ep_cfg.local_selection,
                        "context": dict(ep_cfg.context),
                    })
                    db.append(ep_id, "episode_scored", {
                        "digest": f"prog:{ep_id}",
                        "score": float(ev_obj.score()),
                        "interval": None,
                        "predictions": pp.name,
                        "predictions_digest": pd,
                        "judge_protocol": JUDGE_PROTOCOL,
                        "status": "ok",
                        "rejudged": False,
                    })
                    db.append(ep_id, "episode_finished", {
                        "status": "finished",
                        "trajectory": {"dir": str(root)},
                    })
                return {
                    "episode": ep_id,
                    "task": ep_cfg.task,
                    "harness": ep_cfg.harness,
                    "status": "finished",
                    "score": float(ev_obj.score()),
                    "predictions": str(pp),
                    "scored": {
                        "interval": None,
                        "predictions_digest": pd,
                        "judge_protocol": JUDGE_PROTOCOL,
                        "status": "ok",
                        "rejudged": False,
                    },
                }

            captured_evals: dict = {}

            def _fake_compare(evals, *args, **kwargs):
                captured_evals.update(evals)
                return {"adopted": True, "delta": 0.20}

            with (
                patch.object(verify_mod, "ecogym_home", return_value=root),
                patch.object(verify_mod, "scratch_root", return_value=root),
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "_open", side_effect=lambda tid, b: b.setdefault(tid, hbench)),
                patch.object(verify_mod, "run_episode", side_effect=_fake_run_ep),
                patch.object(verify_mod, "_compare", side_effect=_fake_compare),
            ):
                # V40 RC-P0-1: Default repeats=None with C=4, n_holdout=1 & sufficient reserve -> runs R=4 replicates!
                body = verify_mod.verify_holdout(lp, run_id, concurrency=4)
                # Second call is idempotent -> 0 additional episodes!
                body2 = verify_mod.verify_holdout(lp, run_id, concurrency=4, repeats=4)

            self.assertTrue(body["complete"])
            self.assertEqual(body["repeats"], 4)
            self.assertEqual(len(run_calls), 8)  # 2 arms x 1 task x 4 replicates
            self.assertEqual(len(captured_evals["seed"]["syn:h0"]), 4)
            self.assertEqual(len(captured_evals["final"]["syn:h0"]), 4)
            self.assertEqual(len(body["versions"]["seed"]["episodes"]["syn:h0"]["replicates"]), 4)
            self.assertEqual(len(body["versions"]["final"]["episodes"]["syn:h0"]["replicates"]), 4)
            self.assertAlmostEqual(body["means"]["seed"], 0.25, places=2)
            self.assertAlmostEqual(body["means"]["final"], 0.45, places=2)
            self.assertEqual(body2["versions"], body["versions"])

            # Verify sealed_plan reads all holdout replicate episode IDs cleanly
            with (
                Ledger(lp) as db,
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "_key_bench", return_value=hbench),
            ):
                view_after = verify_mod.fold(db.events(run_id))
                looks, missing = verify_mod.sealed_plan(db, view_after, suite, "validation")
            self.assertEqual(missing, [])
            self.assertEqual({lk.label: len(lk.episodes) for lk in looks}, {"seed": 4, "final": 4})

    def test_colab_v36_release_defaults_and_mode_b_evolver_minutes(self) -> None:
        script_path = REPO_ROOT / "scripts" / "build_colab_release.py"
        spec = importlib.util.spec_from_file_location("build_colab_release_v36_test", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.assertEqual(mod.DEFAULT_RELEASE, "v47")
        nb_b = json.loads((REPO_ROOT / mod.MODE_B_TEMPLATE).read_text(encoding="utf-8"))
        c4_src = "".join(nb_b["cells"][4]["source"])
        _base_cfg, domain_cfgs = mod._extract_cell4_static_configs(c4_src)
        multi_stage = [cfg for cfg in domain_cfgs.values() if int(cfg.get("relay_stages", 1)) >= 2]
        self.assertTrue(multi_stage)
        for cfg in multi_stage:
            self.assertEqual(cfg["evolver_minutes"], 75.0)
        self.assertEqual(mod.check_release(REPO_ROOT, release_tag=mod.DEFAULT_RELEASE, require_dist=False), [])


if __name__ == "__main__":
    unittest.main()
