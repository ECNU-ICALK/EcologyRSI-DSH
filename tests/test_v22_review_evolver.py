"""Regression tests for V22 audit fixes in ``src/ecogym/evolution/evolver.py``.

Covers all 10 evolver-owned items from board #214 (P1 #5, #7, #8, #9, #10; P2 #16, #18, #19)
and #215 (P1 #3, #6).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits, Run, stage_stream
from ecogym.episodes.models import (
    MODEL_CATALOG,
    ArtifactStore,
    ModelToolsConfig,
    ModelToolsContext,
    validate_model_tools_manifest,
)
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evolution import evolver
from ecogym.evolution.evolver import (
    FULL_PROBE_SAMPLE_SIZE,
    EvolverSettings,
    EvolverTools,
    _discovery_bottleneck_hint,
    _is_disqualified_frontier_candidate,
    _resolve_variant_template,
    _select_eligible_island_member,
    _smoke_reports_have_gate_failure,
    brief,
    copy_tree,
    render_acquired_resources_md,
    run_evolver,
    smoke_cache_key,
    template_digest,
)
from ecogym.harness import Harness, normalize, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_action_bench(
    task_id: str = "v22.ctrl@1",
    *,
    dataset: str = "v22_ds",
    days: int = 60,
    seed_val: int = 11,
    with_probes: bool = True,
) -> Bench:
    rng = np.random.default_rng(seed_val)
    n = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    u = np.clip(np.sin(2.0 * np.pi * (hours % 24) / 24.0) + rng.normal(0.0, 0.25, size=n), -2.0, 2.0)
    y = 10.0 + 1.5 * np.sin(2.0 * np.pi * (hours % 24) / 24.0) + 0.8 * u + rng.normal(0.0, 0.1, size=n)
    frame = Frame.build(
        dataset,
        "1h",
        [("A", hours, {"y": y.astype(np.float64), "u": u.astype(np.float64)})],
        {"y": ColumnSpec("y", "state", "u"), "u": ColumnSpec("u", "action", "u")},
    )
    probes = (
        (
            {
                "name": "ctrl_u_up",
                "column": "u",
                "target": "y",
                "delta": 1.0,
                "expected_sign": 1,
                "horizons": (1, 3),
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=(Target("y", 1.0, lo=0.0, hi=30.0),),
        horizons=(1, 3),
        exogenous_roles=("action",),
        known_future_roles=("action",),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=frame)


def _make_custom_harness(root: Path, *, name: str = "h", predictor_code: str | None = None) -> Harness:
    copy_tree(seed().root, root)
    if predictor_code is not None:
        (root / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    normalize(root, name=name, parent="", author="test")
    return Harness.load(root)


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    incumbent: Harness | None = None,
    archived: dict[str, Harness] | None = None,
    suite_gates: SuiteGates | None = None,
    model_context: ModelToolsContext | None = None,
    shared_judged: dict | None = None,
    excluded_frontier_digests: set[str] | None = None,
    bootstrap_frontier: list[dict] | None = None,
    frontier_local_scores: dict[str, float] | None = None,
    events_out: list[tuple[str, dict]] | None = None,
) -> EvolverTools:
    inc = incumbent or seed()
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=("a", "b"),
        tag="t",
        smoke=benches[0],
        others=benches[1:],
        runtime=SimpleNamespace(),  # type: ignore[arg-type]
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 1800.0,
        usage=dict,
        event=(lambda kind, body: events_out.append((kind, body))) if events_out is not None else (lambda *_: None),
        generation=2,
        archived=archived or {},
        suite_gates=suite_gates,
        model_context=model_context,
        shared_judged=shared_judged,
        excluded_frontier_digests=excluded_frontier_digests,
        bootstrap_frontier=bootstrap_frontier,
        frontier_local_scores=frontier_local_scores,
    )


def _eval_from_errors(stage, err: np.ndarray, label: str = "m") -> Evaluation:
    pred = stage.observed - err
    return Evaluation(Genome(label), stage, pred, np.zeros(len(stage.cells), dtype=int))


def _report_from_eval(ev: Evaluation, **extra) -> dict:
    return {
        "status": "ok",
        "coverage": 1.0,
        "score": float(ev.score()),
        "fit_seconds": 0.05,
        "seconds": 0.1,
        "errors": [],
        "stderr": "",
        "cells": ev.cells(),
        "forecast_digest": f"fd:{ev.genome.solver}:{ev.stage.name}",
        **extra,
    }


class TestV22ReviewEvolverFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. #214 P1 #5 (evolver side): train_standalone_model telemetry
    # ------------------------------------------------------------------
    def test_01_train_standalone_model_persists_model_tool_error_telemetry(self) -> None:
        bench = _make_action_bench(task_id="v22.tel@1", dataset="g1", with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "artifacts")
            weights_src = root / "w.npz"
            np.savez(weights_src, ridge_w=np.array([1.0], dtype=np.float64))
            saved_box: dict[str, str] = {}

            class _FakeBroker:
                def train_standalone(self, **_kw):
                    saved = art_store.save(
                        name="ridge_tel",
                        kind="tabular_regressor",
                        trainer="builtin_ridge_mlp",
                        weights=weights_src,
                        train_tasks=[bench.task.id],
                        max_stage="calibration_fit_prefix",
                        config={"seed": 0},
                        feature_schema={},
                        metrics={"train_loss": 0.1},
                        created_by_run="run_v22",
                        created_by_gen=2,
                    )
                    saved_box["digest"] = saved["digest"]
                    return {"artifact_digest": saved["digest"], "manifest": saved, "device_used": "cuda"}

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                allowed_models=("builtin_ridge_mlp",),
                broker=_FakeBroker(),
                artifacts=art_store,
                run_id="run_v22",
                generation=2,
            )
            events: list[tuple[str, dict]] = []
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx, events_out=events)
            (tools.work / "evidence").mkdir(parents=True, exist_ok=True)
            fake_eval = {
                "status": "ok",
                "scope": "fast",
                "mean": 0.18,
                "gain": 0.05,
                "pre_mean": 0.15,
                "pre_gain": 0.04,
                "walk_forward_gain": 0.045,
                "model_tool_error_count": 3,
                "model_tool_errors": ["RuntimeError: worker bridge failed", "ValueError: bad cols"],
                "last_model_tool_error": "ValueError: bad cols",
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=fake_eval):
                out = tools.train_standalone_model(
                    name="ridge_tel",
                    kind="tabular_regressor",
                    trainer_or_script="builtin_ridge_mlp",
                    eval_scope="fast",
                )

            self.assertEqual(out["model_tool_error_count"], 3)
            self.assertEqual(out["last_model_tool_error"], "ValueError: bad cols")
            self.assertEqual(
                out["model_tool_errors"],
                ["RuntimeError: worker bridge failed", "ValueError: bad cols"],
            )
            persisted_metrics = out["manifest"]["metrics"]
            self.assertEqual(persisted_metrics["model_tool_error_count"], 3)
            self.assertEqual(persisted_metrics["last_model_tool_error"], "ValueError: bad cols")
            self.assertEqual(
                persisted_metrics["model_tool_errors"],
                ["RuntimeError: worker bridge failed", "ValueError: bad cols"],
            )
            # Re-read directly from ArtifactStore on disk to confirm persistence
            digest = saved_box["digest"]
            reloaded = art_store.verify(digest, allowed_tasks=[bench.task.id], require_prefix_stage=True)
            self.assertEqual(reloaded["manifest"]["metrics"]["model_tool_error_count"], 3)
            self.assertEqual(reloaded["manifest"]["metrics"]["last_model_tool_error"], "ValueError: bad cols")

            # Ledger event persisted the telemetry
            trained_events = [b for k, b in events if k == "evolver_model_trained"]
            self.assertEqual(len(trained_events), 1)
            self.assertEqual(trained_events[0]["model_tool_error_count"], 3)
            self.assertEqual(trained_events[0]["last_model_tool_error"], "ValueError: bad cols")

            # evidence/model_artifacts.md includes the error count and last error
            art_md = (tools.work / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("model_tool_error_count=`3`", art_md)
            self.assertIn("last_model_tool_error=`ValueError: bad cols`", art_md)

            # _evaluate_probe_template merges pre_reports model_tool_error_* into res
            tpl_dir = root / "probe_tpl"
            tpl_dir.mkdir(parents=True)
            (tpl_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            uq_ok = {
                bench.task.id: {
                    "status": "ok", "score": 0.20, "coverage": 1.0, "cells": [],
                    "model_tool_error_count": 1,
                    "model_tool_errors": ["RuntimeError: uq err"],
                    "last_model_tool_error": "RuntimeError: uq err",
                }
            }
            pre_ok = {
                bench.task.id: {
                    "status": "ok", "score": 0.18, "coverage": 1.0, "cells": [],
                    "model_tool_error_count": 2,
                    "model_tool_errors": ["RuntimeError: pre err"],
                    "last_model_tool_error": "RuntimeError: pre err",
                }
            }
            ref_smoke = {bench.task.id: {"status": "ok", "score": 0.10}}
            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_smoke),
                patch.object(tools, "incumbent_pre_smoke", return_value=ref_smoke),
                patch.object(tools, "_judge_template", return_value=uq_ok),
                patch.object(tools, "_judge_template_pre", return_value=pre_ok),
                patch.object(tools, "_get_cached_evals", return_value=None),
            ):
                eval_res = tools._evaluate_probe_template(tpl_dir, label="artifact:x", scope="fast")
            self.assertEqual(eval_res["model_tool_error_count"], 3)
            self.assertEqual(eval_res["model_tool_errors"], ["RuntimeError: uq err", "RuntimeError: pre err"])
            self.assertEqual(eval_res["last_model_tool_error"], "RuntimeError: pre err")

    # ------------------------------------------------------------------
    # 2. #214 P1 #7: TabFM probe manifest always uses "pretrained"
    # ------------------------------------------------------------------
    def test_02_pretrained_probe_manifest_and_snippet_use_pretrained_for_all_catalog_entries(self) -> None:
        bench = _make_action_bench(task_id="v22.tabfm@1", dataset="g1", with_probes=False)
        all_ids = tuple(MODEL_CATALOG.keys())
        caps = {
            "device": "cuda",
            "models": {mid: {"status": "ready"} for mid in all_ids},
            "ready_models": list(all_ids),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=all_ids,
                ),
                allowed_models=all_ids,
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx)

            for mid in ("tabpfn_v2", "tabicl_v2", "tabpfn_25", "chronos3_cov"):
                tpl_dir = root / f"tpl_{mid}"
                EvolverTools._render_pretrained_probe_template(tpl_dir, mid, {})
                raw_manifest = json.loads((tpl_dir / "model_tools.json").read_text(encoding="utf-8"))
                self.assertIn("pretrained", raw_manifest, f"{mid} must emit pretrained section")
                self.assertNotIn("trainers", raw_manifest, f"{mid} must NOT emit trainers section")
                self.assertEqual(raw_manifest["pretrained"][0]["model_id"], mid)
                errs = validate_model_tools_manifest(raw_manifest, allowed_models=all_ids)
                self.assertEqual(errs, [], f"manifest for {mid} rejected: {errs}")

                with (
                    patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=caps),
                    patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.2}),
                ):
                    out = tools.probe_pretrained_model(mid, scope="fast")
                snippet = out["model_tools_snippet"]
                self.assertIn("pretrained", snippet)
                self.assertNotIn("trainers", snippet)
                self.assertEqual(snippet["pretrained"][0]["model_id"], mid)
                snippet_errs = validate_model_tools_manifest(snippet, allowed_models=all_ids)
                self.assertEqual(snippet_errs, [], f"snippet for {mid} rejected: {snippet_errs}")

    # ------------------------------------------------------------------
    # 3 & 8. #214 P1 #8 & P2 #19: EVOLVE.md / acquired_resources / bottleneck prompt fixes
    # ------------------------------------------------------------------
    def test_03_prompts_fix_trainer_or_script_control_blind_and_contradictions(self) -> None:
        acq_md = render_acquired_resources_md({"packages": [], "models": []}, acquire_enabled=True)
        self.assertNotIn("train_standalone_model(script=", acq_md)
        self.assertIn("train_standalone_model(trainer_or_script=", acq_md)

        bench = _make_action_bench(task_id="v22.prompt@1", dataset="g1")
        suite = SuiteSpec(
            id="v22.prompt",
            title="v22",
            train=(bench.task.id,),
            holdout=(),
            gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.05),
        )
        for pre_on, acq_on in ((True, False), (False, True), (False, False)):
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=pre_on,
                    model_training_enabled=True,
                    model_acquire_enabled=acq_on,
                    enabled_models=("chronos3_cov", "dlinear_revin", "realmlp", "tabm", "lightgbm"),
                ),
                allowed_models=("chronos3_cov", "dlinear_revin", "realmlp", "tabm", "lightgbm"),
            )
            with patch(
                "ecogym.episodes.models.catalog.probe_capabilities",
                return_value={
                    "device": "cuda",
                    "models": {
                        k: {"status": "ready"}
                        for k in ("chronos3_cov", "dlinear_revin", "realmlp", "tabm", "lightgbm")
                    },
                    "ready_models": ["chronos3_cov", "dlinear_revin", "realmlp", "tabm", "lightgbm"],
                },
            ):
                evolve_md = brief(
                    generation=2,
                    suite=suite,
                    tasks=(bench.task,),
                    benches={bench.task.id: bench},
                    names=("a", "b"),
                    repeats=1,
                    episode_minutes=15,
                    episode_tokens=100_000,
                    model=None,
                    incumbent=seed(),
                    limits=Limits(),
                    forbidden=(),
                    minutes=20,
                    tokens=100_000,
                    deadline=clock.now() + 1200.0,
                    model_context=ctx,
                    model_artifact_count=0,
                    model_acquire_enabled=acq_on,
                )
            self.assertNotIn("train_standalone_model(script=", evolve_md)
            self.assertIn("control_blind=None", evolve_md)
            self.assertIn("numpy、pandas、scipy、scikit-learn、statsmodels、lightgbm、xgboost", evolve_md)
            self.assertIn("predict_artifact_batch(", evolve_md)
            self.assertIn("6 路动作+8 路未来槽位", evolve_md)
            if pre_on:
                self.assertIn("probe_pretrained_model(", evolve_md)
                self.assertIn("forecast_tsfm(", evolve_md)

        # Verify _discovery_bottleneck_hint includes lightgbm / xgboost (both branches)
        hint_default = _discovery_bottleneck_hint(2, {"rounds": []}, (bench.task,))
        self.assertIn("lightgbm / xgboost", hint_default)
        hint_atlas = _discovery_bottleneck_hint(
            2, {"rounds": []}, (bench.task,), atlas_bullets=("分时距衰减明显",)
        )
        self.assertIn("lightgbm / xgboost", hint_atlas)

        # Confirm zero remaining stale `train_standalone_model(script=` anywhere in evolver.py
        evolver_src = Path(evolver.__file__).read_text(encoding="utf-8")
        self.assertNotIn("train_standalone_model(script=", evolver_src)

    # ------------------------------------------------------------------
    # 4. #214 P1 #9: screen_templates(scope="fast") speed optimization
    # ------------------------------------------------------------------
    def test_04a_judge_template_stage_wires_single_fit_inline_probes(self) -> None:
        bench = _make_action_bench(task_id="v22.inline@1", dataset="g1", with_probes=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                suite_gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.05, require_probes=True),
            )
            vdir = tools.work / "variants" / "v_inline"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            seen_scenarios: list[list] = []

            def fake_judge(b, program, stage, runtime, limits=None, cancel=None, probe_scenarios=None, **kw):
                del program, runtime, limits, cancel, kw
                stg = b.stage(stage)
                ev = _eval_from_errors(stg, np.zeros_like(stg.observed), label="v_inline")
                rep = _report_from_eval(ev)
                if probe_scenarios is not None:
                    seen_scenarios.append(list(probe_scenarios))
                    base_stream, _ = stage_stream(b, stage)
                    runs = []
                    for sc in probe_scenarios:
                        # Construct a passing positive directional response (+2.0 above base)
                        base_pos = np.searchsorted(stg.time, base_stream.time[sc.ask])
                        pred_arr = np.zeros((len(b.task.target_names), len(b.task.horizons), sc.ask.size))
                        for ti, tgt in enumerate(b.task.target_names):
                            for hi, h in enumerate(b.task.horizons):
                                ci = next(i for i, c in enumerate(stg.cells) if c.key == f"{tgt}@{h}")
                                pred_arr[ti, hi, :] = ev.predicted[ci, base_pos] + 2.0
                        runs.append(Run(pred_arr, "ok", [], 0.05, 0.1, ""))
                    return rep, ev, runs
                return rep, ev

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                patch(
                    "ecogym.evolution.evolver.run_predictor_scenarios",
                    side_effect=AssertionError("second sandbox launch must NOT happen when inline probes ran"),
                ),
                patch(
                    "ecogym.evolution.evolver.run_predictor",
                    side_effect=AssertionError("second fit() must NOT happen when inline probes ran"),
                ),
            ):
                reports = tools._judge_template(
                    vdir,
                    tools.root / "checks" / "inline-test",
                    benches=[bench],
                    run_probes=True,
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                )

            self.assertEqual(len(seen_scenarios), 1)
            self.assertGreater(len(seen_scenarios[0]), 0)
            p_sum = reports[bench.task.id]["probes"]
            self.assertTrue(p_sum["probe_passed"])
            self.assertEqual(p_sum["sample_size"], FULL_PROBE_SAMPLE_SIZE)

            # Also verify an inline timeout run fails closed as probe_status="error" with ZERO 2nd sandbox!
            def fake_judge_timeout(b, program, stage, runtime, limits=None, cancel=None, probe_scenarios=None, **kw):
                del program, runtime, limits, cancel, kw
                stg = b.stage(stage)
                ev = _eval_from_errors(stg, np.zeros_like(stg.observed), label="v_to")
                rep = _report_from_eval(ev)
                runs = [
                    Run(
                        np.full((len(b.task.target_names), len(b.task.horizons), sc.ask.size), np.nan),
                        "timeout",
                        ["probe timeout"],
                        0.05,
                        0.1,
                        "",
                    )
                    for sc in (probe_scenarios or ())
                ]
                return rep, ev, runs

            vdir_to = tools.work / "variants" / "v_inline_to"
            vdir_to.mkdir(parents=True)
            (vdir_to / "predictor.py").write_text("# timeout\nclass Predictor:\n    pass\n", encoding="utf-8")
            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge_timeout),
                patch(
                    "ecogym.evolution.evolver.run_predictor_scenarios",
                    side_effect=AssertionError("inline timeout must not launch a second probe sandbox"),
                ),
            ):
                rep_to = tools._judge_template(
                    vdir_to,
                    tools.root / "checks" / "inline-to",
                    benches=[bench],
                    run_probes=True,
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                )
            self.assertEqual(rep_to[bench.task.id]["probes"]["probe_status"], "error")
            self.assertIn("probe_run_timeout", rep_to[bench.task.id]["probes"]["failed_probes"])

    def test_04b_fast_full_coverage_uses_dual_track_pre_and_full_probe_cache_reuse(self) -> None:
        # 2-group x [base, OOD] = 4-task suite where _fast_benches covers 4/4 (dual-track pre-screen),
        # while scope="fast" ALWAYS uses FAST_SCREEN_PROBE_SAMPLE_SIZE (16) and scope="full" upgrades to 32.
        benches = []
        for gi in range(1, 3):
            benches.append(_make_action_bench(task_id=f"g{gi}@1", dataset=f"g{gi}", seed_val=10 + gi))
            benches.append(_make_action_bench(task_id=f"g{gi}@1:OOD", dataset=f"g{gi}", seed_val=20 + gi))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_custom_harness(root / "inc", name="inc", predictor_code="MODE = 'inc'\n")
            shared_judged: dict = {}
            tools = _make_tools(
                root / "evo",
                benches=benches,
                incumbent=inc,
                suite_gates=SuiteGates(
                    min_delta=0.005, confidence=0.95, task_cap=0.05,
                    require_probes=True, min_probe_pass_rate=0.70,
                ),
                shared_judged=shared_judged,
            )
            self.assertEqual(len(tools._fast_benches()), 4)

            vnames = ("v1", "v2", "v3", "v4", "v_neg_corr", "v_orth")
            for vn in vnames:
                vd = tools.work / "variants" / vn
                vd.mkdir(parents=True)
                (vd / "predictor.py").write_text(f"MODE = '{vn}'\n", encoding="utf-8")

            judge_calls: list[tuple[str, str, str, int | None]] = []

            def fake_judge(b, program, stage_name, runtime, limits=None, cancel=None, probe_scenarios=None, **kw):
                del runtime, limits, cancel, kw
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                mode = src.split("'")[1]
                stg = b.stage(stage_name)
                rng = np.random.default_rng(100 + abs(hash((b.task.id, stage_name))) % 10000)
                base_err = rng.normal(0.0, 2.0, size=stg.observed.shape)
                orth_u = rng.normal(0.0, 2.0, size=stg.observed.shape)
                dot = np.sum(orth_u * base_err, axis=1, keepdims=True)
                orth_u = orth_u - (dot / (np.sum(base_err ** 2, axis=1, keepdims=True) + 1e-12)) * base_err
                orth_u *= np.linalg.norm(base_err, axis=1, keepdims=True) / (
                    np.linalg.norm(orth_u, axis=1, keepdims=True) + 1e-12
                )
                err_map = {
                    "inc": base_err,
                    "v1": 0.85 * base_err,
                    "v2": 0.88 * base_err,
                    "v3": 0.91 * base_err,
                    "v4": 0.94 * base_err,
                    "v_neg_corr": 1.03 * base_err,
                    "v_orth": -0.15 * base_err + 1.03 * orth_u,
                }
                ev = _eval_from_errors(stg, err_map[mode], label=mode)
                rep = _report_from_eval(ev)
                sc_len = len(probe_scenarios) if probe_scenarios is not None else None
                judge_calls.append((mode, stage_name, b.task.id, sc_len))
                if probe_scenarios is not None:
                    base_stream, _ = stage_stream(b, stage_name)
                    runs = []
                    for sc in probe_scenarios:
                        base_pos = np.searchsorted(stg.time, base_stream.time[sc.ask])
                        pred_arr = np.zeros((len(b.task.target_names), len(b.task.horizons), sc.ask.size))
                        for ti, tgt in enumerate(b.task.target_names):
                            for hi, h in enumerate(b.task.horizons):
                                ci = next(i for i, c in enumerate(stg.cells) if c.key == f"{tgt}@{h}")
                                pred_arr[ti, hi, :] = ev.predicted[ci, base_pos] + 2.0
                        runs.append(Run(pred_arr, "ok", [], 0.05, 0.1, ""))
                    return rep, ev, runs
                return rep, ev

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                patch(
                    "ecogym.evolution.evolver.run_predictor_scenarios",
                    side_effect=AssertionError("no separate probe sandbox should spawn"),
                ),
            ):
                res_fast = tools.screen_templates(list(vnames), scope="fast")

                by_name = {item["name"]: item for item in res_fast["variants"]}
                # Top-3 positive (v1, v2, v3) and orthogonal (v_orth) get calibration_pre;
                # 4th positive (v4) and negative correlated (v_neg_corr) are skipped from calibration_pre!
                for promoted in ("v1", "v2", "v3", "v_orth"):
                    self.assertIn("pre_gain", by_name[promoted], f"{promoted} should run calibration_pre")
                self.assertNotIn("pre_gain", by_name["v4"])
                self.assertNotIn("pre_gain", by_name["v_neg_corr"])

                # scope="fast" always keeps FAST_SCREEN_PROBE_SAMPLE_SIZE (16) even on full-coverage suites;
                # calling scope="full" upgrades to FULL_PROBE_SAMPLE_SIZE (32), then a second scope="full" hits cache.
                res_full_1 = tools.screen_templates(["v1"], scope="full")
                self.assertEqual(res_full_1["variants"][0]["name"], "v1")
                calls_after_full_1 = len(judge_calls)
                res_full_2 = tools.screen_templates(["v1"], scope="full")
                self.assertEqual(len(judge_calls), calls_after_full_1)
                self.assertTrue(res_full_2["variants"][0]["cached"])

    # ------------------------------------------------------------------
    # 5. #214 P1 #10: _resolve_variant_template unwraps variants/<name>/template/
    # ------------------------------------------------------------------
    def test_05_resolve_variant_template_unwraps_nested_and_guards_symlinks(self) -> None:
        bench = _make_action_bench(task_id="v22.wrap@1", dataset="g1", with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            events: list[tuple[str, dict]] = []
            tools = _make_tools(root / "evo", benches=[bench], events_out=events)

            # Nested layout created by `cp -r candidates/a/template variants/v_nested` on existing dir
            v_nested = tools.work / "variants" / "v_nested"
            (v_nested / "template").mkdir(parents=True)
            (v_nested / "template" / "predictor.py").write_text(
                "# nested_v\nclass Predictor:\n    pass\n", encoding="utf-8"
            )
            self.assertEqual(_resolve_variant_template(v_nested), v_nested / "template")

            # Flat layout stays flat
            v_flat = tools.work / "variants" / "v_flat"
            v_flat.mkdir(parents=True)
            (v_flat / "predictor.py").write_text("# flat_v\nclass Predictor:\n    pass\n", encoding="utf-8")
            self.assertEqual(_resolve_variant_template(v_flat), v_flat)

            # Symlinked template subdir is NOT unwrapped
            outside = root / "outside"
            outside.mkdir()
            (outside / "predictor.py").write_text("# escape\n", encoding="utf-8")
            v_sym = tools.work / "variants" / "v_sym"
            v_sym.mkdir(parents=True)
            (v_sym / "template").symlink_to(outside)
            self.assertEqual(_resolve_variant_template(v_sym), v_sym)

            # Empty broken dir gives updated `rm -rf variants/...` recovery hint
            v_empty = tools.work / "variants" / "v_empty"
            v_empty.mkdir(parents=True)

            def fake_judge(b, program, stage_name, runtime, limits=None, cancel=None, **kw):
                del runtime, limits, cancel, kw
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                stg = b.stage(stage_name)
                scale = 0.25 if "# nested_v" in src else 0.0
                pred = stg.baseline + scale * (stg.observed - stg.baseline)
                ev = Evaluation(Genome("m"), stg, pred, np.zeros(len(stg.cells), dtype=int))
                return _report_from_eval(ev), ev

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                out = tools.screen_templates(["v_nested", "v_empty"], scope="fast")

            by_name = {item["name"]: item for item in out["variants"]}
            self.assertEqual(by_name["v_nested"]["status"], "ok")
            self.assertIn("pre_gain", by_name["v_nested"])
            self.assertEqual(by_name["v_empty"]["status"], "invalid")
            self.assertIn(
                "rm -rf variants/v_empty && cp -r candidates/a/template variants/v_empty",
                by_name["v_empty"]["problem"],
            )

            # Verify evolver_screen event recorded non-empty diff metadata for the unwrapped nested dir
            screen_evs = [b for k, b in events if k == "evolver_screen"]
            self.assertEqual(len(screen_evs), 1)
            v_ev = next(v for v in screen_evs[0]["variants"] if v["name"] == "v_nested")
            self.assertIn("diff_lines", v_ev)
            self.assertGreater(v_ev["diff_lines"]["added"] + v_ev["diff_lines"]["removed"], 0)

            # Verify EVOLVE.md uses `rm -rf variants/<名字> && cp -r`
            suite = SuiteSpec(
                id="v22.wrap", title="v22", train=(bench.task.id,), holdout=(),
                gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.05),
            )
            evolve_md = brief(
                generation=1, suite=suite, tasks=(bench.task,), benches={bench.task.id: bench},
                names=("a",), repeats=1, episode_minutes=15, episode_tokens=100_000, model=None,
                incumbent=seed(), limits=Limits(), forbidden=(), minutes=20, tokens=100_000,
                deadline=clock.now() + 1200.0,
            )
            self.assertIn("rm -rf variants/<名字> && cp -r candidates/a/template variants/<名字>", evolve_md)

    # ------------------------------------------------------------------
    # 6. #214 P2 #16: Frontier gate-failure filtering in both directions
    # ------------------------------------------------------------------
    def test_06_frontier_gate_failure_filtering_both_directions(self) -> None:
        # (a) _smoke_reports_have_gate_failure catches real `probe_passed: False` and `probe_status: "error"`
        self.assertTrue(
            _smoke_reports_have_gate_failure(
                {"t1": {"status": "ok", "probes": {"probe_passed": False, "probe_pass_rate": 0.40}}}
            )
        )
        self.assertTrue(
            _smoke_reports_have_gate_failure(
                {"t1": {"status": "ok", "probes": {"probe_status": "error", "failed_probes": ["timeout"]}}}
            )
        )
        self.assertTrue(
            _smoke_reports_have_gate_failure({"t1": {"status": "ok", "probes": {"passed": False}}})
        )
        self.assertFalse(
            _smoke_reports_have_gate_failure(
                {"t1": {"status": "ok", "probes": {"probe_passed": True, "probe_status": "passed"}}}
            )
        )

        # (b) Adopted winner with calibrated probe_gate.passed=True (96.88%) MUST NOT be disqualified
        #     even though raw probes.passed=False and one task has probe_passed=False!
        run3_g1a = {
            "status": "adopted",
            "adopted": True,
            "smoke": {
                "probe_gate": {"passed": True, "candidate_pass_rate": 0.9688, "required_pass_rate": 0.70},
                "probes": {"passed": False, "pass_rate": 0.9688, "failed_tasks": {"t1": ["p_minor"]}},
                "tasks": {
                    "t1": {
                        "status": "ok",
                        "score": 0.35,
                        "probes": {"probe_passed": False, "probe_pass_rate": 0.875, "probe_status": "failed"},
                        "diagnostics": {"passed": True, "max_violation_rate": 0.0},
                    }
                },
            },
        }
        self.assertFalse(_is_disqualified_frontier_candidate(run3_g1a))

        # Calibrated probe_gate.passed=False IS disqualified even if raw probes.passed were omitted/True
        self.assertTrue(
            _is_disqualified_frontier_candidate({
                "status": "not_adopted",
                "smoke": {
                    "probe_gate": {"passed": False, "candidate_pass_rate": 0.60, "required_pass_rate": 0.70},
                    "probes": {"passed": True, "pass_rate": 0.60},
                },
            })
        )
        # Diagnostic failure or probe execution error still disqualifies even when probe_gate.passed=True
        self.assertTrue(
            _is_disqualified_frontier_candidate({
                "status": "adopted",
                "adopted": True,
                "smoke": {
                    "probe_gate": {"passed": True},
                    "tasks": {"t1": {"status": "ok", "diagnostics": {"passed": False}}},
                },
            })
        )

        # (c) _resolve_frontier_blend_reference respects _excluded_frontier_digests, bootstrap_frontier gates,
        #     and _smoke_reports_have_gate_failure on cached/fresh task reports!
        bench = synthetic_bench(
            task=synthetic_task(id="v22.fref@1", dataset="g1"), frame=synthetic_frame(days=20, seed=7)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_excl = _make_custom_harness(
                root / "h_excl", name="g1excl", predictor_code="# excl\nclass Predictor: pass\n"
            )
            h_pfail = _make_custom_harness(
                root / "h_pfail", name="g1pfail", predictor_code="# pfail\nclass Predictor: pass\n"
            )
            h_good = _make_custom_harness(
                root / "h_good", name="g1good", predictor_code="# good\nclass Predictor: pass\n"
            )

            skey_pfail = smoke_cache_key(
                "calibration_uq", template_digest(h_pfail.root / "template"), (bench.digest,), Limits()
            )
            skey_good = smoke_cache_key(
                "calibration_uq", template_digest(h_good.root / "template"), (bench.digest,), Limits()
            )
            shared_judged = {
                skey_pfail: {
                    bench.task.id: {
                        "status": "ok", "score": 0.55, "coverage": 1.0,
                        "probes": {"probe_passed": False, "probe_pass_rate": 0.2},
                    }
                },
                skey_good: {
                    bench.task.id: {
                        "status": "ok", "score": 0.30, "coverage": 1.0,
                        "probes": {"probe_passed": True, "probe_pass_rate": 0.95},
                    }
                },
            }
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                archived={"g1excl": h_excl, "g1pfail": h_pfail, "g1good": h_good},
                shared_judged=shared_judged,
                excluded_frontier_digests={h_excl.digest},
                bootstrap_frontier=[
                    {"label": "g1excl", "digest": h_excl.digest, "local_score": 0.65, "probe_passed": True},
                    {"label": "g1pfail", "digest": h_pfail.digest, "local_score": 0.55, "probe_passed": False},
                ],
            )
            # Only g1good should survive into frontier_local_scores and _resolve_frontier_blend_reference
            self.assertEqual(list(tools.frontier_local_scores.keys()), ["g1good"])
            with patch.object(tools, "_judge_template_pre", return_value={}):
                picked = tools._resolve_frontier_blend_reference([bench], [bench], folder=root / "fref")
            self.assertIsNotNone(picked)
            assert picked is not None
            self.assertEqual(picked[0], "g1good")

    # ------------------------------------------------------------------
    # 7. #214 P2 #18: _run_custom_trainer_script dry_run zero-tail window
    # ------------------------------------------------------------------
    def test_07_custom_trainer_dry_run_handles_zero_tail_prefix_tasks(self) -> None:
        rt = discover_runtime()
        if not rt.python:
            self.skipTest("no runtime python")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = _make_action_bench(task_id="v22.ztail@1", dataset="g1", with_probes=False)
            art_store = ArtifactStore(root / "artifacts")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                allowed_models=("builtin_ridge_mlp",),
                artifacts=art_store,
                run_id="run_ztail",
                generation=1,
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx)
            tools.work.mkdir(parents=True, exist_ok=True)
            tools.runtime = rt

            # Multi-panel dataset: first 80 rows non-zero inoculated well, last 60 rows all-zero uninoculated well!
            n_nz, n_z = 80, 60
            vals = np.zeros((n_nz + n_z, 2), dtype=np.float64)
            vals[:n_nz, 0] = np.linspace(2.0, 8.0, n_nz)
            vals[:n_nz, 1] = 1.0
            seg = np.concatenate([np.zeros(n_nz, dtype=np.int64), np.ones(n_z, dtype=np.int64)])
            train_data = [{
                "task_id": bench.task.id,
                "stage": "calibration_fit_prefix",
                "columns": ["y", "u"],
                "time": np.arange(n_nz + n_z, dtype=np.int64),
                "values": vals,
                "segment_id": seg,
                "spec": {
                    "targets": ["y"],
                    "horizons": [1, 6],
                    "season_steps": 1,
                    "columns": [
                        {"name": "y", "role": "target"},
                        {"name": "u", "role": "exog"},
                    ],
                },
            }]

            # Compliant Track-2 zero-inoculation model: outputs exact 0.0 when latest target == 0.0,
            # else outputs 0.5 * latest_y (so window 1 on zero tail WOULD have failed before Fix #18!).
            compliant_script = (
                "import argparse, json\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--data-dir'); p.add_argument('--output-dir'); p.add_argument('--config')\n"
                "a = p.parse_args()\n"
                "out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
                "np.savez(out / 'weights.npz', scale=np.array([0.5], dtype=np.float64))\n"
                "(out / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    vals = np.asarray(arrays[\"values\"], dtype=np.float64)\\n'\n"
                "    '    y_last = float(vals[-1, 0]) if vals.shape[0] > 0 else 0.0\\n'\n"
                "    '    if abs(y_last) <= 1e-12:\\n'\n"
                "    '        return {\"y\": [0.0 for _ in spec[\"horizons\"]]}\\n'\n"
                "    '    return {\"y\": [0.5 * y_last for _ in spec[\"horizons\"]]}\\n',\n"
                "    encoding='utf-8',\n"
                ")\n"
                "(out / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}), encoding='utf-8')\n"
            )
            (tools.work / "train_compliant.py").write_text(compliant_script, encoding="utf-8")

            res_ok = tools._run_custom_trainer_script(
                script_rel="train_compliant.py",
                name="zero_tail_ok",
                kind="custom_neural",
                train_data=train_data,
                train_task_ids=[bench.task.id],
                feature_schema={"context_length": 24},
                config={"seed": 0, "context_length": 24},
                timeout=60.0,
                control_blind=False,
            )
            self.assertTrue(res_ok["contract_dry_run"]["ok"])
            self.assertGreater(res_ok["contract_dry_run"]["max_input_diff"], 0.0)

            # Broken always-zero model STILL hard-fails with constant_zero_output!
            broken_script = compliant_script.replace(
                "0.5 * y_last", "0.0"
            )
            (tools.work / "train_broken_zero.py").write_text(broken_script, encoding="utf-8")
            with self.assertRaises(Exception) as cm_bad:
                tools._run_custom_trainer_script(
                    script_rel="train_broken_zero.py",
                    name="zero_tail_bad",
                    kind="custom_neural",
                    train_data=train_data,
                    train_task_ids=[bench.task.id],
                    feature_schema={"context_length": 24},
                    config={"seed": 0, "context_length": 24},
                    timeout=60.0,
                    control_blind=False,
                )
            self.assertIn("constant_zero_output", str(cm_bad.exception))

    # ------------------------------------------------------------------
    # 9. #215 P1 #3 (evolver side): productive-clade retention in _select_eligible_island_member
    # ------------------------------------------------------------------
    def test_09_select_eligible_island_member_retains_productive_clades(self) -> None:
        archived = {
            "g1_prod": SimpleNamespace(digest="d_prod"),
            "g1_gain": SimpleNamespace(digest="d_gain"),
            "g1_stag": SimpleNamespace(digest="d_stag"),
            "g1_zero": SimpleNamespace(digest="d_zero"),
            "g1_evict": SimpleNamespace(digest="d_evict"),
        }
        # 1) Productive clade (positive > 0, children=3, stagnant=False) -> RETAINED!
        islands_prod = {
            "island_1": {
                "leader": {"label": "g1_prod", "digest": "d_prod", "delta": 0.01, "children": 3},
                "members": [],
            }
        }
        clade_prod = {"d_prod": {"children": 3, "positive": 2, "max_gain": 0.015, "stagnant": False}}
        pick_prod = _select_eligible_island_member(
            islands_prod, "island_1", archived=archived, incumbent_digest="d_inc", clade_stats=clade_prod,
        )
        self.assertIsNotNone(pick_prod)
        self.assertEqual((pick_prod or {}).get("label"), "g1_prod")

        # 2) Productive clade via max_gain >= 0.001 (children=2, positive=0, max_gain=0.005) -> RETAINED!
        islands_gain = {
            "island_2": {
                "leader": {"label": "g1_gain", "digest": "d_gain", "delta": 0.005, "children": 2},
                "members": [],
            }
        }
        clade_gain = {"d_gain": {"children": 2, "positive": 0, "max_gain": 0.005, "stagnant": False}}
        pick_gain = _select_eligible_island_member(
            islands_gain, "island_2", archived=archived, incumbent_digest="d_inc", clade_stats=clade_gain,
        )
        self.assertIsNotNone(pick_gain)
        self.assertEqual((pick_gain or {}).get("label"), "g1_gain")

        # 3) Stagnant clade (stagnant=True) -> SKIPPED!
        islands_stag = {
            "island_1": {
                "leader": {"label": "g1_stag", "digest": "d_stag", "delta": 0.01, "children": 2},
                "members": [],
            }
        }
        clade_stag = {"d_stag": {"children": 2, "positive": 1, "max_gain": 0.005, "stagnant": True}}
        self.assertIsNone(
            _select_eligible_island_member(
                islands_stag, "island_1", archived=archived, incumbent_digest="d_inc", clade_stats=clade_stag,
            )
        )

        # 4) Zero-progress exhausted clade (children=2, no positive/gain) -> SKIPPED!
        islands_zero = {
            "island_1": {
                "leader": {"label": "g1_zero", "digest": "d_zero", "delta": 0.01, "children": 2},
                "members": [],
            }
        }
        self.assertIsNone(
            _select_eligible_island_member(
                islands_zero, "island_1", archived=archived, incumbent_digest="d_inc", clade_stats={},
            )
        )

        # 5) Clade with >= 3 non-positive children in clade_stats -> SKIPPED even if item children == 0!
        islands_evict = {
            "island_1": {
                "leader": {"label": "g1_evict", "digest": "d_evict", "delta": 0.01, "children": 0},
                "members": [],
            }
        }
        clade_evict = {"d_evict": {"children": 3, "positive": 0, "max_gain": 0.0, "stagnant": False}}
        self.assertIsNone(
            _select_eligible_island_member(
                islands_evict, "island_1", archived=archived, incumbent_digest="d_inc", clade_stats=clade_evict,
            )
        )

    # ------------------------------------------------------------------
    # 10. #215 P1 #6 (evolver side): abs_by_digest / incumbent_abs wired into pareto calls
    # ------------------------------------------------------------------
    def test_10_run_evolver_passes_abs_by_digest_and_incumbent_abs_to_pareto(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v22.pareto@1", dataset="g1"), frame=synthetic_frame(days=20, seed=9)
        )
        suite = SuiteSpec(
            id="v22.pareto", title="v22", train=(bench.task.id,), holdout=(),
            gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.05),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                h_g1a = _make_custom_harness(
                    root / "h_g1a", name="g1a", predictor_code="# g1a\nclass Predictor: pass\n"
                )
                h_inc = _make_custom_harness(
                    root / "h_inc", name="g1b", predictor_code="# g1b\nclass Predictor: pass\n"
                )
                for h_obj in (h_seed, h_g1a, h_inc):
                    store(h_obj)

                # View has 2 stagnant rounds after adopting g1b, with g1a compared against seed (different parent!)
                # so len(all_points) < 2 triggers cross_points and stagnant >= 1 triggers stepping-stone fallback.
                view = {
                    "run_id": "run_v22_p6",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "episodes": [],
                            "notes": [],
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_g1a.digest,
                                    "parent": h_seed.digest,
                                    "status": "not_adopted",
                                    "decision": {
                                        "adopted": False,
                                        "delta": 0.08,
                                        "interval": [0.05, 0.11],
                                        "reason": "not best",
                                        "tasks": [
                                            {
                                                "task": bench.task.id,
                                                "candidate": 0.18,
                                                "incumbent": 0.10,
                                                "delta": 0.08,
                                            }
                                        ],
                                    },
                                },
                                {
                                    "name": "b",
                                    "digest": h_inc.digest,
                                    "parent": h_seed.digest,
                                    "status": "adopted",
                                    "decision": {
                                        "adopted": True,
                                        "delta": 0.15,
                                        "interval": [0.12, 0.18],
                                        "reason": "adopted",
                                        "tasks": [
                                            {
                                                "task": bench.task.id,
                                                "candidate": 0.25,
                                                "incumbent": 0.10,
                                                "delta": 0.15,
                                            }
                                        ],
                                    },
                                },
                            ],
                        },
                        {
                            "generation": 2,
                            "finished": True,
                            "incumbent": h_inc.digest,
                            "episodes": [],
                            "notes": [],
                            "candidates": [],
                        },
                    ],
                }
                ledger_path = root / "ledger.sqlite3"
                with Ledger(ledger_path):
                    pass

                seen_extract_kwargs: list[dict] = []
                seen_crossover_kwargs: list[dict] = []
                seen_stone_kwargs: list[dict] = []

                real_extract = evolver.extract_points
                real_crossover = evolver.crossover_pairs
                real_stone = evolver.select_stepping_stone_parent

                def spy_extract(*args, **kwargs):
                    seen_extract_kwargs.append(dict(kwargs))
                    return real_extract(*args, **kwargs)

                def spy_crossover(*args, **kwargs):
                    seen_crossover_kwargs.append(dict(kwargs))
                    return real_crossover(*args, **kwargs)

                def spy_stone(*args, **kwargs):
                    seen_stone_kwargs.append(dict(kwargs))
                    return real_stone(*args, **kwargs)

                fake_sess = SimpleNamespace(
                    activity={"tool_calls": {}},
                    to_dict=lambda: {"status": "ok", "activity": {}},
                )
                fake_gw = SimpleNamespace(
                    deadline=0.0,
                    token_budget=100_000,
                    usage=lambda: {},
                    effective_deadline=None,
                    has_search=False,
                    has_deepseek=False,
                )

                fake_rt = SimpleNamespace(
                    python=sys.executable,
                    home=root / "home",
                    sandbox=None,
                    dsh=None,
                )
                with (
                    patch.object(evolver, "discover_runtime", return_value=fake_rt),
                    patch.object(evolver, "extract_points", side_effect=spy_extract),
                    patch.object(evolver, "crossover_pairs", side_effect=spy_crossover),
                    patch.object(evolver, "select_stepping_stone_parent", side_effect=spy_stone),
                    patch.object(evolver, "make_gateway", return_value=fake_gw),
                    patch.object(evolver, "run_agent", return_value=fake_sess),
                    patch.object(EvolverTools, "collect", return_value=[]),
                ):
                    run_evolver(
                        run_id="run_v22_p6",
                        generation=3,
                        suite=suite,
                        tasks=(bench.task,),
                        benches={bench.task.id: bench},
                        incumbent=h_inc,
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(model="deepseek-chat", minutes=10.0),
                        limits=Limits(),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=100_000,
                        model=None,
                        method_research="internal",
                        use_prior_runs=False,
                    )

            # Every extract_points call (own_points + cross_generation=True all_points) received
            # abs_by_digest and incumbent_abs; V32 O17 suppresses stale parent=None fallback when
            # incumbent absolute scores are already available.
            self.assertGreaterEqual(len(seen_extract_kwargs), 2)
            for kw in seen_extract_kwargs:
                self.assertIn("abs_by_digest", kw)
                self.assertIsNotNone(kw["abs_by_digest"])
                self.assertIn("incumbent_abs", kw)
                self.assertIsNotNone(kw["incumbent_abs"])
            cg_calls = [kw for kw in seen_extract_kwargs if kw.get("cross_generation")]
            self.assertGreaterEqual(len(cg_calls), 1)
            cross_calls = [kw for kw in seen_extract_kwargs if kw.get("parent") is None]
            self.assertEqual(cross_calls, [])

            # Every crossover_pairs call received incumbent_abs
            self.assertGreaterEqual(len(seen_crossover_kwargs), 1)
            for kw in seen_crossover_kwargs:
                self.assertIn("incumbent_abs", kw)

            # select_stepping_stone_parent calls received incumbent_abs
            self.assertGreaterEqual(len(seen_stone_kwargs), 1)
            for kw in seen_stone_kwargs:
                self.assertIn("incumbent_abs", kw)


if __name__ == "__main__":
    unittest.main()
