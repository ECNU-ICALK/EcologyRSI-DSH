"""V30 Evolver & Experience comprehensive regression and contract test suite (WS-5).

Covers:
1. Unified local collapse gate agreement (``screen_templates`` vs ``check_candidate``) via
   canonical ``ecogym.evaluation.gates.check_local_collapse``.
2. Single-source-of-truth ``CALIBRATED_PROBE_FLOOR == 0.50`` and explicit
   ``DEFAULT_STANDALONE_PROBE_FLOOR == 0.70``.
3. Deletion of stale pre-V29 sequence-slot copy-paste and direct delegation to
   ``sequence_features`` & ``tabular_features``.
4. ``channel_independent=None`` sync with ``sequence_features`` ``auto_multi`` for both
   ``eff_control_blind`` and standalone training dedup keys.
5. Honest ``_classify_artifact_contract`` rejecting unenforced ``blend_weight_curve`` spoofs.
6. AST ``import`` / ``from ... import`` inspection in ``_unused_acquired_packages_for_sandbox_py``
   with safe fallback when source files are unavailable.
7. Warmup-aware hidden runtime projection in ``_project_hidden_runtime``.
8. Multi-site (up to 3 diverse reliable sites) ``_fast_benches`` selection on single-dataset suites.
9. V30 Mode B prompt documentation in ``brief()`` (6 action + 8 env/weather slots,
   ``predict_artifact_batch``, ``ecotk.models.select_skill_blend_weights``,
   ``ecotk.models.calibrate_artifact_residuals``) and library-agnostic ``sandbox_py_contract_snippet``
   in ``evidence/train_prefix_schema.json``.
10. Scoped Mode B negative-outcome / falsification notes in ``experience.py`` and ``evolver.py``
    keyed by ``(trainer, feature_schema_version, action_policy_enforced)``.
11. Core domain-, site-, and external-library-agnostic purity assertions on ``evolver.py`` &
    ``experience.py``.
"""

from __future__ import annotations

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import ecogym.episodes.models.sequence_features as sf_mod
import ecogym.episodes.models.tabular_features as tf_mod
import ecogym.evaluation.gates as gates_mod
import ecogym.evolution.evolver as evolver_mod
import ecogym.evolution.experience as experience_mod
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.evaluation.harness import Bench
from ecogym.evolution.evolver import (
    CALIBRATED_PROBE_FLOOR,
    DEFAULT_STANDALONE_PROBE_FLOOR,
    FAST_REP_MIN_ORIGINS,
    MAX_ACTION_FUTURE_SLOTS,
    EvolverTools,
    _aggregate_probe_summaries,
    _build_train_prefix_schema_preview,
    _calibrated_blend_probe_bar,
    _canonical_standalone_feature_schema,
    _classify_artifact_contract,
    _project_hidden_runtime,
    _role_future_series,
    _role_future_tensor_3d,
    _role_future_tensor_specs,
    _role_future_vector,
    _unused_acquired_packages_for_sandbox_py,
    brief,
)
from ecogym.evolution.experience import (
    ModeBFailureScope,
    build_experience_artifacts,
    extract_mode_b_failure_scope,
    mode_b_falsification_applies,
    scope_mode_b_note,
)
from ecogym.harness import fork, seed
from ecogym.kernel import clock
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    names: tuple[str, ...] = ("a",),
    suite_gates: SuiteGates | None = None,
    limits: Limits | None = None,
    agent_local_baseline: dict[str, float] | None = None,
    model_context: ModelToolsContext | None = None,
    playbook_dead_ends: list[dict] | None = None,
    events: list[tuple[str, dict]] | None = None,
) -> EvolverTools:
    seed_h = seed()
    work = root / "work"
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    (work / "evidence").mkdir(parents=True, exist_ok=True)
    for nm in names:
        fork(seed_h, work / "candidates" / nm)
        (work / "proposals" / f"{nm}.md").write_text(
            "---\nbase: incumbent\nmechanism_tags: [v30_test]\n---\n"
            f"# 候选 {nm}\n\n## 起点\nincumbent\n\n## 改了什么\n数据驱动改进。\n\n"
            "## 依据\n实证检验。\n\n## 预期\n提升本地与隐藏期得分。\n\n## 风险\n无。\n",
            encoding="utf-8",
        )
    ev_log = events if events is not None else []
    return EvolverTools(
        root=root,
        incumbent=seed_h,
        names=names,
        tag="v30_test",
        smoke=benches[0],
        others=benches[1:],
        runtime=SimpleNamespace(kind="fake"),  # type: ignore[arg-type]
        limits=limits or Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=120.0),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=lambda: {},
        event=lambda k, b: ev_log.append((k, dict(b))),
        generation=2,
        suite_gates=suite_gates or SuiteGates(),
        agent_local_baseline=agent_local_baseline,
        model_context=model_context,
        playbook_dead_ends=playbook_dead_ends or (),
    )


def _make_report(
    *,
    score: float,
    origins: int = 40,
    cells: list[dict] | None = None,
    seconds: float = 1.0,
    fit_seconds: float = 0.2,
    median_ms_per_origin: float | None = None,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": score,
        "coverage": 1.0,
        "origins": origins,
        "seconds": seconds,
        "fit_seconds": fit_seconds,
        "errors": [],
        "stderr": "",
        "cells": cells if cells is not None else [{"cell": "y@1", "skill": score, "n": origins, "eligible": origins}],
    }
    if median_ms_per_origin is not None:
        rep["median_ms_per_origin"] = median_ms_per_origin
    return rep


def _patch_variant_and_candidate(tools: EvolverTools, name: str, tag: str) -> None:
    code = (
        f"# {tag}\n"
        "class Predictor:\n"
        "    def __init__(self, spec): self.spec = spec\n"
        "    def fit(self, history, future=None): self.last = {}\n"
        "    def forecast(self, history, future=None): return {t: [0.0]*len(self.spec['horizons']) "
        "for t in self.spec['targets']}\n"
    )
    cand_pred = tools.work / "candidates" / name / "template" / "predictor.py"
    cand_pred.write_text(code, encoding="utf-8")
    vdir = tools.work / "variants" / name
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "predictor.py").write_text(code, encoding="utf-8")


def _stub_site_bench(
    task_id: str,
    *,
    dataset: str = "suite.multi_site@1",
    local_origins: int = 40,
    has_pre: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        task=SimpleNamespace(id=task_id, dataset=dataset, probes=()),
        frame=SimpleNamespace(step="1d"),
        local_origins=local_origins,
        has_pre_stage=has_pre,
        stage=lambda name: SimpleNamespace(size=local_origins if name == "calibration_uq" else 100),
    )


def _make_multitarget_action_bench(task_id: str = "v30.mt_act@1", seed_val: int = 19) -> Bench:
    rng = np.random.default_rng(seed_val)
    n = 800
    t = np.arange(n, dtype=np.int64)
    u_heat = rng.uniform(0.0, 1.0, size=n)
    w_env = 15.0 + 4.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.3, size=n)
    y1 = 20.0 + 2.5 * u_heat + 0.4 * w_env + rng.normal(0.0, 0.2, size=n)
    y2 = 60.0 - 1.5 * u_heat + 0.2 * w_env + rng.normal(0.0, 0.3, size=n)
    specs = {
        "y1": ColumnSpec("y1", "state", "u"),
        "y2": ColumnSpec("y2", "state", "u"),
        "u_heat": ColumnSpec("u_heat", "action", "u"),
        "w_env": ColumnSpec("w_env", "environment", "u"),
    }
    frame = Frame.build(
        "v30_mt_ds",
        "1h",
        [("ep0", t, {"y1": y1, "y2": y2, "u_heat": u_heat, "w_env": w_env})],
        specs,
    )
    task = synthetic_task(
        id=task_id,
        dataset="v30_mt_ds",
        targets=(Target("y1", 1.0), Target("y2", 1.0)),
        horizons=(1, 3, 6),
        history_steps=24,
        block_steps=12,
        season_steps=24,
        exogenous_roles=("action", "environment"),
        known_future_roles=("action", "environment"),
        episodes=("ep0",),
    )
    return Bench(task, frame, optimization=["ep0"])


class TestV30ProbeFloorAndCollapseUnification(unittest.TestCase):
    def test_calibrated_probe_floor_single_source_of_truth(self) -> None:
        self.assertIs(CALIBRATED_PROBE_FLOOR, gates_mod.CALIBRATED_PROBE_FLOOR)
        self.assertAlmostEqual(CALIBRATED_PROBE_FLOOR, 0.50, places=6)
        self.assertAlmostEqual(DEFAULT_STANDALONE_PROBE_FLOOR, 0.70, places=6)

        gates_70 = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        # Missing incumbent rate falls back to DEFAULT_STANDALONE_PROBE_FLOOR (0.70)
        self.assertAlmostEqual(_calibrated_blend_probe_bar(None, suite_gates=gates_70), 0.70, places=4)
        # Below-threshold incumbent rate floors at canonical CALIBRATED_PROBE_FLOOR (0.50)
        self.assertAlmostEqual(_calibrated_blend_probe_bar(0.45, suite_gates=gates_70), 0.50, places=4)

        agg_pass = _aggregate_probe_summaries({
            "t1": {"probe_passed": False, "probe_pass_rate": 0.70, "probe_status": "failed", "failed_probes": ["p1"]}
        })
        agg_fail = _aggregate_probe_summaries({
            "t1": {"probe_passed": False, "probe_pass_rate": 0.65, "probe_status": "failed", "failed_probes": ["p1"]}
        })
        assert agg_pass is not None and agg_fail is not None
        self.assertTrue(agg_pass["passed"])
        self.assertFalse(agg_fail["passed"])

    def test_screen_templates_and_check_candidate_agree_one_to_one_via_canonical_collapse_gate(self) -> None:
        b1 = synthetic_bench(
            task=synthetic_task(id="v30.site_a@1", dataset="ds_a"), frame=synthetic_frame(days=20, seed=1)
        )
        b2 = synthetic_bench(
            task=synthetic_task(id="v30.site_b@1", dataset="ds_a"), frame=synthetic_frame(days=20, seed=2)
        )
        inc_reps = {
            b1.task.id: _make_report(score=0.10, origins=40),
            b2.task.id: _make_report(score=0.02, origins=4),
        }

        cases = [
            # (tag, cand_reps, expect_blocking, expect_tiny_warning)
            (
                "task_drop_below_floor_not_below_neg025",
                {
                    # -0.10 is > -0.25 (old screen_templates missed it!) but < max(-0.05, 0.10 - 0.15) = -0.05!
                    b1.task.id: _make_report(score=-0.10, origins=40),
                    b2.task.id: _make_report(score=0.05, origins=40),
                },
                True,
                False,
            ),
            (
                "cell_collapse_below_neg050",
                {
                    b1.task.id: _make_report(
                        score=0.05,
                        origins=40,
                        cells=[
                            {"cell": "y@1", "skill": 0.30, "n": 40, "eligible": 40},
                            {"cell": "y@6", "skill": -0.62, "n": 40, "eligible": 40},
                        ],
                    ),
                    b2.task.id: _make_report(score=0.05, origins=40),
                },
                True,
                False,
            ),
            (
                "online_all_nonfinite_cell_hard_blocks",
                {
                    b1.task.id: _make_report(
                        score=0.05,
                        origins=40,
                        cells=[
                            {"cell": "y@1", "skill": 0.20, "n": 40, "eligible": 40},
                            {"cell": "y@6", "skill": None, "n": 0, "eligible": 25},
                        ],
                    ),
                    b2.task.id: _make_report(score=0.05, origins=40),
                },
                True,
                False,
            ),
            (
                "offline_sparse_cell_skipped_and_tiny_n_downgraded_to_warning",
                {
                    b1.task.id: _make_report(
                        score=0.12,
                        origins=40,
                        cells=[
                            {"cell": "y@1", "skill": 0.12, "n": 40, "eligible": 40},
                            {"cell": "y2@6", "skill": None, "n": 0, "eligible": 0},
                        ],
                    ),
                    b2.task.id: _make_report(
                        score=-0.12,
                        origins=3,
                        cells=[{
                            "cell": "y@1",
                            "skill": -0.75,
                            "n": 3,
                            "eligible": 3,
                            "rmse": 1.8,
                            "baseline_rmse": 1.0,
                        }],
                    ),
                },
                False,
                True,
            ),
            (
                "explosive_rmse_hard_blocks_even_on_tiny_n",
                {
                    b1.task.id: _make_report(score=0.12, origins=40),
                    b2.task.id: _make_report(
                        score=-0.02,
                        origins=3,
                        cells=[{
                            "cell": "y@1",
                            "skill": -0.98,
                            "n": 3,
                            "eligible": 3,
                            "rmse": 50.0,
                            "baseline_rmse": 1.0,
                        }],
                    ),
                },
                True,
                False,
            ),
        ]

        for tag, cand_reps, expect_blocking, expect_tiny in cases:
            with self.subTest(case=tag), tempfile.TemporaryDirectory() as tmp:
                tools = _make_tools(Path(tmp), benches=[b1, b2], names=("a",))
                _patch_variant_and_candidate(tools, "a", tag)
                with (
                    patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                    patch.object(tools, "_judge_template", return_value=cand_reps),
                ):
                    chk = tools.check_candidate("a")
                    scr = tools.screen_templates(["a"], scope="full")

                row = scr["variants"][0]
                chk_has_collapse_block = any("局部塌陷硬拦截" in p for p in chk.get("problems") or ())
                scr_has_collapse_block = bool(row.get("collapse_warning"))
                chk_has_tiny_warn = any("极小本地样本" in w for w in chk.get("warnings") or ())
                scr_has_tiny_warn = bool(row.get("tiny_n_collapse_advisory"))

                self.assertEqual(chk_has_collapse_block, expect_blocking, (tag, chk))
                self.assertEqual(scr_has_collapse_block, expect_blocking, (tag, row))
                self.assertEqual(chk_has_collapse_block, scr_has_collapse_block, tag)
                self.assertEqual(chk_has_tiny_warn, expect_tiny, (tag, chk))
                self.assertEqual(scr_has_tiny_warn, expect_tiny, (tag, row))
                self.assertEqual(chk_has_tiny_warn, scr_has_tiny_warn, tag)


class TestV30DelegationContractAndAstChecks(unittest.TestCase):
    def test_stale_role_future_helpers_delegate_to_shared_feature_modules(self) -> None:
        self.assertEqual(MAX_ACTION_FUTURE_SLOTS, sf_mod.MAX_ACTION_FUTURE_SLOTS)
        self.assertEqual(MAX_ACTION_FUTURE_SLOTS, 6)
        self.assertIs(evolver_mod._ROLE_FUTURE_SLOT_CAPS, tf_mod.ROLE_FUTURE_SLOT_CAPS)
        self.assertIs(_role_future_tensor_specs, sf_mod.role_future_tensor_specs)
        self.assertIs(_role_future_tensor_3d, sf_mod.role_future_tensor_3d)
        self.assertIs(_role_future_series, sf_mod.role_future_series)

        vals = np.zeros((6, 3), dtype=np.float64)
        fut = np.zeros((6, 2, 2), dtype=np.float64)
        fut[:, :, 0] = 2.0
        fut[:, :, 1] = -2.0
        fb = {"action": [(0, 1, 0.0, 1.0), (1, 2, 0.0, 1.0)], "environment": [], "state": [], "other": []}
        vec = _role_future_vector(vals, 0, 1, fut, fb, action_slots=2)
        self.assertEqual(vec.shape, (15,))
        self.assertTrue(np.allclose(vec[0:3], 2.0))
        self.assertTrue(np.allclose(vec[3:6], -2.0))

    def test_classify_artifact_contract_rejects_unenforced_blend_weight_curve_spoof(self) -> None:
        spoof_art = {
            "name": "legacy_seq_with_curve",
            "trainer": "dlinear_revin",
            "metrics": {"blend_weight_curve": [{"w": 0.1, "gain": 0.002}]},
        }
        self.assertEqual(_classify_artifact_contract(spoof_art), "legacy")

        explicit_false = {
            "name": "unenforced_with_curve",
            "action_policy_enforced": False,
            "metrics": {"blend_weight_curve": [{"w": 0.2}]},
        }
        self.assertEqual(_classify_artifact_contract(explicit_false), "legacy")

        enforced_cfg = {
            "name": "enforced_v30",
            "config": {"action_policy_enforced": True},
        }
        self.assertEqual(_classify_artifact_contract(enforced_cfg), "current")

        v30_label = {"name": "v30_art", "contract_version": "v30_action_policy"}
        self.assertEqual(_classify_artifact_contract(v30_label), "current")

    def test_unused_acquired_packages_uses_ast_imports_not_regex_on_names_or_notes(self) -> None:
        acq_snap = {
            "packages": [
                {"name": "alpha_lib", "version": "1.2.3"},
                {"name": "beta-tool", "version": "0.9.0"},
                {"name": "gamma_pkg", "version": "2.0.0"},
            ],
            "models": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")

            # Artifact 1: mentions alpha_lib & beta-tool in name/note/trainer path, yet source only imports numpy!
            w1 = root / "w1.npz"
            np.savez(w1, scale=np.array(1.0))
            tr1 = root / "train_alpha_lib_beta_tool.py"
            tr1.write_text(
                "# tried alpha_lib and beta_tool, fell back to numpy\nimport numpy as np\n",
                encoding="utf-8",
            )
            md1 = root / "model_def1.py"
            md1.write_text("import numpy as np\ndef predict(w, a, m, s): return {}\n", encoding="utf-8")
            m1 = art_store.save(
                name="alpha_lib_experiment",
                kind="custom_sandbox",
                trainer="custom:train_alpha_lib_beta_tool.py",
                weights=w1,
                weights_filename="weights.npz",
                trainer_source=tr1,
                model_def=md1,
                optimization_note="tested without alpha_lib and beta_tool",
                train_tasks=["t1"],
                max_stage="calibration_fit_prefix",
            )
            view_no_import = {"model_artifacts": [m1], "rounds": []}
            unused1 = _unused_acquired_packages_for_sandbox_py(
                view_no_import, acq_snap, artifact_store=art_store
            )
            self.assertEqual(unused1, ["alpha_lib==1.2.3", "beta-tool==0.9.0", "gamma_pkg==2.0.0"])

            # Artifact 2: AST imports alpha_lib in trainer_source.py and beta_tool in model_def.py
            tr2 = root / "train_generic.py"
            tr2.write_text("import alpha_lib\nimport numpy as np\n", encoding="utf-8")
            md2 = root / "model_def2.py"
            md2.write_text(
                "from beta_tool.core import Model\ndef predict(w, a, m, s): return {}\n",
                encoding="utf-8",
            )
            m2 = art_store.save(
                name="generic_model_v2",
                kind="custom_sandbox",
                trainer="custom:train_generic.py",
                weights=w1,
                weights_filename="weights.npz",
                trainer_source=tr2,
                model_def=md2,
                train_tasks=["t1"],
                max_stage="calibration_fit_prefix",
            )
            view_ast = {"model_artifacts": [m1, m2], "rounds": []}
            unused2 = _unused_acquired_packages_for_sandbox_py(
                view_ast, acq_snap, artifact_store=art_store
            )
            self.assertEqual(unused2, ["gamma_pkg==2.0.0"])

            # Safe fallback when source files are unavailable: trusts structured acquired_packages, ignores prose!
            view_fallback = {
                "model_artifacts": [
                    {
                        "name": "alpha_lib_prose_only",
                        "trainer": "custom:train_alpha_lib.py",
                        "inference_track": "sandbox_py",
                        "model_def_file": "model_def.py",
                        "optimization_note": "mentioned alpha_lib in prose",
                        "acquired_packages": ["gamma_pkg==2.0.0"],
                        "artifact_digest": "f" * 64,
                    }
                ],
                "rounds": [],
            }
            unused_fb = _unused_acquired_packages_for_sandbox_py(view_fallback, acq_snap)
            self.assertEqual(unused_fb, ["alpha_lib==1.2.3", "beta-tool==0.9.0"])

    def test_channel_independent_none_sync_with_auto_multi_and_dedup(self) -> None:
        fs_none = _canonical_standalone_feature_schema(None, control_blind=False)
        fs_true = _canonical_standalone_feature_schema({"channel_independent": True}, control_blind=False)
        fs_false = _canonical_standalone_feature_schema({"channel_independent": False}, control_blind=False)
        self.assertIsNone(fs_none["channel_independent"])
        self.assertIs(fs_true["channel_independent"], True)
        self.assertIs(fs_false["channel_independent"], False)
        self.assertNotEqual(fs_none, fs_true)

        bench = _make_multitarget_action_bench()
        seen_calls: list[dict] = []

        class _FakeSeqBroker:
            def __init__(self, store: ArtifactStore) -> None:
                self.store = store
                self.n = 0

            def train_standalone(self, **kwargs):
                self.n += 1
                seen_calls.append({
                    "name": kwargs["name"],
                    "channel_independent": kwargs["feature_schema"].get("channel_independent"),
                    "control_blind": kwargs["config"].get("control_blind"),
                    "dedup_fs": dict(kwargs["feature_schema"]),
                })
                w_path = self.store.root / f"seq_{self.n}.npz"
                w_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(w_path, w=np.array([float(self.n)]))
                man = self.store.save(
                    name=kwargs["name"],
                    kind=kwargs["kind"],
                    trainer=kwargs["trainer"],
                    weights=w_path,
                    weights_filename="weights.npz",
                    feature_schema=kwargs["feature_schema"],
                    config=kwargs["config"],
                    train_tasks=kwargs["train_tasks"],
                    max_stage="calibration_fit_prefix",
                )
                return {"artifact_digest": man["digest"], "manifest": man, "backend": "cpu"}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                enabled_models=("patchtst_revin",),
                model_max_trains_per_gen=6,
            )
            ctx = ModelToolsContext(
                cfg,
                run_id="evo:v30_ci_sync",
                generation=1,
                artifacts=store,
                broker=_FakeSeqBroker(store),  # type: ignore[arg-type]
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)
            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.15}):
                # Omitted channel_independent on multi-target + known-future -> auto_multi (False) & control_blind=False
                r_auto = tools.train_standalone_model(
                    "seq_auto", "sequence_forecaster", "patchtst_revin", config={"seed": 7}
                )
                # Explicit channel_independent=True -> MUST NOT dedup-collide with auto_multi & sets control_blind=True!
                r_ci = tools.train_standalone_model(
                    "seq_ci_true",
                    "sequence_forecaster",
                    "patchtst_revin",
                    feature_schema={"channel_independent": True},
                    config={"seed": 7},
                )
                # Explicit channel_independent=False -> coalesces cleanly with auto_multi!
                r_multi = tools.train_standalone_model(
                    "seq_explicit_multi",
                    "sequence_forecaster",
                    "patchtst_revin",
                    feature_schema={"channel_independent": False},
                    config={"seed": 7},
                )

            self.assertEqual(len(seen_calls), 2)
            self.assertIs(seen_calls[0]["channel_independent"], False)
            self.assertIs(seen_calls[0]["control_blind"], False)
            self.assertIs(seen_calls[1]["channel_independent"], True)
            self.assertIs(seen_calls[1]["control_blind"], True)
            self.assertNotEqual(r_auto["artifact_digest"], r_ci["artifact_digest"])
            self.assertEqual(r_auto["artifact_digest"], r_multi["artifact_digest"])


class TestV30RuntimeProjectionAndMultiSiteFastBenches(unittest.TestCase):
    def test_project_hidden_runtime_separates_warmup_from_steady_per_origin_cost(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v30.modeb_warmup@1", dataset="ds_w"), frame=synthetic_frame(days=60, seed=9)
        )
        n_hidden = int(bench.stage("model_selection").size)
        n_local = 10
        # 1st-step Mode B warmup = 22.9s, steady cost = 10ms/origin -> total local = fit(2.0) + 23.0 = 25.0s
        # Old naive scaling: 2.0 + 2.3 * n_hidden >> 180s (false hard block!).
        # V30 warmup separation: 2.0 + 22.9 + 0.01 * n_hidden (~26-30s) -> clean pass!
        rep_warmup = _make_report(
            score=0.25,
            origins=n_local,
            seconds=25.0,
            fit_seconds=2.0,
            median_ms_per_origin=10.0,
        )
        proj = _project_hidden_runtime(
            {bench.task.id: rep_warmup}, [bench], limits=Limits(total_seconds=180.0), mode_b=True
        )
        self.assertEqual(proj["blockers"], [], proj)
        self.assertEqual(proj["warnings"], [], proj)
        expected = 2.0 + (23.0 - 0.01 * n_local) + 0.01 * n_hidden
        self.assertAlmostEqual(proj["worst_projected_hidden_seconds"], round(expected, 1), places=1)
        self.assertAlmostEqual(proj["tasks"][bench.task.id]["warmup_seconds"], 22.9, places=2)

        # Truly slow steady per-origin cost (800ms/origin) STILL hard-blocks!
        rep_slow = _make_report(
            score=0.25,
            origins=20,
            seconds=20.0,
            fit_seconds=4.0,
            median_ms_per_origin=800.0,
        )
        proj_slow = _project_hidden_runtime(
            {bench.task.id: rep_slow}, [bench], limits=Limits(total_seconds=60.0), mode_b=False
        )
        self.assertTrue(proj_slow["blockers"], proj_slow)

    def test_fast_benches_selects_up_to_three_diverse_reliable_sites_on_single_dataset_suite(self) -> None:
        sites = [
            _stub_site_bench("suite.multi@1:S_BEST", local_origins=134, has_pre=True),
            _stub_site_bench("suite.multi@1:S_MID_HI", local_origins=139, has_pre=True),
            _stub_site_bench("suite.multi@1:S_MID_LO", local_origins=60, has_pre=True),
            _stub_site_bench("suite.multi@1:S_WORST", local_origins=55, has_pre=True),
            _stub_site_bench("suite.multi@1:S_TINY_A", local_origins=3, has_pre=False),
            _stub_site_bench("suite.multi@1:S_TINY_B", local_origins=2, has_pre=False),
            _stub_site_bench("suite.multi@1:S_EMPTY_A", local_origins=0, has_pre=False),
            _stub_site_bench("suite.multi@1:S_EMPTY_B", local_origins=0, has_pre=False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(
                Path(tmp),
                benches=sites,  # type: ignore[arg-type]
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                agent_local_baseline={s.task.id: 0.15 for s in sites},
            )
            tools._incumbent_smoke = {
                "suite.multi@1:S_BEST": {"score": 0.22, "origins": 134, "probes": {"probe_pass_rate": 1.0}},
                "suite.multi@1:S_MID_HI": {"score": 0.12, "origins": 139, "probes": {"probe_pass_rate": 1.0}},
                "suite.multi@1:S_MID_LO": {"score": 0.08, "origins": 60, "probes": {"probe_pass_rate": 1.0}},
                "suite.multi@1:S_WORST": {"score": 0.03, "origins": 55, "probes": {"probe_pass_rate": 0.67}},
                "suite.multi@1:S_TINY_A": {"score": -0.20, "origins": 3, "probes": {"probe_pass_rate": 0.0}},
                "suite.multi@1:S_TINY_B": {"score": -0.10, "origins": 2, "probes": {"probe_pass_rate": 0.33}},
                "suite.multi@1:S_EMPTY_A": {"score": -1.0, "origins": 0, "probes": {"probe_pass_rate": 0.0}},
                "suite.multi@1:S_EMPTY_B": {"score": -1.0, "origins": 0, "probes": {"probe_pass_rate": 0.0}},
            }

            def _fake_pre(b: SimpleNamespace):
                return (("pre",), SimpleNamespace(size=20)) if b.has_pre_stage else None

            with patch("ecogym.evolution.evolver.calibration_pre_stage", side_effect=_fake_pre):
                picked = tools._fast_benches()

            picked_ids = [b.task.id for b in picked]
            self.assertEqual(len(picked_ids), 3)
            for b in picked:
                self.assertGreaterEqual(b.local_origins, FAST_REP_MIN_ORIGINS)
                self.assertTrue(b.has_pre_stage)
            # Spans worst (0.03), median (0.12), and best (0.22); never includes tiny/empty sites!
            self.assertIn("suite.multi@1:S_WORST", picked_ids)
            self.assertIn("suite.multi@1:S_BEST", picked_ids)
            self.assertTrue(
                "suite.multi@1:S_MID_HI" in picked_ids or "suite.multi@1:S_MID_LO" in picked_ids,
                picked_ids,
            )
            self.assertFalse(
                set(picked_ids)
                & {
                    "suite.multi@1:S_TINY_A",
                    "suite.multi@1:S_TINY_B",
                    "suite.multi@1:S_EMPTY_A",
                    "suite.multi@1:S_EMPTY_B",
                }
            )


class TestV30BriefDocsSnippetAndScopedModeBNotes(unittest.TestCase):
    def test_brief_documents_v30_mode_b_apis_and_removes_stale_4_slot_text(self) -> None:
        bench = _make_multitarget_action_bench()
        suite = SuiteSpec(id="v30.suite@1", title="V30", train=(bench.task.id,), holdout=(), gates=SuiteGates())
        for pre_on in (True, False):
            with self.subTest(pretrained_on=pre_on), tempfile.TemporaryDirectory() as tmp:
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=pre_on,
                        model_training_enabled=True,
                        model_acquire_enabled=not pre_on,
                    ),
                    run_id="evo:v30_brief",
                    generation=2,
                    artifacts=ArtifactStore(Path(tmp) / "arts"),
                )
                md = brief(
                    generation=2,
                    suite=suite,
                    tasks=(bench.task,),
                    benches={bench.task.id: bench},
                    names=("a",),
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
                )
                self.assertNotIn("最多 4 路独立动作槽位", md)
                self.assertIn("6 路", md)
                self.assertIn("8 路", md)
                self.assertIn("predict_artifact_batch", md)
                self.assertIn('mode="prefix_oof"', md)
                self.assertIn("ecotk.models.select_skill_blend_weights", md)
                self.assertIn("ecotk.models.calibrate_artifact_residuals", md)

    def test_train_prefix_schema_embeds_library_agnostic_valid_sandbox_py_snippet(self) -> None:
        bench = _make_multitarget_action_bench()
        preview = _build_train_prefix_schema_preview([bench])
        snippet = preview.get("sandbox_py_contract_snippet")
        self.assertIsInstance(snippet, str)
        assert isinstance(snippet, str)
        # Outer snippet parses cleanly as valid Python
        tree = ast.parse(snippet)
        # Extract embedded MODEL_DEF_SRC constant and parse it too!
        model_def_src = ""
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "MODEL_DEF_SRC" for t in node.targets)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                model_def_src = node.value.value
                break
        self.assertTrue(model_def_src, "expected MODEL_DEF_SRC in sandbox_py_contract_snippet")
        md_tree = ast.parse(model_def_src)
        md_fns = {n.name for n in md_tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("predict", md_fns)
        self.assertIn("predict_batch", md_fns)
        self.assertIn("ecogym.prefix-data/2", snippet)
        self.assertIn("model_def.py", snippet)
        # Strictly library- and domain-agnostic!
        low = snippet.lower()
        forbidden_toks = (
            "neuralforecast",
            "pygam",
            "statsforecast",
            "chronos",
            "timesfm",
            "neon_",
            "greenhouse",
            "chlorophyll",
        )
        for forbidden_tok in forbidden_toks:
            self.assertNotIn(forbidden_tok, low)

    def test_scoped_mode_b_falsification_notes_prevent_global_gpu_blacklist(self) -> None:
        # 1. Pure experience.py scoping semantics
        sc_unenf = ModeBFailureScope(
            trainer="dlinear_revin", feature_schema_version="seq_v1", action_policy_enforced=False
        )
        sc_v30_enf = ModeBFailureScope(
            trainer="dlinear_revin", feature_schema_version="seq_v2", action_policy_enforced=True
        )
        sc_other_tr = ModeBFailureScope(
            trainer="timexer_revin", feature_schema_version="seq_v2", action_policy_enforced=True
        )
        sc_blanket = ModeBFailureScope(
            trainer="unspecified", feature_schema_version="unspecified", action_policy_enforced=None
        )
        self.assertFalse(mode_b_falsification_applies(sc_unenf, sc_v30_enf))
        self.assertFalse(mode_b_falsification_applies(sc_v30_enf, sc_other_tr))
        self.assertFalse(mode_b_falsification_applies(sc_blanket, sc_v30_enf))
        self.assertTrue(mode_b_falsification_applies(sc_v30_enf, sc_v30_enf))

        # 2. scope_mode_b_note annotates Mode B negative notes & leaves non-Mode-B notes untouched
        art = {
            "name": "dlinear_v1",
            "trainer": "dlinear_revin",
            "feature_schema": {"sequence_feature_version": 1},
            "action_policy_enforced": False,
        }
        scoped = scope_mode_b_note(
            "dlinear_revin GPU neural training failed; skip Mode B",
            kind="dead_end",
            model_artifacts=[art],
        )
        self.assertTrue(scoped["scoped"])
        self.assertEqual(scoped["mode_b_scope"]["trainer"], "dlinear_revin")
        self.assertEqual(scoped["mode_b_scope"]["feature_schema_version"], "seq_v1")
        self.assertIs(scoped["mode_b_scope"]["action_policy_enforced"], False)
        self.assertIn("[mode_b_scope:", scoped["text"])

        plain = scope_mode_b_note("observed lag-1 autocorrelation drift", kind="finding")
        self.assertFalse(plain["scoped"])
        self.assertIsNone(plain["mode_b_scope"])
        self.assertEqual(plain["text"], "observed lag-1 autocorrelation drift")

        # 3. EvolverTools.note() records structured mode_b_scope; dead_end_warnings respects scope!
        bench = _make_multitarget_action_bench()
        events: list[tuple[str, dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            pb_dead_ends = [
                {
                    "mechanism_id": "standalone_model_artifact",
                    "mechanism_tags": ["standalone_model_artifact", "deep_ts"],
                    "title": "独立序列制品",
                    "category": "dead_end",
                    "condition": "单次旧配置负增益",
                    "scoped_mode_b_only": True,
                    "mode_b_scopes": [sc_unenf.to_dict()],
                }
            ]
            mode_b_ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                generation=2,
            )
            tools = _make_tools(
                Path(tmp),
                benches=[bench],
                playbook_dead_ends=pb_dead_ends,
                model_context=mode_b_ctx,
                events=events,
            )
            note_res = tools.note(
                "dead_end",
                "dlinear_revin GPU sequence artifact regressed",
                trainer="dlinear_revin",
                feature_schema_version="seq_v1",
                action_policy_enforced=False,
            )
            self.assertEqual(note_res["mode_b_scope"]["trainer"], "dlinear_revin")
            self.assertEqual(events[-1][0], "evolver_note")
            self.assertEqual(events[-1][1]["mode_b_scope"]["action_policy_enforced"], False)
            self.assertIn("[mode_b_scope:", events[-1][1]["text"])

            # Switching to a different trainer (timexer_revin) or enforced v30 config is NOT warned/blacklisted!
            (tools.work / "candidates" / "a" / "template" / "model_tools.json").write_text(
                json.dumps({
                    "schema": "ecogym.model-tools/1",
                    "trainers": [{"alias": "seq_a", "model_id": "timexer_revin"}],
                }),
                encoding="utf-8",
            )
            prop_mb = (
                "---\n"
                "mechanism_tags: [standalone_model_artifact, deep_ts]\n"
                "falsification: 'if timexer_revin regresses on uq then drop'\n"
                "---\n"
                "Use timexer_revin.\n"
            )
            warns_diff = tools.dead_end_warnings(
                "a",
                mine={"import ecogym_models", "ecogym_models.predict_artifact(d, h)"},
                proposal=prop_mb,
            )
            self.assertEqual(warns_diff, [])

            # Matching EXACT enforced scope DOES emit a scoped warning!
            tools.playbook_dead_ends = [
                {
                    "mechanism_id": "standalone_model_artifact",
                    "mechanism_tags": ["standalone_model_artifact"],
                    "title": "独立序列制品",
                    "category": "dead_end",
                    "condition": "同配置重复失败",
                    "scoped_mode_b_only": True,
                    "mode_b_scopes": [
                        {
                            "trainer": "timexer_revin",
                            "feature_schema_version": "v30",
                            "action_policy_enforced": True,
                        }
                    ],
                }
            ]
            warns_same = tools.dead_end_warnings(
                "a",
                mine={"import ecogym_models", "ecogym_models.predict_artifact(d, h)"},
                proposal=prop_mb,
            )
            self.assertTrue(warns_same)
            self.assertIn("trainer=timexer_revin", warns_same[0])

        # 4. build_experience_artifacts renders scoped Mode B artifact table cleanly
        view_art = {
            "seed": {"digest": "s" * 64, "name": "seed"},
            "incumbent": "s" * 64,
            "rounds": [],
            "screens": [],
            "model_artifacts": [
                {
                    "generation": 1,
                    "name": "bad_seq_v1",
                    "kind": "sequence_forecaster",
                    "trainer": "dlinear_revin",
                    "artifact_digest": "1" * 64,
                    "feature_schema": {"sequence_feature_version": 1},
                    "action_policy_enforced": False,
                    "metrics": {"calibration_uq_mean": -0.08},
                }
            ],
        }
        exp_out = build_experience_artifacts(view_art)
        self.assertIn("enforced=false", exp_out["trial_journal_md"])
        self.assertIn("action_policy_enforced", exp_out["trial_journal_md"])
        sc_ext = extract_mode_b_failure_scope(view_art["model_artifacts"][0])
        self.assertEqual(sc_ext.scope_key(), ("dlinear_revin", "seq_v1", False))

    def test_core_purity_zero_domain_site_or_third_party_library_hardcoding(self) -> None:
        forbidden = re.compile(r"neon_|chlorophyll|greenhouse|neuralforecast|pygam", re.I)
        for mod in (evolver_mod, experience_mod):
            src = Path(mod.__file__).read_text(encoding="utf-8")
            m = forbidden.search(src)
            self.assertIsNone(
                m,
                f"forbidden token {m.group(0)!r} found in {mod.__file__}" if m is not None else "",
            )


if __name__ == "__main__":
    unittest.main()
