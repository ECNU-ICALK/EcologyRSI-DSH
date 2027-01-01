"""V46 WS-3 regression tests for Evolver fixes RC-6, RC-7, RC-8, RC-9, and RC-11b.

Covers:
1. RC-6: Non-destructive recursive file overlay in ``_stage_variant_modules`` (preserving inherited
   ``module.toml`` & ``contract_test.py`` on partial ``impl.py`` overlays) + explicit ``module_load_errors``
   surfacing in ``screen_templates`` / ``_screen_result`` / variant ``problem`` diagnostics.
2. RC-7: Domain- and library-agnostic ``short_panel_advisory`` clarifying built-in low-context tabular
   trainers come before custom scripts + concise ``evidence/model_artifacts.md`` zero-artifact nudge for
   ``mode_b=True, generation>=2, artifacts==0`` without bloating ``brief()`` past 10,000 chars.
3. RC-8: Steering ``train_standalone_model`` probe guardrail & schema toward ``action_policy`` and
   ``config={'auto_action_monotonicity': True}`` first (with strictly causal affine-invariant prefix
   estimation for tabular trainers), clearly warning against ``control_blind=True`` misuse while
   preserving full ``control_blind=True`` functionality for decoupled ``f_obs + g_ctrl`` hybrids.
4. RC-9: Stale ``base: seed`` anti-spoofing + incumbent near-clone & tightened same-run rejected-twin
   prechecks, preserving all legitimate exemptions (``non_template_changed``, ``_verified_pareto_modularize``,
   ``_verified_runtime_speedup``, genuine probe/diagnostic repair, affine shift) and keeping raw
   line-overlap blocking retired.
5. RC-11b: Bounded Mode B host GPU tool-time deadline allowance (``min(gpu_s, 0.35 * base_budget, 900.0)``)
   tracked separately from ``EVOLVER_STALL_COMPENSATION_MAX_SECONDS = 600.0`` and Gateway stall caps.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.gateway import Gateway, GatewayTimeouts
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evolution.evolver import (
    BASE_SEED_SPOOF_MIN_CODE_DICE,
    INCUMBENT_NEAR_CLONE_ERR_CORR,
    INCUMBENT_NEAR_CLONE_MAX_RMS_DIST,
    MODE_B_GPU_TOOL_EXTENSION_BUDGET_SHARE,
    MODE_B_GPU_TOOL_EXTENSION_MAX_SECONDS,
    REJECTED_NEAR_TWIN_ERR_CORR,
    REJECTED_NEAR_TWIN_MAX_RMS_DIST,
    EvolverTools,
    ToolError,
    _augment_model_artifacts_md,
    _build_train_prefix_schema_preview,
    _estimate_prefix_action_policy,
    brief,
    calibration_fit_prefix_data,
    dead_ends,
    smoke_cache_key,
)
from ecogym.evolution.loop import EVOLVER_STALL_COMPENSATION_MAX_SECONDS
from ecogym.harness import Harness
from ecogym.harness import resolve as resolve_harness
from ecogym.harness.modules import materialize_modules_package_isolated
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_harness(root: Path, *, name: str = "h", predictor_src: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    pred = predictor_src or (
        "class Predictor:\n"
        "    def __init__(self, spec): self.spec = spec\n"
        "    def fit(self, history, spec=None): return self\n"
        "    def forecast(self, history, future=None, spec=None):\n"
        "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
    )
    (root / "template" / "predictor.py").write_text(pred, encoding="utf-8")
    (root / "instructions.md").write_text("Follow protocol.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Lessons\n- baseline note\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name} summary"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return root


def _write_valid_module(
    harness_root: Path,
    mod_id: str,
    *,
    scope: str = "predictor",
    impl_body: str | None = None,
    test_body: str | None = None,
) -> Path:
    mod_dir = harness_root / "modules" / mod_id
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "module.toml").write_text(
        f'schema = "ecogym.module/1"\n'
        f'id = "{mod_id}"\n'
        f"version = 1\n"
        f'kind = "transform"\n'
        f'scope = "{scope}"\n'
        f'summary = "Deterministic helper {mod_id}"\n'
        f'entrypoint = "impl:run"\n'
        f"timeout_ms = 2000\n"
        f'requires = ["numpy"]\n\n'
        f"[contract]\n"
        f'inputs = "series"\n'
        f'outputs = "transformed"\n'
        f"deterministic = true\n"
        f"causal = true\n"
        f"domain_agnostic = true\n\n"
        f"[attribution]\n"
        f'root_cause_class = "structural_representation"\n'
        f'mechanism = "Reusable causal helper"\n'
        f'generalization_scope = "All time-series tasks"\n'
        f'why_not_patch = "Shared pure-CPU module"\n'
        f'evidence_refs = ["evidence/overview.md"]\n',
        encoding="utf-8",
    )
    (mod_dir / "impl.py").write_text(
        impl_body or "def run(x):\n    return float(x) + 1.0\n",
        encoding="utf-8",
    )
    (mod_dir / "contract_test.py").write_text(
        test_body or "from impl import run\nassert run(1.0) == 2.0\n",
        encoding="utf-8",
    )
    return mod_dir


def _make_eval(
    *,
    observed: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    horizons: tuple[int, ...] = (1, 2),
    targets: tuple[str, ...] = ("y",),
) -> Evaluation:
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    if obs.ndim == 3:
        obs = obs.reshape(obs.shape[0], -1).T
        pred = pred.reshape(pred.shape[0], -1).T
        base = base.reshape(base.shape[0], -1).T
    n_cells, n_obs = obs.shape
    cells = tuple(Cell(target=t, horizon=h) for t in targets for h in horizons)
    fake_origins = SimpleNamespace(
        size=n_obs,
        rows=np.arange(n_obs, dtype=np.int64),
        time=np.arange(n_obs, dtype=np.int64),
        stage=LOCAL_STAGE,
        target_names=targets,
    )
    stage = StageData(
        name=LOCAL_STAGE,
        origins=fake_origins,  # type: ignore[arg-type]
        cells=cells,
        observed=obs,
        baseline=base,
        blocks=np.arange(n_obs, dtype=np.int64) // 5,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.full(n_cells, 1.0 / n_cells, dtype=np.float64),
    )
    return Evaluation(
        genome=Genome(solver="test"),
        stage=stage,
        predicted=pred,
        clipped=np.zeros(n_cells, dtype=np.int64),
        raw_predicted=pred.copy(),
    )


def _ok_report(
    score: float,
    *,
    forecast_digest: str = "fd_0",
    seconds: float = 2.0,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    module_load_errors: list[str] | None = None,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "seconds": float(seconds),
        "fit_seconds": 0.2,
        "errors": [],
        "stderr": "",
        "cells": [],
        "forecast_digest": forecast_digest,
    }
    if probes is not None:
        rep["probes"] = probes
    if diagnostics is not None:
        rep["diagnostics"] = diagnostics
    if module_load_errors is not None:
        rep["module_load_errors"] = list(module_load_errors)
    return rep


def _make_coupled_action_bench(
    *,
    task_id: str = "syn.act@1",
    n_steps: int = 240,
    seed: int = 17,
    y_scale: float = 1.0,
    y_offset: float = 0.0,
    u_scale: float = 1.0,
    u_offset: float = 0.0,
) -> Bench:
    rng = np.random.default_rng(seed)
    times = np.arange(10_000, 10_000 + n_steps, dtype=np.int64)
    u_pos = u_scale * rng.normal(0.0, 1.0, size=n_steps) + u_offset
    u_neut = u_scale * rng.normal(0.0, 1.0, size=n_steps) + u_offset
    y_raw = np.zeros(n_steps, dtype=np.float64)
    for i in range(1, n_steps):
        y_raw[i] = 0.65 * y_raw[i - 1] + 2.5 * (u_pos[i] - u_offset) / u_scale + rng.normal(0.0, 0.2)
    y = y_scale * y_raw + y_offset
    specs = {
        "y": ColumnSpec("y", "target", "u"),
        "u_pos": ColumnSpec("u_pos", "action", "u"),
        "u_neut": ColumnSpec("u_neut", "action", "u"),
    }
    frame = Frame.build("syn_act", "1h", [("A", times, {"y": y, "u_pos": u_pos, "u_neut": u_neut})], specs)
    task = TaskSpec(
        id=task_id,
        title="synthetic coupled action",
        dataset="syn_act",
        episodes=("A",),
        targets=(Target("y", 1.0, lo=None, hi=None),),
        horizons=(1, 2),
        history_steps=24,
        history_scope="partition",
        exogenous_roles=("action",),
        known_future_roles=("action",),
        fill_age={"action": 6},
        min_coverage=0.2,
        block_steps=12,
        season_steps=24,
        periods=(24,),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            embargo=4,
            min_fit_origins=8,
            min_fit_blocks=3,
            min_uq_rows=8,
            min_uq_blocks=2,
        ),
        gates=GateSpec(resamples=100),
        probes=(
            {
                "name": "u_pos_raises_y",
                "column": "u_pos",
                "target": "y",
                "delta": 1.0,
                "expected_sign": 1,
                "min_compliance": 0.8,
            },
        ),
    )
    return Bench(task, frame, optimization=["A"])


# ---------------------------------------------------------------------------
# RC-6: Non-destructive _stage_variant_modules + module_load_errors surfacing
# ---------------------------------------------------------------------------


class TestV46RC6VariantModulesOverlayAndLoadErrors(unittest.TestCase):
    """RC-6: Partial variant module overlays must merge file-by-file and surface module_load_errors."""

    def test_stage_variant_modules_non_destructive_partial_overlay_preserves_toml_and_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_root = _write_minimal_harness(root / "inc")
            _write_valid_module(
                inc_root,
                "causal_phase",
                impl_body="def run(x):\n    return float(x) + 1.0\n",
                test_body="from impl import run\nassert run(2.0) == 3.0\n",
            )
            _write_valid_module(inc_root, "inc_only")
            incumbent = Harness.load(inc_root)

            ev_root = root / "ev"
            var_dir = ev_root / "work" / "variants" / "v_partial"
            var_dir.mkdir(parents=True, exist_ok=True)
            (var_dir / "predictor.py").write_text(
                "from harness_modules.causal_phase import v2_helper\n"
                "class Predictor:\n"
                "    def fit(self, history, spec): pass\n"
                "    def forecast(self, history, future, spec): return {}\n",
                encoding="utf-8",
            )
            # Partial overlay: ONLY impl.py (no module.toml, no contract_test.py!)
            partial_mod = var_dir / "modules" / "causal_phase"
            partial_mod.mkdir(parents=True, exist_ok=True)
            (partial_mod / "impl.py").write_text(
                "def run(x):\n    return float(x) + 1.0\n\ndef v2_helper(x):\n    return float(x) * 3.0\n",
                encoding="utf-8",
            )
            # Plus a brand-new complete module alongside the partial overlay
            _write_valid_module(var_dir, "brand_new")

            bench = synthetic_bench()
            tools = EvolverTools(
                root=ev_root,
                incumbent=incumbent,
                names=("a",),
                tag="g5",
                smoke=bench,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300.0,
                usage=dict,
                event=lambda *_: None,
                generation=5,
            )

            stage_folder = root / "staged"
            stage_tpl = stage_folder / "template"
            stage_tpl.mkdir(parents=True)
            tools._stage_variant_modules(var_dir, var_dir, stage_tpl, stage_folder)

            # Inherited module.toml & contract_test.py MUST survive while impl.py gets overlaid!
            self.assertTrue((stage_folder / "modules" / "causal_phase" / "module.toml").is_file())
            self.assertTrue((stage_folder / "modules" / "causal_phase" / "contract_test.py").is_file())
            self.assertIn("v2_helper", (stage_folder / "modules" / "causal_phase" / "impl.py").read_text("utf-8"))
            # Unrelated inherited sibling module & brand-new variant module both survive
            self.assertTrue((stage_folder / "modules" / "inc_only" / "module.toml").is_file())
            self.assertTrue((stage_folder / "modules" / "brand_new" / "module.toml").is_file())

            # Fault-isolated materialization succeeds cleanly with ZERO module_load_errors!
            pkg_dir, mod_errs = materialize_modules_package_isolated(
                stage_folder, root / "pkg" / "harness_modules"
            )
            self.assertIsNotNone(pkg_dir)
            self.assertEqual(mod_errs, [])
            assert pkg_dir is not None
            self.assertIn("v2_helper", (pkg_dir / "causal_phase" / "__init__.py").read_text("utf-8"))

    def test_screen_templates_partial_overlay_passes_and_broken_module_surfaces_load_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc_root = _write_minimal_harness(root / "inc")
            _write_valid_module(inc_root, "causal_phase")
            incumbent = Harness.load(inc_root)

            ev_root = root / "ev"
            work = ev_root / "work"
            # (a) Valid partial overlay: overrides ONLY impl.py with new exported helper
            v_ok = work / "variants" / "v_ok_partial"
            v_ok.mkdir(parents=True, exist_ok=True)
            (v_ok / "predictor.py").write_text(
                "from harness_modules.causal_phase import v2_helper\n"
                "class Predictor:\n"
                "    def fit(self, history, spec): pass\n"
                "    def forecast(self, history, future, spec): return {}\n",
                encoding="utf-8",
            )
            (v_ok / "modules" / "causal_phase").mkdir(parents=True, exist_ok=True)
            (v_ok / "modules" / "causal_phase" / "impl.py").write_text(
                "def run(x):\n    return float(x) + 1.0\n\ndef v2_helper(x):\n    return float(x) * 2.0\n",
                encoding="utf-8",
            )

            # (b) Genuinely broken brand-new module dir (missing module.toml, NOT in incumbent)
            v_bad = work / "variants" / "v_bad_mod"
            v_bad.mkdir(parents=True, exist_ok=True)
            (v_bad / "predictor.py").write_text(
                "from harness_modules.orphan_bad import run\n"
                "class Predictor:\n"
                "    def fit(self, history, spec): pass\n"
                "    def forecast(self, history, future, spec): return {}\n",
                encoding="utf-8",
            )
            (v_bad / "modules" / "orphan_bad").mkdir(parents=True, exist_ok=True)
            (v_bad / "modules" / "orphan_bad" / "impl.py").write_text("def run(x): return x\n", encoding="utf-8")

            tools = EvolverTools(
                root=ev_root,
                incumbent=incumbent,
                names=("a",),
                tag="g5",
                smoke=bench,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300.0,
                usage=dict,
                event=lambda *_: None,
                generation=5,
            )

            ok_rep = {bench.task.id: _ok_report(0.20, forecast_digest="fd_ok")}
            fail_rep = {
                bench.task.id: {
                    "status": "error",
                    "score": None,
                    "coverage": 0.0,
                    "seconds": 0.3,
                    "errors": ["ModuleNotFoundError: No module named 'harness_modules'"],
                    "stderr": "",
                    "module_load_errors": ["modules/orphan_bad: missing module.toml"],
                }
            }

            def _fake_judge(template, folder, **_kw):
                if "v_bad_mod" in str(folder):
                    return fail_rep
                return ok_rep

            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value={}),
                patch.object(tools, "_judge_template", side_effect=_fake_judge),
            ):
                scr = tools.screen_templates(["v_ok_partial", "v_bad_mod"], scope="full")

            by_name = {v["name"]: v for v in scr["variants"]}
            # Valid partial overlay has ZERO blockers and ZERO module_load_errors!
            self.assertEqual(by_name["v_ok_partial"]["status"], "ok")
            self.assertFalse(by_name["v_ok_partial"].get("check_candidate_blockers"))
            self.assertFalse(by_name["v_ok_partial"].get("module_load_errors"))

            # Broken module explicitly surfaces module_load_errors in both structured field AND problem string!
            self.assertEqual(by_name["v_bad_mod"]["status"], "failed")
            bad_errs = by_name["v_bad_mod"].get("module_load_errors", ())
            self.assertTrue(
                any("orphan_bad" in e and "module.toml" in e for e in bad_errs),
                by_name["v_bad_mod"],
            )
            self.assertIn("module_load_errors", by_name["v_bad_mod"].get("problem", ""))
            self.assertIn("orphan_bad", by_name["v_bad_mod"].get("problem", ""))

            # Runtime _screen_result also surfaces module_load_errors on status="ok" (fault isolation)
            ok_with_err = tools._screen_result(
                "v_iso",
                {
                    bench.task.id: _ok_report(
                        0.20,
                        forecast_digest="fd_iso",
                        module_load_errors=["modules/bad_sib: missing module.toml"],
                    )
                },
                ok_rep,
            )
            self.assertEqual(ok_with_err["status"], "ok")
            self.assertEqual(ok_with_err["module_load_errors"], ["modules/bad_sib: missing module.toml"])


# ---------------------------------------------------------------------------
# RC-7: Mode B GPU starvation fixes (short_panel_advisory + model_artifacts.md)
# ---------------------------------------------------------------------------


class TestV46RC7ModeBGpuStarvationGuidance(unittest.TestCase):
    """RC-7: Clarify short_panel_advisory agnostically and nudge Mode B gen>=2 zero-artifact runs."""

    def test_short_panel_advisory_clarifies_builtin_tabular_first_and_stays_agnostic(self) -> None:
        b1 = synthetic_bench()
        n_rows = len(b1.frame.time)
        short_seg = np.arange(n_rows, dtype=np.int64) // 10
        fake_item = {
            "task_id": b1.task.id,
            "stage": "calibration_fit_prefix",
            "step": "1d",
            "columns": ["y"],
            "future_columns": [],
            "values": np.ones((n_rows, 1), dtype=np.float64),
            "time": np.arange(n_rows, dtype=np.int64),
            "segment_id": short_seg,
            "rows": n_rows,
            "spec": {"columns": [{"name": "y", "role": "target"}], "targets": ["y"], "horizons": [1, 2]},
        }
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=fake_item):
            prev = _build_train_prefix_schema_preview([b1])
        adv = str(prev.get("short_panel_advisory") or "")
        self.assertIn("p90_segment_len", adv)
        self.assertIn("train_standalone_model", adv)
        self.assertIn("action_policy", adv)
        self.assertIn("ecogym_train_sdk", adv)
        self.assertIn("dry_run_custom_trainer", adv)
        self.assertIn("优先于从零编写自定义训练脚本", adv)
        for forbidden_tok in (
            "lightgbm", "catboost", "xgboost", "tabm", "realmlp", "chronos",
            "transformer", "microcosm", "greenhouse", "neon", "aquatics",
            "neuralforecast", "pygam", "gluonts", "darts", "prophet",
        ):
            self.assertNotIn(forbidden_tok, adv.lower(), adv)

    def test_model_artifacts_md_zero_artifact_nudge_and_brief_under_10k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) mode_b=True, training_enabled=True, generation=2, artifacts==0 -> writes nudge!
            ev2 = root / "ev_g2"
            _augment_model_artifacts_md(
                ev2, {"rounds": [], "model_artifacts": []}, mode_b=True, generation=2, training_enabled=True
            )
            md_g2 = (ev2 / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("Mode B 零训练制品提示", md_g2)
            self.assertIn("train_standalone_model", md_g2)
            self.assertIn("action_policy", md_g2)
            self.assertIn("auto_action_monotonicity", md_g2)
            for forbidden_tok in (
                "lightgbm", "catboost", "xgboost", "tabm", "realmlp", "chronos",
                "microcosm", "greenhouse", "neon", "aquatics",
            ):
                self.assertNotIn(forbidden_tok, md_g2.lower(), md_g2)

            # 2) generation=1 -> NO zero-artifact nudge file created when blueprints/artifacts empty
            ev1 = root / "ev_g1"
            _augment_model_artifacts_md(
                ev1, {"rounds": [], "model_artifacts": []}, mode_b=True, generation=1, training_enabled=True
            )
            self.assertFalse((ev1 / "model_artifacts.md").exists())

            # 3) mode_b=False or training_enabled=False -> NO nudge
            ev_ma = root / "ev_ma"
            _augment_model_artifacts_md(
                ev_ma, {"rounds": [], "model_artifacts": []}, mode_b=False, generation=3, training_enabled=True
            )
            self.assertFalse((ev_ma / "model_artifacts.md").exists())

            ev_notr = root / "ev_notr"
            _augment_model_artifacts_md(
                ev_notr, {"rounds": [], "model_artifacts": []}, mode_b=True, generation=3, training_enabled=False
            )
            self.assertFalse((ev_notr / "model_artifacts.md").exists())

            # 4) artifacts >= 1 -> NO zero-artifact nudge
            ev_has = root / "ev_has"
            _augment_model_artifacts_md(
                ev_has,
                {
                    "rounds": [],
                    "model_artifacts": [
                        {
                            "artifact_digest": "a" * 64,
                            "name": "tab_v1",
                            "trainer": "tabm",
                            "generation": 1,
                            "action_policy": {"*": {"u": "positive"}},
                        }
                    ],
                },
                mode_b=True,
                generation=3,
                training_enabled=True,
            )
            md_has = (ev_has / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertNotIn("Mode B 零训练制品提示", md_has)

            # 5) Full Mode B brief() stays strictly <= 10,000 chars
            all_b = [synthetic_bench(frame=synthetic_frame(days=30, seed=10 + i)) for i in range(6)]
            tasks = [b.task for b in all_b]
            benches = {b.task.id: b for b in all_b}
            suite = SuiteSpec(
                id="v46.brief@1",
                title="V46",
                train=tuple(t.id for t in tasks),
                holdout=(),
                gates=SuiteGates(confidence=0.95, min_delta=0.005, task_cap=0.05, require_probes=True),
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                    model_device="cpu",
                ),
                artifacts=ArtifactStore(root / "arts"),
            )
            txt = brief(
                generation=3,
                suite=suite,
                tasks=tasks,
                benches=benches,
                names=("a", "b"),
                repeats=2,
                episode_minutes=20.0,
                episode_tokens=1_000_000,
                model="deepseek-v4-pro",
                incumbent=resolve_harness("seed"),
                limits=Limits(),
                forbidden=(),
                minutes=45.0,
                tokens=2_000_000,
                deadline=clock.now() + 2700.0,
                archived={},
                local_selection="walk_forward/1",
                model_context=ctx,
                has_model_artifacts=True,
                model_artifact_count=0,
                has_acquired_resources=True,
                model_acquire_enabled=True,
                has_modules=True,
            )
            self.assertLessEqual(len(txt), 10_000, f"Mode B brief() bloated to {len(txt)} chars")


# ---------------------------------------------------------------------------
# RC-8: Steer train_standalone_model away from control_blind=True escape hatch
# ---------------------------------------------------------------------------


class TestV46RC8SteerAwayFromControlBlind(unittest.TestCase):
    """RC-8: Prefer action_policy & auto_action_monotonicity; warn on control_blind=True while preserving it."""

    def test_guardrail_message_and_schema_prioritize_action_policy_and_auto_monotonicity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = _make_coupled_action_bench()
            inc = Harness.load(_write_minimal_harness(root / "inc"))
            mctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_device="cpu",
                    model_max_trains_per_gen=4,
                ),
                artifacts=ArtifactStore(root / "arts"),
                train_budget_remaining=4,
            )
            tools = EvolverTools(
                root=root / "ev",
                incumbent=inc,
                names=("a",),
                tag="g2",
                smoke=bench,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=mctx,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )

            # 1) Unconstrained call fails fast and steers to action_policy & auto_action_monotonicity first
            with self.assertRaises(ToolError) as ctx:
                tools.train_standalone_model("unconstrained_m", "tabular_regressor", "lightgbm")
            msg = str(ctx.exception)
            self.assertIn("action_policy", msg)
            self.assertIn("auto_action_monotonicity", msg)
            self.assertIn("control_blind=True", msg)
            self.assertIn("zeroes ALL future action columns", msg)
            self.assertLess(msg.index("action_policy"), msg.index("control_blind=True"))
            self.assertLess(msg.index("auto_action_monotonicity"), msg.index("control_blind=True"))

            # 2) Tool schema highlights action_policy & auto_action_monotonicity and warns on control_blind
            cat_by_name = {t.name: t for t in tools.catalog()}
            tr_schema = cat_by_name["train_standalone_model"].schema["properties"]
            self.assertIn("auto_action_monotonicity", tr_schema["config"]["description"])
            self.assertIn("首选", tr_schema["action_policy"]["description"])
            self.assertIn(
                "切勿将 `control_blind=true` 当作绕过探针门控的捷径",
                tr_schema["control_blind"]["description"],
            )

    def test_auto_action_monotonicity_works_on_tabular_and_sequence_and_control_blind_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = _make_coupled_action_bench()
            inc = Harness.load(_write_minimal_harness(root / "inc"))
            art_store = ArtifactStore(root / "arts")
            mctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_device="cpu",
                    model_max_trains_per_gen=6,
                ),
                artifacts=art_store,
                train_budget_remaining=6,
            )
            seen_calls: list[dict] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    seen_calls.append(dict(kwargs))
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

            mctx.broker = _FakeBroker()  # type: ignore[assignment]
            tools = EvolverTools(
                root=root / "ev",
                incumbent=inc,
                names=("a",),
                tag="g2",
                smoke=bench,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=mctx,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )
            fake_eval = {
                "status": "ok",
                "scope": "fast",
                "mean": 0.28,
                "pre_mean": 0.29,
                "blend_w": 0.4,
                "blend_uq_gain": 0.02,
                "probes": {"pass_rate": 1.0, "passed": True},
                "blend_probe_safe": True,
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=fake_eval):
                # (a) Tabular trainer with auto_action_monotonicity=True infers positive/masked policy
                out_tab = tools.train_standalone_model(
                    "auto_tab_v1",
                    "tabular_regressor",
                    "lightgbm",
                    config={"auto_action_monotonicity": True, "seed": 1},
                )
                self.assertTrue(out_tab["ok"])
                tab_call = seen_calls[-1]
                self.assertFalse(tab_call["config"]["control_blind"])
                self.assertEqual(tab_call["config"]["action_policy"]["y"]["u_pos"], "positive")
                self.assertEqual(tab_call["config"]["action_policy"]["y"]["u_neut"], "masked")

                # (b) Sequence trainer (even channel-independent patchtst_revin) with auto_action_monotonicity=True
                out_seq = tools.train_standalone_model(
                    "auto_seq_v1",
                    "sequence_forecaster",
                    "patchtst_revin",
                    config={"auto_action_monotonicity": True, "seed": 2},
                )
                self.assertTrue(out_seq["ok"])
                seq_call = seen_calls[-1]
                self.assertFalse(seq_call["config"]["control_blind"])
                self.assertTrue(seq_call["config"]["auto_action_monotonicity"])

                # (c) Explicit control_blind=True STILL works cleanly for valid decoupled f_obs + g_ctrl hybrids!
                out_cb = tools.train_standalone_model(
                    "decoupled_obs_v1",
                    "tabular_regressor",
                    "lightgbm",
                    control_blind=True,
                    config={"seed": 3},
                )
                self.assertTrue(out_cb["ok"])
                cb_call = seen_calls[-1]
                self.assertTrue(cb_call["config"]["control_blind"])

    def test_estimate_prefix_action_policy_is_affine_invariant_and_stage_firewalled(self) -> None:
        b_base = _make_coupled_action_bench(seed=17, y_scale=1.0, y_offset=0.0, u_scale=1.0, u_offset=0.0)
        b_scaled = _make_coupled_action_bench(seed=17, y_scale=500.0, y_offset=-1234.0, u_scale=0.02, u_offset=42.0)
        d_base = calibration_fit_prefix_data(b_base)
        d_scaled = calibration_fit_prefix_data(b_scaled)
        pol_base = _estimate_prefix_action_policy([d_base])
        pol_scaled = _estimate_prefix_action_policy([d_scaled])
        self.assertEqual(pol_base, {"y": {"u_pos": "positive", "u_neut": "masked"}})
        self.assertEqual(pol_base, pol_scaled)
        # Non-prefix stage MUST be ignored by leakage firewall
        self.assertEqual(_estimate_prefix_action_policy([{**d_base, "stage": "calibration_uq"}]), {})


# ---------------------------------------------------------------------------
# RC-9: Stale base: seed anti-spoofing + incumbent/rejected near-clone guards
# ---------------------------------------------------------------------------


class TestV46RC9AntiSpoofingAndNearClonePrechecks(unittest.TestCase):
    """RC-9: Block stale base: seed spoofing and near-clonal incumbent/rejected tweaks while keeping exemptions."""

    def _build_env(
        self,
        tmp: str,
        *,
        inc_code: str | None = None,
        dead_ends_list: list[dict] | None = None,
        shared_evals: dict | None = None,
        inc_seed_same: bool = False,
    ):
        root = Path(tmp)
        seed_code = (
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history, spec=None): return self\n"
            "    def forecast(self, history, future=None, spec=None):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )
        rich_inc_code = inc_code or (
            "import numpy as np\n"
            "ALPHA = 32.0\n"
            "SHRINK = 0.88\n"
            "LAMS = (0.5, 1.0, 1.5, 2.5)\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "        self.alpha = ALPHA\n"
            "        self.shrink = SHRINK\n"
            "        self.lams = LAMS\n"
            "        self.weights = {}\n"
            "        self.bias = {}\n"
            "    def _decay_basis(self, arr, lam):\n"
            "        out = np.zeros_like(arr, dtype=float)\n"
            "        for i in range(len(arr)):\n"
            "            out[i] = np.log1p(abs(arr[i]) * lam)\n"
            "        return out\n"
            "    def fit(self, history, spec=None):\n"
            "        for t in self.spec['targets']:\n"
            "            self.weights[t] = self.shrink / (1.0 + self.alpha)\n"
            "            self.bias[t] = 0.0\n"
            "        return self\n"
            "    def forecast(self, history, future=None, spec=None):\n"
            "        return {t: [self.bias.get(t, 0.0) for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )
        seed_h = Harness.load(_write_minimal_harness(root / "seed_h", name="seed", predictor_src=seed_code))
        inc_h = seed_h if inc_seed_same else Harness.load(
            _write_minimal_harness(root / "inc_h", name="g1a", predictor_src=rich_inc_code)
        )
        b1 = synthetic_bench(task=synthetic_task(id="suite.t1", dataset="g1"), frame=synthetic_frame(days=45, seed=1))
        b2 = synthetic_bench(task=synthetic_task(id="suite.t2", dataset="g2"), frame=synthetic_frame(days=45, seed=2))
        ev_root = root / "ev"
        for cname in ("a", "b"):
            dst = ev_root / "work" / "candidates" / cname
            _write_minimal_harness(dst, name=cname, predictor_src=rich_inc_code if not inc_seed_same else seed_code)
        (ev_root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
        tools = EvolverTools(
            root=ev_root,
            incumbent=inc_h,
            names=("a", "b"),
            tag="g3",
            smoke=b1,
            others=[b2],
            runtime=None,
            limits=Limits(),
            forbidden=(),
            deadline=clock.now() + 600.0,
            usage=dict,
            event=lambda *_: None,
            generation=3,
            archived={"seed": seed_h},
            dead_ends=tuple(dead_ends_list or ()),
            shared_evals=shared_evals,
            seed_digest=seed_h.digest,
            suite_gates=SuiteGates(min_delta=0.005, confidence=0.95),
        )
        return tools, [b1, b2], inc_h, seed_h

    def test_stale_base_seed_anti_spoofing_blocks_tweaks_and_allows_real_resets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared_evals: dict = {}
            rej_tpl_dig = "e" * 64
            rej_dead = [
                {
                    "label": "g2b",
                    "same_run": True,
                    "delta": 0.002,
                    "reason": "below_practical_delta",
                    "template_digest": rej_tpl_dig,
                    "local_mean": 0.300,
                }
            ]
            tools, all_b, _inc_h, _seed_h = self._build_env(
                tmp, dead_ends_list=rej_dead, shared_evals=shared_evals
            )
            # Candidate `b` is a 1-line tweak of incumbent yet declares `base: seed` in proposal frontmatter!
            pred_b = tools.work / "candidates" / "b" / "template" / "predictor.py"
            pred_b.write_text(
                pred_b.read_text("utf-8").replace("ALPHA = 32.0", "ALPHA = 28.0"),
                encoding="utf-8",
            )
            prop_spoof = "---\nbase: seed\n---\nReset hypothesis with leftover base: seed.\n" + ("detail " * 20)
            msg_code_spoof = tools._stale_base_seed_problem(
                "b",
                staging=tools.work / "candidates" / "b",
                raw_proposal=prop_spoof,
                base_label=None,
                cand_evals=None,
                inc_evals=None,
                cand_mean=0.28,
                inc_mean=0.275,
                inc_err_corr=None,
                inc_rms_dist=None,
                non_template_changed=False,
            )
            self.assertIsNotNone(msg_code_spoof)
            self.assertIn("伪造/残留 `base: seed` 硬拦截", msg_code_spoof or "")
            self.assertGreaterEqual(BASE_SEED_SPOOF_MIN_CODE_DICE, 0.80)

            # Exemption: workflow co-evolution (non_template_changed=True) is NOT blocked
            self.assertIsNone(
                tools._stale_base_seed_problem(
                    "b",
                    staging=tools.work / "candidates" / "b",
                    raw_proposal=prop_spoof,
                    base_label=None,
                    cand_evals=None,
                    inc_evals=None,
                    cand_mean=0.28,
                    inc_mean=0.275,
                    inc_err_corr=0.995,
                    inc_rms_dist=0.01,
                    non_template_changed=True,
                )
            )

            # Genuine clean-slate rewrite from seed with distinct code and orthogonal predictions -> ALLOWED!
            pred_b.write_text(
                "import math\n"
                "def kernel_score(vals, tau=3.0):\n"
                "    return sum(math.exp(-i / tau) * v for i, v in enumerate(vals)) / max(1, len(vals))\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, spec=None): return self\n"
                "    def forecast(self, history, future=None, spec=None):\n"
                "        return {t: [kernel_score([1.0, 2.0]) for _ in self.spec['horizons']] "
                "for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            self.assertIsNone(
                tools._stale_base_seed_problem(
                    "b",
                    staging=tools.work / "candidates" / "b",
                    raw_proposal=prop_spoof,
                    base_label="seed",
                    cand_evals=None,
                    inc_evals=None,
                    cand_mean=0.29,
                    inc_mean=0.275,
                    inc_err_corr=0.82,
                    inc_rms_dist=0.18,
                    non_template_changed=False,
                )
            )

            # Prediction-clone spoofing vs incumbent (even with rewritten code) when err_corr>=0.99 & rms<=0.03
            msg_pred_spoof = tools._stale_base_seed_problem(
                "b",
                staging=tools.work / "candidates" / "b",
                raw_proposal=prop_spoof,
                base_label="seed",
                cand_evals=None,
                inc_evals=None,
                cand_mean=0.276,
                inc_mean=0.275,
                inc_err_corr=0.994,
                inc_rms_dist=0.012,
                non_template_changed=False,
            )
            self.assertIsNotNone(msg_pred_spoof)
            self.assertIn("伪造/残留 `base: seed` 硬拦截", msg_pred_spoof or "")

            # Prediction-clone spoofing vs same-run rejected G2b under leftover `base: seed`
            rng = np.random.default_rng(123)
            obs = rng.normal(0.0, 1.0, size=(30, 2, 1))
            base_p = np.zeros_like(obs)
            rej_p = obs * 0.5 + rng.normal(0.0, 0.25, size=obs.shape)
            cand_p = rej_p + rng.normal(0.0, 0.01, size=obs.shape)
            bench_digs = tuple(b.digest for b in all_b)
            shared_evals[smoke_cache_key(LOCAL_STAGE, rej_tpl_dig, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=rej_p, baseline=base_p) for b in all_b
            }
            cand_ev_map = {b.task.id: _make_eval(observed=obs, predicted=cand_p, baseline=base_p) for b in all_b}
            msg_rej_spoof = tools._stale_base_seed_problem(
                "b",
                staging=tools.work / "candidates" / "b",
                raw_proposal=prop_spoof,
                base_label="seed",
                cand_evals=cand_ev_map,
                inc_evals=None,
                cand_mean=0.301,
                inc_mean=0.275,
                inc_err_corr=0.80,
                inc_rms_dist=0.20,
                non_template_changed=False,
            )
            self.assertIsNotNone(msg_rej_spoof)
            self.assertIn("g2b", msg_rej_spoof or "")

            # Cold-start Gen 1 (incumbent == seed): `base: seed` is ALWAYS legitimate!
            with tempfile.TemporaryDirectory() as tmp2:
                tools_cs, *_ = self._build_env(tmp2, inc_seed_same=True)
                self.assertIsNone(
                    tools_cs._stale_base_seed_problem(
                        "b",
                        staging=tools_cs.work / "candidates" / "b",
                        raw_proposal=prop_spoof,
                        base_label="seed",
                        cand_evals=None,
                        inc_evals=None,
                        cand_mean=0.01,
                        inc_mean=0.0,
                        inc_err_corr=0.999,
                        inc_rms_dist=0.001,
                        non_template_changed=False,
                    )
                )

    def test_incumbent_near_clone_blocks_cosmetic_tweak_and_preserves_all_exemptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared_evals: dict = {}
            tools, all_b, _inc_h, _seed_h = self._build_env(tmp, shared_evals=shared_evals)
            # 1) Direct unit verification of _incumbent_near_clone_problem & exemptions
            blk = tools._incumbent_near_clone_problem(
                "a",
                inc_err_corr=0.9997,
                inc_rms_dist=0.004,
                cand_mean=0.2760,
                inc_mean=0.2741,  # +0.0019 < 0.0025
                non_template_changed=False,
            )
            self.assertIsNotNone(blk)
            self.assertIn("在任近同质克隆硬拦截", blk or "")
            self.assertAlmostEqual(INCUMBENT_NEAR_CLONE_ERR_CORR, 0.999)
            self.assertAlmostEqual(INCUMBENT_NEAR_CLONE_MAX_RMS_DIST, 0.015)

            # Exemptions: meaningful gain, probe repair, diag repair, speedup, modularize, non_template, affine shift
            self.assertIsNone(
                tools._incumbent_near_clone_problem(
                    "a", inc_err_corr=0.9997, inc_rms_dist=0.004, cand_mean=0.2780, inc_mean=0.2741,
                    non_template_changed=False,  # gain +0.0039 >= 0.0025
                )
            )
            self.assertIsNone(
                tools._incumbent_near_clone_problem(
                    "a", inc_err_corr=0.9997, inc_rms_dist=0.004, cand_mean=0.2750, inc_mean=0.2741,
                    non_template_changed=False, has_probe_repair=True,
                )
            )
            self.assertIsNone(
                tools._incumbent_near_clone_problem(
                    "a", inc_err_corr=0.9997, inc_rms_dist=0.004, cand_mean=0.2750, inc_mean=0.2741,
                    non_template_changed=False, has_diag_repair=True,
                )
            )
            self.assertIsNone(
                tools._incumbent_near_clone_problem(
                    "a", inc_err_corr=0.9997, inc_rms_dist=0.004, cand_mean=0.2750, inc_mean=0.2741,
                    non_template_changed=False, is_speedup=True,
                )
            )
            self.assertIsNone(
                tools._incumbent_near_clone_problem(
                    "a", inc_err_corr=0.9997, inc_rms_dist=0.004, cand_mean=0.2750, inc_mean=0.2741,
                    non_template_changed=False, is_mod_refactor=True,
                )
            )
            self.assertIsNone(
                tools._incumbent_near_clone_problem(
                    "a", inc_err_corr=0.9997, inc_rms_dist=0.004, cand_mean=0.2750, inc_mean=0.2741,
                    non_template_changed=True,
                )
            )
            self.assertIsNone(
                tools._incumbent_near_clone_problem(
                    "a", inc_err_corr=0.9997, inc_rms_dist=0.04, cand_mean=0.2750, inc_mean=0.2741,
                    non_template_changed=False,  # affine shift: rms_dist > 0.015
                )
            )
            # Raw line-overlap blocking stays strictly retired!
            self.assertEqual(tools.overlap_problems("a", {}), [])

            # 2) End-to-end check_candidate hard-blocks cosmetic 2-line incumbent near-clone (G3a scenario!)
            rng = np.random.default_rng(99)
            obs = rng.normal(0.0, 1.0, size=(30, 2, 1))
            base_p = np.zeros_like(obs)
            inc_p = obs * 0.6 + rng.normal(0.0, 0.25, size=obs.shape)
            near_p = inc_p + rng.normal(0.0, 0.002, size=obs.shape)
            inc_evals_map = {b.task.id: _make_eval(observed=obs, predicted=inc_p, baseline=base_p) for b in all_b}
            cand_evals_map = {b.task.id: _make_eval(observed=obs, predicted=near_p, baseline=base_p) for b in all_b}
            pred_a = tools.work / "candidates" / "a" / "template" / "predictor.py"
            pred_a.write_text(pred_a.read_text("utf-8").replace("ALPHA = 32.0", "ALPHA = 32.1"), encoding="utf-8")
            inc_reps = {b.task.id: _ok_report(0.2741, forecast_digest=f"inc_{b.task.id}") for b in all_b}
            cand_reps = {b.task.id: _ok_report(0.2760, forecast_digest=f"cand_{b.task.id}") for b in all_b}
            tools._incumbent_smoke = inc_reps
            inc_dig = tools._incumbent_template_digest()

            def _fake_cached_evals(stage, tpl_dig, benches, **_kw):
                if tpl_dig == inc_dig:
                    return inc_evals_map
                return cand_evals_map

            with (
                patch.object(tools, "_judge_template", return_value=cand_reps),
                patch.object(tools, "_get_cached_evals", side_effect=_fake_cached_evals),
            ):
                res = tools.check_candidate("a")
            self.assertFalse(res["ok"], res)
            self.assertEqual(res["status"], "duplicate")
            self.assertTrue(any("在任近同质克隆硬拦截" in p for p in res["problems"]), res["problems"])

            # 3) screen_templates emits early incumbent_near_clone_warning for near-clonal variants
            v_near = tools.work / "variants" / "v_near_inc"
            v_near.mkdir(parents=True, exist_ok=True)
            (v_near / "predictor.py").write_text(pred_a.read_text("utf-8"), encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "incumbent_pre_smoke", return_value={}),
                patch.object(tools, "_judge_template", return_value=cand_reps),
                patch.object(tools, "_get_cached_evals", side_effect=_fake_cached_evals),
            ):
                scr = tools.screen_templates(["v_near_inc"], scope="full")
            v_item = scr["variants"][0]
            self.assertIn("incumbent_near_clone_warning", v_item, v_item)
            self.assertTrue(any("在任近同质克隆硬拦截" in w for w in v_item.get("warnings", ())), v_item)

    def test_rejected_near_twin_blocks_same_run_tweak_and_preserves_exemptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared_evals: dict = {}
            rej_tpl_dig = "r" * 64
            view = {
                "run_id": "run:v46_test",
                "rounds": [
                    {
                        "generation": 2,
                        "finished": True,
                        "candidates": [
                            {
                                "name": "b",
                                "digest": "d_g2b",
                                "template_digest": rej_tpl_dig,
                                "template_sig": ["sig_rej_1", "sig_rej_2"],
                                "summary": "Huber ridge",
                                "changes": [{"path": "template/predictor.py", "patch": "+HUBER = 1.8\n"}],
                                "smoke": {
                                    "tasks": {
                                        "suite.t1": {"score": 0.300, "seconds": 10.0},
                                        "suite.t2": {"score": 0.300, "seconds": 10.0},
                                    },
                                    "probes": {"pass_rate": 0.84},
                                },
                                "decision": {
                                    "adopted": False,
                                    "delta": 0.002,
                                    "reason": "below_practical_delta",
                                    "probe_pass_rate": 0.84,
                                },
                            }
                        ],
                    }
                ],
            }
            failed = dead_ends([view], min_delta=0.005, current="run:v46_test")
            self.assertEqual(len(failed), 1)
            tools, all_b, *_ = self._build_env(tmp, dead_ends_list=failed, shared_evals=shared_evals)
            task_ids = [b.task.id for b in all_b]
            bench_digs = tuple(b.digest for b in all_b)

            rng = np.random.default_rng(77)
            obs = rng.normal(0.0, 1.0, size=(35, 2, 1))
            base_p = np.zeros_like(obs)
            rej_p = obs * 0.55 + rng.normal(0.0, 0.25, size=obs.shape)
            shared_evals[smoke_cache_key(LOCAL_STAGE, rej_tpl_dig, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=rej_p, baseline=base_p) for b in all_b
            }
            # Cosmetic scalar tweak on rejected G2b: err_corr ~ 0.998, rms ~ 0.015, gain +0.001 < 0.0025
            tweak_p = rej_p + rng.normal(0.0, 0.012, size=obs.shape)
            tweak_evals = {b.task.id: _make_eval(observed=obs, predicted=tweak_p, baseline=base_p) for b in all_b}
            same_reps = {b.task.id: _ok_report(0.301, forecast_digest=f"tw_{b.task.id}", seconds=10.0) for b in all_b}

            blk = tools._rejected_prediction_twin_problem(
                "b",
                sig=("tw_1", "tw_2"),
                cand_evals=tweak_evals,
                cand_mean=0.301,
                reports=same_reps,
                task_ids=task_ids,
                non_template_changed=False,
                cand_probe_pass_rate=0.84,
            )
            self.assertIsNotNone(blk)
            self.assertIn("跨代失败近同质克隆硬拦截", blk or "")
            self.assertAlmostEqual(REJECTED_NEAR_TWIN_ERR_CORR, 0.995)
            self.assertAlmostEqual(REJECTED_NEAR_TWIN_MAX_RMS_DIST, 0.03)

            # Exemption 1: genuine probe repair over rejected twin (0.84 -> 1.00) -> ALLOWED!
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "b",
                    sig=("tw_1", "tw_2"),
                    cand_evals=tweak_evals,
                    cand_mean=0.301,
                    reports=same_reps,
                    task_ids=task_ids,
                    non_template_changed=False,
                    cand_probe_pass_rate=1.00,
                )
            )
            # Exemption 2: meaningful score improvement over rejected twin (+0.004 >= 0.0025) -> ALLOWED!
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "b",
                    sig=("tw_1", "tw_2"),
                    cand_evals=tweak_evals,
                    cand_mean=0.304,
                    reports=same_reps,
                    task_ids=task_ids,
                    non_template_changed=False,
                    cand_probe_pass_rate=0.84,
                )
            )
            # Exemption 3: affine-scaled predictions (rms > 0.03) -> ALLOWED!
            affine_p = obs + 1.15 * (rej_p - obs)
            affine_evals = {b.task.id: _make_eval(observed=obs, predicted=affine_p, baseline=base_p) for b in all_b}
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "b",
                    sig=("af_1", "af_2"),
                    cand_evals=affine_evals,
                    cand_mean=0.3005,
                    reports=same_reps,
                    task_ids=task_ids,
                    non_template_changed=False,
                )
            )
            # Exemption 4: non_template_changed=True -> ALLOWED!
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "b",
                    sig=("tw_1", "tw_2"),
                    cand_evals=tweak_evals,
                    cand_mean=0.301,
                    reports=same_reps,
                    task_ids=task_ids,
                    non_template_changed=True,
                )
            )


# ---------------------------------------------------------------------------
# RC-11b: Bounded Mode B host GPU tool-time deadline allowance
# ---------------------------------------------------------------------------


class TestV46RC11bModeBGpuToolDeadlineAllowance(unittest.TestCase):
    """RC-11b: Bounded GPU tool-time allowance extends deadline separately from LLM stall cap."""

    def test_mode_b_gpu_tool_extension_bounded_and_separate_from_stall_cap(self) -> None:
        self.assertAlmostEqual(EVOLVER_STALL_COMPENSATION_MAX_SECONDS, 600.0)
        self.assertAlmostEqual(MODE_B_GPU_TOOL_EXTENSION_MAX_SECONDS, 900.0)
        self.assertAlmostEqual(MODE_B_GPU_TOOL_EXTENSION_BUDGET_SHARE, 0.35)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc = Harness.load(_write_minimal_harness(root / "inc"))
            t0 = clock.now()
            base_budget = 2250.0  # 37.5 min relay stage-1 (gh1_b_pjlab #391 scenario)
            gw = Gateway(key="k", token="t", log_path=root / "gw.jsonl", deadline=t0 + base_budget)
            try:
                GatewayTimeouts(stall_compensation_seconds=EVOLVER_STALL_COMPENSATION_MAX_SECONDS).apply(
                    gw, base_budget=base_budget
                )
                self.assertAlmostEqual(gw.hard_stall_compensation_cap, 600.0)
                mctx = ModelToolsContext(
                    config=ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=True,
                        model_training_enabled=True,
                        model_device="cuda",
                    ),
                    artifacts=ArtifactStore(root / "arts"),
                )
                tools = EvolverTools(
                    root=root / "ev",
                    incumbent=inc,
                    names=("a",),
                    tag="g2r1",
                    smoke=bench,
                    others=[],
                    runtime=None,
                    limits=Limits(),
                    forbidden=(),
                    deadline=t0 + base_budget,
                    deadline_fn=gw.effective_deadline,
                    usage=dict,
                    event=lambda *_: None,
                    generation=2,
                    model_context=mctx,
                    stage_budget_seconds=base_budget,
                    gpu_tool_extension_cb=lambda d: setattr(gw, "deadline", float(gw.deadline) + d),
                )
                expected_cap = min(0.35 * base_budget, 900.0)  # 787.5s
                self.assertAlmostEqual(tools._gpu_tool_extension_cap, expected_cap, places=2)

                # Step 1: 400s CUDA compute -> extends deadline by +400s, stall comp untouched (0s)
                tools._record_model_telemetry(seconds=400.0, device="cuda")
                self.assertAlmostEqual(gw.deadline, t0 + base_budget + 400.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 0.0, places=2)

                # Step 2: another 605s CUDA compute (1005s total > 787.5s cap) -> capped strictly at 787.5s!
                tools._record_model_telemetry(seconds=605.0, device="cuda")
                self.assertAlmostEqual(gw.deadline, t0 + base_budget + expected_cap, places=2)
                self.assertAlmostEqual(tools.deadline, t0 + base_budget + expected_cap, places=2)
                self.assertAlmostEqual(gw.hard_stall_compensation_cap, 600.0)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 0.0, places=2)

                tel = tools.model_telemetry_summary()
                self.assertAlmostEqual(tel["model_tool_seconds"], 1005.0, places=2)
                self.assertAlmostEqual(tel["gpu_tool_seconds"], 1005.0, places=2)
                self.assertAlmostEqual(tel["gpu_tool_extended_seconds"], expected_cap, places=2)
                self.assertAlmostEqual(tel["gpu_tool_extension_cap_seconds"], expected_cap, places=2)
            finally:
                gw.close()

    def test_large_budget_caps_at_900s_and_mode_a_or_cpu_never_extends(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc = Harness.load(_write_minimal_harness(root / "inc"))
            t0 = clock.now()

            # (a) Large budget (4500s, 35% = 1575s) caps strictly at 900.0s
            mctx_gpu = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_device="cuda"),
                artifacts=ArtifactStore(root / "arts_gpu"),
            )
            ext_log: list[float] = []
            tools_big = EvolverTools(
                root=root / "ev_big",
                incumbent=inc,
                names=("a",),
                tag="g2",
                smoke=bench,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=t0 + 4500.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=mctx_gpu,
                stage_budget_seconds=4500.0,
                gpu_tool_extension_cb=ext_log.append,
            )
            # CPU compute in Mode B does NOT trigger GPU tool-time extension!
            tools_big._record_model_telemetry(seconds=300.0, device="cpu")
            self.assertEqual(ext_log, [])
            self.assertAlmostEqual(tools_big.deadline, t0 + 4500.0, places=2)
            # CUDA compute caps strictly at 900.0s!
            tools_big._record_model_telemetry(seconds=1400.0, device="cuda")
            self.assertAlmostEqual(sum(ext_log), 900.0, places=2)
            self.assertAlmostEqual(tools_big.deadline, t0 + 4500.0 + 900.0, places=2)

            # (b) Mode A (model_context=None) NEVER extends deadline
            ext_ma: list[float] = []
            tools_ma = EvolverTools(
                root=root / "ev_ma",
                incumbent=inc,
                names=("a",),
                tag="g2",
                smoke=bench,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=t0 + 2700.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=None,
                stage_budget_seconds=2700.0,
                gpu_tool_extension_cb=ext_ma.append,
            )
            tools_ma._record_model_telemetry(seconds=500.0, device="cuda")
            self.assertEqual(ext_ma, [])
            self.assertAlmostEqual(tools_ma.deadline, t0 + 2700.0, places=2)

    def test_core_purity_stays_clean_after_ws3_edits(self) -> None:
        script_path = REPO_ROOT / "scripts" / "build_colab_release.py"
        spec = importlib.util.spec_from_file_location("bcr_v46_ws3", script_path)
        assert spec is not None and spec.loader is not None
        bcr = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bcr
        spec.loader.exec_module(bcr)
        self.assertEqual(bcr.validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
