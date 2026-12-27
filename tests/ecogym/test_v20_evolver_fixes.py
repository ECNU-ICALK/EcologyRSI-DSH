"""V20 root-cause regression tests for evolver.py and evolver.md.

Covers all 5 V20 root-cause fix groups:
1. [P0 / MB-1] `input_mode="tabular"` no longer breaks `sandbox_py` `model_def.py` into `eval_unavailable`;
   `task_diagnostics` and `eval_error` persist into manifest, ledger event, and `model_artifacts.md`.
2. [P0 / MB-2] Custom trainer contract docs, read-only zero-leakage `evidence/train_prefix_schema.json` preview,
   accurate `control_blind` docstring & built-in future-conditioned sequence defaults, and multi-schema
   `dry_run.py` + `control_blind_conflict` fail-fast gate.
3. [P0 / MB-Uplift] Frontier-referenced auto-eval blending when incumbent is naive (`det_score <= 0.01`).
4. [P0] `check_candidate` quality/modularity/zero-cell/horizon-aliasing/frontier-drop/generic-target-stem gates.
5. [P0/P1] OOD-inclusive `scope="fast"`, sticky `auto_fast_track` (`force_template_only=True`), and `evolver.md`.
"""

from __future__ import annotations

import json
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.agent import Cancelled
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evolution.evolver import (
    EvolverTools,
    _build_train_prefix_schema_preview,
    _horizon_aliasing_findings,
    bloat_warnings,
    brief,
    copy_tree,
    extract_target_stem_groups,
    forbidden_terms,
    smoke_cache_key,
    target_stem_hardcoding_problems,
    template_digest,
)
from ecogym.harness import Harness, normalize, seed
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, Target
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_action_bench(
    task_id: str = "v20.ctrl@1",
    *,
    dataset: str = "v20_ctrl_ds",
    targets: tuple[str, ...] = ("y",),
    horizons: tuple[int, ...] = (1, 3),
    days: int = 24,
    seed_val: int = 20,
    with_probes: bool = False,
    with_segments: bool = False,
) -> Bench:
    rng = np.random.default_rng(seed_val)
    n_rows = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n_rows, dtype=np.int64)
    exog = np.sin(2.0 * np.pi * (hours % 24) / 24.0) + 0.1 * rng.normal(size=n_rows)
    act = (rng.random(n_rows) < 0.25).astype(np.float64)
    cols_data: dict[str, np.ndarray] = {"exog_env": exog, "act_ctrl": act}
    specs: dict[str, ColumnSpec] = {
        "exog_env": ColumnSpec("exog_env", "environment", "u"),
        "act_ctrl": ColumnSpec("act_ctrl", "action", "u"),
    }
    for idx, t_name in enumerate(targets):
        cols_data[t_name] = (
            10.0 + 2.0 * idx + 0.8 * exog - (1.5 + 0.2 * idx) * act + 0.2 * rng.normal(size=n_rows)
        )
        specs[t_name] = ColumnSpec(t_name, "state", "u")
    frame = Frame.build(dataset, "1h", [("A", hours, cols_data)], specs)
    if with_segments:
        seg = np.repeat(np.arange(max(1, n_rows // 24), dtype=np.int64), 24)[:n_rows]
        object.__setattr__(frame, "segment_id", seg)
    probes = (
        (
            {
                "name": "act_lowers_y",
                "column": "act_ctrl",
                "target": targets[0],
                "delta": 1.0,
                "expected_sign": -1,
                "horizons": horizons,
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=tuple(Target(t, 1.0) for t in targets),
        horizons=horizons,
        exogenous_roles=("environment", "action"),
        known_future_roles=("environment", "action"),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=frame)


def _make_custom_harness(
    root: Path,
    *,
    name: str = "h_custom",
    summary: str = "custom harness",
    instructions: str = "# Instructions\nFollow clean workflow.\n",
    lessons: str | None = None,
    predictor_code: str | None = None,
    ecotk_helpers: dict[str, str] | None = None,
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\n'
        f'summary = "{summary}"\n'
        "[agent]\n"
        'model = "deepseek-v4-flash"\n'
        'reasoning_effort = "low"\n'
        "web_search = false\n"
        "subagent_depth = 0\n"
        "parallel_tool_calls = 4\n",
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    if lessons is not None:
        (root / "memory").mkdir(parents=True, exist_ok=True)
        (root / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    if predictor_code is None:
        predictor_code = (
            "import numpy as np\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        return None\n"
            "    def forecast(self, history, future=None):\n"
            "        out = {}\n"
            "        for t in self.spec['targets']:\n"
            "            s = history[t].to_numpy(dtype=float)\n"
            "            fin = s[np.isfinite(s)]\n"
            "            v = float(fin[-1]) if fin.size else 0.0\n"
            "            out[t] = [v for _ in self.spec['horizons']]\n"
            "        return out\n"
        )
    (tpl / "predictor.py").write_text(predictor_code, encoding="utf-8")
    if ecotk_helpers:
        ecotk_dir = tpl / "ecotk"
        ecotk_dir.mkdir(parents=True, exist_ok=True)
        (ecotk_dir / "__init__.py").write_text("", encoding="utf-8")
        for fname, code in ecotk_helpers.items():
            (ecotk_dir / fname).write_text(code, encoding="utf-8")
    return normalize(root, name=name, parent="", author="test")


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a",),
    archived: dict[str, Harness] | None = None,
    model_context: ModelToolsContext | None = None,
    events_log: list | None = None,
    fast_track_active: bool = False,
    force_template_only: bool = False,
    agent_local_baseline: dict[str, float] | None = None,
    frontier_local_scores: dict[str, float] | None = None,
    excluded_frontier_digests: set[str] | tuple[str, ...] = (),
    shared_judged: dict | None = None,
    clean_slate_slots: tuple[str, ...] = (),
    suite_gates: SuiteGates | None = None,
) -> EvolverTools:
    inc = incumbent if incumbent is not None else seed()
    (root / "work" / "candidates").mkdir(parents=True, exist_ok=True)
    (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
    (root / "work" / "variants").mkdir(parents=True, exist_ok=True)
    (root / "work" / "evidence").mkdir(parents=True, exist_ok=True)
    for nm in names:
        cdir = root / "work" / "candidates" / nm
        if not cdir.exists():
            copy_tree(inc.root, cdir)
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v20test",
        smoke=benches[0],
        others=benches[1:],
        runtime=discover_runtime(),
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=dict,
        event=(lambda k, b: events_log.append((k, b))) if events_log is not None else (lambda *_: None),
        generation=2,
        workers=2,
        archived=archived,
        model_context=model_context,
        fast_track_active=fast_track_active,
        force_template_only=force_template_only,
        agent_local_baseline=agent_local_baseline,
        frontier_local_scores=frontier_local_scores,
        excluded_frontier_digests=excluded_frontier_digests,
        shared_judged=shared_judged,
        clean_slate_slots=clean_slate_slots,
        suite_gates=suite_gates,
    )


def _patch_cand(cand_dir: Path, summary: str, extra_code: str) -> None:
    ht = cand_dir / "harness.toml"
    txt = ht.read_text(encoding="utf-8")
    ht.write_text(txt.replace('summary = "seed"', f'summary = "{summary}"'), encoding="utf-8")
    pred = cand_dir / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + "\n" + extra_code + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. [P0 / MB-1] input_mode="tabular" + sandbox_py + eval_error persistence
# ---------------------------------------------------------------------------


class TestV20MB1CustomTrackRoutingAndDiagPersistence(unittest.TestCase):
    def test_sandbox_py_model_def_ignores_input_mode_tabular_and_uses_custom_track(self) -> None:
        bench = _make_action_bench(task_id="v20.mb1@1", days=20, seed_val=101)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:v20_mb1",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)

            (tools.work / "train_mb1.py").write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "od = pathlib.Path(args.output_dir)\n"
                "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                "(od / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    assert \"history_tail\" in arrays and \"X_test\" not in arrays\\n'\n"
                "    '    assert isinstance(spec, dict) and spec.get(\"targets\")\\n'\n"
                "    '    v = float(np.nanmean(arrays[\"history_tail\"]))\\n'\n"
                "    '    fcols = list(spec.get(\"known_future_columns\") or [])\\n'\n"
                "    '    ai = fcols.index(\"act_ctrl\") if \"act_ctrl\" in fcols else 0\\n'\n"
                "    '    a = float(np.nanmean(arrays[\"future\"][:, ai]))\\n'\n"
                "    '    return {t: [v - 1.2 * a + 0.05 * i for i, _ in enumerate(spec[\"horizons\"])] '\n"
                "    'for t in spec[\"targets\"]}\\n'\n"
                ")\n"
                "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                encoding="utf-8",
            )

            called_custom: list[bool] = []
            orig_custom = EvolverTools._render_custom_artifact_probe_template

            def spy_custom(*args, **kwargs):
                called_custom.append(True)
                return orig_custom(*args, **kwargs)

            def forbid_tabular(*args, **kwargs):
                raise AssertionError("_render_artifact_probe_template MUST NOT be called for sandbox_py model_def.py")

            with (
                patch.object(EvolverTools, "_render_custom_artifact_probe_template", side_effect=spy_custom),
                patch.object(EvolverTools, "_render_artifact_probe_template", side_effect=forbid_tabular),
                patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.22}),
            ):
                res = tools.train_standalone_model(
                    "mb1_tab_flag",
                    "custom_mlp",
                    "train_mb1.py",
                    feature_schema={"input_mode": "tabular"},
                )
            self.assertTrue(res["ok"])
            self.assertEqual(len(called_custom), 1)
            self.assertEqual(res["evaluation"]["status"], "ok")

            # Verify tool schema explicitly warns against input_mode='tabular' for Track-2 model_def.py
            train_tool = {t.name: t for t in tools.catalog()}["train_standalone_model"]
            fs_desc = train_tool.schema["properties"]["feature_schema"]["description"]
            self.assertIn("model_def.py", fs_desc)
            self.assertIn("input_mode='tabular'", fs_desc)

    def test_eval_unavailable_persists_task_diagnostics_and_eval_error_everywhere(self) -> None:
        bench = _make_action_bench(task_id="v20.diag@1", days=20, seed_val=102)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            events: list[tuple[str, dict]] = []
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:v20_diag",
                generation=2,
                artifacts=art_store,
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx, events_log=events)
            (tools.work / "train_d.py").write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "od = pathlib.Path(args.output_dir)\n"
                "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                "(od / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    v = float(np.nanmean(arrays[\"values\"]))\\n'\n"
                "    '    a = float(np.nanmean(arrays[\"future\"]))\\n'\n"
                "    '    return {t: [v - a + 0.1 * i for i, _ in enumerate(spec[\"horizons\"])] '\n"
                "    'for t in spec[\"targets\"]}\\n'\n"
                ")\n"
                "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                encoding="utf-8",
            )
            failed_eval = {
                "status": "failed",
                "problem": "v20.diag@1: status error, coverage 0%",
                "task_diagnostics": {
                    bench.task.id: {
                        "status": "error",
                        "coverage": 0.0,
                        "errors": ["KeyError: 'history_tail'"],
                        "stderr_tail": "KeyError: 'history_tail'",
                    }
                },
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=failed_eval):
                res = tools.train_standalone_model("diag_art", "custom_mlp", "train_d.py")

            mf_metrics = res["manifest"]["metrics"]
            self.assertEqual(mf_metrics["probe_status"], "eval_unavailable")
            self.assertIn("eval_error", mf_metrics)
            self.assertIn(bench.task.id, mf_metrics["eval_error"])
            self.assertIn("task_diagnostics", mf_metrics)
            self.assertEqual(mf_metrics["task_diagnostics"][bench.task.id]["status"], "error")
            self.assertIn("history_tail", mf_metrics["task_diagnostics"][bench.task.id]["error"])

            trained_events = [b for k, b in events if k == "evolver_model_trained"]
            self.assertEqual(len(trained_events), 1)
            ev_b = trained_events[0]
            self.assertIn("eval_error", ev_b)
            self.assertIn("task_diagnostics", ev_b)
            self.assertIn("eval_error", ev_b["metrics"])

            md_txt = (tools.work / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("probe_status=`eval_unavailable`", md_txt)
            self.assertIn("eval_error=", md_txt)


# ---------------------------------------------------------------------------
# 2. [P0 / MB-2] Contract docs, train_prefix_schema.json, control_blind, dry_run
# ---------------------------------------------------------------------------


class TestV20MB2ContractSchemaControlBlindAndDryRun(unittest.TestCase):
    def test_control_blind_docs_and_builtin_future_conditioned_defaults(self) -> None:
        bench = _make_action_bench(task_id="v20.cb@1", days=20, seed_val=103)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            seen: list[dict] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    seen.append(dict(kwargs))
                    wp = root / f"w_{len(seen)}.npz"
                    np.savez(wp, w=np.zeros((1,), dtype=np.float32))
                    mf = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=wp,
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        metrics={"device_used": "cpu"},
                    )
                    return {"artifact_digest": mf["digest"], "manifest": mf}

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("dlinear_revin", "timexer_revin", "nsm_ude_pulse", "patchtst_revin"),
                    model_max_trains_per_gen=6,
                ),
                run_id="evo:v20_cb",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)

            # Verify tool doc accurately documents custom contract & control_blind
            train_tool = {t.name: t for t in tools.catalog()}["train_standalone_model"]
            desc = train_tool.description
            cb_desc = train_tool.schema["properties"]["control_blind"]["description"]
            for needle in (
                "list[str]", "list[dict]", "segment_id", "has_segment_id", "2D", "3D", "train_prefix_schema.json",
            ):
                self.assertIn(needle, desc)
            self.assertIn("默认 `false`", cb_desc)
            self.assertIn("control_blind_conflict", cb_desc)

            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.15}):
                r_dl = tools.train_standalone_model("dl_v1", "sequence_forecaster", "dlinear_revin")
                r_tx = tools.train_standalone_model("tx_v1", "sequence_forecaster", "timexer_revin")
                r_nsm = tools.train_standalone_model("nsm_v1", "sequence_forecaster", "nsm_ude_pulse")
                r_pt = tools.train_standalone_model("pt_v1", "sequence_forecaster", "patchtst_revin")
                r_dl_explicit = tools.train_standalone_model(
                    "dl_blind", "sequence_forecaster", "dlinear_revin", control_blind=True
                )

            # Future-conditioned built-in sequence trainers default to control_blind=False when actions exist
            self.assertFalse(r_dl["control_blind"])
            self.assertFalse(r_tx["control_blind"])
            self.assertFalse(r_nsm["control_blind"])
            # Channel-independent patchtst_revin keeps control_blind=True by default
            self.assertTrue(r_pt["control_blind"])
            # Explicit override is always respected
            self.assertTrue(r_dl_explicit["control_blind"])

    def test_train_prefix_schema_preview_written_readonly_and_zero_leakage(self) -> None:
        b1 = _make_action_bench(
            task_id="v20.s1@1", dataset="g_one", targets=("y_alpha",), with_segments=True, seed_val=11,
        )
        b2 = _make_action_bench(
            task_id="v20.s2@1", dataset="g_two", targets=("y_beta", "y_gamma"), with_segments=False, seed_val=12
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=True),
                run_id="evo:v20_schema",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = _make_tools(root / "w", benches=[b1, b2], model_context=ctx)
            schema_path = tools.work / "evidence" / "train_prefix_schema.json"
            self.assertTrue(schema_path.is_file())
            mode = stat.S_IMODE(schema_path.stat().st_mode)
            self.assertEqual(mode & 0o222, 0, f"expected read-only file mode, got {oct(mode)}")

            data = json.loads(schema_path.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "ecogym.train-prefix-schema/1")
            self.assertEqual(data["source_stage"], "calibration_fit_prefix")
            self.assertEqual(len(data["tasks"]), 2)
            t1, t2 = data["tasks"]
            self.assertEqual(t1["stage"], "calibration_fit_prefix")
            self.assertTrue(t1["has_segment_id"])
            self.assertIn("segment_id", t1["arrays"])
            self.assertEqual(t1["arrays"]["segment_id"]["dtype"], "int64")
            self.assertIn("act_ctrl", t1["actions"])
            self.assertEqual(len(t1["arrays"]["fit_future"]["shape"]), 3)
            self.assertEqual(len(t1["predict_arrays"]["future"]["shape"]), 2)
            self.assertFalse(t2["has_segment_id"])
            self.assertEqual(t2["targets"], ["y_beta", "y_gamma"])
            # Zero raw data values leaked
            for t_row in data["tasks"]:
                self.assertNotIn("values", t_row)
                self.assertNotIn("raw_rows", t_row)
            # Direct helper check
            direct = _build_train_prefix_schema_preview([b1, b2])
            self.assertEqual(len(direct["tasks"]), 2)

    def test_dry_run_checks_every_distinct_schema_and_detects_control_blind_conflict(self) -> None:
        b1 = _make_action_bench(task_id="v20.d1@1", dataset="g1", targets=("y1",), seed_val=31)
        b2 = _make_action_bench(task_id="v20.d2@1", dataset="g2", targets=("y1", "y2"), seed_val=32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=6,
                ),
                run_id="evo:v20_dry",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root / "w", benches=[b1, b2], model_context=ctx)

            def _write_trainer(fname: str, model_def_src: str) -> None:
                (tools.work / fname).write_text(
                    "import argparse, json, pathlib, numpy as np\n"
                    "ap = argparse.ArgumentParser()\n"
                    "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                    "args = ap.parse_args()\n"
                    "od = pathlib.Path(args.output_dir)\n"
                    "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                    f"(od / 'model_def.py').write_text({model_def_src!r}, encoding='utf-8')\n"
                    "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                    encoding="utf-8",
                )

            budget_before = ctx.train_budget_remaining

            # 1) Fails on 2nd schema (b2 has 2 targets) even though 1st schema (b1) succeeds!
            _write_trainer(
                "train_bad_schema2.py",
                "import numpy as np\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    if len(spec['targets']) > 1:\n"
                "        raise ValueError('multi-target shape mismatch on schema 2')\n"
                "    v = float(np.nanmean(arrays['values']))\n"
                "    a = float(np.nanmean(arrays['future']))\n"
                "    return {t: [v - a + 0.1 * i for i, _ in enumerate(spec['horizons'])] for t in spec['targets']}\n",
            )
            with self.assertRaises(ToolError) as cm_s2:
                tools.train_standalone_model("bad_s2", "custom_mlp", "train_bad_schema2.py")
            self.assertIn(b2.task.id, str(cm_s2.exception))
            self.assertIn("multi-target shape mismatch", str(cm_s2.exception))
            self.assertEqual(ctx.train_budget_remaining, budget_before)

            # 2) control_blind=True conflict when model_def.py depends on future action column -> fail fast!
            _write_trainer(
                "train_cb_conflict.py",
                "import numpy as np\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    v = float(np.nanmean(arrays['values']))\n"
                "    fcols = list(spec.get('known_future_columns') or [])\n"
                "    ai = fcols.index('act_ctrl') if 'act_ctrl' in fcols else 0\n"
                "    a = float(np.nanmean(arrays['future'][:, ai]))\n"
                "    return {t: [v - 1.5 * a + 0.05 * i for i, _ in enumerate(spec['horizons'])] "
                "for t in spec['targets']}\n",
            )
            with self.assertRaises(ToolError) as cm_cb:
                tools.train_standalone_model("cb_conf", "custom_mlp", "train_cb_conflict.py", control_blind=True)
            self.assertIn("control_blind_conflict", str(cm_cb.exception))
            self.assertEqual(ctx.train_budget_remaining, budget_before)

            # 3) Schema-agnostic action-aware model_def passes BOTH schemas with control_blind=False (default)
            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.25}):
                res_ok = tools.train_standalone_model("good_multi", "custom_mlp", "train_cb_conflict.py")
            self.assertTrue(res_ok["ok"])
            dr = res_ok["contract_dry_run"]
            self.assertEqual(dr["schemas_checked"], 2)
            self.assertEqual(dr["tasks_checked"], [b1.task.id, b2.task.id])
            self.assertGreater(dr["max_action_diff"], 0.0)


# ---------------------------------------------------------------------------
# 3. [P0 / MB-Uplift] Frontier-referenced auto-eval blending
# ---------------------------------------------------------------------------


class TestV20FrontierReferencedAutoEvalBlend(unittest.TestCase):
    def test_naive_incumbent_blends_against_best_archived_frontier_template(self) -> None:
        bench = _make_action_bench(task_id="v20.fblend@1", days=60, seed_val=41, with_probes=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Frontier archived template: uses known-future act_ctrl & exog_env cleanly (passes probes + >0.10 score)
            frontier_code = (
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        return None\n"
                "    def forecast(self, history, future=None):\n"
                "        ex = np.zeros(3) if future is None else "
                "np.nan_to_num(np.asarray(future['exog_env'], dtype=float), nan=0.0)\n"
                "        ac = np.zeros(3) if future is None else "
                "np.nan_to_num(np.asarray(future['act_ctrl'], dtype=float), nan=0.0)\n"
                "        out = {}\n"
                "        for t in self.spec['targets']:\n"
                "            preds = []\n"
                "            for h in self.spec['horizons']:\n"
                "                idx = min(h - 1, len(ex) - 1)\n"
                "                preds.append(float(10.0 + 0.8 * ex[idx] - 1.5 * ac[idx]))\n"
                "            out[t] = preds\n"
                "        return out\n"
            )
            h_frontier = _make_custom_harness(root / "h_frontier", name="g1a", predictor_code=frontier_code)
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=True),
                run_id="evo:v20_fblend",
                generation=2,
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = _make_tools(
                root / "w",
                benches=[bench],
                incumbent=seed(),
                archived={"g1a": h_frontier},
                model_context=ctx,
            )
            # Standalone probe template (exog-only control-blind residual model -> 0% action probe rate standalone!)
            probe_tpl = root / "probe_tpl"
            probe_tpl.mkdir(parents=True)
            (probe_tpl / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        ex = np.zeros(3) if future is None else "
                "np.nan_to_num(np.asarray(future['exog_env'], dtype=float), nan=0.0)\n"
                "        return {t: [float(10.0 + 0.7 * ex[min(h - 1, len(ex) - 1)]) "
                "for h in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )

            res = tools._evaluate_probe_template(
                probe_tpl,
                label="artifact:test_fblend",
                scope="full",
                run_probes=True,
                evaluate_blend_gates=True,
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["blend_ref_version"], "g1a")
            self.assertEqual(res["blend_ref_digest"], h_frontier.digest)
            self.assertGreater(res["blend_ref_score"], 0.10)
            self.assertIn("frontier_blend_w", res)
            self.assertIn("frontier_blend_uq_gain", res)
            self.assertIn("frontier_err_corr", res)
            # Blended against frontier (which honors action probes), NOT naive seed (0.0 probe rate)!
            self.assertGreaterEqual(res.get("blend_probe_pass_rate", 0.0), 0.75)
            self.assertEqual(res.get("frontier_blend_probe_pass_rate"), res.get("blend_probe_pass_rate"))


# ---------------------------------------------------------------------------
# 4. [P0] check_candidate Quality, Modularity, Zero-Cell, Horizon-Aliasing,
#    Frontier Drop, & Generic Target-Stem Hardcoding Gates
# ---------------------------------------------------------------------------


class TestV20CheckCandidateGates(unittest.TestCase):
    def test_task_collapse_floor_blocks_negative_on_seed_and_respects_negative_incumbent(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="v20.c1@1", dataset="g1"), frame=synthetic_frame(days=20, seed=1))
        b2 = synthetic_bench(task=synthetic_task(id="v20.c2@1", dataset="g2"), frame=synthetic_frame(days=20, seed=2))

        def _rep(sc: float) -> dict:
            return {
                "status": "ok", "score": sc, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.5,
                "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": sc}], "forecast_digest": f"fd_{sc}",
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1, b2])
            _patch_cand(tools.work / "candidates" / "a", "collapse test", "x_val = 1")

            # 1) On naive seed (inc_sc=0.0): -0.056 and -0.095 MUST be blocked (floor is -0.05, NOT -0.15!)
            inc_seed = {b1.task.id: _rep(0.0), b2.task.id: _rep(0.0)}
            for bad_sc in (-0.056, -0.095):
                with (
                    patch.object(tools, "incumbent_smoke", return_value=inc_seed),
                    patch.object(
                        tools, "_judge_template", return_value={b1.task.id: _rep(0.20), b2.task.id: _rep(bad_sc)},
                    ),
                ):
                    r = tools.check_candidate("a")
                self.assertFalse(r["ok"], f"score {bad_sc} should be blocked on seed")
                self.assertTrue(any("局部塌陷" in p for p in r["problems"]), r["problems"])

            # 2) Mild -0.041 on seed still passes
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_seed),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.20), b2.task.id: _rep(-0.041)}),
            ):
                r_ok = tools.check_candidate("a")
            self.assertTrue(r_ok["ok"], r_ok.get("problems"))

            # 3) On negative incumbent (inc_sc=-0.04): floor is min(-0.05, -0.04 - 0.10) = -0.14
            inc_neg = {b1.task.id: _rep(0.10), b2.task.id: _rep(-0.04)}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_neg),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.12), b2.task.id: _rep(-0.10)}),
            ):
                r_neg_ok = tools.check_candidate("a")
            self.assertTrue(r_neg_ok["ok"], r_neg_ok.get("problems"))
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_neg),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.12), b2.task.id: _rep(-0.15)}),
            ):
                r_neg_bad = tools.check_candidate("a")
            self.assertFalse(r_neg_bad["ok"])

    def test_zero_cell_collapse_gate(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="v20.z1@1", dataset="g1"), frame=synthetic_frame(days=20, seed=3))

        def _rep(sc: float, cell_skills: list[float]) -> dict:
            return {
                "status": "ok", "score": sc, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.5,
                "errors": [], "stderr": "",
                "cells": [{"cell": f"y{i}@1", "skill": s} for i, s in enumerate(cell_skills)],
                "forecast_digest": f"fd_{sc}_{cell_skills}",
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1])
            _patch_cand(tools.work / "candidates" / "a", "zero cell test", "zc = 1")

            inc_naive = {b1.task.id: _rep(0.0, [0.0, 0.0, 0.0, 0.0])}
            # 1a) V28 P1-2: 1/4 (25%) zero cells on a strongly improving task (+0.20 >= +0.01 over naive, cov=1.0,
            #     0 errors) downgrades to diagnostic advisory warning instead of hard-blocking!
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_naive),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.20, [0.25, 0.28, 0.27, 0.0])}),
            ):
                r_adv = tools.check_candidate("a")
            self.assertTrue(r_adv["ok"], r_adv.get("problems"))
            self.assertTrue(any("收缩回持续性基线提醒" in w for w in r_adv.get("warnings") or ()), r_adv)

            # 1b) Severe >75% (4/5 = 80%) zero-cell collapse OR non-improving (+0.005 < +0.01) STILL hard-blocks!
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_naive),
                patch.object(
                    tools,
                    "_judge_template",
                    return_value={b1.task.id: _rep(0.20, [0.99, 0.0, 0.0, 0.0, 0.0])},
                ),
            ):
                r_blk = tools.check_candidate("a")
            self.assertFalse(r_blk["ok"])
            self.assertTrue(any("零技能格塌陷" in p for p in r_blk["problems"]), r_blk["problems"])

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_naive),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.005, [0.02, 0.02, 0.0, 0.0])}),
            ):
                r_noimp = tools.check_candidate("a")
            self.assertFalse(r_noimp["ok"])
            self.assertTrue(any("零技能格塌陷" in p for p in r_noimp["problems"]), r_noimp["problems"])

            # 2) Non-naive candidate with 1/5 (20% < 25%) zero cells -> PASSES
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_naive),
                patch.object(
                    tools,
                    "_judge_template",
                    return_value={b1.task.id: _rep(0.20, [0.25, 0.25, 0.25, 0.25, 0.0])},
                ),
            ):
                r_low = tools.check_candidate("a")
            self.assertTrue(r_low["ok"], r_low.get("problems"))

            # 3) Non-naive incumbent ALREADY has 2/4 zero cells -> 2/4 exempt, 3/4 blocked
            inc_non_naive = {b1.task.id: _rep(0.15, [0.30, 0.30, 0.0, 0.0])}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_non_naive),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.16, [0.32, 0.32, 0.0, 0.0])}),
            ):
                r_exempt = tools.check_candidate("a")
            self.assertTrue(r_exempt["ok"], r_exempt.get("problems"))
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_non_naive),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.08, [0.32, 0.0, 0.0, 0.0])}),
            ):
                r_worse = tools.check_candidate("a")
            self.assertFalse(r_worse["ok"])
            self.assertTrue(any("零技能格塌陷" in p for p in r_worse["problems"]), r_worse["problems"])

    def test_horizon_aliasing_gate_catches_singleton_overwrite_and_ignores_persistence(self) -> None:
        # 1) Direct unit check on _horizon_aliasing_findings
        n = 16
        obs = np.vstack([np.linspace(1.0, 5.0, n), np.linspace(1.2, 5.5, n)])
        base = np.vstack([np.linspace(0.9, 4.9, n), np.linspace(0.9, 4.9, n)])
        stage = StageData(
            name="calibration_uq",
            origins=SimpleNamespace(size=n, time=np.arange(n, dtype=np.int64)),  # type: ignore[arg-type]
            cells=(Cell("y", 1), Cell("y", 3)),
            observed=obs,
            baseline=base,
            blocks=np.repeat(np.arange(4, dtype=np.int64), 4),
            scales=np.array([1.0, 1.0]),
            weights=np.array([0.5, 0.5]),
        )
        # Identical h=1 and h=3 non-persistence predictions -> flagged!
        same_h = np.linspace(1.1, 5.2, n)
        ev_alias = Evaluation(Genome("alias", {}), stage, np.vstack([same_h, same_h]), np.zeros(2, dtype=np.int64))
        self.assertTrue(_horizon_aliasing_findings({"t0": ev_alias}))
        # Distinct h=1 and h=3 predictions -> clean!
        ev_good = Evaluation(
            Genome("good", {}), stage, np.vstack([same_h, same_h + 0.15]), np.zeros(2, dtype=np.int64)
        )
        self.assertEqual(_horizon_aliasing_findings({"t0": ev_good}), [])
        # Naive persistence (pred == base) -> NOT flagged!
        ev_naive = Evaluation(Genome("naive", {}), stage, base.copy(), np.zeros(2, dtype=np.int64))
        self.assertEqual(_horizon_aliasing_findings({"t0": ev_naive}), [])

        # 2) End-to-end check_candidate blocks horizon-aliased predictor (g2b/g5b _FAMILIES bug)
        bench = _make_action_bench(task_id="v20.halias@1", horizons=(1, 3), days=60, seed_val=55)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench])
            aliased_code = (
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        ex = np.zeros(3) if future is None else "
                "np.nan_to_num(np.asarray(future['exog_env'], dtype=float), nan=0.0)\n"
                "        ac = np.zeros(3) if future is None else "
                "np.nan_to_num(np.asarray(future['act_ctrl'], dtype=float), nan=0.0)\n"
                "        # Bug: identical forecast value across h=1 and h=3 (overwritten singleton weights)\n"
                "        val = float(10.0 + 0.8 * ex[-1] - 1.5 * ac[-1])\n"
                "        return {t: [val for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
            )
            (tools.work / "candidates" / "a" / "template" / "predictor.py").write_text(aliased_code, encoding="utf-8")
            ht = tools.work / "candidates" / "a" / "harness.toml"
            ht.write_text(
                ht.read_text(encoding="utf-8").replace('summary = "seed"', 'summary = "aliased"'), encoding="utf-8",
            )
            res = tools.check_candidate("a")
            self.assertFalse(res["ok"])
            self.assertTrue(any("Horizon Aliasing" in p for p in res["problems"]), res["problems"])

            # Fixing distinct per-horizon forecasts (schema-driven by column role) -> passes cleanly!
            fixed_code = (
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.env_cols = [\n"
                "            c['name'] for c in spec.get('known_future_specs', []) if c.get('role') == 'environment'\n"
                "        ]\n"
                "        self.act_cols = [\n"
                "            c['name'] for c in spec.get('known_future_specs', []) if c.get('role') == 'action'\n"
                "        ]\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        n_h = max(self.spec['horizons'])\n"
                "        ex = (\n"
                "            np.nan_to_num(np.asarray(future[self.env_cols[0]], dtype=float), nan=0.0)\n"
                "            if (future is not None and self.env_cols and self.env_cols[0] in future)\n"
                "            else np.zeros(n_h)\n"
                "        )\n"
                "        ac = (\n"
                "            np.nan_to_num(np.asarray(future[self.act_cols[0]], dtype=float), nan=0.0)\n"
                "            if (future is not None and self.act_cols and self.act_cols[0] in future)\n"
                "            else np.zeros(n_h)\n"
                "        )\n"
                "        return {\n"
                "            t: [\n"
                "                float(10.0 + 0.8 * ex[min(h - 1, len(ex) - 1)] - 1.5 * ac[min(h - 1, len(ac) - 1)])\n"
                "                for h in self.spec['horizons']\n"
                "            ]\n"
                "            for t in self.spec['targets']\n"
                "        }\n"
            )
            (tools.work / "candidates" / "a" / "template" / "predictor.py").write_text(fixed_code, encoding="utf-8")
            res_ok = tools.check_candidate("a")
            self.assertTrue(res_ok["ok"], res_ok.get("problems"))

    def test_modularity_gate_and_bloat_warnings(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v20.mod@1", dataset="g1"), frame=synthetic_frame(days=20, seed=4),
        )
        ok_rep = {
            bench.task.id: {
                "status": "ok", "score": 0.22, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.5,
                "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": 0.22}], "forecast_digest": "fd_mod",
            }
        }
        inc_rep = {
            bench.task.id: {
                "status": "ok", "score": 0.0, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": 0.0}], "forecast_digest": "fd_inc",
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench])
            cand_dir = tools.work / "candidates" / "a"
            pad_lines = "\n".join(f"_pad_{i} = {i}" for i in range(560))
            _patch_cand(cand_dir, "monolith cand", pad_lines)

            # 1) V31 Pillar 2: 560L predictor.py is NOT hard-blocked (demoted Goodhart cap);
            #    anti-DoS hard block triggers only above TEMPLATE_TOTAL_HARD_MAX_LINES (3500L)!
            self.assertEqual(bloat_warnings(seed().root), [])
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                r_560 = tools.check_candidate("a")
            self.assertTrue(r_560["ok"], r_560.get("problems"))

            # 2a) > 3500L total non-stock template lines -> HARD BLOCKED + bloat_warnings fires
            huge_lines = "\n".join(f"_pad_{i} = {i}" for i in range(3600))
            _patch_cand(cand_dir, "huge cand", huge_lines)
            self.assertTrue(any("过度膨胀" in w for w in bloat_warnings(cand_dir)))
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                r_blk = tools.check_candidate("a")
            self.assertFalse(r_blk["ok"])
            self.assertTrue(any("模板总代码规模硬拦截" in p for p in r_blk["problems"]), r_blk["problems"])

            # 2b) Genuine modular extraction into template/ecotk/ bringing total <= 2500L -> PASSES
            (cand_dir / "template" / "ecotk" / "regime_ops.py").write_text(
                "\n".join(f"_helper_{i} = {i}" for i in range(250)) + "\n", encoding="utf-8"
            )
            seed_pred = (seed().root / "template" / "predictor.py").read_text(encoding="utf-8")
            (cand_dir / "template" / "predictor.py").write_text(
                seed_pred + "\n" + "\n".join(f"_core_{i} = {i}" for i in range(300)) + "\n",
                encoding="utf-8",
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                r_ok = tools.check_candidate("a")
            self.assertTrue(r_ok["ok"], r_ok.get("problems"))

            # 3) Unchanged large predictor.py (only instructions.md changed) -> EXEMPT
            big_inc = _make_custom_harness(
                root / "big_inc",
                name="big_inc",
                predictor_code=pad_lines + "\nclass Predictor:\n    pass\n",
            )
            tools2 = _make_tools(root / "w2", benches=[bench], incumbent=big_inc)
            (tools2.work / "candidates" / "a" / "instructions.md").write_text("# Updated\nNew tip.\n", encoding="utf-8")
            ht2 = tools2.work / "candidates" / "a" / "harness.toml"
            ht2.write_text(
                ht2.read_text(encoding="utf-8").replace('summary = "custom harness"', 'summary = "doc edit"'),
                encoding="utf-8",
            )
            r_exempt = tools2.check_candidate("a")
            self.assertFalse(any("模板模块化硬拦截" in p for p in r_exempt.get("problems", [])))

    def test_frontier_drop_guard_blocks_severe_drop_below_archived_frontier(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="v20.f1@1", dataset="g1"), frame=synthetic_frame(days=20, seed=5))

        def _rep(sc: float) -> dict:
            return {
                "status": "ok", "score": sc, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.5,
                "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": sc}], "forecast_digest": f"fd_{sc}",
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1], frontier_local_scores={"g3b": 0.266})
            _patch_cand(tools.work / "candidates" / "a", "frontier drop test", "fd_v = 1")
            inc_rep = {b1.task.id: _rep(0.0)}

            # V31 Pillar 2: FRONTIER_DROP demoted from hard blocker to advisory warning (unblocking zero-shot shifts).
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.196)}),
            ):
                r_bad = tools.check_candidate("a")
            self.assertTrue(r_bad["ok"], r_bad.get("problems"))
            self.assertTrue(any("前沿回退" in w and "g3b" in w for w in r_bad["warnings"]), r_bad["warnings"])

            # Within 0.05 of frontier (0.240 vs 0.266) -> PASSES cleanly without frontier warning
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value={b1.task.id: _rep(0.240)}),
            ):
                r_ok = tools.check_candidate("a")
            self.assertTrue(r_ok["ok"], r_ok.get("problems"))
            self.assertFalse(any("前沿回退" in w for w in r_ok["warnings"]), r_ok["warnings"])

            # Pre-populated shared_judged for an archived frontier also surfaces deterministic advisory warning
            h_f = _make_custom_harness(root / "h_front", name="g2a", predictor_code="class Predictor:\n    pass\n")
            skey = smoke_cache_key("calibration_uq", template_digest(h_f.root / "template"), (b1.digest,), Limits())
            tools_shared = _make_tools(
                root / "w_shared",
                benches=[b1],
                archived={"g2a": h_f},
                shared_judged={skey: {b1.task.id: _rep(0.300)}},
            )
            _patch_cand(tools_shared.work / "candidates" / "a", "frontier shared test", "fd_v = 2")
            with (
                patch.object(tools_shared, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools_shared, "_judge_template", return_value={b1.task.id: _rep(0.200)}),
            ):
                r_shared_bad = tools_shared.check_candidate("a")
            self.assertTrue(r_shared_bad["ok"], r_shared_bad.get("problems"))
            self.assertTrue(
                any("前沿回退" in w and "g2a" in w for w in r_shared_bad["warnings"]),
                r_shared_bad["warnings"],
            )

    def test_generic_target_stem_hardcoding_guard(self) -> None:
        # Synthetic domain-agnostic task with 4 distinct entity-like targets
        bench = _make_action_bench(
            task_id="v20.stems@1",
            dataset="synth_multi",
            targets=("log_alphaent", "log_betaent", "log_gammaent", "log_deltaent"),
            seed_val=61,
        )
        # 1) forbidden_terms remains untouched (no column name collision!)
        forb_low = {t.lower() for t in forbidden_terms([bench.task])}
        self.assertNotIn("log_alphaent", forb_low)
        stems = extract_target_stem_groups([bench.task])
        self.assertIn("alphaent", stems["log_alphaent"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench])
            cand_dir = tools.work / "candidates" / "a"

            # 2) Hardcoded dict embedding 3+ target stems -> BLOCKED in check_candidate!
            prior_code = (
                "SIGN_PRIOR = {\n"
                "    ('alphaent', 'env_a'): -1,\n"
                "    ('betaent', 'env_b'): 1,\n"
                "    ('gammaent', 'env_c'): 1,\n"
                "}\n"
            )
            _patch_cand(cand_dir, "hardcoded priors", prior_code)
            probs = target_stem_hardcoding_problems(cand_dir, [bench.task])
            self.assertTrue(probs)
            self.assertIn("硬编码目标列", probs[0])

            ok_rep = {
                bench.task.id: {
                    "status": "ok", "score": 0.25, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "", "cells": [{"cell": "log_alphaent@1", "skill": 0.25}],
                    "forecast_digest": "fd_prior",
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                res_blk = tools.check_candidate("a")
            self.assertFalse(res_blk["ok"])
            self.assertTrue(any("硬编码目标列" in p for p in res_blk["problems"]), res_blk["problems"])

            # 3) Benign generic code (generic strings, short <= 3 char strings, docstrings only) -> NEVER flagged!
            clean_dir = root / "clean_tpl"
            copy_tree(seed().root, clean_dir)
            (clean_dir / "template" / "predictor.py").write_text(
                '"""Docstring mentioning alphaent betaent gammaent deltaent must not trigger."""\n'
                "KEYS = ['time', 'y', 'target', 'action', 'residual', 'history_tail', 'a1', 'b2', 'c3']\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n",
                encoding="utf-8",
            )
            self.assertEqual(target_stem_hardcoding_problems(clean_dir, [bench.task]), [])


# ---------------------------------------------------------------------------
# 5. [P0/P1] OOD-inclusive _fast_benches, sticky auto_fast_track, evolver.md
# ---------------------------------------------------------------------------


class TestV20FastBenchesStickyFastTrackAndPrompt(unittest.TestCase):
    def test_fast_benches_includes_ood_and_worst_gap_tasks_while_preserving_plain_fast(self) -> None:
        base_f = synthetic_frame(days=20, seed=7)

        def _b(tid: str, ds: str) -> Bench:
            return synthetic_bench(task=synthetic_task(id=tid, dataset=ds), frame=base_f)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) 4-task @2-style suite (2 groups x [base, OOD]) -> ALL 4 tasks included!
            b_4 = [_b("ds1.t@1", "ds1"), _b("ds1.t@1:OOD_A", "ds1"), _b("ds2.t@1", "ds2"), _b("ds2.t@1:OOD_A", "ds2")]
            t4 = _make_tools(root / "t4", benches=b_4)
            self.assertEqual([b.task.id for b in t4._fast_benches()], [b.task.id for b in b_4])

            # 2) 8-task cross-domain-style suite (4 groups x [base, OOD]) -> 1 representative per group
            #    (4 tasks, prioritizing OOD/deficit tasks so 1 parallel wave fits under branch_workers=4)
            b_8 = [
                _b("g1@1", "g1"), _b("g1@1:OOD_A", "g1"),
                _b("g2@1", "g2"), _b("g2@1:OOD_A", "g2"),
                _b("g3@1", "g3"), _b("g3@1:OOD_A", "g3"),
                _b("g4@1", "g4"), _b("g4@1:OOD_A", "g4"),
            ]
            t8 = _make_tools(root / "t8", benches=b_8)
            fast8 = [b.task.id for b in t8._fast_benches()]
            self.assertEqual(len(fast8), 4)
            for grp in ("g1", "g2", "g3", "g4"):
                self.assertIn(f"{grp}@1:OOD_A", fast8)

            # 3) Large 12-task suite (3 groups x [base, OOD_A, OOD_B, OOD_C]) -> picks worst-gap/OOD rep per group
            b_12 = [
                _b(f"grp{g}@1{suf}", f"grp{g}")
                for g in (1, 2, 3)
                for suf in ("", ":OOD_A", ":OOD_B", ":OOD_C")
            ]
            t12 = _make_tools(
                root / "t12",
                benches=b_12,
                agent_local_baseline={"grp1@1:OOD_C": 0.35, "grp1@1:OOD_A": 0.20, "grp1@1:OOD_B": 0.20},
            )
            t12._incumbent_smoke = {
                "grp1@1": {"status": "ok", "score": 0.20},
                "grp1@1:OOD_A": {"status": "ok", "score": 0.20},
                "grp1@1:OOD_B": {"status": "ok", "score": 0.20},
                "grp1@1:OOD_C": {"status": "ok", "score": 0.10},  # largest deficit (-0.25)
            }
            fast12 = [b.task.id for b in t12._fast_benches()]
            self.assertEqual(len(fast12), 3)
            self.assertIn("grp1@1:OOD_C", fast12)

            # 4) Plain non-OOD synthetic suite with no baseline gap -> still 1 per group
            b_plain = [_b("g1_ep1", "alpha"), _b("g1_ep2", "alpha"), _b("g2_ep1", "beta"), _b("g2_ep2", "beta")]
            t_plain = _make_tools(root / "t_plain", benches=b_plain)
            self.assertEqual([b.task.id for b in t_plain._fast_benches()], ["g1_ep1", "g2_ep1"])

    def test_sticky_auto_fast_track_force_template_only_blocks_shell_edits_and_preserves_reset(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v20.ft@1", dataset="g1"), frame=synthetic_frame(days=20, seed=8),
        )
        ok_rep = {
            bench.task.id: {
                "status": "ok", "score": 0.25, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": 0.25}], "forecast_digest": "fd_ft",
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_custom_harness(root / "inc", name="inc", instructions="# Clean Incumbent\nKeep this.\n")
            arch = _make_custom_harness(
                root / "arch",
                name="g1a",
                instructions="# Old Stale Archive\nDo not copy.\n",
                lessons="# Old lessons\nStale.\n",
            )
            tools = _make_tools(
                root / "w",
                benches=[bench],
                incumbent=inc,
                archived={"g1a": arch},
                fast_track_active=True,
                force_template_only=True,
            )

            # 1a) V31 Pillar 2 + V32 O8: bounded linted memory/lessons.md (<= 40L) paired with a
            #     substantive template/ edit (distinct forecast_digest) IS allowed even under
            #     force_template_only=True, while instructions.md or >40L lessons IS HARD BLOCKED!
            cand_a = tools.work / "candidates" / "a"
            (cand_a / "template" / "predictor.py").write_text(
                (cand_a / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# edit_ft = 1\n",
                encoding="utf-8",
            )
            (cand_a / "memory").mkdir(parents=True, exist_ok=True)
            (cand_a / "memory" / "lessons.md").write_text("# Bounded empirical note\n", encoding="utf-8")
            cand_rep = {bench.task.id: {**ok_rep[bench.task.id], "forecast_digest": "fd_ft_new"}}
            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                res_lessons_ok = tools.check_candidate("a")
            self.assertTrue(res_lessons_ok["ok"], res_lessons_ok.get("problems"))

            # 1b) Editing instructions.md under force_template_only=True IS HARD BLOCKED
            (cand_a / "instructions.md").write_text("# Unauthorized bootstrap edit\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                res_blk = tools.check_candidate("a")
            self.assertFalse(res_blk["ok"])
            self.assertTrue(any("force_template_only=True" in p for p in res_blk["problems"]), res_blk["problems"])

            # 2) reset_candidate(scope="full") under force_template_only=True forces scope="template" & preserves shell
            rst = tools.reset_candidate("a", "g1a", scope="full")
            self.assertEqual(rst["scope"], "template")
            self.assertEqual(
                (cand_a / "instructions.md").read_text(encoding="utf-8"),
                (inc.root / "instructions.md").read_text(encoding="utf-8"),
            )
            self.assertFalse((cand_a / "memory" / "lessons.md").exists())

    def test_evolver_md_and_brief_enforce_rewrite_escape_hatch_regime_lessons_and_modularity(self) -> None:
        md = Path("src/ecogym/evolution/evolver.md").read_text(encoding="utf-8")
        # V31 Pillar 4: principle-driven evolver.md preserves scientific discipline & rewrite escape hatch
        # while deleting rigid V20 300-450/550L monolith threats and prohibitive lesson wording.
        self.assertIn("TASK.md", md)
        self.assertIn("keep_start", md)
        self.assertIn("memory/lessons.md", md)
        self.assertIn("template/ecotk/", md)
        self.assertLessEqual(len(md), 4200)

        # EVOLVE.md brief must also stop instructing premature 2-attempt keep_start
        bench = _make_action_bench(task_id="v20.br@1", days=20, seed_val=9)
        fake_suite = SimpleNamespace(gates=SuiteGates())
        brief_txt = brief(
            generation=2,
            suite=fake_suite,  # type: ignore[arg-type]
            tasks=[bench.task],
            benches={bench.task.id: bench},
            names=("a", "b"),
            repeats=2,
            episode_minutes=30.0,
            episode_tokens=1_000_000,
            model=None,
            incumbent=seed(),
            limits=Limits(),
            forbidden=(),
            minutes=45.0,
            tokens=6_000_000,
            deadline=clock.now() + 2700.0,
        )
        self.assertNotIn("若前 2 次本地实验均无净增益，应及早停止并直接保留起始模板", brief_txt)
        self.assertIn("TASK.md", brief_txt)

    def test_frontier_blend_reference_propagates_session_cancelled_on_pre_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = _make_action_bench(task_id="v20.cancel_pre@1", days=20, seed_val=13)
            inc = seed()
            arch_dir = root / "arch_g1a"
            copy_tree(inc.root, arch_dir)
            (arch_dir / "template" / "predictor.py").write_text(
                (arch_dir / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# frontier_var = 1\n",
                encoding="utf-8",
            )
            arch_h = SimpleNamespace(name="g1a", digest="d_g1a_cancel_pre", root=arch_dir)
            tools = _make_tools(root / "w", benches=[bench], incumbent=inc, archived={"g1a": arch_h})
            ok_uq = {bench.task.id: {"status": "ok", "score": 0.42, "coverage": 1.0}}

            # Session cancellation (budget_event unset) must propagate out of _judge_template_pre
            with (
                patch.object(tools, "_judge_template", return_value=ok_uq),
                patch.object(tools, "_judge_template_pre", side_effect=Cancelled("session stop")),
                self.assertRaises(Cancelled),
            ):
                tools._resolve_frontier_blend_reference(
                    [bench], [bench], folder=root / "f_cancel", budget_event=threading.Event()
                )

            # Budget-driven cancellation (budget_event set) must NOT crash; returns frontier choice gracefully
            b_ev = threading.Event()

            def _pre_budget_cancel(*_args, **_kwargs):
                b_ev.set()
                raise Cancelled("per-call budget reached")

            with (
                patch.object(tools, "_judge_template", return_value=ok_uq),
                patch.object(tools, "_judge_template_pre", side_effect=_pre_budget_cancel),
            ):
                res = tools._resolve_frontier_blend_reference(
                    [bench], [bench], folder=root / "f_budget", budget_event=b_ev
                )
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res[0], "g1a")

    def test_frontier_disqualification_excludes_overfit_and_probe_failing_archive_candidates(self) -> None:
        from ecogym.evolution.evolver import _is_disqualified_frontier_candidate, _smoke_reports_have_gate_failure

        # Valid stepping stone (positive hidden delta, no gate failures) -> NOT disqualified
        self.assertFalse(
            _is_disqualified_frontier_candidate({
                "status": "not_adopted",
                "smoke": {"probes": {"passed": True, "pass_rate": 0.9}},
                "decision": {"adopted": False, "delta": 0.04, "reason": "interval_crosses_zero"},
            })
        )
        # Disqualified cases: probe failure, diagnostic failure, negative hidden delta, rejected status
        self.assertTrue(
            _is_disqualified_frontier_candidate({
                "status": "not_adopted",
                "decision": {"adopted": False, "delta": 0.05, "reason": "probe_regression"},
            })
        )
        self.assertTrue(
            _is_disqualified_frontier_candidate({
                "status": "not_adopted",
                "decision": {"adopted": False, "delta": -0.08, "reason": "below_incumbent"},
            })
        )
        self.assertTrue(
            _is_disqualified_frontier_candidate({
                "status": "not_adopted",
                "smoke": {"probes": {"passed": False, "pass_rate": 0.2}},
            })
        )
        self.assertTrue(_is_disqualified_frontier_candidate({"status": "rejected"}))
        self.assertTrue(_smoke_reports_have_gate_failure({"t1": {"status": "ok", "probes": {"passed": False}}}))
        self.assertFalse(_smoke_reports_have_gate_failure({"t1": {"status": "ok", "probes": {"passed": True}}}))

        # End-to-end EvolverTools.__init__ respects excluded_frontier_digests and probe-failing shared_judged
        b1 = synthetic_bench(
            task=synthetic_task(id="v20.fdisq@1", dataset="g1"), frame=synthetic_frame(days=20, seed=7)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_bad = _make_custom_harness(root / "h_bad", name="g1bad", predictor_code="class Predictor:\n    pass\n")
            h_pfail = _make_custom_harness(
                root / "h_pfail", name="g1pfail", predictor_code="class Predictor:\n    x=1\n"
            )
            skey_bad = smoke_cache_key(
                "calibration_uq", template_digest(h_bad.root / "template"), (b1.digest,), Limits()
            )
            skey_pf = smoke_cache_key(
                "calibration_uq", template_digest(h_pfail.root / "template"), (b1.digest,), Limits()
            )
            ok_rep_hi = {
                b1.task.id: {
                    "status": "ok", "score": 0.45, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.5,
                    "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": 0.45}], "forecast_digest": "fd_hi",
                }
            }
            pfail_rep_hi = {
                b1.task.id: {
                    "status": "ok", "score": 0.48, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.5,
                    "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": 0.48}],
                    "probes": {"passed": False, "pass_rate": 0.25}, "forecast_digest": "fd_pf",
                }
            }
            tools = _make_tools(
                root / "w",
                benches=[b1],
                archived={"g1bad": h_bad, "g1pfail": h_pfail},
                shared_judged={skey_bad: ok_rep_hi, skey_pf: pfail_rep_hi},
                excluded_frontier_digests={h_bad.digest},
            )
            self.assertEqual(tools.frontier_local_scores, {})

    def test_evaluate_probe_template_cleans_temp_folder_on_frontier_cancelled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = _make_action_bench(task_id="v20.clean_cancel@1", days=20, seed_val=19)
            inc = seed()
            arch_dir = root / "arch_g1a"
            copy_tree(inc.root, arch_dir)
            (arch_dir / "template" / "predictor.py").write_text(
                (arch_dir / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# f_clean = 1\n",
                encoding="utf-8",
            )
            arch_h = SimpleNamespace(name="g1a", digest="d_g1a_clean", root=arch_dir)
            tools = _make_tools(root / "w", benches=[bench], incumbent=inc, archived={"g1a": arch_h})
            created_folders: list[Path] = []

            def _cancel_after_mkdir(_ab, _pb, *, folder, **_kw):
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "marker.txt").write_text("temp", encoding="utf-8")
                created_folders.append(folder)
                raise Cancelled("session aborted during frontier pre-warm")

            with (
                patch.object(tools, "incumbent_smoke", return_value={bench.task.id: {"status": "ok", "score": 0.0}}),
                patch.object(tools, "_resolve_frontier_blend_reference", side_effect=_cancel_after_mkdir),
                self.assertRaises(Cancelled),
            ):
                tools._evaluate_probe_template(inc.root / "template", label="cand_clean", scope="full")
            self.assertEqual(len(created_folders), 1)
            self.assertFalse(created_folders[0].exists(), f"temp folder leaked: {created_folders[0]}")


if __name__ == "__main__":
    unittest.main()
