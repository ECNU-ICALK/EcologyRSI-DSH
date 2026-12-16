"""Comprehensive tests for v16 autonomous Mode B evolver, discovery blueprints, prompt gating, and probe gate."""

from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import (
    ArtifactStore,
    ModelToolsConfig,
    ModelToolsContext,
)
from ecogym.episodes.runner import EpisodeConfig, _episode_prompt
from ecogym.episodes.sandbox import discover_runtime
from ecogym.episodes.workspace import task_brief
from ecogym.evolution import evolver
from ecogym.evolution.discovery import (
    AUTONOMOUS_MODE_B_DISCOVERY_PROMPT,
    DISCOVERY_PROMPT,
    _sanitized_task_profiles,
    discover_methods,
    method_guidance,
)
from ecogym.evolution.evidence import model_artifacts_summary
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _evaluate_probe_gate_compat,
    brief,
    run_evolver,
)
from ecogym.evolution.fold import fold
from ecogym.harness import Harness, normalize, resolve
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


class _FakeFrame:
    """Minimal pandas-DataFrame-like table for sandboxed predictor unit tests without pandas."""

    def __init__(self, cols: dict[str, list[float]]) -> None:
        self._cols = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}
        self.columns = list(cols.keys())
        self._n = len(next(iter(self._cols.values()))) if self._cols else 0

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, key: str):
        arr = self._cols[key]
        return SimpleNamespace(to_numpy=lambda dtype=np.float64, copy=False: np.asarray(arr, dtype=dtype))

    @property
    def iloc(self):
        frame = self

        class _Iloc:
            def __getitem__(self, sl):
                return _FakeFrame({k: list(v[sl]) for k, v in frame._cols.items()})

        return _Iloc()

    def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
        if not self.columns:
            return np.empty((self._n, 0), dtype=dtype)
        mat = np.column_stack([self._cols[c] for c in self.columns]).astype(dtype, copy=copy)
        return mat


def _make_harness(root: Path, *, name: str = "h0", predictor_code: str | None = None) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "test harness {name}"\n'
        '[agent]\nmodel = "deepseek-v4-flash"\nreasoning_effort = "low"\nweb_search = false\n'
        'subagent_depth = 0\nparallel_tool_calls = 4\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Instructions\nSolve cleanly.\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    code = predictor_code or (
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
        "            v = float(s[-1]) if s.size and np.isfinite(s[-1]) else 0.0\n"
        "            out[t] = [v for _ in self.spec['horizons']]\n"
        "        return out\n"
    )
    (tpl / "predictor.py").write_text(code, encoding="utf-8")
    return normalize(root, name=name, parent="", author="test")


def _make_tools(
    root: Path,
    *,
    bench,
    model_context=None,
    events_log=None,
    suite_gates=None,
    others=(),
) -> EvolverTools:
    inc = _make_harness(root / "incumbent")
    cand = root / "work" / "candidates" / "a"
    _make_harness(cand, name="cand_a")
    (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
    (root / "work" / "proposals" / "a.md").write_text(
        "This is a detailed candidate proposal explaining the structural model improvement.\n",
        encoding="utf-8",
    )
    (root / "work" / "variants").mkdir(parents=True, exist_ok=True)
    logged = events_log if events_log is not None else []
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=["a"],
        tag="v16",
        smoke=bench,
        others=others,
        runtime=discover_runtime(),
        limits=Limits(),
        forbidden=("forbidden_domain_term",),
        deadline=clock.now() + 1200.0,
        usage=lambda: {"tokens": 0},
        event=lambda kind, body: logged.append((kind, body)),
        generation=1,
        model_context=model_context,
        suite_gates=suite_gates,
    )


class _V2ContractArtifactStore(ArtifactStore):
    """Subclass mimicking @modeb-runtime's v2 ArtifactStore.save contract (#13) for contract tests."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.saved_calls: list[dict] = []

    def save(
        self,
        *args,
        model_def=None,
        inference_track: str | None = None,
        device_used: str = "",
        **kwargs,
    ) -> dict:
        self.saved_calls.append({
            "model_def": Path(model_def).name if model_def is not None else None,
            "inference_track": inference_track,
            "device_used": device_used,
            "weights_filename": kwargs.get("weights_filename"),
        })
        manifest = super().save(*args, **kwargs)
        extra_meta = {}
        if model_def is not None:
            extra_meta["model_def_file"] = "model_def.py"
        if inference_track:
            extra_meta["inference_track"] = inference_track
        if device_used:
            extra_meta["device_used"] = device_used
        if extra_meta:
            manifest = {**manifest, **extra_meta}
        return manifest


class CustomTrainerV2FutureAndTracksTests(unittest.TestCase):
    def test_custom_trainer_receives_v2_fit_future_and_exports_track2_with_auto_oof_and_probes(self) -> None:
        frame = synthetic_frame(days=30, seed=7)
        task = synthetic_task(
            id="syn_ctrl_v2@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = _V2ContractArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=3,
                ),
                run_id="evo:v16_t2",
                generation=1,
                artifacts=art_store,
            )
            events_log: list[tuple[str, dict]] = []
            tools = _make_tools(root / "w", bench=bench, model_context=ctx, events_log=events_log)

            # Custom trainer verifies ecogym.prefix-data/2 + fit_future + writes Track-2 model_def.py + weights.npz
            script = tools.work / "train_track2.py"
            script.write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "data_dir, out_dir = pathlib.Path(args.data_dir), pathlib.Path(args.output_dir)\n"
                "manifest = json.loads((data_dir / 'manifest.json').read_text())\n"
                "assert manifest['schema'] == 'ecogym.prefix-data/2', manifest['schema']\n"
                "t0 = manifest['tasks'][0]\n"
                "assert t0['has_future'] is True, t0\n"
                "assert t0['future_columns'] == ['x'], t0['future_columns']\n"
                "d = np.load(data_dir / t0['npz'], allow_pickle=False)\n"
                "assert 'fit_future' in d, list(d.keys())\n"
                "assert d['fit_future'].ndim == 3 and d['fit_future'].shape[0] == d['values'].shape[0]\n"
                "assert d['fit_future'].shape[2] == 1\n"
                "assert np.isnan(d['fit_future'][-1, -1, 0]), 'boundary future must be strictly NaN'\n"
                "np.savez(out_dir / 'weights.npz', scale=np.array([1.0], dtype=np.float32))\n"
                "(out_dir / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    return {t: [0.0 for _ in spec[\"horizons\"]] for t in spec[\"targets\"]}\\n'\n"
                ")\n"
                "(out_dir / 'metrics.json').write_text(json.dumps({\n"
                "    'device_used': 'cuda:0', 'train_loss': 0.12, 'val_loss': 0.15\n"
                "}))\n",
                encoding="utf-8",
            )

            seen_eval_calls: list[dict] = []

            def fake_eval_probe(tpl_dir, *, label, scope, run_probes=None, **_kw):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                seen_eval_calls.append({"label": label, "scope": scope, "run_probes": run_probes, "src": src})
                return {
                    "status": "ok",
                    "mean": 0.28,
                    "gain": 0.04,
                    "pre_mean": 0.25,
                    "pre_gain": 0.03,
                    "walk_forward_gain": 0.035,
                    "err_corr": 0.74,
                    "blend_w": 0.4,
                    "blend_pre_gain": 0.045,
                    "blend_uq_gain": 0.055,
                    "blend_wf_gain": 0.05,
                    "probes": {
                        "tasks": 1,
                        "evaluated_tasks": 1,
                        "passed": True,
                        "pass_rate": 0.92,
                        "failed_tasks": {},
                    },
                    "scope": scope,
                    "tasks_evaluated": [bench.task.id],
                }

            with patch.object(tools, "_evaluate_probe_template", side_effect=fake_eval_probe):
                res = tools.train_standalone_model(
                    "custom_world_v1",
                    "custom_ode",
                    "train_track2.py",
                    eval_scope="fast",
                )

            self.assertTrue(res["ok"])
            self.assertEqual(res["device_used"], "cuda")
            self.assertEqual(res["inference_track"], "sandbox_py")
            # Forwarded exact v2 ArtifactStore.save kwargs (#13)
            self.assertEqual(len(art_store.saved_calls), 1)
            self.assertEqual(art_store.saved_calls[0]["model_def"], "model_def.py")
            self.assertEqual(art_store.saved_calls[0]["inference_track"], "sandbox_py")
            self.assertEqual(art_store.saved_calls[0]["device_used"], "cuda")
            # Auto OOF + counterfactual probe evaluation ran automatically!
            self.assertEqual(len(seen_eval_calls), 1)
            self.assertTrue(seen_eval_calls[0]["run_probes"])
            self.assertIn("predict_artifact", seen_eval_calls[0]["src"])
            self.assertIn("'future'", seen_eval_calls[0]["src"])
            # Metrics persisted to event & rendered into evidence/model_artifacts.md
            self.assertEqual(len(events_log), 1)
            ev_kind, ev_body = events_log[0]
            self.assertEqual(ev_kind, "evolver_model_trained")
            self.assertEqual(ev_body["device_used"], "cuda")
            self.assertEqual(ev_body["inference_track"], "sandbox_py")
            self.assertEqual(ev_body["metrics"]["probe_pass_rate"], 0.92)
            self.assertEqual(ev_body["metrics"]["walk_forward_gain"], 0.035)
            self.assertEqual(ev_body["metrics"]["err_corr"], 0.74)
            self.assertEqual(ev_body["metrics"]["blend_wf_gain"], 0.05)

            ledger_path = root / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                db.append("evo:v16_t2", "evolve_started", {
                    "seed": {"digest": "s0", "name": "seed"},
                    "suite": {"id": "demo", "train": [bench.task.id]},
                    "config": {"model_tools_enabled": True, "model_pretrained_enabled": False},
                })
                db.append("evo:v16_t2", "round_started", {"generation": 1, "incumbent": "s0"})
                db.append("evo:v16_t2", ev_kind, ev_body)
                view = fold(db.events("evo:v16_t2"))
            md = model_artifacts_summary(view)
            self.assertIn("wf=+0.0350", md)
            self.assertIn("err_corr=0.740", md)
            self.assertIn("blend_wf=+0.0500", md)
            self.assertIn("device_used=cuda", md)
            self.assertIn("inference_track=sandbox_py", md)
            self.assertIn("probe_pass_rate=0.92", md)

    def test_custom_trainer_track1_onnx_priority_and_invalid_model_def_rejected(self) -> None:
        bench = synthetic_bench()  # v1 task without known_future_roles (backward compatibility!)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = _V2ContractArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=3,
                ),
                run_id="evo:v16_t1",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root / "w", bench=bench, model_context=ctx)

            # 1) Track-1 .onnx takes primary weight over auxiliary .npz and triggers auto OOF eval
            onnx_script = tools.work / "train_onnx.py"
            onnx_script.write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "data_dir, out_dir = pathlib.Path(args.data_dir), pathlib.Path(args.output_dir)\n"
                "manifest = json.loads((data_dir / 'manifest.json').read_text())\n"
                "assert manifest['schema'] == 'ecogym.prefix-data/2'\n"
                "assert manifest['tasks'][0]['has_future'] is False\n"
                "assert manifest['tasks'][0]['future_columns'] == []\n"
                "d = np.load(data_dir / manifest['tasks'][0]['npz'], allow_pickle=False)\n"
                "assert 'time' in d and 'values' in d and 'fit_future' not in d\n"
                "(out_dir / 'model.onnx').write_bytes(b'\\x08\\x07ONNX_STUB')\n"
                "np.savez(out_dir / 'weights.npz', aux=np.array([1.0], dtype=np.float32))\n"
                "(out_dir / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                encoding="utf-8",
            )
            eval_called = []
            with patch.object(
                tools,
                "_evaluate_probe_template",
                side_effect=lambda *a, **kw: (eval_called.append(True), {"status": "ok", "mean": 0.21})[1],
            ):
                res = tools.train_standalone_model("tide_onnx_v1", "custom_tide", "train_onnx.py")
            self.assertTrue(res["ok"])
            self.assertEqual(res["inference_track"], "onnx")
            self.assertEqual(res["device_used"], "cpu")
            self.assertEqual(art_store.saved_calls[0]["weights_filename"], "model.onnx")
            self.assertEqual(art_store.saved_calls[0]["inference_track"], "onnx")
            self.assertEqual(len(eval_called), 1)

            # 2) Malformed model_def.py (missing def predict) rejected cleanly & refunds train budget
            bad_md = tools.work / "train_bad_md.py"
            bad_md.write_text(
                "import argparse, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "out_dir = pathlib.Path(args.output_dir)\n"
                "np.savez(out_dir / 'weights.npz', w=np.zeros(1))\n"
                "(out_dir / 'model_def.py').write_text('def not_predict(): return 1\\n')\n",
                encoding="utf-8",
            )
            before_rem = ctx.train_budget_remaining
            with self.assertRaisesRegex(ToolError, "def predict"):
                tools.train_standalone_model("bad_md_v1", "custom_neural", "train_bad_md.py")
            self.assertEqual(ctx.train_budget_remaining, before_rem)

            # 3) Broken symlink model_def.py and symlinked output/ directory are rejected cleanly
            broken_link = tools.work / "train_broken_md_symlink.py"
            broken_link.write_text(
                "import argparse, os, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "out_dir = pathlib.Path(args.output_dir)\n"
                "np.savez(out_dir / 'weights.npz', w=np.zeros(1))\n"
                "os.symlink('/nonexistent/target.py', out_dir / 'model_def.py')\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ToolError, "symlinks forbidden"):
                tools.train_standalone_model("broken_md_v1", "custom_neural", "train_broken_md_symlink.py")
            self.assertEqual(ctx.train_budget_remaining, before_rem)

            # 4) Leading-underscore kind is rejected BEFORE consuming training budget (aligned with ArtifactStore)
            with self.assertRaisesRegex(ToolError, "starting with a letter"):
                tools.train_standalone_model("bad_kind_v1", "_private_kind", "train_onnx.py")
            self.assertEqual(ctx.train_budget_remaining, before_rem)

    def test_custom_artifact_probe_template_normalizes_dict_and_ndarray_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl"
            EvolverTools._render_custom_artifact_probe_template(
                tpl_dir, "a" * 64, "custom_tide", "art_tide", context_length=16
            )
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
            fake_mod = SimpleNamespace()
            ns: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": fake_mod}):
                exec(compile(src, "predictor.py", "exec"), ns)
            spec = {"targets": ["y1", "y2"], "horizons": [1, 6]}
            hist = _FakeFrame({"y1": [1.0, 2.0, 3.0], "y2": [4.0, 5.0, 6.0]})
            fut = _FakeFrame({"u": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]})
            pred = ns["Predictor"](spec)

            # 1) Dict return
            seen = []

            def fake_predict_dict(digest, payload, *, future=None, spec=None):
                seen.append((digest, set(payload.keys()), future is not None, spec))
                return {"y1": [3.5, 4.0], "y2": [6.5, 7.0]}

            fake_mod.predict_artifact = fake_predict_dict
            out1 = pred.forecast(hist, future=fut)
            self.assertEqual(out1, {"y1": [3.5, 4.0], "y2": [6.5, 7.0]})
            self.assertIn("future", seen[0][1])
            self.assertTrue(seen[0][2])

            # 2) ndarray (1, n_t, n_h) return with pre-merge signature (no future kwarg)
            def fake_predict_arr(digest, payload, spec=None):
                del digest, payload, spec
                return np.array([[[3.1, 3.2], [6.1, 6.2]]], dtype=np.float64)

            fake_mod.predict_artifact = fake_predict_arr
            out2 = pred.forecast(hist, future=fut)
            self.assertEqual(out2, {"y1": [3.1, 3.2], "y2": [6.1, 6.2]})

            # 3) Track-1 ONNX mode omits duplicate 'values' alias so 2-input ONNX binds history_tail + future cleanly
            onnx_tpl = Path(tmp) / "tpl_onnx"
            EvolverTools._render_custom_artifact_probe_template(
                onnx_tpl, "b" * 64, "custom_tide", "art_onnx", context_length=16, include_values_alias=False
            )
            onnx_src = (onnx_tpl / "predictor.py").read_text(encoding="utf-8")
            onnx_seen: list[set[str]] = []
            fake_onnx_mod = SimpleNamespace(
                predict_artifact=lambda digest, payload, *, future=None, spec=None: (
                    onnx_seen.append(set(payload.keys())),
                    {"y1": [1.0, 2.0], "y2": [3.0, 4.0]},
                )[1]
            )
            ns_onnx: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": fake_onnx_mod}):
                exec(compile(onnx_src, "predictor.py", "exec"), ns_onnx)
            ns_onnx["Predictor"](spec).forecast(hist, future=fut)
            self.assertEqual(onnx_seen[0], {"history_tail", "future"})


class PretrainedGatingAndPromptTests(unittest.TestCase):
    FORBIDDEN_PRETRAINED_TOKENS = (
        "chronos3_cov",
        "chronos3_univar",
        "chronos2_cov",
        "timesfm25",
        "tirex2",
        "tabpfn_v2",
        "tabicl_v2",
        "forecast_tsfm",
        "probe_pretrained_model",
    )

    def test_episode_config_default_is_autonomous_mode_b(self) -> None:
        cfg = EpisodeConfig(task="demo")
        self.assertFalse(cfg.model_tools_enabled)
        self.assertFalse(cfg.model_pretrained_enabled)
        self.assertTrue(cfg.model_training_enabled)

    def test_workspace_and_runner_strictly_gate_pretrained_guidance(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        ctx_auto = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                enabled_models=("lightgbm", "catboost", "dlinear_revin"),
            ),
            allowed_models=("lightgbm", "catboost", "dlinear_revin"),
        )
        brief_auto = task_brief(
            bench,
            {"scored_days": 10},
            minutes=10,
            tokens=10_000,
            deadline=clock.now() + 600,
            limits=Limits(),
            model_context=ctx_auto,
        )
        prompt_auto = _episode_prompt(None, model_context=ctx_auto)
        for text in (brief_auto, prompt_auto):
            for tok in self.FORBIDDEN_PRETRAINED_TOKENS:
                self.assertNotIn(tok, text, f"pretrained token {tok!r} leaked when model_pretrained_enabled=False")
            self.assertIn("fit_custom_model", text)
            self.assertIn("predict_custom_model", text)
            self.assertIn("predict_artifact", text)
            self.assertIn("零预下载", text)
        self.assertIn("fit_sequence", brief_auto)
        self.assertIn("future=None", brief_auto)

        # Explicit pretrained ablation (model_pretrained_enabled=True) restores foundation guidance
        ctx_pre = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                model_training_enabled=True,
                enabled_models=("chronos3_cov", "tabpfn_v2", "lightgbm"),
            ),
            allowed_models=("chronos3_cov", "tabpfn_v2", "lightgbm"),
        )
        brief_pre = task_brief(
            bench,
            {"scored_days": 10},
            minutes=10,
            tokens=10_000,
            deadline=clock.now() + 600,
            limits=Limits(),
            model_context=ctx_pre,
        )
        prompt_pre = _episode_prompt(None, model_context=ctx_pre)
        self.assertIn("chronos3_cov", brief_pre)
        self.assertIn("tabpfn_v2", brief_pre)
        self.assertIn("forecast_tsfm", brief_pre)
        self.assertIn("forecast_tsfm", prompt_pre)

    def test_evolver_catalog_brief_and_agents_md_gate_pretrained_and_fix_probe_known_future(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx_auto = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp", "dlinear_revin"),
                ),
                run_id="evo:auto",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = _make_tools(root / "w", bench=bench, model_context=ctx_auto)
            cat_names = {t.name for t in tools.catalog()}
            self.assertIn("list_model_tools", cat_names)
            self.assertIn("train_standalone_model", cat_names)
            self.assertNotIn("probe_pretrained_model", cat_names)
            with self.assertRaisesRegex(ToolError, "model_pretrained_enabled is False"):
                tools.probe_pretrained_model("chronos3_cov")
            listed = tools.list_model_tools()
            self.assertFalse(listed["pretrained_enabled"])
            self.assertEqual(listed["pretrained_models"], [])

            inc = _make_harness(root / "inc")
            suite = SimpleNamespace(gates=SuiteGates())
            ev_brief = brief(
                generation=2,
                suite=suite,
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=("a",),
                repeats=1,
                episode_minutes=10.0,
                episode_tokens=100_000,
                model=None,
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=10.0,
                tokens=100_000,
                deadline=clock.now() + 600.0,
                model_context=ctx_auto,
                has_model_artifacts=False,
                model_artifact_count=0,
            )
            for tok in self.FORBIDDEN_PRETRAINED_TOKENS:
                self.assertNotIn(tok, ev_brief, f"pretrained token {tok!r} leaked into brief()")
            self.assertIn("train_standalone_model", ev_brief)
            self.assertIn("fit_future", ev_brief)
            self.assertIn("fit_custom_model", ev_brief)
            self.assertIn("model_def.py", ev_brief)
            self.assertIn(".onnx", ev_brief)

            # Check run_evolver AGENTS.md and prompt have zero pretrained leaks when model_pretrained_enabled=False
            ledger_path = root / "ledger.sqlite3"
            h_seed = resolve("seed")
            with Ledger(ledger_path) as db:
                db.append("evo:evauto", "evolve_started", {
                    "suite": {"id": "demo", "train": [bench.task.id], "holdout_tasks": 0},
                    "config": {
                        "model_tools_enabled": True,
                        "model_pretrained_enabled": False,
                        "model_training_enabled": True,
                    },
                    "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                })
                view = fold(db.events("evo:evauto"))

            captured: dict = {}

            def fake_run_agent(*, root: Path, prompt: str, on_close=None, **_kw):
                captured["prompt"] = prompt
                captured["agents_md"] = (root / "work" / "AGENTS.md").read_text(encoding="utf-8")
                if callable(on_close):
                    on_close()
                return SimpleNamespace(
                    status="finished",
                    activity={"tool_calls": {}},
                    to_dict=lambda: {"status": "finished", "tokens": 10},
                )

            class _FakeBroker:
                def register_http_session(self, **_kw):
                    return {"url": "http://127.0.0.1:44123", "port": 44123, "token": "tok", "session_id": "s"}

                def unregister_http_session(self, _tok):
                    return None

            ctx_run = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                ),
                run_id="evo:evauto",
                generation=1,
                artifacts=ArtifactStore(root / "arts2"),
                broker=_FakeBroker(),
            )
            fake_gw = SimpleNamespace(
                deadline=clock.now() + 300.0,
                token_budget=10_000,
                has_deepseek=False,
                usage=lambda: {},
                on_call=None,
                close=lambda: None,
            )
            fake_rt = SimpleNamespace(
                python=Path(sys.executable),
                python_roots=(),
                dsh=Path("/bin/true"),
                node_root=Path("/tmp"),
            )
            fake_suite = SimpleNamespace(
                id="demo",
                title="Demo",
                train=(bench.task.id,),
                holdout=(),
                gates=SuiteGates(),
                digest="sd123",
                tasks=lambda _side="train": [bench.task],
            )
            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(root / "home"), "ECOGYM_SCRATCH": str(root / "scratch")}),
                patch.object(evolver, "discover_runtime", return_value=fake_rt),
                patch.object(evolver, "make_gateway", return_value=fake_gw),
                patch.object(evolver, "run_agent", side_effect=fake_run_agent),
                patch.object(evolver, "check_workers", return_value=1),
                patch.object(evolver.EvolverTools, "collect", return_value=[]),
            ):
                run_evolver(
                    run_id="evo:evauto",
                    generation=1,
                    incumbent=h_seed,
                    suite=fake_suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    ledger_path=ledger_path,
                    view=view,
                    repeats=1,
                    episode_minutes=5.0,
                    episode_tokens=10_000,
                    model=None,
                    settings=EvolverSettings(model="deepseek/test", minutes=5, tokens=10_000, candidates=1),
                    model_context=ctx_run,
                )
            for tok in self.FORBIDDEN_PRETRAINED_TOKENS:
                self.assertNotIn(tok, captured["agents_md"], f"{tok!r} leaked into AGENTS.md")
                self.assertNotIn(tok, captured["prompt"], f"{tok!r} leaked into prompt")
            self.assertIn("ecogym.prefix-data/2", captured["agents_md"])
            self.assertIn("fit_future", captured["agents_md"])
            self.assertIn("fit_custom_model", captured["agents_md"])
            self.assertIn("model_def.py", captured["agents_md"])
            self.assertIn("save_file", captured["agents_md"])

            # Verify _render_pretrained_probe_template auto-enables use_known_future=True on known-future tasks
            probe_tpl = root / "probe_tpl"
            EvolverTools._render_pretrained_probe_template(probe_tpl, "chronos3_cov", {"max_covariates": 8})
            probe_src = (probe_tpl / "predictor.py").read_text(encoding="utf-8")
            calls = []
            fake_mod = SimpleNamespace(
                forecast_tsfm=lambda mid, h, spec, **kw: (calls.append((mid, kw)), {"y": [0.0]})[1]
            )
            ns: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": fake_mod}):
                exec(compile(probe_src, "predictor.py", "exec"), ns)
            p_kf = ns["Predictor"]({"targets": ["y"], "horizons": [1], "known_future_columns": ["x"]})
            p_kf.forecast(_FakeFrame({"y": [1.0]}), future=_FakeFrame({"x": [2.0]}))
            self.assertTrue(calls[0][1].get("use_known_future"))

            p_no_kf = ns["Predictor"]({"targets": ["y"], "horizons": [1]})
            p_no_kf.forecast(_FakeFrame({"y": [1.0]}))
            self.assertNotIn("use_known_future", calls[1][1])


class DiscoveryBlueprintTests(unittest.TestCase):
    def test_sanitized_task_profiles_include_known_future_probes_and_mode_b_without_leaks(self) -> None:
        frame = synthetic_frame(days=30, seed=11)
        task = synthetic_task(
            id="greenhouse.secret_site_99@1",
            title="Secret Team Alpha Private Title",
            dataset="secret_dataset_xyz",
            episodes=("TeamSecret",),
            known_future_roles=("action",),
            future_pairings={"x": "x"},
            probes=(
                {"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},
                {
                    "name": "x_neutral",
                    "column": "x",
                    "delta": 1.0,
                    "target": "y",
                    "expected_sign": 0,
                    "perturb_mode": "step_1",
                },
            ),
        )
        bench = SimpleNamespace(frame=frame)
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
            ),
            allowed_models=("dlinear_revin",),
        )
        profiles = _sanitized_task_profiles([task], {task.id: bench}, model_context=ctx)
        self.assertEqual(len(profiles), 1)
        prof = profiles[0]
        prof_json = json.dumps(prof, ensure_ascii=False)
        for leaked in ("secret_site_99", "Secret Team Alpha", "secret_dataset_xyz", "TeamSecret"):
            self.assertNotIn(leaked, prof_json)
        self.assertEqual(prof["known_future_roles"], ["action"])
        self.assertIn("known_future_covariates", prof)
        self.assertEqual(prof["known_future_covariates"]["column_count"], 1)
        self.assertIn("counterfactual_probes", prof)
        self.assertEqual(prof["counterfactual_probes"]["probe_count"], 2)
        self.assertEqual(prof["counterfactual_probes"]["sign_counts"], {"positive": 1, "negative": 0, "neutral": 1})
        self.assertIn("autonomous_self_training", prof)
        self.assertTrue(prof["autonomous_self_training"]["zero_pretrained_default"])
        self.assertIn("torchdiffeq", prof["autonomous_self_training"]["operators"])

    def test_discover_methods_mode_b_emits_architecture_blueprint_guidance(self) -> None:
        frame = synthetic_frame(days=30, seed=13)
        task = synthetic_task(
            id="greenhouse.ctrl_demo@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = SimpleNamespace(frame=frame)
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
            ),
            allowed_models=("dlinear_revin",),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            url = "https://arxiv.org/abs/2304.08424"
            body = {"content": [
                {"type": "web_search_tool_result", "content": [
                    {"type": "web_search_result", "url": url, "title": "TiDE"},
                ]},
            ]}
            with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "path": "/anthropic/v1/messages",
                    "status": 200,
                    "request": {"messages": [{"content": [{"text": "Perform a web search for the query: TiDE"}]}]},
                    "response": json.dumps(body),
                }) + "\n")

            seen = {}

            def fake_agent(**kwargs):
                seen["prompt"] = kwargs["prompt"]
                seen["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                rec_fn = kwargs["tools"][0].handler
                year = time.gmtime().tm_year
                rec_fn(
                    "competitive",
                    url,
                    "TiDE",
                    "encoder_decoder_mlp",
                    year,
                    "Outperforms patch transformers with future covariates",
                    "Split past encoder and future covariate decoder",
                    "Fits known-future control tasks",
                    blueprint="Past MLP -> Residual Decoder + softplus monotonic control head",
                )
                return Session("finished", 0, False, 2, 50, 30, 1, 1, 0, 0, "done", {}, {"web_queries": ["TiDE"]})

            handoff, _ = discover_methods(
                root=root / "disc",
                trajectory=traj,
                runtime=None,
                settings=EvolverSettings(minutes=4, tokens=400),
                tasks=[task],
                benches={task.id: bench},
                limits=Limits(),
                started=clock.now(),
                cancel=None,
                observe_search=Mock(),
                make_gateway_fn=lambda *a, **kw: Mock(),
                run_agent_fn=fake_agent,
                model_context=ctx,
            )
            self.assertEqual(seen["prompt"], AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)
            self.assertNotIn("无需复现原作", seen["profile"])
            self.assertIn("Model Architecture Blueprints", seen["profile"])
            self.assertIn("known_future_roles", seen["profile"])
            self.assertIn("counterfactual_probes", seen["profile"])
            self.assertEqual(
                handoff["records"][0]["blueprint"],
                "Past MLP -> Residual Decoder + softplus monotonic control head",
            )

            # Mode A preserves legacy prompt and wording
            seen_a = {}

            def fake_agent_a(**kwargs):
                seen_a["prompt"] = kwargs["prompt"]
                seen_a["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                return Session("finished", 0, False, 1, 10, 10, 1, 1, 0, 0, "done", {}, {})

            discover_methods(
                root=root / "disc_a",
                trajectory=traj,
                runtime=None,
                settings=EvolverSettings(minutes=4, tokens=400),
                tasks=[task],
                benches={task.id: bench},
                limits=Limits(),
                started=clock.now(),
                cancel=None,
                observe_search=Mock(),
                make_gateway_fn=lambda *a, **kw: Mock(),
                run_agent_fn=fake_agent_a,
                model_context=None,
            )
            self.assertEqual(seen_a["prompt"], DISCOVERY_PROMPT)
            self.assertIn("无需复现原作", seen_a["profile"])

            # method_guidance with mode_b_training=True encourages blueprint implementation
            mg_b = method_guidance(
                "autonomous",
                generation=1,
                registry=None,
                search=True,
                view={"rounds": []},
                discovery=handoff,
                mode_b_training=True,
            )
            self.assertIn("Model Architecture Blueprints", mg_b)
            self.assertIn("train_standalone_model", mg_b)
            self.assertNotIn("无需复现论文", mg_b)


class CheckCandidateProbeGateTests(unittest.TestCase):
    def _probe_summary(self, *, passed: bool, pass_rate: float, status: str = "passed", failed=()):
        return {
            "total": 10,
            "evaluated": 10,
            "passed_count": round(10 * pass_rate),
            "failed_count": 10 - round(10 * pass_rate),
            "skipped_count": 0,
            "probe_passed": passed,
            "probe_pass_rate": pass_rate,
            "probe_status": status,
            "failed_probes": list(failed),
        }

    def test_check_candidate_enforces_strict_and_calibrated_probe_gate(self) -> None:
        frame = synthetic_frame(days=30, seed=19)
        task = synthetic_task(
            id="syn_probe_gate@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        base_rep = {
            "status": "ok",
            "score": 0.25,
            "coverage": 1.0,
            "fit_seconds": 0.2,
            "seconds": 0.5,
            "errors": [],
            "stderr": "",
            "cells": [{"cell": "y@1", "skill": 0.25}],
            "forecast_digest": "fd-cand",
        }
        inc_rep = {**base_rep, "score": 0.20, "forecast_digest": "fd-inc"}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) Strict require_probes (min_probe_pass_rate=None): any failed probe blocks check_candidate
            strict_gates = SuiteGates(require_probes=True)
            tools_strict = _make_tools(root / "strict", bench=bench, suite_gates=strict_gates)
            (tools_strict.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "# modified\n" + (tools_strict.work / "candidates" / "a" / "template" / "predictor.py").read_text(),
                encoding="utf-8",
            )
            rep_fail = {
                **base_rep,
                "probes": self._probe_summary(passed=False, pass_rate=0.80, status="failed", failed=["x_pos"]),
            }
            with (
                patch.object(tools_strict, "_judge_template", return_value={task.id: rep_fail}),
                patch.object(tools_strict, "incumbent_smoke", return_value={task.id: inc_rep}),
                patch.object(tools_strict, "_incumbent_probe_summaries", return_value={}),
            ):
                res_strict = tools_strict.check_candidate("a")
            self.assertFalse(res_strict["ok"])
            self.assertEqual(res_strict["status"], "invalid")
            self.assertFalse(res_strict["smoke"]["probe_gate"]["passed"])
            self.assertTrue(any("反事实物理单调性探针门控未通过" in p for p in res_strict["problems"]))

            # 2) Calibrated gate (min_probe_pass_rate=0.70, tol=0.02):
            #    - cand 0.80 vs inc 0.75 -> PASSES (with partial warning)
            #    - cand 0.55 vs inc 0.75 -> BLOCKED
            #    - cand error -> FAIL-CLOSED BLOCKED
            cal_gates = SimpleNamespace(
                require_probes=True,
                min_probe_pass_rate=0.70,
                probe_regression_tol=0.02,
                max_diagnostic_violation_rate=None,
            )
            tools_cal = _make_tools(root / "cal", bench=bench, suite_gates=cal_gates)
            (tools_cal.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "# modified\n" + (tools_cal.work / "candidates" / "a" / "template" / "predictor.py").read_text(),
                encoding="utf-8",
            )
            inc_p75 = {task.id: self._probe_summary(passed=False, pass_rate=0.75, status="failed", failed=["x_pos"])}
            with (
                patch.object(tools_cal, "_judge_template", return_value={task.id: rep_fail}),
                patch.object(tools_cal, "incumbent_smoke", return_value={task.id: inc_rep}),
                patch.object(tools_cal, "_incumbent_probe_summaries", return_value=inc_p75),
            ):
                res_cal_pass = tools_cal.check_candidate("a")
            self.assertTrue(res_cal_pass["ok"], res_cal_pass.get("problems"))
            self.assertTrue(res_cal_pass["smoke"]["probe_gate"]["passed"])
            self.assertEqual(res_cal_pass["smoke"]["probe_gate"]["mode"], "calibrated")
            self.assertTrue(any("满足校准探针门控" in w for w in res_cal_pass["warnings"]))

            rep_low = {
                **base_rep,
                "probes": self._probe_summary(passed=False, pass_rate=0.55, status="failed", failed=["x_pos"]),
            }
            with (
                patch.object(tools_cal, "_judge_template", return_value={task.id: rep_low}),
                patch.object(tools_cal, "incumbent_smoke", return_value={task.id: inc_rep}),
                patch.object(tools_cal, "_incumbent_probe_summaries", return_value=inc_p75),
            ):
                res_cal_block = tools_cal.check_candidate("a")
            self.assertFalse(res_cal_block["ok"])
            self.assertFalse(res_cal_block["smoke"]["probe_gate"]["passed"])
            self.assertAlmostEqual(res_cal_block["smoke"]["probe_gate"]["required_pass_rate"], 0.70)

            rep_err = {
                **base_rep,
                "probes": self._probe_summary(passed=False, pass_rate=0.0, status="error", failed=["probe_error"]),
            }
            with (
                patch.object(tools_cal, "_judge_template", return_value={task.id: rep_err}),
                patch.object(tools_cal, "incumbent_smoke", return_value={task.id: inc_rep}),
                patch.object(tools_cal, "_incumbent_probe_summaries", return_value=inc_p75),
            ):
                res_err_block = tools_cal.check_candidate("a")
            self.assertFalse(res_err_block["ok"])
            self.assertIn(task.id, res_err_block["smoke"]["probe_gate"]["probe_errors"])

    def test_evaluate_probe_gate_compat_delegates_to_shared_suite_helper_when_present(self) -> None:
        from ecogym.evaluation import suite as suite_eval_mod

        sentinel = SimpleNamespace(
            passed=True,
            reason="ok",
            mode="calibrated",
            candidate_pass_rate=0.8,
            incumbent_pass_rate=0.75,
            required_pass_rate=0.70,
            probe_errors={},
            probe_failures={},
            to_dict=lambda: {"passed": True, "delegated": True},
        )
        gates = SimpleNamespace(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with patch.object(suite_eval_mod, "evaluate_probe_gate", create=True, return_value=sentinel) as mocked:
            out = _evaluate_probe_gate_compat({"t1": {"probe_passed": True, "probe_pass_rate": 0.8}}, gates)
        mocked.assert_called_once()
        self.assertIs(out, sentinel)


if __name__ == "__main__":
    unittest.main()
