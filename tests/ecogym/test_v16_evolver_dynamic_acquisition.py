"""Comprehensive tests for v16 agent-driven dynamic acquisition in evolver, discovery, workspace, loop, and runner."""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.runner import EpisodeConfig, _episode_prompt
from ecogym.episodes.sandbox import discover_runtime
from ecogym.episodes.workspace import task_brief
from ecogym.evolution import evolver
from ecogym.evolution.discovery import (
    AUTONOMOUS_MODE_B_DISCOVERY_PROMPT,
    _sanitized_task_profiles,
    discover_methods,
    method_guidance,
)
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    brief,
    render_acquired_resources_md,
    run_evolver,
)
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import Evolution, EvolveConfig, Snapshot
from ecogym.harness import Harness, normalize, resolve
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

FORBIDDEN_BRAND_TOKENS = (
    "chronos",
    "chronos3_cov",
    "chronos3_univar",
    "chronos2_cov",
    "timesfm",
    "timesfm25",
    "tirex",
    "tirex2",
    "tabpfn",
    "tabpfn_v2",
    "tabicl",
    "tabicl_v2",
    "moirai",
    "lag-llama",
    "forecast_tsfm",
    "probe_pretrained_model",
)


def _make_harness(root: Path, *, name: str = "h0") -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "test harness {name}"\n'
        '[agent]\nmodel = "deepseek-v4-flash"\nreasoning_effort = "low"\nweb_search = false\n'
        "subagent_depth = 0\nparallel_tool_calls = 4\n",
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Instructions\nSolve cleanly.\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    (tpl / "predictor.py").write_text(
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
        "        return out\n",
        encoding="utf-8",
    )
    return normalize(root, name=name, parent="", author="test")


def _make_fake_acquire_module(base_dir: Path) -> tuple[types.ModuleType, dict[str, list]]:
    """Create a contract-faithful fake ``ecogym.episodes.models.acquire`` module backed by ``base_dir``."""

    mod = types.ModuleType("ecogym.episodes.models.acquire")
    calls: dict[str, list] = {"install": [], "download": []}
    state: dict[str, list[dict]] = {"packages": [], "models": []}

    class FakeRegistry:
        def __init__(self, root: Path | str | None = None) -> None:
            self.root = Path(root) if root is not None else base_dir

        def list_packages(self) -> list[dict]:
            return [dict(p) for p in state["packages"]]

        def list_models(self) -> list[dict]:
            return [dict(m) for m in state["models"]]

        def get_model(self, repo_id: str, *, revision: str | None = None) -> dict | None:
            for item in state["models"]:
                if item.get("repo_id") == repo_id and (not revision or item.get("revision") == revision):
                    return dict(item)
            return None

        def snapshot(self) -> dict:
            return {
                "schema": "ecogym.acquired-resources/1",
                "root": str(self.root),
                "updated_at": "2026-12-16T00:00:00Z",
                "packages": self.list_packages(),
                "models": self.list_models(),
            }

    def install_model_package(
        packages,
        *,
        model_python,
        reason: str = "",
        timeout: float = 300.0,
        protect_torch: bool = True,
        root=None,
    ) -> dict:
        del timeout, root
        calls["install"].append({
            "packages": list(packages),
            "model_python": str(model_python),
            "reason": reason,
            "protect_torch": protect_torch,
        })
        for spec in packages:
            if str(spec).startswith("-") or "://" in str(spec) or ".." in str(spec):
                raise ValueError(f"invalid package spec: {spec!r}")
        installed_versions: dict[str, str] = {}
        for spec in packages:
            pkg_name = str(spec).split("=")[0].split(">")[0].split("<")[0].split("[")[0].strip()
            installed_versions[pkg_name] = "1.2.3"
            state["packages"] = [p for p in state["packages"] if p.get("name") != pkg_name]
            state["packages"].append({
                "name": pkg_name,
                "spec": str(spec),
                "version": "1.2.3",
                "reason": reason,
                "installed_at": "2026-12-16T12:00:00Z",
                "model_python": str(model_python),
            })
        return {
            "ok": True,
            "packages": list(packages),
            "installed_versions": installed_versions,
            "protected_torch": "2.4.0+cu121",
            "import_smoke": {
                "checked": len(installed_versions),
                "status": "passed",
                "passed": True,
                "failed": [],
                "results": [
                    {"distribution": k, "module": k.replace("-", "_"), "ok": True}
                    for k in installed_versions
                ],
            },
            "elapsed_seconds": 3.4,
            "reason": reason,
        }

    def download_model_weights(
        repo_id: str,
        *,
        revision: str | None = None,
        allow_patterns=None,
        ignore_patterns=None,
        reason: str = "",
        max_repo_gb=None,
        max_total_gb=None,
        model_python=None,
        root=None,
    ) -> dict:
        del max_repo_gb, max_total_gb, root
        calls["download"].append({
            "repo_id": repo_id,
            "revision": revision,
            "allow_patterns": list(allow_patterns) if allow_patterns is not None else None,
            "ignore_patterns": list(ignore_patterns) if ignore_patterns is not None else None,
            "reason": reason,
            "model_python": str(model_python) if model_python is not None else None,
        })
        if "/" not in repo_id or ".." in repo_id:
            raise ValueError(f"invalid repo_id: {repo_id!r}")
        local_dir = base_dir / repo_id.replace("/", "__")
        local_dir.mkdir(parents=True, exist_ok=True)
        size_bytes = 5 * 1024 * 1024
        resolved_rev = revision or "abcdef123456"
        entry = {
            "repo_id": repo_id,
            "revision": revision or "",
            "resolved_revision": resolved_rev,
            "local_path": str(local_dir),
            "size_bytes": size_bytes,
            "files_count": 4,
            "reason": reason,
            "downloaded_at": "2026-12-16T12:01:00Z",
        }
        state["models"] = [m for m in state["models"] if m.get("repo_id") != repo_id]
        state["models"].append(entry)
        return {
            "ok": True,
            "repo_id": repo_id,
            "revision": revision or "",
            "resolved_revision": resolved_rev,
            "local_path": str(local_dir),
            "size_bytes": size_bytes,
            "files_count": 4,
            "cached": False,
            "reason": reason,
        }

    def acquired_repo_ids(root=None) -> frozenset[str]:
        del root
        return frozenset(
            str(m["repo_id"]).strip()
            for m in state["models"]
            if isinstance(m, dict) and str(m.get("repo_id") or "").strip()
        )

    mod.ACQUIRED_MODELS_DIR_ENV = "ECOGYM_ACQUIRED_MODELS_DIR"  # type: ignore[attr-defined]
    mod.acquired_models_root = lambda: base_dir  # type: ignore[attr-defined]
    mod.acquired_repo_ids = acquired_repo_ids  # type: ignore[attr-defined]
    mod.AcquiredResourceRegistry = FakeRegistry  # type: ignore[attr-defined]
    mod.install_model_package = install_model_package  # type: ignore[attr-defined]
    mod.download_model_weights = download_model_weights  # type: ignore[attr-defined]
    mod._state = state  # type: ignore[attr-defined]
    return mod, calls


@contextlib.contextmanager
def _patch_acquire_module(fake_acq: types.ModuleType, *, acq_dir: Path | None = None):
    """Patch both ``sys.modules`` and the parent package attribute so ``from ..models import acquire`` always hooks."""

    import ecogym.episodes.models as models_pkg

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {"ecogym.episodes.models.acquire": fake_acq}))
        stack.enter_context(patch.object(models_pkg, "acquire", fake_acq, create=True))
        if acq_dir is not None:
            acq_dir.mkdir(parents=True, exist_ok=True)
            stack.enter_context(patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}))
        yield


class _ProvenanceArtifactStore(ArtifactStore):
    """Subclass capturing the runtime ``acquired_models`` / ``acquired_packages`` save contract (#47)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.saved_calls: list[dict] = []

    def save(
        self,
        *args,
        model_def=None,
        inference_track: str | None = None,
        device_used: str = "",
        acquired_models=None,
        acquired_packages=None,
        **kwargs,
    ) -> dict:
        self.saved_calls.append({
            "model_def": Path(model_def).name if model_def is not None else None,
            "inference_track": inference_track,
            "device_used": device_used,
            "acquired_models": list(acquired_models) if acquired_models is not None else None,
            "acquired_packages": list(acquired_packages) if acquired_packages is not None else None,
        })
        manifest = super().save(*args, **kwargs)
        extras: dict = {}
        if model_def is not None:
            extras["model_def_file"] = "model_def.py"
        if inference_track:
            extras["inference_track"] = inference_track
        if device_used:
            extras["device_used"] = device_used
        if acquired_models:
            extras["acquired_models"] = list(acquired_models)
        if acquired_packages:
            extras["acquired_packages"] = list(acquired_packages)
        return {**manifest, **extras}


def _make_tools(
    root: Path,
    *,
    bench,
    model_context=None,
    model_acquire_enabled=None,
    events_log=None,
    model_python: Path | None = None,
) -> EvolverTools:
    inc = _make_harness(root / "incumbent")
    cand = root / "work" / "candidates" / "a"
    _make_harness(cand, name="cand_a")
    (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
    (root / "work" / "proposals" / "a.md").write_text(
        "Detailed structural proposal for testing dynamic acquisition.\n",
        encoding="utf-8",
    )
    (root / "work" / "variants").mkdir(parents=True, exist_ok=True)
    rt = discover_runtime()
    if model_python is not None:
        rt = SimpleNamespace(
            python=rt.python,
            python_roots=rt.python_roots,
            dsh=rt.dsh,
            node_root=rt.node_root,
            model_python=model_python,
            model_python_roots=(model_python.parent.parent,),
        )
    logged = events_log if events_log is not None else []
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=["a"],
        tag="v16acq",
        smoke=bench,
        others=(),
        runtime=rt,
        limits=Limits(),
        forbidden=("forbidden_domain_term",),
        deadline=clock.now() + 1200.0,
        usage=lambda: {"tokens": 0},
        event=lambda kind, body: logged.append((kind, body)),
        generation=2,
        model_context=model_context,
        model_acquire_enabled=model_acquire_enabled,
    )


class ConfigWiringTests(unittest.TestCase):
    def test_evolve_config_and_episode_config_model_acquire_enabled_defaults_and_forwarding(self) -> None:
        ec = EpisodeConfig(task="demo")
        self.assertFalse(ec.model_tools_enabled)
        self.assertTrue(ec.model_acquire_enabled)
        self.assertFalse(ec.model_pretrained_enabled)
        self.assertTrue(ec.model_training_enabled)

        ec_off = EpisodeConfig(task="demo", model_tools_enabled=True, model_acquire_enabled=False)
        self.assertFalse(ec_off.model_acquire_enabled)

        cfg = EvolveConfig(suite="demo_suite", model_tools_enabled=True)
        self.assertTrue(cfg.model_acquire_enabled)
        d = cfg.to_dict()
        self.assertTrue(d["model_acquire_enabled"])
        self.assertTrue(EvolveConfig.from_dict(d).model_acquire_enabled)

        # Legacy dict missing model_acquire_enabled defaults to True
        legacy_d = dict(d)
        legacy_d.pop("model_acquire_enabled", None)
        self.assertTrue(EvolveConfig.from_dict(legacy_d).model_acquire_enabled)

        cfg_off = EvolveConfig(suite="demo_suite", model_tools_enabled=True, model_acquire_enabled=False)
        self.assertFalse(cfg_off.model_acquire_enabled)
        self.assertFalse(EvolveConfig.from_dict(cfg_off.to_dict()).model_acquire_enabled)

        with self.assertRaises(ValueError):
            EvolveConfig(suite="demo_suite", model_acquire_enabled="yes")  # type: ignore[arg-type]

    def test_loop_forwards_model_acquire_enabled_to_episode_and_evolver(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="demo_suite",
                model_tools_enabled=True,
                model_acquire_enabled=False,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                enabled_models=("builtin_ridge_mlp",),
            )
            fake_suite = SimpleNamespace(
                id="demo_suite",
                title="Demo",
                train=(bench.task.id,),
                holdout=(),
                gates=SuiteGates(),
                digest="sdig",
                tasks=lambda side="train": [bench.task] if side == "train" else [],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=fake_suite):
                evo = Evolution(cfg, ledger_path)
            evo.benches[bench.task.id] = bench
            inc = _make_harness(root / "inc")

            # 1) Evolution._episode forwards model_acquire_enabled=False into EpisodeConfig
            seen_ep_cfgs: list[EpisodeConfig] = []

            def fake_run_episode(ep_cfg: EpisodeConfig, *_a, **_kw):
                seen_ep_cfgs.append(ep_cfg)
                return {
                    "episode": "ep:1",
                    "status": "finished",
                    "score": 0.1,
                    "predictions": "/tmp/p.npz",
                    "scored": {"digest": "p1", "status": "ok"},
                    "tokens": 10,
                    "metered_tokens": 10,
                    "seconds": 1.0,
                }

            snap = Snapshot(until=0, guidance={bench.task.id: None})
            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run_episode):
                evo._episode("evo:wire", 1, inc, "incumbent", None, bench.task, 0, snap, "plan1", 0)
            self.assertEqual(len(seen_ep_cfgs), 1)
            self.assertTrue(seen_ep_cfgs[0].model_tools_enabled)
            self.assertFalse(seen_ep_cfgs[0].model_acquire_enabled)

            # 2) Evolution._run_evolver_session forwards model_acquire_enabled=False to run_evolver
            seen_ev_kwargs: list[dict] = []

            def fake_run_evolver(**kwargs):
                seen_ev_kwargs.append(kwargs)
                return {"session": {"status": "finished", "seconds": 5.0}, "candidates": [{"status": "proposed"}]}

            with patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver):
                evo._run_evolver_session(
                    "evo:wire",
                    1,
                    inc,
                    {"rounds": [], "seed": {"digest": inc.digest}},
                    snap,
                    settings=EvolverSettings(model="deepseek/test", minutes=5, tokens=10_000, candidates=1),
                )
            self.assertEqual(len(seen_ev_kwargs), 1)
            self.assertFalse(seen_ev_kwargs[0]["model_acquire_enabled"])


class EvolverAcquisitionToolsTests(unittest.TestCase):
    def test_mcp_catalog_gating_and_host_acquisition_tools_events_and_evidence(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            fake_acq, calls = _make_fake_acquire_module(acq_root)
            fake_model_py = Path(sys.executable)

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                ),
                run_id="evo:acq1",
                generation=2,
                artifacts=ArtifactStore(root / "arts"),
            )

            # 1) Disabled when model_acquire_enabled=False
            tools_off = _make_tools(
                root / "w_off",
                bench=bench,
                model_context=ctx,
                model_acquire_enabled=False,
                model_python=fake_model_py,
            )
            off_names = {t.name for t in tools_off.catalog()}
            self.assertNotIn("install_model_package", off_names)
            self.assertNotIn("download_model_weights", off_names)
            with self.assertRaisesRegex(ToolError, "model_acquire_enabled is False"):
                tools_off.install_model_package(["some-pkg"])
            with self.assertRaisesRegex(ToolError, "model_acquire_enabled is False"):
                tools_off.download_model_weights("open-org/demo-model")

            # 2) Disabled in Mode A (model_context=None)
            tools_a = _make_tools(root / "w_a", bench=bench, model_context=None)
            a_names = {t.name for t in tools_a.catalog()}
            self.assertNotIn("install_model_package", a_names)
            self.assertNotIn("download_model_weights", a_names)
            with self.assertRaisesRegex(ToolError, "Mode A"):
                tools_a.install_model_package(["some-pkg"])
            with self.assertRaisesRegex(ToolError, "Mode A"):
                tools_a.download_model_weights("open-org/demo-model")

            # 3) Enabled when model_tools_enabled=True and model_acquire_enabled=True
            events_log: list[tuple[str, dict]] = []
            tools = _make_tools(
                root / "w_on",
                bench=bench,
                model_context=ctx,
                model_acquire_enabled=True,
                events_log=events_log,
                model_python=fake_model_py,
            )
            on_names = {t.name for t in tools.catalog()}
            self.assertIn("install_model_package", on_names)
            self.assertIn("download_model_weights", on_names)

            with (
                _patch_acquire_module(fake_acq, acq_dir=acq_root),
                patch("ecogym.episodes.models.catalog.invalidate_capability_cache") as mock_inv,
            ):
                pkg_res = tools.install_model_package(
                    ["open-ts-lib>=1.0"],
                    reason="Research blueprint recommends modular covariate backbone",
                )
                self.assertTrue(pkg_res["ok"])
                self.assertEqual(pkg_res["kind"], "package")
                self.assertEqual(pkg_res["installed_versions"]["open-ts-lib"], "1.2.3")
                self.assertEqual(pkg_res["protected_torch"], "2.4.0+cu121")
                self.assertIn("minutes_left", pkg_res)
                mock_inv.assert_called_once()
                self.assertEqual(len(calls["install"]), 1)

                wt_res = tools.download_model_weights(
                    "open-org/cov-world-small",
                    revision="v1.0",
                    allow_patterns=["*.safetensors", "*.json"],
                    ignore_patterns=["*.bin"],
                    reason="Candidate open weights for offline fine-tuning",
                )
                self.assertTrue(wt_res["ok"])
                self.assertEqual(wt_res["kind"], "weights")
                self.assertEqual(wt_res["repo_id"], "open-org/cov-world-small")
                self.assertEqual(wt_res["revision"], "v1.0")
                self.assertEqual(wt_res["size_mb"], 5.0)
                self.assertTrue(Path(wt_res["local_path"]).is_dir())
                self.assertIn("minutes_left", wt_res)
                self.assertEqual(calls["download"][0]["allow_patterns"], ["*.safetensors", "*.json"])
                self.assertEqual(calls["download"][0]["ignore_patterns"], ["*.bin"])

                # Security / input validation errors translate cleanly to ToolError
                with self.assertRaisesRegex(ToolError, "invalid package spec"):
                    tools.install_model_package(["--index-url=http://evil.invalid"])
                with self.assertRaisesRegex(ToolError, "invalid repo_id"):
                    tools.download_model_weights("../escape")
                with self.assertRaisesRegex(ToolError, "non-empty list"):
                    tools.install_model_package("not-a-list")  # type: ignore[arg-type]

                # list_model_tools surfaces acquired packages & models
                listed = tools.list_model_tools()
                self.assertTrue(listed["acquire_enabled"])
                self.assertEqual(listed["acquired_models_dir"], str(acq_root))
                self.assertEqual(len(listed["acquired_packages"]), 1)
                self.assertEqual(len(listed["acquired_models"]), 1)

            # Verify ledger events
            self.assertEqual(len(events_log), 2)
            self.assertEqual(events_log[0][0], "evolver_resource_acquired")
            self.assertEqual(events_log[0][1]["kind"], "package")
            self.assertTrue(events_log[0][1]["ok"])
            self.assertEqual(events_log[0][1]["packages"], ["open-ts-lib>=1.0"])
            self.assertEqual(events_log[1][0], "evolver_resource_acquired")
            self.assertEqual(events_log[1][1]["kind"], "weights")
            self.assertTrue(events_log[1][1]["ok"])
            self.assertEqual(events_log[1][1]["repo_id"], "open-org/cov-world-small")
            self.assertEqual(events_log[1][1]["size_mb"], 5.0)

            # Verify evidence/acquired_resources.md was updated automatically
            acq_md_path = tools.work / "evidence" / "acquired_resources.md"
            self.assertTrue(acq_md_path.is_file())
            acq_md = acq_md_path.read_text(encoding="utf-8")
            self.assertIn("open-ts-lib", acq_md)
            self.assertIn("open-org/cov-world-small", acq_md)
            self.assertIn("5.00", acq_md)
            self.assertIn("local_files_only=True", acq_md)

    def test_custom_trainer_receives_acquired_config_no_hf_token_and_forwards_provenance(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30, seed=5))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            fake_acq, _ = _make_fake_acquire_module(acq_root)
            fake_acq.install_model_package(["open-ts-lib>=1.0"], model_python=Path(sys.executable), reason="r1")
            fake_acq.download_model_weights("open-org/backbone-tiny", revision="main", reason="r2")

            art_store = _ProvenanceArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:prov",
                generation=2,
                artifacts=art_store,
            )
            events_log: list[tuple[str, dict]] = []
            tools = _make_tools(
                root / "w",
                bench=bench,
                model_context=ctx,
                model_acquire_enabled=True,
                events_log=events_log,
            )

            # 1) Trainer inspects config.json & env (verifying HF_TOKEN is absent & HF_HUB_OFFLINE=1)
            #    and explicitly declares acquired_models / acquired_packages in metrics.json
            script_declared = tools.work / "train_declared.py"
            script_declared.write_text(
                "import argparse, json, os, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "out_dir = pathlib.Path(args.output_dir)\n"
                "cfg = json.loads(pathlib.Path(args.config).read_text())\n"
                "assert cfg['acquired_models_dir'] == os.environ['ECOGYM_ACQUIRED_MODELS_DIR']\n"
                "assert len(cfg['acquired_models']) == 1\n"
                "assert cfg['acquired_models'][0]['repo_id'] == 'open-org/backbone-tiny'\n"
                "assert len(cfg['acquired_packages']) == 1\n"
                "assert os.environ.get('HF_HUB_OFFLINE') == '1'\n"
                "assert os.environ.get('TRANSFORMERS_OFFLINE') == '1'\n"
                "assert 'HF_TOKEN' not in os.environ and 'HUGGING_FACE_HUB_TOKEN' not in os.environ\n"
                "np.savez(out_dir / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                "(out_dir / 'metrics.json').write_text(json.dumps({\n"
                "    'device_used': 'cpu',\n"
                "    'acquired_models': ['open-org/backbone-tiny'],\n"
                "    'acquired_packages': ['open-ts-lib>=1.0'],\n"
                "}))\n",
                encoding="utf-8",
            )

            # 2) Trainer uses ECOGYM_ACQUIRED_MODELS_DIR implicitly without declaring metrics.json provenance
            script_implicit = tools.work / "train_implicit.py"
            script_implicit.write_text(
                "import argparse, json, os, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "out_dir = pathlib.Path(args.output_dir)\n"
                "_base = os.environ.get('ECOGYM_ACQUIRED_MODELS_DIR', '')\n"
                "import_hint = 'open_ts_lib'\n"
                "np.savez(out_dir / 'weights.npz', w=np.array([2.0], dtype=np.float32))\n"
                "(out_dir / 'metrics.json').write_text(json.dumps({'device_used': 'cpu', 'note': import_hint}))\n",
                encoding="utf-8",
            )

            # 3) Pure scratch trainer referencing neither acquired models nor packages
            script_scratch = tools.work / "train_scratch.py"
            script_scratch.write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "out_dir = pathlib.Path(args.output_dir)\n"
                "np.savez(out_dir / 'weights.npz', w=np.array([3.0], dtype=np.float32))\n"
                "(out_dir / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                encoding="utf-8",
            )

            with (
                _patch_acquire_module(fake_acq, acq_dir=acq_root),
                patch.dict(os.environ, {"HF_TOKEN": "hf_secret_never_leak", "HUGGING_FACE_HUB_TOKEN": "hf_secret_2"}),
            ):
                res1 = tools.train_standalone_model("adapter_v1", "custom_adapter", "train_declared.py")
                res2 = tools.train_standalone_model("adapter_v2", "custom_adapter", "train_implicit.py")
                res3 = tools.train_standalone_model("scratch_v1", "custom_neural", "train_scratch.py")

            # Verify _safe_acquired_models_dir is invoked with must_exist=False so config.json matches env
            from ecogym.episodes import sandbox as sandbox_mod

            seen_must_exist: list[bool] = []

            def fake_safe_acq(*, must_exist: bool = True):
                seen_must_exist.append(must_exist)
                return None if must_exist else acq_root.resolve()

            with (
                _patch_acquire_module(fake_acq, acq_dir=acq_root),
                patch.object(sandbox_mod, "_safe_acquired_models_dir", fake_safe_acq, create=True),
            ):
                # Distinct seed avoids V27 cross-branch dedup hit against scratch_v1 so the custom script executes
                res4 = tools.train_standalone_model(
                    "scratch_v2", "custom_neural", "train_scratch.py", config={"seed": 1}
                )
            self.assertTrue(res4["ok"])
            self.assertIn(False, seen_must_exist)

            self.assertTrue(res1["ok"])
            self.assertTrue(res2["ok"])
            self.assertTrue(res3["ok"])

            # Call 1: explicit declaration enriched with registry local_path & resolved_revision
            c1 = art_store.saved_calls[0]
            self.assertEqual(c1["acquired_models"][0]["repo_id"], "open-org/backbone-tiny")
            self.assertEqual(c1["acquired_models"][0]["resolved_revision"], "main")
            self.assertEqual(c1["acquired_packages"], ["open-ts-lib>=1.0"])
            self.assertEqual(events_log[0][1]["acquired_models"][0]["repo_id"], "open-org/backbone-tiny")
            self.assertEqual(events_log[0][1]["acquired_packages"], ["open-ts-lib>=1.0"])

            # Call 2: auto-detected from script usage of ECOGYM_ACQUIRED_MODELS_DIR + package token
            c2 = art_store.saved_calls[1]
            self.assertEqual(c2["acquired_models"][0]["repo_id"], "open-org/backbone-tiny")
            self.assertEqual(c2["acquired_packages"], ["open-ts-lib>=1.0"])

            # Call 3: pure scratch trainer has no spurious acquired provenance
            c3 = art_store.saved_calls[2]
            self.assertIsNone(c3["acquired_models"])
            self.assertIsNone(c3["acquired_packages"])


class NeutralPromptsDiscoveryAndWorkspaceTests(unittest.TestCase):
    def test_run_evolver_renders_acquired_resources_md_logs_real_ledger_and_uses_neutral_prompts(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30, seed=9))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            fake_acq, _ = _make_fake_acquire_module(acq_root)
            fake_acq.install_model_package(["open-ssm-pkg>=0.4"], model_python=Path(sys.executable), reason="SSM")
            fake_acq.download_model_weights("open-org/seq-backbone", revision="r1", reason="Prior gen download")

            ledger_path = root / "ledger.sqlite3"
            h_seed = resolve("seed")
            with Ledger(ledger_path) as db:
                db.append("evo:acqrun", "evolve_started", {
                    "suite": {"id": "demo", "train": [bench.task.id], "holdout_tasks": 0},
                    "config": {
                        "model_tools_enabled": True,
                        "model_acquire_enabled": True,
                        "model_pretrained_enabled": False,
                        "model_training_enabled": True,
                    },
                    "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                })
                db.append("evo:acqrun", "round_started", {"generation": 2, "incumbent": h_seed.digest})
                view = fold(db.events("evo:acqrun"))

            captured: dict = {}

            def fake_run_agent(*, root: Path, prompt: str, tools, on_close=None, **_kw):
                captured["prompt"] = prompt
                captured["agents_md"] = (root / "work" / "AGENTS.md").read_text(encoding="utf-8")
                captured["evolve_md"] = (root / "work" / "EVOLVE.md").read_text(encoding="utf-8")
                acq_file = root / "work" / "evidence" / "acquired_resources.md"
                captured["acquired_md_initial"] = acq_file.read_text(encoding="utf-8") if acq_file.is_file() else ""
                captured["tool_names"] = {t.name for t in tools}
                # Invoke download_model_weights through the real run_evolver Events -> SQLite Ledger!
                dl_tool = next(t for t in tools if t.name == "download_model_weights")
                dl_tool.handler(repo_id="open-org/new-gen2-model", revision="v2", reason="Gen2 research")
                captured["acquired_md_after"] = acq_file.read_text(encoding="utf-8")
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
                run_id="evo:acqrun",
                generation=2,
                artifacts=ArtifactStore(root / "arts"),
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
                model_python=Path(sys.executable),
                model_python_roots=(),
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
                _patch_acquire_module(fake_acq, acq_dir=acq_root),
                patch.dict(os.environ, {"ECOGYM_HOME": str(root / "home"), "ECOGYM_SCRATCH": str(root / "scratch")}),
                patch.object(evolver, "discover_runtime", return_value=fake_rt),
                patch.object(evolver, "make_gateway", return_value=fake_gw),
                patch.object(evolver, "run_agent", side_effect=fake_run_agent),
                patch.object(evolver, "check_workers", return_value=1),
                patch.object(evolver.EvolverTools, "collect", return_value=[]),
            ):
                run_evolver(
                    run_id="evo:acqrun",
                    generation=2,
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
                    model_acquire_enabled=True,
                )

            # Both acquisition tools exposed
            self.assertIn("install_model_package", captured["tool_names"])
            self.assertIn("download_model_weights", captured["tool_names"])

            # Round-start evidence/acquired_resources.md lists prior-gen resources for reuse
            self.assertIn("open-ssm-pkg", captured["acquired_md_initial"])
            self.assertIn("open-org/seq-backbone", captured["acquired_md_initial"])
            # In-session download updates acquired_resources.md immediately
            self.assertIn("open-org/new-gen2-model", captured["acquired_md_after"])

            # SQLite ledger persisted evolver_resource_acquired and fold() stays clean
            with Ledger(ledger_path) as db:
                all_events = db.events("evo:acqrun")
                acq_events = [e for e in all_events if e.kind == "evolver_resource_acquired"]
                self.assertEqual(len(acq_events), 1)
                self.assertEqual(acq_events[0].body["kind"], "weights")
                self.assertEqual(acq_events[0].body["repo_id"], "open-org/new-gen2-model")
                folded_after = fold(all_events)
                self.assertEqual(folded_after["status"], "running")

            # Neutral prompt checks across AGENTS.md, EVOLVE.md, and prompt:
            # BOTH Path A (self-design) and Path B (dynamic acquisition) present, ZERO hardcoded brand bias!
            for label, txt in (
                ("AGENTS.md", captured["agents_md"]),
                ("EVOLVE.md", captured["evolve_md"]),
                ("prompt", captured["prompt"]),
            ):
                low = txt.lower()
                for bad in FORBIDDEN_BRAND_TOKENS:
                    self.assertNotIn(bad, low, f"Hardcoded brand token {bad!r} leaked into {label}")
                self.assertIn("install_model_package", txt)
                self.assertIn("download_model_weights", txt)
                self.assertIn("train_standalone_model", txt)
                self.assertIn("fit_custom_model", txt)
            self.assertIn("acquired_resources.md", captured["evolve_md"])
            self.assertIn("ECOGYM_ACQUIRED_MODELS_DIR", captured["agents_md"])
            self.assertIn("local_files_only=True", captured["agents_md"])
            self.assertIn("acquired_models_dir", captured["agents_md"])

    def test_discovery_blueprint_acquisition_fields_and_neutrality(self) -> None:
        frame = synthetic_frame(days=30, seed=17)
        task = synthetic_task(
            id="greenhouse.secret_site_42@1",
            title="Private Title X",
            dataset="secret_ds_9",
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
        with tempfile.TemporaryDirectory() as iso_acq, patch.dict(
            os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": iso_acq}
        ):
            profiles = _sanitized_task_profiles([task], {task.id: bench}, model_context=ctx)
        prof = profiles[0]
        self.assertTrue(prof["autonomous_self_training"]["dynamic_acquisition_enabled"])
        self.assertIn("install_model_package", prof["autonomous_self_training"]["dynamic_acquisition"]["host_tools"])
        self.assertIn("download_model_weights", prof["autonomous_self_training"]["dynamic_acquisition"]["host_tools"])
        prof_json = json.dumps(prof, ensure_ascii=False).lower()
        for bad in (*FORBIDDEN_BRAND_TOKENS, "secret_site_42", "private title x", "secret_ds_9"):
            self.assertNotIn(bad, prof_json)

        # Prompt itself is neutral (zero brand bias, covers both scratch + dynamic acquisition)
        low_prompt = AUTONOMOUS_MODE_B_DISCOVERY_PROMPT.lower()
        for bad in FORBIDDEN_BRAND_TOKENS:
            self.assertNotIn(bad, low_prompt)
        self.assertIn("pypi_packages", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)
        self.assertIn("hf_repo_id", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)

        # discover_methods accepts optional pypi_packages, hf_repo_id, resource_notes in record_discovery
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            url = "https://arxiv.org/abs/2401.00001"
            body = {"content": [
                {"type": "web_search_tool_result", "content": [
                    {"type": "web_search_result", "url": url, "title": "Covariate Open Model"},
                ]},
            ]}
            with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "path": "/anthropic/v1/messages",
                    "status": 200,
                    "request": {"messages": [{"content": [{"text": "Perform a web search for the query: cov model"}]}]},
                    "response": json.dumps(body),
                }) + "\n")

            seen: dict = {}

            def fake_agent(**kwargs):
                seen["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                seen["tool_props"] = set(kwargs["tools"][0].schema["properties"].keys())
                rec_fn = kwargs["tools"][0].handler
                rec_fn(
                    "competitive",
                    url,
                    "OpenCovNet",
                    "cov_neural",
                    time.gmtime().tm_year,
                    "Strong covariate scaling on multi-horizon benchmarks",
                    "Fine-tune open backbone with monotonic control adapter",
                    "Fits known-future control tasks",
                    blueprint="Dual-pathway encoder + softplus control head",
                    pypi_packages=["open-cov-lib>=0.2"],
                    hf_repo_id="open-org/cov-net-base",
                    resource_notes="Apache-2.0, ~1.2GB VRAM fp16, offline safetensors supported",
                )
                return Session("finished", 0, False, 2, 50, 30, 1, 1, 0, 0, "done", {}, {"web_queries": ["cov model"]})

            with patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(root / "empty_acquired")}):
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
            self.assertIn("pypi_packages", seen["tool_props"])
            self.assertIn("hf_repo_id", seen["tool_props"])
            self.assertIn("resource_notes", seen["tool_props"])
            for bad in FORBIDDEN_BRAND_TOKENS:
                self.assertNotIn(bad, seen["profile"].lower())
            rec = handoff["records"][0]
            self.assertEqual(rec["pypi_packages"], ["open-cov-lib>=0.2"])
            self.assertEqual(rec["hf_repo_id"], "open-org/cov-net-base")
            self.assertIn("Apache-2.0", rec["resource_notes"])

            mg_on = method_guidance(
                "autonomous",
                generation=1,
                registry=None,
                search=True,
                view={"rounds": []},
                discovery=handoff,
                mode_b_training=True,
                mode_b_acquire=True,
            )
            self.assertIn("install_model_package", mg_on)
            self.assertIn("download_model_weights", mg_on)
            self.assertIn("local_files_only=True", mg_on)
            for bad in FORBIDDEN_BRAND_TOKENS:
                self.assertNotIn(bad, mg_on.lower())

            mg_off = method_guidance(
                "autonomous",
                generation=1,
                registry=None,
                search=True,
                view={"rounds": []},
                discovery=handoff,
                mode_b_training=True,
                mode_b_acquire=False,
            )
            self.assertNotIn("install_model_package", mg_off)
            self.assertNotIn("download_model_weights", mg_off)

    def test_workspace_and_runner_list_acquired_resources_and_stay_brand_neutral(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30, seed=19))
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                enabled_models=("lightgbm", "dlinear_revin"),
            ),
            allowed_models=("lightgbm", "dlinear_revin"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            fake_acq, _ = _make_fake_acquire_module(acq_root)

            # Empty registry: still documents offline lookup APIs + zero pre-download
            with _patch_acquire_module(fake_acq, acq_dir=acq_root):
                tb_empty = task_brief(
                    bench,
                    {"scored_days": 10},
                    minutes=10,
                    tokens=10_000,
                    deadline=clock.now() + 600,
                    limits=Limits(),
                    model_context=ctx,
                )
                ep_prompt = _episode_prompt(None, model_context=ctx)
            for text in (tb_empty, ep_prompt):
                for bad in FORBIDDEN_BRAND_TOKENS:
                    self.assertNotIn(bad, text.lower())
                self.assertIn("ecogym_models.list_acquired_models()", text)
                self.assertIn("acquired_model_path", text)
            self.assertIn("ECOGYM_ACQUIRED_MODELS_DIR", tb_empty)
            self.assertIn("local_files_only=True", tb_empty)
            self.assertIn("当前尚未下载外部模型权重", tb_empty)

            # Populated registry: TASK.md lists acquired packages & downloaded repos explicitly
            fake_acq.install_model_package(["open-cov-lib>=0.2"], model_python=Path(sys.executable), reason="r")
            fake_acq.download_model_weights("open-org/cov-net-base", revision="v1", reason="r")
            with _patch_acquire_module(fake_acq, acq_dir=acq_root):
                tb_pop = task_brief(
                    bench,
                    {"scored_days": 10},
                    minutes=10,
                    tokens=10_000,
                    deadline=clock.now() + 600,
                    limits=Limits(),
                    model_context=ctx,
                )
            self.assertIn("open-cov-lib", tb_pop)
            self.assertIn("1.2.3", tb_pop)
            self.assertIn("open-org/cov-net-base", tb_pop)
            self.assertIn("5.0 MB", tb_pop)
            self.assertIn(str(acq_root), tb_pop)
            for bad in FORBIDDEN_BRAND_TOKENS:
                self.assertNotIn(bad, tb_pop.lower())

        # Direct unit check of render_acquired_resources_md empty & populated states
        empty_md = render_acquired_resources_md({"acquired_models_dir": "/opt/acq", "packages": [], "models": []})
        self.assertIn("/opt/acq", empty_md)
        self.assertIn("尚未动态安装", empty_md)
        self.assertIn("尚未动态下载", empty_md)

        # brief() with model_acquire_enabled=False hides acquisition tools cleanly
        with tempfile.TemporaryDirectory() as tmp:
            inc = _make_harness(Path(tmp) / "inc")
            b_off = brief(
                generation=1,
                suite=SimpleNamespace(gates=SuiteGates()),
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=("a",),
                repeats=1,
                episode_minutes=10.0,
                episode_tokens=10_000,
                model=None,
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=10.0,
                tokens=10_000,
                deadline=clock.now() + 600,
                model_context=ctx,
                model_acquire_enabled=False,
            )
            self.assertNotIn("install_model_package", b_off)
            self.assertNotIn("download_model_weights", b_off)


if __name__ == "__main__":
    unittest.main()
