"""Tests for CLI, Service HTTP API, and Web DSH UI (client.js) Model-as-Tool support."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from ecogym.cli import _model_tool_kwargs, build_parser
from ecogym.cli import main as cli_main
from ecogym.episodes.models import ArtifactStore, save_artifact
from ecogym.harness import resolve as resolve_harness
from ecogym.service import EVOLVE_FIELDS, ROUTES, Service, _id_tuple, make_server

ROOT = Path(__file__).resolve().parents[2]
CLIENT_JS = ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli_main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _sample_capabilities(*, runtime_ready: bool = True, cuda: bool = True) -> dict[str, Any]:
    hw = (
        {
            "requested_device": "auto",
            "effective_device": "cuda",
            "label": "NVIDIA L4 (22.0 GB VRAM)",
            "cuda_available": True,
            "cuda_device_name": "NVIDIA L4",
            "vram_gb": 22.0,
            "mps_available": False,
            "cpu_count": 8,
            "torch_version": "2.6.0",
        }
        if cuda
        else {
            "requested_device": "auto",
            "effective_device": "cpu",
            "label": "CPU (8 cores)",
            "cuda_available": False,
            "cuda_device_name": None,
            "vram_gb": None,
            "mps_available": False,
            "cpu_count": 8,
            "torch_version": None,
        }
    )
    groups = [
        {
            "id": "tsfm",
            "label": "开源时序基座 (TSFM)",
            "category": "pretrained",
            "models": [
                {
                    "id": "chronos3_cov",
                    "name": "Chronos-3 (协变量)",
                    "category": "pretrained",
                    "group": "tsfm",
                    "status": "ready" if runtime_ready else "missing_dep",
                    "reason": "Ready on cuda" if runtime_ready else "Missing packages",
                    "device": hw["effective_device"],
                    "description": "Zero-shot time-series foundation model with covariates.",
                },
                {
                    "id": "timesfm25",
                    "name": "TimesFM-2.5 (200M)",
                    "category": "pretrained",
                    "group": "tsfm",
                    "status": "uncached" if runtime_ready else "missing_dep",
                    "reason": "Weights download on first use",
                    "device": hw["effective_device"],
                    "description": "TimesFM 2.5 zero-shot forecaster.",
                },
                {
                    "id": "tirex2",
                    "name": "TiRex-2 (xLSTM)",
                    "category": "pretrained",
                    "group": "tsfm",
                    "status": "ready" if (runtime_ready and cuda) else "cuda_only",
                    "reason": "Requires CUDA GPU",
                    "device": hw["effective_device"],
                    "description": "xLSTM time-series foundation model.",
                },
            ],
        },
        {
            "id": "tabfm",
            "label": "开源表格基座 (TabFM / ICL)",
            "category": "pretrained",
            "models": [
                {
                    "id": "tabicl_v2",
                    "name": "TabICLv2",
                    "category": "pretrained",
                    "group": "tabfm",
                    "status": "ready" if runtime_ready else "missing_dep",
                    "reason": "Ready",
                    "device": hw["effective_device"],
                    "description": "Tabular in-context regressor.",
                },
                {
                    "id": "tabpfn_25",
                    "name": "TabPFN-2.5",
                    "category": "pretrained",
                    "group": "tabfm",
                    "status": "gated",
                    "reason": "Requires HF_TOKEN",
                    "device": hw["effective_device"],
                    "description": "Gated tabular prior regressor.",
                },
            ],
        },
        {
            "id": "tabular_trainer",
            "label": "表格训练器 (GBDT & 深度表格)",
            "category": "trainer",
            "models": [
                {
                    "id": "lightgbm",
                    "name": "LightGBM",
                    "category": "trainer",
                    "group": "tabular_trainer",
                    "status": "ready" if runtime_ready else "missing_dep",
                    "reason": "Ready",
                    "device": "cpu",
                    "description": "Gradient boosted decision trees.",
                },
                {
                    "id": "builtin_ridge_mlp",
                    "name": "Built-in Ridge / MLP (NumPy)",
                    "category": "trainer",
                    "group": "tabular_trainer",
                    "status": "ready",
                    "reason": "Built-in NumPy trainer ready",
                    "device": "cpu",
                    "builtin": True,
                    "description": "Deterministic NumPy trainer.",
                },
            ],
        },
        {
            "id": "sequence_trainer",
            "label": "深度时序与科学计算训练器 (DeepTS & SciML)",
            "category": "trainer",
            "models": [
                {
                    "id": "patchtst_revin",
                    "name": "PatchTST-RevIN",
                    "category": "trainer",
                    "group": "sequence_trainer",
                    "status": "ready" if runtime_ready else "missing_dep",
                    "reason": "Ready",
                    "device": hw["effective_device"],
                    "description": "Patched transformer sequence trainer.",
                },
            ],
        },
    ]
    models = {m["id"]: m for g in groups for m in g["models"]}
    ready_models = [mid for mid, m in models.items() if m["status"] == "ready"]
    return {
        "model_runtime_ready": runtime_ready,
        "model_python": "/opt/ecogym/model-python/bin/python" if runtime_ready else None,
        "recommended_setup": "ecogym setup --with-models",
        "hardware": hw,
        "profiles": ["core", "gbdt", "tsfm", "tabfm", "all"],
        "artifact_count": 1,
        "groups": groups,
        "models": models,
        "ready_models": ready_models,
        "probed_at": "2026-12-13T00:00:00Z",
    }


def _run_client_vm(js_body: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node not available on PATH")
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
const payload = JSON.parse(fs.readFileSync(0, "utf8") || "{}");
const storage = new Map();
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};
let states = [];
let stateIdx = 0;
let refs = [];
let refIdx = 0;
let pendingEffects = [];
let runEffects = false;
const resetHooks = () => { states = []; stateIdx = 0; refs = []; refIdx = 0; pendingEffects = []; };
const rerenderReset = () => { stateIdx = 0; refIdx = 0; pendingEffects = []; };
const React = {
  Fragment: Symbol("Fragment"),
  Component: class {},
  createElement: (type, props, ...children) => ({
    type,
    props: props || {},
    children: children.flat(Infinity),
  }),
  useState: (init) => {
    const idx = stateIdx++;
    if (!(idx in states)) states[idx] = typeof init === "function" ? init() : init;
    return [
      states[idx],
      (v) => { states[idx] = typeof v === "function" ? v(states[idx]) : v; },
    ];
  },
  useEffect: (fn) => { if (runEffects) pendingEffects.push(fn); },
  useMemo: (fn) => fn(),
  useRef: (v) => {
    const idx = refIdx++;
    if (!(idx in refs)) refs[idx] = { current: v };
    return refs[idx];
  },
  useCallback: (fn) => fn,
};
const fetchCalls = [];
let mockFetch = async (url, init) => ({
  ok: true,
  status: 200,
  headers: { get: () => "application/json" },
  json: async () => ({ run_id: "evo:mock001" }),
  text: async () => JSON.stringify({ run_id: "evo:mock001" }),
});
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {}, localStorage,
  },
  document: {
    hidden: false,
    createElement: () => ({
      style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "",
    }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage, URL, URLSearchParams,
  fetch: async (url, init) => {
    fetchCalls.push({ url, init });
    return mockFetch(url, init);
  },
  console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp,
  Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { Api, SAVED, MODEL_TOOL_DEFAULTS, modelToolsSummary, artifactMetricsOf, "
    + "artifactUsageMap, readText, callTarget, ToolAction, resultBrief, ModelToolsPanel, "
    + "ModelArtifactBadges, ModelTrainFailures, ArtifactDetailModal, ConfigCard, "
    + "NewEvolutionForm, EvolutionPage, EvolverStep, GenerationStory }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

const expand = (node) => {
  if (node == null || typeof node === "boolean") return null;
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(expand).filter((x) => x !== null);
  if (typeof node.type === "function") {
    return expand(node.type({ ...(node.props || {}), children: node.children }));
  }
  return {
    type: typeof node.type === "symbol" ? "Fragment" : node.type,
    props: node.props || {},
    children: (node.children || []).map(expand).filter((x) => x !== null),
  };
};
const renderText = (node) => {
  if (node == null) return "";
  if (typeof node === "string") return node;
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  return (node.children || []).map(renderText).join(" ");
};
const findAll = (node, pred, out = []) => {
  if (!node || typeof node === "string") return out;
  if (Array.isArray(node)) { node.forEach((n) => findAll(n, pred, out)); return out; }
  if (pred(node)) out.push(node);
  (node.children || []).forEach((c) => findAll(c, pred, out));
  return out;
};
(async () => {
  const result = await (async function() {
""" + js_body + r"""
  })();
  process.stdout.write(JSON.stringify(result ?? { ok: true }));
  process.exit(0);
})().catch((err) => {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    proc = subprocess.run(
        [node, "-e", harness, str(CLIENT_JS)],
        input=json.dumps(payload or {}),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node VM failed (rc={proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    return json.loads(proc.stdout)


class CliModelToolsTests(unittest.TestCase):
    def test_setup_default_unchanged_and_with_models_invokes_setup_model_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "runtime" / "python" / "bin" / "python"
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

            # Default `ecogym setup`: does NOT invoke setup_model_runtime
            with (
                patch("ecogym.episodes.sandbox.runtime_python", return_value=fake_py),
                patch("ecogym.episodes.models.setup_model_runtime") as mock_setup,
            ):
                code, out, err = _run_cli("setup")
            self.assertEqual(code, 0, err)
            self.assertIn("agent runtime already at", out)
            mock_setup.assert_not_called()

            # `ecogym setup --with-models --profile tsfm --prefetch-weights --json`
            fake_result = {
                "python": str(Path(tmp) / "runtime" / "model-python" / "bin" / "python"),
                "venv": str(Path(tmp) / "runtime" / "model-python"),
                "profile": "tsfm",
                "packages": ["numpy>=1.26", "torch"],
                "created": True,
                "prefetched": ["amazon/chronos-2"],
                "prefetch_errors": {},
            }
            with (
                patch("ecogym.episodes.sandbox.runtime_python", return_value=fake_py),
                patch("ecogym.episodes.models.setup_model_runtime", return_value=fake_result) as mock_setup,
            ):
                code, out, err = _run_cli(
                    "setup", "--with-models", "--profile", "tsfm", "--prefetch-weights", "--json"
                )
            self.assertEqual(code, 0, err)
            mock_setup.assert_called_once_with(profile="tsfm", prefetch_weights=True, force=False)
            parsed = json.loads(out)
            self.assertEqual(parsed["model_runtime"]["profile"], "tsfm")
            self.assertEqual(parsed["model_runtime"]["prefetched"], ["amazon/chronos-2"])

    def test_episode_and_evolve_run_model_tool_flags_parsing(self) -> None:
        parser = build_parser()

        # Defaults (Mode A: model_tools_enabled=False gates model_acquire_enabled=False)
        ep_default = parser.parse_args(["episode", "run", "synthetic@1"])
        self.assertEqual(
            _model_tool_kwargs(ep_default),
            {
                "model_tools_enabled": False,
                "model_acquire_enabled": False,
                "model_pretrained_enabled": False,
                "model_training_enabled": True,
                "enabled_models": (),
                "model_device": "auto",
                "model_train_seconds": 300.0,
                "model_max_trains_per_gen": 3,
            },
        )

        # Mode B flags on episode run (explicit --no-pretrained-models still accepted)
        ep_mode_b = parser.parse_args([
            "episode", "run", "synthetic@1",
            "--model-tools",
            "--no-pretrained-models",
            "--enabled-models", "lightgbm,catboost,lightgbm",
            "--model-device", "mps",
            "--model-train-seconds", "180",
            "--model-max-trains-per-gen", "2",
        ])
        self.assertEqual(
            _model_tool_kwargs(ep_mode_b),
            {
                "model_tools_enabled": True,
                "model_acquire_enabled": True,
                "model_pretrained_enabled": False,
                "model_training_enabled": True,
                "enabled_models": ("lightgbm", "catboost"),
                "model_device": "mps",
                "model_train_seconds": 180.0,
                "model_max_trains_per_gen": 2,
            },
        )

        # Mode B flags on evolve run (explicit --pretrained-models ablation + --no-model-training + --no-model-acquire)
        evo_mode_b = parser.parse_args([
            "evolve", "run", "--suite", "demo.suite@1",
            "--model-tools",
            "--no-model-acquire",
            "--pretrained-models",
            "--no-model-training",
            "--enabled-models", "chronos3_cov,tabicl_v2",
            "--model-device", "cuda",
            "--model-train-seconds", "450",
            "--model-max-trains-per-gen", "1",
        ])
        self.assertEqual(
            _model_tool_kwargs(evo_mode_b),
            {
                "model_tools_enabled": True,
                "model_acquire_enabled": False,
                "model_pretrained_enabled": True,
                "model_training_enabled": False,
                "enabled_models": ("chronos3_cov", "tabicl_v2"),
                "model_device": "cuda",
                "model_train_seconds": 450.0,
                "model_max_trains_per_gen": 1,
            },
        )

    def test_episode_run_passes_model_tool_fields_to_episode_config(self) -> None:
        captured: dict[str, Any] = {}

        def fake_run_episode(cfg, ledger):
            captured["config"] = cfg
            return {"episode": "ep:test", "status": "finished", "seconds": 1.0,
                    "tokens": 0, "metered_tokens": 0, "llm_calls": 0, "submissions": 0,
                    "trajectory": {"dir": "/tmp"}}

        with (
            patch("ecogym.cli.task_spec", return_value=MagicMock()),
            patch("ecogym.episodes.runner.run_episode", side_effect=fake_run_episode),
        ):
            code, _out, err = _run_cli(
                "episode", "run", "synthetic@1",
                "--model-tools", "--pretrained-models", "--no-model-training",
                "--enabled-models", "chronos3_cov",
                "--model-device", "cpu",
                "--model-train-seconds", "120",
                "--model-max-trains-per-gen", "4",
                "--json",
            )
        self.assertEqual(code, 0, err)
        cfg = captured["config"]
        self.assertTrue(cfg.model_tools_enabled)
        self.assertTrue(cfg.model_pretrained_enabled)
        self.assertFalse(cfg.model_training_enabled)
        self.assertEqual(cfg.enabled_models, ("chronos3_cov",))
        self.assertEqual(cfg.model_device, "cpu")
        self.assertEqual(cfg.model_train_seconds, 120.0)
        self.assertEqual(cfg.model_max_trains_per_gen, 4)

    def test_evolve_run_passes_model_tool_fields_to_evolve_config(self) -> None:
        captured: dict[str, Any] = {}

        class FakeEvolution:
            def __init__(self, config, ledger, on_event=None):
                captured["config"] = config
                self.tasks = ["t1", "t2"]
                self.suite = MagicMock(gates=MagicMock(test="t", confidence=0.95))

            def start(self, label=""):
                return "evo:clitest01"

            def view(self, run_id):
                return {"seed": {"name": "seed", "digest": "0" * 64}}

            def run(self, run_id):
                return {
                    "seed": "0" * 64, "final": "0" * 64, "adoptions": 0,
                    "episodes": 0, "attempts": 0, "tokens": 0,
                }

        fake_suite = MagicMock(repeats=2)
        with (
            patch("ecogym.task.suite.suite_spec", return_value=fake_suite),
            patch("ecogym.evolution.Evolution", FakeEvolution),
        ):
            code, _out, err = _run_cli(
                "evolve", "run", "--suite", "demo.suite@1",
                "--model-tools", "--no-pretrained-models",
                "--enabled-models", "lightgbm,patchtst_revin",
                "--model-device", "mps",
                "--model-train-seconds", "240",
                "--model-max-trains-per-gen", "2",
                "--json",
            )
        self.assertEqual(code, 0, err)
        cfg = captured["config"]
        self.assertTrue(cfg.model_tools_enabled)
        self.assertFalse(cfg.model_pretrained_enabled)
        self.assertTrue(cfg.model_training_enabled)
        self.assertEqual(cfg.enabled_models, ("lightgbm", "patchtst_revin"))
        self.assertEqual(cfg.model_device, "mps")
        self.assertEqual(cfg.model_train_seconds, 240.0)
        self.assertEqual(cfg.model_max_trains_per_gen, 2)

    def test_harness_bundle_and_import_cli_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as src_home, tempfile.TemporaryDirectory() as dst_home:
            src_art_dir = Path(src_home) / "model_artifacts"
            dst_art_dir = Path(dst_home) / "model_artifacts"
            archive_path = Path(src_home) / "portable.tar.gz"

            # Save a real SafeTensors artifact in source machine
            src_env = {"ECOGYM_HOME": src_home, "ECOGYM_MODEL_ARTIFACT_DIR": str(src_art_dir)}
            with patch.dict(os.environ, src_env, clear=False):
                manifest = save_artifact(
                    name="channel_indep_v1",
                    kind="tabular_forecaster",
                    trainer="builtin_ridge_mlp",
                    weights={"w": np.array([1.0, -0.5, 0.25], dtype=np.float32)},
                    train_tasks=["task_a@1"],
                    metrics={"calibration_pre": 0.145, "calibration_uq": 0.162},
                )
                digest = manifest["digest"]

                # Create a temporary harness directory copied from seed + template/model_tools.json
                seed_root = resolve_harness("seed").root
                custom_harness = Path(src_home) / "custom_harness"
                shutil.copytree(seed_root, custom_harness)
                (custom_harness / "template" / "model_tools.json").write_text(
                    json.dumps({
                        "schema": "ecogym.model-tools/1",
                        "pretrained": [],
                        "trainers": [],
                        "artifacts": [{"alias": "artifact_01", "digest": digest, "kind": "tabular_forecaster"}],
                    }, indent=2),
                    encoding="utf-8",
                )

                code, out, err = _run_cli("harness", "bundle", str(custom_harness), "-o", str(archive_path), "--json")
                self.assertEqual(code, 0, err)
                bundled = json.loads(out)
                self.assertEqual(bundled["artifacts"], [digest])
                self.assertTrue(archive_path.is_file())

            # Import on a completely separate empty machine
            dst_env = {"ECOGYM_HOME": dst_home, "ECOGYM_MODEL_ARTIFACT_DIR": str(dst_art_dir)}
            with patch.dict(os.environ, dst_env, clear=False):
                code, out, err = _run_cli("harness", "import", str(archive_path), "--json")
                self.assertEqual(code, 0, err)
                imported = json.loads(out)
                self.assertEqual(imported["harness_digest"], bundled["harness_digest"])
                self.assertEqual(imported["artifacts_imported"], [digest])
                verified = ArtifactStore(dst_art_dir).verify(digest)
                self.assertTrue(verified["ok"])
                self.assertEqual(verified["manifest"]["weights_sha256"], manifest["weights_sha256"])


class ServiceModelToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.art_dir = self.home / "model_artifacts"
        self._env_patch = patch.dict(
            os.environ,
            {"ECOGYM_HOME": str(self.home), "ECOGYM_MODEL_ARTIFACT_DIR": str(self.art_dir)},
            clear=False,
        )
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)
        self.service = Service(self.home / "ledger.sqlite3")
        self.server = make_server(self.service, "127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._shutdown)

    def _shutdown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.service.close()

    def call(self, path: str, body: dict[str, Any] | None = None, *, header: bool = True) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method="POST" if body is not None else "GET")
        request.add_header("Content-Type", "application/json")
        if header and body is not None:
            request.add_header("X-Ecogym", "1")
        try:
            with NO_PROXY.open(request, timeout=30) as response:
                raw = response.read().decode()
                return response.status, json.loads(raw) if "json" in response.headers["Content-Type"] else raw
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode())

    def test_id_tuple_and_evolve_fields_and_routes_registered(self) -> None:
        self.assertEqual(_id_tuple("chronos3_cov, lightgbm , chronos3_cov"), ("chronos3_cov", "lightgbm"))
        self.assertEqual(_id_tuple(["tabicl_v2", "catboost"]), ("tabicl_v2", "catboost"))
        self.assertEqual(_id_tuple([]), ())
        for key in (
            "model_tools_enabled",
            "model_acquire_enabled",
            "model_pretrained_enabled",
            "model_training_enabled",
            "enabled_models",
            "model_device",
            "model_train_seconds",
            "model_max_trains_per_gen",
        ):
            self.assertIn(key, EVOLVE_FIELDS)
        self.assertIs(EVOLVE_FIELDS["enabled_models"], _id_tuple)

        route_pairs = {(r.method, r.path) for r in ROUTES}
        self.assertIn(("GET", "models/tools"), route_pairs)
        self.assertIn(("POST", "models/tools/check"), route_pairs)
        self.assertIn(("GET", "models/artifacts"), route_pairs)
        self.assertIn(("GET", "models/artifacts/{digest}"), route_pairs)

    def test_catalog_includes_model_tools_and_defaults(self) -> None:
        fake_caps = _sample_capabilities(runtime_ready=True, cuda=True)
        with patch("ecogym.episodes.models.probe_capabilities", return_value=fake_caps):
            status, body = self.call("/api/catalog")
        self.assertEqual(status, 200)
        self.assertEqual(body["model_tools"]["hardware"]["effective_device"], "cuda")
        self.assertEqual(len(body["model_tools"]["groups"]), 4)
        defaults = body["evolve_defaults"]
        self.assertFalse(defaults["model_tools_enabled"])
        self.assertTrue(defaults["model_acquire_enabled"])
        self.assertFalse(defaults["model_pretrained_enabled"])
        self.assertTrue(defaults["model_training_enabled"])
        self.assertEqual(defaults["enabled_models"], [])
        self.assertEqual(defaults["model_device"], "auto")
        self.assertEqual(defaults["model_train_seconds"], 300.0)
        self.assertEqual(defaults["model_max_trains_per_gen"], 3)

    def test_model_tools_refresh_and_check_caching(self) -> None:
        fake_caps = _sample_capabilities(runtime_ready=True, cuda=False)
        with patch("ecogym.episodes.models.probe_capabilities", return_value=fake_caps) as mock_probe:
            status, body = self.call("/api/models/tools")
        self.assertEqual(status, 200)
        mock_probe.assert_called_once_with(refresh=True)
        self.assertEqual(body["hardware"]["effective_device"], "cpu")

        # Validation errors
        self.assertEqual(self.call("/api/models/tools/check", {"model_id": "lightgbm"}, header=False)[0], 403)
        self.assertEqual(self.call("/api/models/tools/check", {})[0], 400)
        self.assertEqual(self.call("/api/models/tools/check", {"model_id": "lightgbm", "device": "tpu"})[0], 400)

        # Successful check is cached for 10 min; failed check is not cached
        call_count = 0

        def fake_check(model_id: str, *, device: str = "auto", use_cache: bool = True):
            nonlocal call_count
            call_count += 1
            if model_id == "bad_model":
                return {"ok": False, "model_id": model_id, "status": "missing_dep", "error": "missing"}
            return {"ok": True, "model_id": model_id, "status": "ready", "device": device, "elapsed_ms": 17}

        with patch("ecogym.episodes.models.check_model_tool", side_effect=fake_check):
            s1, r1 = self.call("/api/models/tools/check", {"model_id": "lightgbm", "device": "cpu"})
            s2, r2 = self.call("/api/models/tools/check", {"model_id": "lightgbm", "device": "cpu"})
            self.assertEqual(s1, 200)
            self.assertEqual(s2, 200)
            self.assertTrue(r1["ok"])
            self.assertTrue(r2["cached"])
            self.assertEqual(call_count, 1)

            # Failure should NOT be cached
            s3, r3 = self.call("/api/models/tools/check", {"model_id": "bad_model"})
            s4, r4 = self.call("/api/models/tools/check", {"model_id": "bad_model"})
            self.assertEqual(s3, 200)
            self.assertEqual(s4, 200)
            self.assertFalse(r3["ok"])
            self.assertFalse(r4["ok"])
            self.assertEqual(call_count, 3)

            # Refreshing /api/models/tools clears the service check cache
            with patch("ecogym.episodes.models.probe_capabilities", return_value=fake_caps):
                self.call("/api/models/tools")
            s5, r5 = self.call("/api/models/tools/check", {"model_id": "lightgbm", "device": "cpu"})
            self.assertEqual(s5, 200)
            self.assertTrue(r5["ok"])
            self.assertEqual(call_count, 4)

    def test_model_artifacts_list_and_detail_endpoints(self) -> None:
        status, items = self.call("/api/models/artifacts")
        self.assertEqual(status, 200)
        self.assertEqual(items, [])

        status, missing = self.call("/api/models/artifacts/deadbeef1234")
        self.assertEqual(status, 404)
        self.assertIn("error", missing)

        manifest = save_artifact(
            name="residual_ridge_v1",
            kind="tabular_forecaster",
            trainer="builtin_ridge_mlp",
            weights={"coef": np.array([0.4, 0.6], dtype=np.float32)},
            train_tasks=["suite.t1@1", "suite.t2@1"],
            metrics={"calibration_pre": 0.214, "calibration_uq": 0.229},
            created_by_run="evo:demo01",
            created_by_gen=2,
        )
        digest = manifest["digest"]

        status, items = self.call("/api/models/artifacts")
        self.assertEqual(status, 200)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["digest"], digest)

        status, detail = self.call(f"/api/models/artifacts/{digest}")
        self.assertEqual(status, 200)
        self.assertEqual(detail["trainer"], "builtin_ridge_mlp")
        self.assertEqual(detail["max_stage"], "calibration_fit_prefix")
        self.assertEqual(detail["weights_sha256"], manifest["weights_sha256"])
        self.assertAlmostEqual(detail["metrics"]["calibration_uq"], 0.229)

        # Prefix lookup also works; invalid/traversal string returns 404
        status, by_prefix = self.call(f"/api/models/artifacts/{digest[:12]}")
        self.assertEqual(status, 200)
        self.assertEqual(by_prefix["digest"], digest)
        self.assertEqual(self.call("/api/models/artifacts/not-valid-hex")[0], 404)

    def test_model_artifact_detail_exposes_verified_trainer_source_and_flags_tamper(self) -> None:
        src_code = "# custom trainer v2\nLR = 0.005\n"
        parent_dig = "a" * 64
        manifest = save_artifact(
            name="custom_source_v2",
            kind="custom_prior",
            trainer="custom:train_v2.py",
            weights={"w": np.array([1.0, 2.0], dtype=np.float32)},
            extra_files={"scaler.json": b'{"mean": 1.5}\n'},
            train_tasks=["suite.t1@1"],
            trainer_source=src_code,
            parent_artifact_digest=parent_dig,
            optimization_note="added scaler and lowered lr to 0.005",
            created_by_run="evo:src01",
            created_by_gen=2,
        )
        digest = manifest["digest"]

        status, detail = self.call(f"/api/models/artifacts/{digest}")
        self.assertEqual(status, 200)
        self.assertEqual(detail["trainer_source"], src_code)
        self.assertEqual(detail["parent_artifact_digest"], parent_dig)
        self.assertEqual(detail["optimization_note"], "added scaler and lowered lr to 0.005")
        self.assertIn("scaler.json", detail["extra_files"])
        self.assertNotIn("trainer_source_error", detail)

        # Tampering with trainer_source.py on disk -> flags trainer_source_error and NEVER leaks tampered content
        ts_path = ArtifactStore().artifact_dir(digest) / "trainer_source.py"
        os.chmod(ts_path, 0o644)
        ts_path.write_text("# TAMPERED CODE\n", encoding="utf-8")
        status_bad, detail_bad = self.call(f"/api/models/artifacts/{digest}")
        self.assertEqual(status_bad, 200)
        self.assertNotIn("trainer_source", detail_bad)
        self.assertIn("SHA-256 mismatch", detail_bad.get("trainer_source_error", ""))

    def test_model_artifact_detail_blocks_spoofing_tampered_paths_stripped_meta_and_truncates(self) -> None:
        # 1. Large >200KB trainer_source.py is verified and truncated cleanly
        big_src = "# header\n" + ("x = 1\n" * 40_000)  # ~240,009 chars
        big_manifest = save_artifact(
            name="big_trainer_v1",
            kind="custom_prior",
            trainer="custom:big.py",
            weights={"w": np.array([1.0], dtype=np.float32)},
            train_tasks=["suite.t1@1"],
            trainer_source=big_src,
        )
        st_big, d_big = self.call(f"/api/models/artifacts/{big_manifest['digest']}")
        self.assertEqual(st_big, 200)
        self.assertTrue(d_big.get("trainer_source_truncated"))
        self.assertEqual(len(d_big.get("trainer_source", "")), 200_000)
        self.assertNotIn("trainer_source_error", d_big)

        # 2. Digest-spoofing tamper: artifact B's manifest["digest"] overwritten with artifact A's digest
        #    MUST NOT leak artifact A's trainer_source.py!
        art_a = save_artifact(
            name="secret_a",
            kind="custom_prior",
            trainer="custom:a.py",
            weights={"w": np.array([2.0], dtype=np.float32)},
            train_tasks=["suite.t1@1"],
            trainer_source="# SECRET A SOURCE\n",
        )
        art_b = save_artifact(
            name="victim_b",
            kind="custom_prior",
            trainer="custom:b.py",
            weights={"w": np.array([3.0], dtype=np.float32)},
            train_tasks=["suite.t1@1"],
            trainer_source="# B SOURCE\n",
        )
        store = ArtifactStore()
        m_b_path = store.artifact_dir(art_b["digest"]) / "manifest.json"
        m_b = json.loads(m_b_path.read_text(encoding="utf-8"))
        m_b["digest"] = art_a["digest"]
        m_b_path.write_text(json.dumps(m_b), encoding="utf-8")
        st_spoof, d_spoof = self.call(f"/api/models/artifacts/{art_b['digest']}")
        self.assertEqual(st_spoof, 200)
        self.assertNotIn("trainer_source", d_spoof)
        self.assertIn("digest", d_spoof.get("trainer_source_error", "").lower())

        # 3. Tampered trainer_source_file pointing to non-standard path -> trainer_source_error
        art_c = save_artifact(
            name="tamper_path_c",
            kind="custom_prior",
            trainer="custom:c.py",
            weights={"w": np.array([4.0], dtype=np.float32)},
            train_tasks=["suite.t1@1"],
            trainer_source="# C SOURCE\n",
        )
        m_c_path = store.artifact_dir(art_c["digest"]) / "manifest.json"
        m_c = json.loads(m_c_path.read_text(encoding="utf-8"))
        m_c["trainer_source_file"] = "../evil.py"
        m_c_path.write_text(json.dumps(m_c), encoding="utf-8")
        st_c, d_c = self.call(f"/api/models/artifacts/{art_c['digest']}")
        self.assertEqual(st_c, 200)
        self.assertNotIn("trainer_source", d_c)
        self.assertIn("invalid trainer_source_file", d_c.get("trainer_source_error", ""))

        # 4. Stripping trainer_source_file/sha256 from manifest while trainer_source.py stays on disk -> error
        art_d = save_artifact(
            name="stripped_d",
            kind="custom_prior",
            trainer="custom:d.py",
            weights={"w": np.array([5.0], dtype=np.float32)},
            train_tasks=["suite.t1@1"],
            trainer_source="# D SOURCE\n",
        )
        m_d_path = store.artifact_dir(art_d["digest"]) / "manifest.json"
        m_d = json.loads(m_d_path.read_text(encoding="utf-8"))
        m_d.pop("trainer_source_file", None)
        m_d.pop("trainer_source_sha256", None)
        m_d_path.write_text(json.dumps(m_d), encoding="utf-8")
        st_d, d_d = self.call(f"/api/models/artifacts/{art_d['digest']}")
        self.assertEqual(st_d, 200)
        self.assertNotIn("trainer_source", d_d)
        self.assertIn("digest mismatch", d_d.get("trainer_source_error", ""))

        # 5. Unauthorized trainer_source.py dropped into an artifact that never declared one -> error
        art_e = save_artifact(
            name="no_src_e",
            kind="tabular_regressor",
            trainer="builtin_ridge_mlp",
            weights={"w": np.array([6.0], dtype=np.float32)},
            train_tasks=["suite.t1@1"],
        )
        (store.artifact_dir(art_e["digest"]) / "trainer_source.py").write_text("# INJECTED\n", encoding="utf-8")
        st_e, d_e = self.call(f"/api/models/artifacts/{art_e['digest']}")
        self.assertEqual(st_e, 200)
        self.assertNotIn("trainer_source", d_e)
        self.assertIn("not declared in manifest", d_e.get("trainer_source_error", ""))

    def test_service_close_invokes_shutdown_model_broker_safely(self) -> None:
        svc = Service(self.home / "close-test.sqlite3")
        with patch("ecogym.episodes.models.shutdown_model_broker") as mock_shutdown:
            ok = svc.close()
        self.assertTrue(ok)
        mock_shutdown.assert_called_once_with()

        # Exception inside shutdown_model_broker must never break Service.close()
        svc2 = Service(self.home / "close-test-2.sqlite3")
        with patch("ecogym.episodes.models.shutdown_model_broker", side_effect=RuntimeError("boom")):
            self.assertTrue(svc2.close())

    def test_start_evolution_api_parses_and_validates_model_tool_fields(self) -> None:
        captured: dict[str, Any] = {}

        class FakeEvolution:
            def __init__(self, config, ledger_path):
                captured["config"] = config
                self.cancel = threading.Event()
                self.stop_reason = None

            def start(self, label=""):
                return "evo:svcmodeb01"

            def run(self, run_id, stop=None):
                return {}

        fake_suite = MagicMock(repeats=2)
        with (
            patch("ecogym.task.suite.suite_spec", return_value=fake_suite),
            patch("ecogym.evolution.Evolution", FakeEvolution),
        ):
            # Invalid: model_tools_enabled=True with both sub-toggles False -> HTTP 400
            bad_status, bad_body = self.call("/api/evolutions", {
                "suite": "demo.suite@1",
                "model_tools_enabled": True,
                "model_pretrained_enabled": False,
                "model_training_enabled": False,
            })
            self.assertEqual(bad_status, 400)
            self.assertIn("ValueError", bad_body["error"])

            # Valid Mode B payload with list enabled_models -> parsed via _id_tuple into EvolveConfig
            ok_status, ok_body = self.call("/api/evolutions", {
                "suite": "demo.suite@1",
                "model_tools_enabled": True,
                "model_pretrained_enabled": True,
                "model_training_enabled": True,
                "enabled_models": ["chronos3_cov", "lightgbm", "chronos3_cov"],
                "model_device": "cuda",
                "model_train_seconds": 180,
                "model_max_trains_per_gen": 2,
            })
            self.assertEqual(ok_status, 201, ok_body)
            self.assertEqual(ok_body["run_id"], "evo:svcmodeb01")
        cfg = captured["config"]
        self.assertTrue(cfg.model_tools_enabled)
        self.assertTrue(cfg.model_pretrained_enabled)
        self.assertTrue(cfg.model_training_enabled)
        self.assertEqual(cfg.enabled_models, ("chronos3_cov", "lightgbm"))
        self.assertEqual(cfg.model_device, "cuda")
        self.assertEqual(cfg.model_train_seconds, 180.0)
        self.assertEqual(cfg.model_max_trains_per_gen, 2)

    def test_fresh_machine_preflight_chronos_lora_rejection_and_resume_preflight(self) -> None:
        from ecogym.evolution import loop as loop_mod
        from ecogym.kernel.ledger import Ledger
        from ecogym.task.suite import SuiteGates

        # 1. /api/models/tools/check honestly reports chronos_lora as unsupported
        status, chk = self.call("/api/models/tools/check", {"model_id": "chronos_lora"})
        self.assertEqual(status, 200)
        self.assertFalse(chk["ok"])
        self.assertEqual(chk["status"], "unsupported")

        # 2. /api/evolutions rejects unsupported chronos_lora with HTTP 400
        fake_suite = MagicMock(
            id="demo.suite@1", title="Demo", digest="sd", repeats=2,
            train=("t1", "t2", "t3"), holdout=(), gates=SuiteGates(),
            tasks=lambda side="train": [MagicMock(id=tid) for tid in (("t1", "t2", "t3") if side == "train" else ())],
        )
        with (
            patch("ecogym.task.suite.suite_spec", return_value=fake_suite),
            patch.object(loop_mod, "suite_spec", return_value=fake_suite),
            patch.object(loop_mod, "resolve_model_python", return_value=None),
        ):
            st_lora, body_lora = self.call("/api/evolutions", {
                "suite": "demo.suite@1",
                "model_tools_enabled": True,
                "enabled_models": ["chronos_lora"],
            })
            self.assertEqual(st_lora, 400)
            self.assertIn("unsupported", body_lora["error"])

            # 3. Fresh machine (no model-python): empty enabled_models fails real Evolution.start() preflight -> 400
            st_empty, body_empty = self.call("/api/evolutions", {
                "suite": "demo.suite@1",
                "model_tools_enabled": True,
                "enabled_models": [],
            })
            self.assertEqual(st_empty, 400)
            self.assertIn("ecogym setup --with-models", body_empty["error"])
            self.assertIn("builtin_ridge_mlp", body_empty["error"])

            # 4. Fresh machine with builtin_ridge_mlp passes real Evolution.start() preflight -> 201
            with (
                patch("ecogym.episodes.providers.check"),
                patch("ecogym.episodes.providers.probe"),
                patch.object(self.service, "_launch"),
            ):
                st_ok, body_ok = self.call("/api/evolutions", {
                    "suite": "demo.suite@1",
                    "model_tools_enabled": True,
                    "model_pretrained_enabled": False,
                    "model_training_enabled": True,
                    "enabled_models": ["builtin_ridge_mlp"],
                })
            self.assertEqual(st_ok, 201, body_ok)
            self.assertTrue(body_ok["run_id"].startswith("evo:"))

            # 5. Resuming a Mode B run (empty enabled_models) without model-python fails preflight -> 400
            with Ledger(self.service.ledger_path) as ledger:
                ledger.append("evo:resume_b", "evolve_started", {
                    "seed": {"digest": "0" * 64, "name": "seed"},
                    "suite": {"id": "demo.suite@1", "train": ["t1", "t2", "t3"]},
                    "config": {
                        "suite": "demo.suite@1",
                        "generations": 2,
                        "candidates": 1,
                        "repeats": 2,
                        "model_tools_enabled": True,
                        "model_pretrained_enabled": True,
                        "model_training_enabled": True,
                        "enabled_models": [],
                    },
                })
                ledger.append("evo:resume_b", "evolve_failed", {"error": "stopped", "stopped": True})

            st_res, body_res = self.call("/api/evolutions/evo:resume_b/resume", {})
            self.assertEqual(st_res, 400, body_res)
            self.assertIn("ecogym setup --with-models", body_res["error"])

            # 6. CLI `ecogym evolve run --resume` also runs preflight BEFORE claim_resume
            with (
                patch.object(loop_mod, "claim_resume") as mock_claim,
                self.assertRaises(SystemExit) as cm_exit,
            ):
                _run_cli(
                    "evolve", "run",
                    "--ledger", str(self.service.ledger_path),
                    "--resume", "evo:resume_b",
                )
            mock_claim.assert_not_called()
            self.assertIn("ecogym setup --with-models", str(cm_exit.exception))


class WebUiModelToolsTests(unittest.TestCase):
    def test_client_js_syntax_valid(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")
        proc = subprocess.run([node, "--check", str(CLIENT_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_new_evolution_form_handles_missing_model_tools_and_defaults_off(self) -> None:
        out = _run_client_vm(
            r"""
            const catalog = {
              suites: [{
                id: "demo.suite@1", title: "示例任务组", recommended: true, repeats: 2,
                train: ["t1", "t2", "t3"], holdout_tasks: 1,
                gates: { test: "t", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
              }],
              evolve_defaults: {
                harness: "seed", generations: 3, candidates: 1, repeats: 2, minutes: 30,
                tokens: 5000000, model: "", evolver_minutes: 45, evolver_tokens: 6000000,
                evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
                auto_resume: true, check_adoptions: false, method_research: "autonomous",
                local_selection: "walk_forward/1", template_fast_track: false,
                auto_fast_track: true, early_prune: true, beam_width: 1, reuse_incumbent: false,
                use_prior_runs: false, relay_stages: 1, relay_batch: 0, relay_candidates: 0,
              },
              models: { routes: [] },
              // Intentionally omit catalog.model_tools!
            };
            resetHooks();
            const tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const text = renderText(tree);
            assert(text.includes("预测模型工具与独立训练模式"), text);
            assert(text.includes("启用预测模型工具与独立训练（默认关闭）"), text);
            assert(text.includes("沿用现有不训练的纯 Harness 轻量 CPU 进化方案"), text);
            // Collapsed by default: model list must NOT render while toggle is OFF
            assert(!text.includes("TimesFM-2.5"), text);
            assert(!text.includes("TabPFN-2.5"), text);

            const toggle = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_tools_enabled")[0];
            assert(toggle, "Missing model_tools_enabled switch");
            assert.strictEqual(toggle.props.checked, false);

            // Submit in Mode A sends all 8 fields with model_acquire_enabled gated off while model_tools_enabled=false
            await tree.props.onSubmit({ preventDefault: () => {} });
            assert.strictEqual(fetchCalls.length, 1);
            const sent = JSON.parse(fetchCalls[0].init.body);
            assert.strictEqual(sent.model_tools_enabled, false);
            assert.strictEqual(sent.model_acquire_enabled, false);
            assert.strictEqual(sent.model_pretrained_enabled, false);
            assert.strictEqual(sent.model_training_enabled, true);
            assert.deepStrictEqual(sent.enabled_models, []);
            assert.strictEqual(sent.model_device, "auto");
            assert.strictEqual(sent.model_train_seconds, 300);
            assert.strictEqual(sent.model_max_trains_per_gen, 3);

            // Toggling ON even when catalog.model_tools is undefined must NOT crash and renders fallback groups
            toggle.props.onChange({ target: { checked: true } });
            rerenderReset();
            const openTree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const openText = renderText(openTree);
            assert(openText.includes("开源时序基座 (TSFM)"), openText);
            assert(openText.includes("Chronos-3 (协变量)"), openText);
            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])

    def test_new_evolution_form_mode_b_presets_selection_checks_and_validation(self) -> None:
        caps = _sample_capabilities(runtime_ready=True, cuda=True)
        unready_caps = _sample_capabilities(runtime_ready=False, cuda=False)
        out = _run_client_vm(
            r"""
            const { caps, unreadyCaps } = payload;
            const catalog = {
              suites: [{
                id: "demo.suite@1", title: "示例任务组", recommended: true, repeats: 2,
                train: ["t1", "t2", "t3"], holdout_tasks: 1,
                gates: { test: "t", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
              }],
              evolve_defaults: {
                harness: "seed", generations: 3, candidates: 1, repeats: 2, minutes: 30,
                tokens: 5000000, model: "", evolver_minutes: 45, evolver_tokens: 6000000,
                evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
                auto_resume: true, check_adoptions: false, method_research: "autonomous",
                local_selection: "walk_forward/1", template_fast_track: false,
                auto_fast_track: true, early_prune: true, beam_width: 1, reuse_incumbent: false,
                use_prior_runs: false, relay_stages: 1, relay_batch: 0, relay_candidates: 0,
                model_tools_enabled: false, model_pretrained_enabled: true, model_training_enabled: true,
                enabled_models: [], model_device: "auto", model_train_seconds: 300, model_max_trains_per_gen: 3,
              },
              models: { routes: [] },
              model_tools: caps,
            };

            mockFetch = async (url, init) => {
              if (url.endsWith("models/tools")) {
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify(unreadyCaps) };
              }
              if (url.endsWith("models/tools/check")) {
                const body = JSON.parse(init.body);
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify({
                    ok: true, model_id: body.model_id, status: "ready", device: body.device, elapsed_ms: 42,
                  }) };
              }
              return { ok: true, status: 201, headers: { get: () => "application/json" },
                text: async () => JSON.stringify({ run_id: "evo:modeb01" }) };
            };

            resetHooks();
            let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const toggle = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_tools_enabled")[0];
            toggle.props.onChange({ target: { checked: true } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const txt = renderText(tree);
            assert(txt.includes("⚡ NVIDIA L4 (22.0 GB VRAM)"), txt);
            assert(txt.includes("model-python 已就绪"), txt);
            assert(txt.includes("Mode B 自主模型工具（默认：不预下载，按需自研/获取）"), txt);
            assert(txt.includes("自主模型工具 + 预置外部基座封装（消融）"), txt);
            assert(txt.includes("仅预置外部基座封装（消融）"), txt);
            assert(txt.includes("不耽误普通 Harness 进化"), txt);
            assert(txt.includes("就绪") && txt.includes("未缓存") && txt.includes("需令牌"), txt);

            // Click preset "仅预置外部基座封装（消融）" -> training becomes false
            const preOnlyBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).trim() === "仅预置外部基座封装（消融）",
            )[0];
            assert(preOnlyBtn, "Missing 仅预置外部基座封装（消融） preset");
            preOnlyBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const preChk = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_pretrained_enabled")[0];
            const trChk = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_training_enabled")[0];
            assert.strictEqual(preChk.props.checked, true);
            assert.strictEqual(trChk.props.checked, false);

            // Uncheck pretrained too -> BOTH false -> submit must be blocked!
            preChk.props.onChange({ target: { checked: false } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert(renderText(tree).includes("请至少勾选"), renderText(tree));
            await tree.props.onSubmit({ preventDefault: () => {} });
            assert.strictEqual(fetchCalls.length, 0, "Submit must be prevented when both sub-toggles are false");

            // Click preset "自主模型工具 + 预置外部基座封装（消融）", select models, run per-item check
            const bothBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).trim() === "自主模型工具 + 预置外部基座封装（消融）",
            )[0];
            bothBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const c3Box = findAll(tree, (n) => n.type === "input" && n.props?.["data-model-id"] === "chronos3_cov")[0];
            const lgbBox = findAll(tree, (n) => n.type === "input" && n.props?.["data-model-id"] === "lightgbm")[0];
            assert(c3Box && lgbBox, "Missing model checkboxes");
            c3Box.props.onChange({ target: { checked: true } });
            lgbBox.props.onChange({ target: { checked: true } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));

            // Click per-item check button on chronos3_cov
            const checkBtn = findAll(
              tree,
              (n) => n.type === "button" && n.props?.["data-check-model"] === "chronos3_cov",
            )[0];
            assert(checkBtn, "Missing check button for chronos3_cov");
            await checkBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert(renderText(tree).includes("可用 · auto · 42ms"), renderText(tree));

            // Expand guardrails and set device=cuda, train_seconds=180, max_trains=2
            const guardDetails = findAll(
              tree,
              (n) => n.type === "details" && renderText(n).includes("训练护栏与设备设置"),
            )[0];
            assert(guardDetails, "Missing training guardrails Details");
            guardDetails.props.onToggle({ currentTarget: { open: true } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const devSel = findAll(tree, (n) => n.type === "select" && n.props?.name === "model_device")[0];
            const secInp = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_train_seconds")[0];
            const maxInp = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_max_trains_per_gen")[0];
            assert(devSel && secInp && maxInp, "Missing guardrail inputs");
            devSel.props.onChange({ target: { value: "cuda" } });
            secInp.props.onChange({ target: { value: "180" } });
            maxInp.props.onChange({ target: { value: "2" } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));

            // Refresh probe -> switches to unreadyCaps and shows setup hint
            const refreshBtn = findAll(tree, (n) => n.type === "button" && renderText(n).trim() === "刷新探测")[0];
            assert(refreshBtn, "Missing 刷新探测 button");
            await refreshBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const afterRefresh = renderText(tree);
            assert(afterRefresh.includes("ecogym setup --with-models"), afterRefresh);
            assert(afterRefresh.includes("仅 CUDA"), afterRefresh);

            // Submit form -> verify exact payload types for all 8 fields
            await tree.props.onSubmit({ preventDefault: () => {} });
            const evoCall = fetchCalls.find((c) => c.url.endsWith("evolutions"));
            assert(evoCall, "Expected POST to evolutions");
            const sent = JSON.parse(evoCall.init.body);
            assert.strictEqual(sent.model_tools_enabled, true);
            assert.strictEqual(sent.model_acquire_enabled, true);
            assert.strictEqual(sent.model_pretrained_enabled, true);
            assert.strictEqual(sent.model_training_enabled, true);
            assert.deepStrictEqual(sent.enabled_models, ["chronos3_cov", "lightgbm"]);
            assert.strictEqual(sent.model_device, "cuda");
            assert.strictEqual(sent.model_train_seconds, 180);
            assert.strictEqual(sent.model_max_trains_per_gen, 2);

            return { ok: true };
            """,
            {"caps": caps, "unreadyCaps": unready_caps},
        )
        self.assertTrue(out["ok"])

    def test_config_card_and_artifact_badges_and_detail_inspector(self) -> None:
        out = _run_client_vm(
            r"""
            // 1. ConfigCard Mode A vs Mode B summary
            const baseView = {
              suite: { id: "s", train: ["t1"] },
              gates: { test: "t", min_delta: 0.005, confidence: 0.95 },
            };
            const modeAText = renderText(expand(exp.ConfigCard({
              view: { ...baseView, config: { generations: 3, candidates: 1, model_tools_enabled: false } },
              catalog: {}, go: () => {},
            })));
            assert(modeAText.includes("预测模型工具"), modeAText);
            assert(modeAText.includes("纯 Harness 模式（不训练/不调用外部模型）"), modeAText);

            const modeBText = renderText(expand(exp.ConfigCard({
              view: {
                ...baseView,
                config: {
                  generations: 3, candidates: 1,
                  model_tools_enabled: true,
                  model_pretrained_enabled: true,
                  model_training_enabled: true,
                  enabled_models: ["chronos3_cov", "lightgbm"],
                  model_device: "cuda",
                  model_train_seconds: 240,
                  model_max_trains_per_gen: 2,
                },
              },
              catalog: {}, go: () => {},
            })));
            const expectedModeB =
              "Mode B 自主模型工具 + 允许按需安装框架与下载权重 + " +
              "可选消融：启用预置外部基座封装";
            assert(modeBText.includes(expectedModeB), modeBText);
            assert(modeBText.includes("chronos3_cov、lightgbm"), modeBText);
            assert(modeBText.includes("设备 cuda"), modeBText);
            assert(modeBText.includes("240s"), modeBText);
            assert(modeBText.includes("每代 ≤ 2 次"), modeBText);

            // 2. Artifact badges in round EvolverStep + click opens ArtifactDetailModal fetching API
            const digest = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
            const roundArtifact = {
              digest,
              name: "channel_indep_v1",
              trainer: "lightgbm",
              created_by_gen: 1,
              metrics: { calibration_pre: 0.192, calibration_uq: 0.218 },
            };
            const fullManifest = {
              ...roundArtifact,
              kind: "tabular_forecaster",
              max_stage: "calibration_fit_prefix",
              train_tasks: ["suite.t1@1", "suite.t2@1"],
              weights_file: "model.lgb",
              weights_sha256: "ff00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",
              code_digest: "code99887766",
              config: { num_leaves: 31 },
              feature_schema: { kind: "channel_independent", n_features: 12 },
              created_by_run: "evo:modeb01",
            };
            let picked = null;
            resetHooks();
            const stepTree = expand(exp.EvolverStep({
              view: { run_id: "evo:modeb01", active: false, config: { model_tools_enabled: true } },
              round: {
                generation: 1,
                evolver: { status: "finished", seconds: 40, tokens: 12000, llm_calls: 4 },
                model_artifacts: [roundArtifact],
                notes: [],
              },
              go: () => {},
              back: {},
              onInspectArtifact: (item) => { picked = item; },
            }));
            const badgeBtn = findAll(
              stepTree,
              (n) => n.type === "button" && n.props?.["data-artifact-digest"] === digest,
            )[0];
            assert(badgeBtn, "Missing clickable artifact badge in EvolverStep");
            badgeBtn.props.onClick();
            assert.strictEqual(picked.digest, digest);

            // Render ArtifactDetailModal and execute its useResource effect against
            // GET /api/ecogym/models/artifacts/{digest}
            mockFetch = async (url) => ({
              ok: true,
              status: 200,
              headers: { get: () => "application/json" },
              text: async () => JSON.stringify(fullManifest),
            });
            resetHooks();
            runEffects = true;
            expand(exp.ArtifactDetailModal({ target: picked, onClose: () => {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            const modalTree = expand(exp.ArtifactDetailModal({ target: picked, onClose: () => {} }));
            const modalTxt = renderText(modalTree);
            assert(
              fetchCalls.some((c) => c.url.endsWith(`models/artifacts/${digest}`)),
              "Expected GET models/artifacts/{digest}",
            );
            assert(modalTxt.includes("lightgbm"), modalTxt);
            assert(modalTxt.includes("calibration_fit_prefix"), modalTxt);
            assert(modalTxt.includes("双折零泄漏前缀"), modalTxt);
            assert(modalTxt.includes("suite.t1@1、suite.t2@1"), modalTxt);
            assert(modalTxt.includes("ff00112233445566"), modalTxt);
            assert(modalTxt.includes("+0.1920") && modalTxt.includes("+0.2180"), modalTxt);

            // 3. EvolutionPage renders overview model_artifacts card and clicking opens ArtifactDetailModal
            const evoView = {
              run_id: "evo:modeb01",
              status: "finished",
              active: false,
              verifying: false,
              seed: { digest: "000000000000", name: "seed" },
              incumbent: "000000000000",
              suite: { id: "s", title: "示例", train: ["t1"], holdout_tasks: 0 },
              gates: { test: "t", min_delta: 0.005, confidence: 0.95 },
              config: {
                generations: 1, candidates: 1, repeats: 1,
                model_tools_enabled: true, model_pretrained_enabled: true, model_training_enabled: true,
                enabled_models: ["lightgbm"], model_device: "cpu",
                model_train_seconds: 180, model_max_trains_per_gen: 2,
              },
              adoptions: [],
              ancestry: [],
              rounds: [],
              model_artifacts: [roundArtifact],
              verification: { holdout: null, sealed: {} },
            };
            mockFetch = async (url) => {
              if (url.includes(`models/artifacts/${digest}`)) {
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify(fullManifest) };
              }
              return { ok: true, status: 200, headers: { get: () => "application/json" },
                text: async () => JSON.stringify(evoView) };
            };
            resetHooks();
            runEffects = true;
            expand(exp.EvolutionPage({ id: "evo:modeb01", go: () => {}, catalog: {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            let pageTree = expand(exp.EvolutionPage({ id: "evo:modeb01", go: () => {}, catalog: {} }));
            const pageTxt = renderText(pageTree);
            assert(pageTxt.includes("独立训练模型制品（1）"), pageTxt);
            const overviewBtn = findAll(
              pageTree,
              (n) => n.type === "button" && n.props?.["data-artifact-digest"] === digest,
            )[0];
            assert(overviewBtn, "Missing overview artifact badge in EvolutionPage");
            overviewBtn.props.onClick();
            rerenderReset();
            runEffects = true;
            expand(exp.EvolutionPage({ id: "evo:modeb01", go: () => {}, catalog: {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            pageTree = expand(exp.EvolutionPage({ id: "evo:modeb01", go: () => {}, catalog: {} }));
            const dialog = findAll(pageTree, (n) => n.props?.role === "dialog")[0];
            assert(dialog, "Expected ArtifactDetailModal dialog to open when clicking overview artifact badge");
            const dialogTxt = renderText(dialog);
            assert(dialogTxt.includes("calibration_fit_prefix") && dialogTxt.includes("ff00112233445566"), dialogTxt);
            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])

    def test_evolver_metric_keys_deep_merge_and_tool_result_briefs(self) -> None:
        out = _run_client_vm(
            r"""
            // 1. resultBrief uses evolver.py's pretrained_models key (with pretrained fallback)
            assert.strictEqual(
              exp.resultBrief("list_model_tools", {
                pretrained_models: [{ id: "chronos3_cov" }, { id: "tabicl_v2" }],
                trainers: [{ id: "lightgbm" }],
              }),
              "2 基座 · 1 训练器",
            );
            assert.strictEqual(
              exp.resultBrief("list_model_tools", { pretrained: ["a"], trainers: ["b", "c"] }),
              "1 基座 · 2 训练器",
            );
            assert.strictEqual(
              exp.resultBrief("probe_pretrained_model", { gain: 0.0125 }),
              "增益 +0.0125",
            );
            assert.strictEqual(
              exp.resultBrief("train_standalone_model", { artifact_digest: "abcdef1234567890" }),
              "制品 abcdef123456",
            );

            // 2. Real evolver_model_trained metric keys (calibration_pre_mean / calibration_uq_mean)
            //    render on ModelArtifactBadges and survive ArtifactDetailModal merge when disk manifest
            //    has empty metrics: {} or training-only metrics with nullish entries.
            const digest = "b1c2d3e4f5a60718293a4b5c6d7e8f90b1c2d3e4f5a60718293a4b5c6d7e8f90";
            const ledgerItem = {
              digest,
              name: "channel_indep_v2",
              trainer: "lightgbm",
              generation: 2,
              metrics: {
                status: "ok",
                pre_mean: 0.175,
                mean: 0.204,
                calibration_pre_mean: 0.175,
                calibration_uq_mean: 0.204,
                gain: 0.0315,
              },
            };
            const badgeTree = expand(exp.ModelArtifactBadges({ artifacts: [ledgerItem] }));
            const badgeTxt = renderText(badgeTree);
            assert(badgeTxt.includes("pre +0.175") && badgeTxt.includes("uq +0.204"), badgeTxt);

            // Case A: disk manifest.json has empty metrics: {} (real save-before-eval flow)
            const diskManifestEmpty = {
              digest,
              name: "channel_indep_v2",
              kind: "tabular_forecaster",
              trainer: "lightgbm",
              max_stage: "calibration_fit_prefix",
              train_tasks: ["suite.t1@1"],
              weights_file: "model.lgb",
              weights_sha256: "1122334455667788990011223344556677889900112233445566778899001122",
              metrics: {},
            };
            mockFetch = async () => ({
              ok: true,
              status: 200,
              headers: { get: () => "application/json" },
              text: async () => JSON.stringify(diskManifestEmpty),
            });
            resetHooks();
            runEffects = true;
            expand(exp.ArtifactDetailModal({ target: ledgerItem, onClose: () => {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            const modalEmpty = renderText(expand(exp.ArtifactDetailModal({ target: ledgerItem, onClose: () => {} })));
            assert(modalEmpty.includes("+0.1750") && modalEmpty.includes("+0.2040"), modalEmpty);
            assert(modalEmpty.includes("gain: 0.0315"), modalEmpty);
            assert(modalEmpty.includes("第 2 代"), modalEmpty);
            // Primary keys must NOT be duplicated in extraMetrics footer
            assert(!modalEmpty.includes("calibration_pre_mean:"), modalEmpty);
            assert(!modalEmpty.includes("calibration_uq_mean:"), modalEmpty);
            assert(!modalEmpty.includes("pre_mean:"), modalEmpty);

            // Case B: disk manifest.json has training-only metric + null calibration_pre
            const diskManifestWithTrain = {
              ...diskManifestEmpty,
              metrics: { train_loss: 0.0412, calibration_pre: null },
            };
            mockFetch = async () => ({
              ok: true,
              status: 200,
              headers: { get: () => "application/json" },
              text: async () => JSON.stringify(diskManifestWithTrain),
            });
            resetHooks();
            runEffects = true;
            expand(exp.ArtifactDetailModal({ target: ledgerItem, onClose: () => {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            const modalMerged = renderText(expand(exp.ArtifactDetailModal({ target: ledgerItem, onClose: () => {} })));
            assert(modalMerged.includes("+0.1750") && modalMerged.includes("+0.2040"), modalMerged);
            assert(modalMerged.includes("train_loss: 0.0412"), modalMerged);
            assert(modalMerged.includes("gain: 0.0315"), modalMerged);

            // Case C: fallback to pre_mean / mean when only short keys exist
            const shortOnly = exp.artifactMetricsOf({ metrics: { pre_mean: -0.02, mean: 0.05 } });
            assert.strictEqual(shortOnly.pre, -0.02);
            assert.strictEqual(shortOnly.uq, 0.05);

            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])

    def test_model_tools_panel_ready_filter_uncheck_and_refresh_clears_checks(self) -> None:
        caps = _sample_capabilities(runtime_ready=True, cuda=True)
        unready_caps = _sample_capabilities(runtime_ready=False, cuda=False)
        out = _run_client_vm(
            r"""
            const { caps, unreadyCaps } = payload;
            const catalog = {
              suites: [{ id: "s1", title: "Demo Suite", recommended: true, train: ["t1"], holdout_tasks: 1, repeats: 2,
                         gates: { test: "t", min_delta: 0.005, confidence: 0.95 } }],
              models: { routes: [] },
              model_tools: caps,
              evolve_defaults: {
                generations: 2, candidates: 1, minutes: 20, tokens: 100000,
                evolver_model: "deepseek/chat", evolver_minutes: 30, evolver_tokens: 100000,
                model_tools_enabled: false, model_pretrained_enabled: true, model_training_enabled: true,
                enabled_models: [], model_device: "auto", model_train_seconds: 300, model_max_trains_per_gen: 3,
              },
            };
            mockFetch = async (url, init) => {
              if (url.endsWith("models/tools/check")) {
                const body = JSON.parse(init.body);
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify({
                    ok: true, model_id: body.model_id, status: "ready", device: body.device, elapsed_ms: 17,
                  }) };
              }
              if (url.endsWith("models/tools")) {
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify(unreadyCaps) };
              }
              return { ok: true, status: 201, headers: { get: () => "application/json" },
                text: async () => JSON.stringify({ run_id: "evo:ok" }) };
            };

            resetHooks();
            let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            findAll(tree, (n) => n.type === "input" && n.props?.name === "model_tools_enabled")[0]
              .props.onChange({ target: { checked: true } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));

            // Initially both categories are enabled: 6 ready models total (3 pretrained + 3 trainers)
            const pickReadyAll = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).startsWith("勾选已就绪（"),
            )[0];
            assert(renderText(pickReadyAll).includes("（6）"), renderText(pickReadyAll));

            // Switch to autonomous preset -> "勾选已就绪" counts/selects ONLY the 3 ready trainers
            const autoLabel = "Mode B 自主模型工具（默认：不预下载，按需自研/获取）";
            const trainOnlyBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).trim() === autoLabel,
            )[0];
            trainOnlyBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const pickReadyBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).startsWith("勾选已就绪（"),
            )[0];
            assert(renderText(pickReadyBtn).includes("（3）"), renderText(pickReadyBtn));
            pickReadyBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const lgbBox = findAll(tree, (n) => n.type === "input" && n.props?.["data-model-id"] === "lightgbm")[0];
            const c3Box = findAll(tree, (n) => n.type === "input" && n.props?.["data-model-id"] === "chronos3_cov")[0];
            assert.strictEqual(lgbBox.props.checked, true);
            assert.strictEqual(c3Box.props.checked, false);

            // Switch to "仅预置外部基座封装（消融）" while lightgbm is checked:
            // - warning should appear (0 active checked models)
            // - lightgbm checkbox stays enabled so user can uncheck it (not stuck disabled!)
            const preOnlyBtn = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).trim() === "仅预置外部基座封装（消融）",
            )[0];
            preOnlyBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert(renderText(tree).includes("实际生效的模型工具将为空"), renderText(tree));
            const lgbBoxDisabledGroup = findAll(
              tree,
              (n) => n.type === "input" && n.props?.["data-model-id"] === "lightgbm",
            )[0];
            assert.strictEqual(lgbBoxDisabledGroup.props.checked, true);
            assert.strictEqual(lgbBoxDisabledGroup.props.disabled, false);

            // Submitting while all checked models belong to disabled categories must be blocked cleanly
            let postedBody = null;
            const origFetch = globalThis.fetch;
            globalThis.fetch = async (url, init = {}) => {
              if (String(url).endsWith("/evolutions") && init.method === "POST") {
                postedBody = JSON.parse(init.body);
                return { ok: true, status: 200, text: async () => JSON.stringify({ run_id: "evo:should_not_run" }) };
              }
              return origFetch(url, init);
            };
            await tree.props.onSubmit({ preventDefault: () => {} });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            globalThis.fetch = origFetch;
            assert.strictEqual(postedBody, null);
            assert(renderText(tree).includes("已勾选的模型均属于当前关闭的类别"), renderText(tree));

            // Run per-model check, then refresh probe -> stale check badge must be cleared
            const chkBtn = findAll(
              tree,
              (n) => n.type === "button" && n.props?.["data-check-model"] === "chronos3_cov",
            )[0];
            await chkBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert(renderText(tree).includes("可用 · auto · 17ms"), renderText(tree));

            const refreshBtn = findAll(tree, (n) => n.type === "button" && renderText(n).trim() === "刷新探测")[0];
            await refreshBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert(!renderText(tree).includes("可用 · auto · 17ms"), renderText(tree));

            return { ok: true };
            """,
            {"caps": caps, "unreadyCaps": unready_caps},
        )
        self.assertTrue(out["ok"])

    def test_fresh_machine_ux_and_chronos_lora_unsupported_handling(self) -> None:
        fresh_caps = _sample_capabilities(runtime_ready=False, cuda=False)
        fresh_caps["hardware"] = {
            "requested_device": "auto",
            "effective_device": "mps",
            "label": "Apple Silicon (10 cores, MPS requires PyTorch)",
            "cuda_available": False,
            "cuda_device_name": None,
            "vram_gb": None,
            "mps_available": True,
            "cpu_count": 10,
            "torch_version": None,
        }
        # Include chronos_lora as unsupported (and defensively test ready_models filtering too)
        fresh_caps["groups"][3]["models"].append({
            "id": "chronos_lora",
            "name": "Chronos-LoRA",
            "category": "trainer",
            "group": "sequence_trainer",
            "status": "unsupported",
            "supported": False,
            "reason": "Experimental / not yet implemented",
            "device": "mps",
            "description": "Low-rank adapter fine-tuning (experimental).",
        })
        fresh_caps["models"]["chronos_lora"] = fresh_caps["groups"][3]["models"][-1]
        fresh_caps["ready_models"] = ["builtin_ridge_mlp", "chronos_lora"]

        out = _run_client_vm(
            r"""
            const { freshCaps } = payload;
            const catalog = {
              suites: [{
                id: "demo.suite@1", title: "示例任务组", recommended: true, repeats: 2,
                train: ["t1", "t2", "t3"], holdout_tasks: 1,
                gates: { test: "t", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
              }],
              evolve_defaults: {
                harness: "seed", generations: 3, candidates: 1, repeats: 2, minutes: 30,
                tokens: 5000000, model: "", evolver_minutes: 45, evolver_tokens: 6000000,
                evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
                auto_resume: true, check_adoptions: false, method_research: "autonomous",
                local_selection: "walk_forward/1", template_fast_track: false,
                auto_fast_track: true, early_prune: true, beam_width: 1, reuse_incumbent: false,
                use_prior_runs: false, relay_stages: 1, relay_batch: 0, relay_candidates: 0,
                model_tools_enabled: false, model_pretrained_enabled: true, model_training_enabled: true,
                enabled_models: [], model_device: "auto", model_train_seconds: 300, model_max_trains_per_gen: 3,
              },
              models: { routes: [] },
              model_tools: freshCaps,
            };

            // 1. Fresh machine Mode B UX + chronos_lora disabled + 1-click builtin_ridge_mlp switch
            resetHooks();
            let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            findAll(tree, (n) => n.type === "input" && n.props?.name === "model_tools_enabled")[0]
              .props.onChange({ target: { checked: true } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const txt = renderText(tree);
            assert(txt.includes("MPS requires PyTorch"), txt);
            assert(txt.includes("启动前检查将拒绝运行"), txt);
            assert(txt.includes("ecogym setup --with-models"), txt);
            assert(txt.includes("暂不支持"), txt);

            // chronos_lora is excluded from readyModels count (only builtin_ridge_mlp -> 1)
            const pickReady = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).startsWith("勾选已就绪（"),
            )[0];
            assert(renderText(pickReady).includes("（1）"), renderText(pickReady));
            assert.strictEqual(pickReady.props.disabled, false);

            // chronos_lora checkbox and check button are both disabled
            const loraBox = findAll(
              tree,
              (n) => n.type === "input" && n.props?.["data-model-id"] === "chronos_lora",
            )[0];
            const loraChk = findAll(
              tree,
              (n) => n.type === "button" && n.props?.["data-check-model"] === "chronos_lora",
            )[0];
            assert(loraBox && loraBox.props.disabled === true, "chronos_lora checkbox must be disabled");
            assert(loraChk && loraChk.props.disabled === true, "chronos_lora check button must be disabled");
            assert.strictEqual(renderText(loraChk).trim(), "暂不支持");

            // Switch to "仅预置外部基座封装（消融）": readyModels becomes 0 and button is disabled
            const preOnlyBtnFresh = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).trim() === "仅预置外部基座封装（消融）",
            )[0];
            preOnlyBtnFresh.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const pickReadyZero = findAll(
              tree,
              (n) => n.type === "button" && renderText(n).startsWith("勾选已就绪（"),
            )[0];
            assert(renderText(pickReadyZero).includes("（0）"), renderText(pickReadyZero));
            assert.strictEqual(pickReadyZero.props.disabled, true);

            // Click 1-click "仅用内置训练器试跑（builtin_ridge_mlp）" button
            const builtinBtn = findAll(
              tree,
              (n) => n.type === "button" && n.props?.["data-use-builtin-only"] === "1",
            )[0];
            assert(builtinBtn, "Missing 1-click builtin_ridge_mlp button");
            builtinBtn.props.onClick();
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const readyTxt = renderText(tree);
            assert(readyTxt.includes("零依赖内置训练器模式就绪"), readyTxt);

            // Submit sends exact builtin-only payload that backend _preflight_model_tools accepts
            await tree.props.onSubmit({ preventDefault: () => {} });
            assert.strictEqual(fetchCalls.length, 1);
            const sent = JSON.parse(fetchCalls[0].init.body);
            assert.strictEqual(sent.model_tools_enabled, true);
            assert.strictEqual(sent.model_pretrained_enabled, false);
            assert.strictEqual(sent.model_training_enabled, true);
            assert.deepStrictEqual(sent.enabled_models, ["builtin_ridge_mlp"]);

            // 2. Stale localStorage containing chronos_lora: checkbox stays uncheckable and submit is blocked
            localStorage.setItem(exp.SAVED, JSON.stringify({
              _schema: 6,
              suite: "demo.suite@1",
              model_tools_enabled: true,
              model_pretrained_enabled: true,
              model_training_enabled: true,
              enabled_models: ["chronos_lora"],
            }));
            fetchCalls.length = 0;
            resetHooks();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const staleTxt = renderText(tree);
            assert(staleTxt.includes("暂不支持的实验性模型"), staleTxt);
            const staleLoraBox = findAll(
              tree,
              (n) => n.type === "input" && n.props?.["data-model-id"] === "chronos_lora",
            )[0];
            assert.strictEqual(staleLoraBox.props.checked, true);
            assert.strictEqual(staleLoraBox.props.disabled, false);

            await tree.props.onSubmit({ preventDefault: () => {} });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert.strictEqual(fetchCalls.length, 0, "Submit must be blocked when unsupported model is selected");
            assert(renderText(tree).includes("暂不支持的模型：chronos_lora"), renderText(tree));

            // Unchecking chronos_lora clears the unsupported state and re-disables the checkbox
            const uncheckLora = findAll(
              tree,
              (n) => n.type === "input" && n.props?.["data-model-id"] === "chronos_lora",
            )[0];
            uncheckLora.props.onChange({ target: { checked: false } });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const afterUncheck = findAll(
              tree,
              (n) => n.type === "input" && n.props?.["data-model-id"] === "chronos_lora",
            )[0];
            assert.strictEqual(afterUncheck.props.checked, false);
            assert.strictEqual(afterUncheck.props.disabled, true);

            // 3. Stale localStorage with builtin_ridge_mlp + chronos_lora must NOT show "零依赖内置训练器模式就绪"
            //    and chronos_lora / cuda_only tirex2 cards must NOT show misleading "· mps" device text
            localStorage.setItem(exp.SAVED, JSON.stringify({
              _schema: 6,
              suite: "demo.suite@1",
              model_tools_enabled: true,
              model_pretrained_enabled: false,
              model_training_enabled: true,
              enabled_models: ["builtin_ridge_mlp", "chronos_lora"],
            }));
            resetHooks();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            const mixedTxt = renderText(tree);
            assert(!mixedTxt.includes("零依赖内置训练器模式就绪"), mixedTxt);
            assert(mixedTxt.includes("暂不支持的实验性模型"), mixedTxt);
            assert(!mixedTxt.includes("chronos_lora  · mps") && !mixedTxt.includes("chronos_lora · mps"), mixedTxt);
            assert(!mixedTxt.includes("tirex2  · mps") && !mixedTxt.includes("tirex2 · mps"), mixedTxt);

            // 4. Stale localStorage with unknown model ID shows danger alert and blocks submit
            localStorage.setItem(exp.SAVED, JSON.stringify({
              _schema: 6,
              suite: "demo.suite@1",
              model_tools_enabled: true,
              model_pretrained_enabled: true,
              model_training_enabled: true,
              enabled_models: ["legacy_removed_model"],
            }));
            fetchCalls.length = 0;
            resetHooks();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert(renderText(tree).includes("未知模型 ID"), renderText(tree));
            await tree.props.onSubmit({ preventDefault: () => {} });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert.strictEqual(fetchCalls.length, 0);
            assert(renderText(tree).includes("未知模型 ID：legacy_removed_model"), renderText(tree));

            // 5. Non-integer model_max_trains_per_gen is rejected cleanly on submit
            localStorage.setItem(exp.SAVED, JSON.stringify({
              _schema: 6,
              suite: "demo.suite@1",
              model_tools_enabled: true,
              model_pretrained_enabled: false,
              model_training_enabled: true,
              enabled_models: ["builtin_ridge_mlp"],
              model_max_trains_per_gen: 1.5,
            }));
            fetchCalls.length = 0;
            resetHooks();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            await tree.props.onSubmit({ preventDefault: () => {} });
            rerenderReset();
            tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
            assert.strictEqual(fetchCalls.length, 0);
            assert(renderText(tree).includes("每代最大独立训练次数必须是非负整数"), renderText(tree));

            return { ok: true };
            """,
            {"freshCaps": fresh_caps},
        )
        self.assertTrue(out["ok"])

    def test_ui_renders_train_failures_lineage_adoption_status_and_trainer_source_modal(self) -> None:
        out = _run_client_vm(
            r"""
            const dParent = "1111111111111111111111111111111111111111111111111111111111111111";
            const dChild = "2222222222222222222222222222222222222222222222222222222222222222";
            const dRunnerUp = "3333333333333333333333333333333333333333333333333333333333333333";
            const dUnused = "4444444444444444444444444444444444444444444444444444444444444444";

            const artParent = {
              artifact_digest: dParent,
              digest: dParent,
              name: "resid_prior_v1",
              kind: "custom_prior",
              trainer: "custom:train_v1.py",
              generation: 1,
              has_trainer_source: true,
              metrics: { status: "ready", train_loss: 0.25, val_loss: 0.34 },
            };
            const artChild = {
              artifact_digest: dChild,
              digest: dChild,
              name: "resid_prior_v2",
              kind: "custom_prior",
              trainer: "custom:train_v2.py",
              generation: 2,
              parent_artifact_digest: dParent,
              optimization_note: "added l2=0.25 regularization and halved lr",
              has_trainer_source: true,
              extra_files: ["scaler.json"],
              tensor_schema: { w: { shape: [4], dtype: "float32" } },
              metrics: { status: "ready", train_loss: 0.14, val_loss: 0.19 },
            };
            const artRunnerUp = {
              artifact_digest: dRunnerUp,
              digest: dRunnerUp,
              name: "runner_up_v1",
              kind: "tabular_regressor",
              trainer: "lightgbm",
              generation: 1,
            };
            const artUnused = {
              artifact_digest: dUnused,
              digest: dUnused,
              name: "unused_v1",
              kind: "tabular_regressor",
              trainer: "catboost",
              generation: 2,
            };
            const failures = [
              {
                generation: 1,
                name: "diverged_v1",
                kind: "custom_prior",
                trainer: "custom:train_fail.py",
                parent_artifact_digest: dParent,
                optimization_note: "aggressive lr=1.0",
                config: { lr: 1.0, epochs: 30 },
                error: "ValueError: nan gradient explosion",
                timed_out: false,
                seconds: 2.3,
              },
              {
                generation: 1,
                name: "slow_v1",
                kind: "custom_prior",
                trainer: "custom:train_slow.py",
                error: "custom trainer timed out after 30s",
                timed_out: true,
                seconds: 30.1,
              },
            ];

            const evoView = {
              run_id: "evo:autoloop01",
              status: "finished",
              active: false,
              verifying: false,
              seed: { digest: "000000000000", name: "seed" },
              incumbent: "h_g2a",
              suite: { id: "s", title: "示例", train: ["t1"], holdout_tasks: 0 },
              gates: { test: "t", min_delta: 0.005, confidence: 0.95 },
              config: {
                generations: 2, candidates: 2, repeats: 1,
                model_tools_enabled: true, model_pretrained_enabled: true, model_training_enabled: true,
                enabled_models: [], model_device: "cpu", model_train_seconds: 300, model_max_trains_per_gen: 3,
              },
              adoptions: [
                { generation: 1, name: "a", digest: "h_g1a", delta: 0.018 },
                { generation: 2, name: "a", digest: "h_g2a", delta: 0.028 },
              ],
              ancestry: [],
              model_artifacts: [artParent, artRunnerUp, artChild, artUnused],
              model_train_failures: failures,
              rounds: [
                {
                  generation: 1,
                  finished: true,
                  incumbent: "000000000000",
                  incumbent_after: "h_g1a",
                  adopted: "a",
                  evolver: { status: "finished", seconds: 42, tokens: 10000, llm_calls: 5 },
                  model_artifacts: [artParent, artRunnerUp],
                  model_train_failures: failures,
                  episodes: [],
                  notes: [],
                  candidates: [
                    {
                      name: "a", digest: "h_g1a", status: "adopted",
                      artifact_digests: [dParent],
                      decision: { adopted: true, delta: 0.018, interval: [0.005, 0.03], reason: "adopted", tasks: [] },
                    },
                    {
                      name: "b", digest: "h_g1b", status: "passed",
                      artifact_digests: [dRunnerUp],
                      decision: { adopted: true, delta: 0.011, interval: [0.001, 0.02], reason: "passed", tasks: [] },
                    },
                  ],
                },
                {
                  generation: 2,
                  finished: true,
                  incumbent: "h_g1a",
                  incumbent_after: "h_g2a",
                  adopted: "a",
                  evolver: { status: "finished", seconds: 38, tokens: 9000, llm_calls: 4 },
                  model_artifacts: [artChild, artUnused],
                  model_train_failures: [],
                  episodes: [],
                  notes: [],
                  candidates: [
                    {
                      name: "a", digest: "h_g2a", status: "adopted",
                      artifact_digests: [dChild],
                      changes: [{
                        path: "template/model_tools.json",
                        patch: `-  "digest": "${dParent}"\n+  "digest": "${dChild}"\n`,
                      }],
                      decision: { adopted: true, delta: 0.028, interval: [0.01, 0.04], reason: "adopted", tasks: [] },
                    },
                    {
                      name: "b", digest: "h_g2b", status: "invalid",
                      artifact_digests: [dUnused],
                      decision: null,
                    },
                  ],
                },
              ],
              verification: { holdout: null, sealed: {} },
            };

            // 1. Verify artifactUsageMap downstream adoption/ablation semantics
            const uMap = exp.artifactUsageMap(evoView);
            assert.strictEqual(uMap.get(dChild).status, "adopted");
            assert.strictEqual(uMap.get(dChild).in_incumbent, true);
            assert.strictEqual(uMap.get(dParent).status, "adopted");
            assert.strictEqual(uMap.get(dParent).in_incumbent, false);
            assert.strictEqual(uMap.get(dParent).candidates.length, 1); // g2a ablation '-' line NOT credited
            assert.strictEqual(uMap.get(dRunnerUp).status, "tested_rejected"); // runner-up 'passed' NOT adopted
            assert.strictEqual(uMap.get(dUnused).status, "unused"); // invalid candidate ignored

            // 2. Verify ModelArtifactBadges renders status tags, delta, parent lineage, and 脚本 tag
            const badgesTxt = renderText(expand(exp.ModelArtifactBadges({
              artifacts: evoView.model_artifacts, usageMap: uMap, onInspect: () => {},
            })));
            assert(badgesTxt.includes("在任使用中"), badgesTxt);
            assert(badgesTxt.includes("已采纳·在任已移除"), badgesTxt);
            assert(badgesTxt.includes("已测未采纳"), badgesTxt);
            assert(badgesTxt.includes("未使用"), badgesTxt);
            assert(badgesTxt.includes("+0.0280"), badgesTxt);
            assert(badgesTxt.includes("↳ 11111111"), badgesTxt);
            assert(badgesTxt.includes("脚本"), badgesTxt);

            // 3. Verify EvolutionPage renders combined artifacts + failures overview card & GenerationStory summary
            const childDetail = {
              ...artChild,
              max_stage: "calibration_fit_prefix",
              train_tasks: ["t1"],
              weights_file: "weights.npz",
              weights_sha256: "aaaa1111bbbb2222",
              trainer_source_file: "trainer_source.py",
              trainer_source_sha256: "cccc3333dddd4444",
              trainer_source: "# verified custom v2\nL2 = 0.25\n",
            };
            const parentDetail = {
              ...artParent,
              max_stage: "calibration_fit_prefix",
              train_tasks: ["t1"],
              weights_file: "weights.npz",
              weights_sha256: "eeee5555ffff6666",
              trainer_source_file: "trainer_source.py",
              trainer_source_error: "trainer_source.py SHA-256 mismatch",
            };
            mockFetch = async (url) => {
              if (url.includes(dChild)) {
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify(childDetail) };
              }
              if (url.includes(dParent)) {
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify(parentDetail) };
              }
              return { ok: true, status: 200, headers: { get: () => "application/json" },
                text: async () => JSON.stringify(evoView) };
            };
            resetHooks();
            runEffects = true;
            expand(exp.EvolutionPage({ id: "evo:autoloop01", go: () => {}, catalog: {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            let pageTree = expand(exp.EvolutionPage({ id: "evo:autoloop01", go: () => {}, catalog: {} }));
            const pageTxt = renderText(pageTree);
            assert(pageTxt.includes("独立训练模型制品（4 · 失败/超时 2）"), pageTxt);
            assert(pageTxt.includes("diverged_v1") && pageTxt.includes("nan gradient explosion"), pageTxt);
            assert(pageTxt.includes("slow_v1") && pageTxt.includes("⏱ 超时"), pageTxt);
            assert(pageTxt.includes("训练失败 2"), pageTxt); // in GenerationStory roundLine

            // Click child artifact -> ArtifactDetailModal opens with lineage, adoption, extra_files,
            // tensor_schema, and verified read-only trainer_source.py; then click parent link -> switches
            // to parent & shows tamper alert
            const childBtn = findAll(
              pageTree,
              (n) => n.type === "button" && n.props?.["data-artifact-digest"] === dChild,
            )[0];
            assert(childBtn, "Missing child artifact chip");
            childBtn.props.onClick();
            rerenderReset();
            runEffects = true;
            expand(exp.EvolutionPage({ id: "evo:autoloop01", go: () => {}, catalog: {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            pageTree = expand(exp.EvolutionPage({ id: "evo:autoloop01", go: () => {}, catalog: {} }));
            const dialog = findAll(pageTree, (n) => n.props?.role === "dialog")[0];
            assert(dialog, "Expected ArtifactDetailModal dialog");
            const dlgTxt = renderText(dialog);
            assert(dlgTxt.includes("在任使用中"), dlgTxt);
            assert(dlgTxt.includes("g2a (adopted, Δ +0.0280)"), dlgTxt);
            assert(dlgTxt.includes("added l2=0.25 regularization and halved lr"), dlgTxt);
            assert(dlgTxt.includes("scaler.json"), dlgTxt);
            assert(dlgTxt.includes("只读存档 · 推理绝不执行"), dlgTxt);
            assert(dlgTxt.includes("查看只读训练脚本 trainer_source.py"), dlgTxt);
            assert(dlgTxt.includes("张量模式 (tensor_schema)"), dlgTxt);

            // Toggle collapsible <details> to expand verified read-only trainer_source.py
            const srcDetails = findAll(
              dialog,
              (n) => n.type === "details" && renderText(n).includes("查看只读训练脚本"),
            )[0];
            assert(srcDetails, "Missing collapsible trainer_source.py <details>");
            srcDetails.props.onToggle({ currentTarget: { open: true } });
            rerenderReset();
            pageTree = expand(exp.EvolutionPage({ id: "evo:autoloop01", go: () => {}, catalog: {} }));
            const expandedDlg = findAll(pageTree, (n) => n.props?.role === "dialog")[0];
            assert(renderText(expandedDlg).includes("L2 = 0.25"), renderText(expandedDlg));

            // Click parent artifact link inside modal -> switches to parent and shows trainer_source_error danger alert
            const parentLink = findAll(
              expandedDlg,
              (n) => n.type === "a" && renderText(n).includes("resid_prior_v1"),
            )[0];
            assert(parentLink, "Missing clickable parent lineage link in modal");
            parentLink.props.onClick({ preventDefault: () => {} });
            rerenderReset();
            runEffects = true;
            expand(exp.EvolutionPage({ id: "evo:autoloop01", go: () => {}, catalog: {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            pageTree = expand(exp.EvolutionPage({ id: "evo:autoloop01", go: () => {}, catalog: {} }));
            const parentDlgTxt = renderText(findAll(pageTree, (n) => n.props?.role === "dialog")[0]);
            assert(parentDlgTxt.includes("只读训练脚本校验失败：trainer_source.py SHA-256 mismatch"), parentDlgTxt);
            assert(parentDlgTxt.includes("已采纳·在任已移除"), parentDlgTxt);

            // 4. Failures-only run (0 artifacts, 1 failure) still renders overview failure card
            const failOnlyView = { ...evoView, model_artifacts: [], model_train_failures: [failures[0]] };
            mockFetch = async () => ({
              ok: true, status: 200, headers: { get: () => "application/json" },
              text: async () => JSON.stringify(failOnlyView),
            });
            resetHooks();
            runEffects = true;
            expand(exp.EvolutionPage({ id: "evo:failonly", go: () => {}, catalog: {} }));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            const failOnlyTree = expand(exp.EvolutionPage({ id: "evo:failonly", go: () => {}, catalog: {} }));
            const failOnlyTxt = renderText(failOnlyTree);
            assert(failOnlyTxt.includes("独立模型训练记录（失败/超时 1）"), failOnlyTxt);
            assert(failOnlyTxt.includes("nan gradient explosion"), failOnlyTxt);

            // 5. Evidence readText & train_standalone_model callTarget/ToolAction show lineage & trainer script labels
            assert(exp.readText({ kind: "evidence", key: "model_artifacts.md" }).includes("独立模型制品与避坑记忆"));
            assert(exp.readText({ kind: "evidence", key: "trainers/g1_x_11111111.py" }).includes("训练脚本"));
            const targetLine = exp.callTarget(
              {
                name: "mcp__ecogym__train_standalone_model",
                target: JSON.stringify({
                  name: "resid_prior_v2",
                  trainer_or_script: "train_v2.py",
                  parent_artifact_digest: dParent,
                }),
              },
              "train_standalone_model",
            );
            assert(targetLine.includes("resid_prior_v2 · train_v2.py ← 11111111"), targetLine);
            const actTxt = renderText(expand(exp.ToolAction({
              item: {
                tool: "train_standalone_model",
                arguments: {
                  name: "resid_prior_v2",
                  trainer_or_script: "train_v2.py",
                  parent_artifact_digest: dParent,
                  optimization_note: "tuned l2",
                },
                result: { artifact_digest: dChild },
              },
              catalog: {},
            })));
            assert(actTxt.includes("11111111") && actTxt.includes("tuned l2"), actTxt);

            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])

    def test_ui_modal_edge_cases_stale_error_reset_cross_run_parent_and_live_evolver_step(self) -> None:
        out = _run_client_vm(
            r"""
            const dExtParent = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
            const dChild = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

            // 1. useResource resets error on modal close -> reopen (no stale 404 flash!)
            //    and Details gets a distinct key per digest
            let failChild = true;
            mockFetch = async (url) => {
              if (url.includes(dChild) && failChild) {
                return { ok: false, status: 404, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify({ error: "not found yet" }) };
              }
              if (url.includes(dChild)) {
                return { ok: true, status: 200, headers: { get: () => "application/json" },
                  text: async () => JSON.stringify({
                    digest: dChild, name: "child_v2", trainer: "custom:c.py",
                    parent_artifact_digest: dExtParent,
                    trainer_source_file: "trainer_source.py",
                    trainer_source: "# child code\n",
                  }) };
              }
              return { ok: false, status: 404, headers: { get: () => "application/json" },
                text: async () => JSON.stringify({ error: "parent missing" }) };
            };
            const targetChild = {
              artifact_digest: dChild, name: "child_v2", trainer: "custom:c.py",
              parent_artifact_digest: dExtParent,
            };
            const baseModalProps = { target: targetChild, view: null, onInspect: () => {}, onClose: () => {} };
            resetHooks();
            runEffects = true;
            expand(exp.ArtifactDetailModal(baseModalProps));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            let modal1 = expand(exp.ArtifactDetailModal(baseModalProps));
            assert(renderText(modal1).includes("not found yet"), renderText(modal1));

            // Close modal (target=null) -> effect resets last.current + state
            rerenderReset();
            runEffects = true;
            expand(exp.ArtifactDetailModal({ ...baseModalProps, target: null }));
            for (const eff of pendingEffects) eff();
            runEffects = false;

            // Reopen same child BEFORE fetch finishes: MUST NOT flash stale "not found yet" error!
            failChild = false;
            rerenderReset();
            const reopenedBeforeFetch = expand(exp.ArtifactDetailModal(baseModalProps));
            assert(!renderText(reopenedBeforeFetch).includes("not found yet"), "Stale 404 flashed on reopen!");

            // Finish fetch -> Details carries per-digest key and cross-run parent link is clickable
            rerenderReset();
            runEffects = true;
            expand(exp.ArtifactDetailModal(baseModalProps));
            for (const eff of pendingEffects) eff();
            await new Promise((r) => setTimeout(r, 10));
            runEffects = false;
            rerenderReset();
            let clickedCrossRun = null;
            const rawLoaded = exp.ArtifactDetailModal({
              target: targetChild,
              view: {
                incumbent: "h_inc",
                model_artifacts: [targetChild],
                rounds: [{ generation: 1, candidates: [{ digest: "h_inc", artifact_digests: [dChild] }] }],
                adoptions: [],
              },
              onInspect: (obj) => { clickedCrossRun = obj; },
              onClose: () => {},
            });
            const rawDetails = findAll(rawLoaded, (n) => n.props?.key === `trainer-src-${dChild}`);
            assert.strictEqual(rawDetails.length, 1, "Expected per-digest key on trainer_source Details");
            const modalLoaded = expand(rawLoaded);
            const modalLoadedTxt = renderText(modalLoaded);
            assert(modalLoadedTxt.includes("继承自在任版本"), modalLoadedTxt);
            assert(!modalLoadedTxt.includes("尚无候选模板引用"), modalLoadedTxt);
            const detNodes = findAll(
              modalLoaded,
              (n) => n.type === "details" && renderText(n).includes("查看只读训练脚本"),
            );
            assert.strictEqual(detNodes.length, 1);
            // Cross-run parent link (dExtParent is NOT in view.model_artifacts) must STILL be clickable
            const extLink = findAll(
              modalLoaded,
              (n) => n.type === "a" && renderText(n).includes(dExtParent.slice(0, 8)),
            )[0];
            assert(extLink, "Missing clickable cross-run parent link in ArtifactDetailModal");
            extLink.props.onClick({ preventDefault: () => {} });
            assert.strictEqual(clickedCrossRun?.artifact_digest, dExtParent);

            // Check ModelTrainFailures cross-run parent link too
            let failParentClicked = null;
            const failTree = expand(exp.ModelTrainFailures({
              failures: [{
                generation: 2, name: "cross_fail", trainer: "custom:f.py",
                parent_artifact_digest: dExtParent, error: "OOM", timed_out: false, seconds: 1.5,
              }],
              artifacts: [],
              onInspectArtifact: (obj) => { failParentClicked = obj; },
            }));
            const failLink = findAll(
              failTree,
              (n) => n.type === "a" && renderText(n).includes(dExtParent.slice(0, 8)),
            )[0];
            assert(failLink, "Missing clickable cross-run parent link in ModelTrainFailures");
            failLink.props.onClick({ preventDefault: () => {} });
            assert.strictEqual(failParentClicked?.artifact_digest, dExtParent);

            // 2. Live EvolverStep (round.evolver === null) STILL renders model_artifacts and model_train_failures!
            resetHooks();
            const liveView = {
              run_id: "evo:live01", active: true, incumbent: "h0",
              model_artifacts: [targetChild],
              rounds: [{
                generation: 1, finished: false, evolver: null,
                model_artifacts: [targetChild],
                model_train_failures: [{
                  generation: 1, name: "live_timeout", trainer: "custom:t.py",
                  error: "timed out after 30s", timed_out: true, seconds: 30.0,
                }],
              }],
            };
            const liveStepTxt = renderText(expand(exp.EvolverStep({
              view: liveView,
              round: liveView.rounds[0],
              go: () => {},
              back: null,
              onInspectArtifact: () => {},
            })));
            assert(liveStepTxt.includes("评审智能体正在阅读证据"), liveStepTxt);
            assert(liveStepTxt.includes("child_v2"), liveStepTxt);
            assert(liveStepTxt.includes("live_timeout") && liveStepTxt.includes("⏱ 超时"), liveStepTxt);

            return { ok: true };
            """,
        )
        self.assertTrue(out["ok"])


if __name__ == "__main__":
    unittest.main()
