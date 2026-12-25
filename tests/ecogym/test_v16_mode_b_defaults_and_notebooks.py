"""Tests for V16 pure autonomous Mode B defaults (service, CLI, Web UI) and V15 Colab notebooks."""

from __future__ import annotations

import ast
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from ecogym.cli import _model_tool_kwargs, build_parser
from ecogym.cli import main as cli_main
from ecogym.domains import load_domains
from ecogym.episodes.models.catalog import (
    GENERIC_OPERATOR_PACKAGES,
    MODEL_PROFILES,
    OPTIONAL_PRETRAINED_PACKAGES,
    setup_model_runtime,
)
from ecogym.kernel.ledger import Ledger
from ecogym.service import DEFAULT_MODEL_ACQUIRE_ENABLED, ApiError, Service

REPO_ROOT = Path(__file__).resolve().parents[2]
CLIENT_JS = REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
COLAB_DIR = REPO_ROOT / "colab"

V15_L4_NOTEBOOK = COLAB_DIR / "EcologyRSI_Colab_V15_ControlV2_L4.ipynb"
V15_CPU_NOTEBOOKS = (
    COLAB_DIR / "EcologyRSI_Colab_V15_ControlV2_HarnessOnly_CPU.ipynb",
    COLAB_DIR / "EcologyRSI_Colab_V15_Deliverable_HarnessOnly_CPU.ipynb",
)
ALL_V15_NOTEBOOKS = (V15_L4_NOTEBOOK, *V15_CPU_NOTEBOOKS)
V16_MODE_A_NOTEBOOK = COLAB_DIR / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
V16_MODE_B_NOTEBOOK = COLAB_DIR / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"
ALL_V16_NOTEBOOKS = (V16_MODE_A_NOTEBOOK, V16_MODE_B_NOTEBOOK)


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli_main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _load_notebook(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_notebooks_or_skip(test: unittest.TestCase, *paths: Path) -> None:
    if not (REPO_ROOT / ".git").exists() and not all(p.is_file() for p in paths):
        test.skipTest("Colab notebooks excluded from slim source archive")


def _cell_source(nb: dict[str, Any], index: int) -> str:
    return "".join(nb["cells"][index].get("source", []))


def _extract_cell4_configs(cell_source: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Safely evaluate only the static _BASE_EVOLVE_CFG and DOMAIN_EVOLVE_CFGS assignments from Cell 4."""

    tree = ast.parse(cell_source)
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name in ("_BASE_EVOLVE_CFG", "DOMAIN_EVOLVE_CFGS") for name in targets):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, Any] = {}
    exec(compile(mod, "<cell4-configs>", "exec"), {"__builtins__": {}}, ns)
    return ns["_BASE_EVOLVE_CFG"], ns["DOMAIN_EVOLVE_CFGS"]


class CatalogGenericOperatorTests(unittest.TestCase):
    def test_huggingface_hub_in_generic_operators_with_zero_foundation_packages_and_no_default_prefetch(self) -> None:
        self.assertIn("huggingface_hub", GENERIC_OPERATOR_PACKAGES)
        self.assertEqual(MODEL_PROFILES["core"], GENERIC_OPERATOR_PACKAGES)
        # Zero pre-installed foundation model packages in GENERIC_OPERATOR_PACKAGES / core profile
        for forbidden in ("chronos-forecasting", "tabicl", "tabpfn", "timesfm", "tirex-2"):
            self.assertFalse(
                any(forbidden in pkg for pkg in GENERIC_OPERATOR_PACKAGES),
                f"Foundation package {forbidden!r} must not be pre-installed in GENERIC_OPERATOR_PACKAGES",
            )
        self.assertNotIn("huggingface_hub", OPTIONAL_PRETRAINED_PACKAGES)
        # No duplicate packages in core or all profiles
        self.assertEqual(len(MODEL_PROFILES["core"]), len(set(MODEL_PROFILES["core"])))
        self.assertEqual(len(MODEL_PROFILES["all"]), len(set(MODEL_PROFILES["all"])))

        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "venv" / "bin" / "python"
            fake_py.parent.mkdir(parents=True)
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(fake_py, 0o755)
            seen_cmds: list[list[str]] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> Any:
                del kwargs
                seen_cmds.append(list(cmd))
                return MagicMock(returncode=0, stdout="", stderr="")

            with patch("ecogym.episodes.models.catalog.subprocess.run", side_effect=fake_run):
                res = setup_model_runtime(profile="core", python=fake_py)
            self.assertIn("huggingface_hub", res["packages"])
            self.assertEqual(res["prefetched"], [])
            self.assertEqual(res["prefetch_errors"], {})
            self.assertFalse(any("snapshot_download" in " ".join(c) for c in seen_cmds))


class ServiceModeBDefaultsAndReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_domains()

    def test_catalog_and_start_evolution_default_to_autonomous_mode_b_without_pretrained(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                "ECOGYM_HOME": str(root),
                "ECOGYM_DATA_ROOT": str(root / "data"),
                "ECOGYM_CACHE_DIR": str(root / "cache"),
            }
            (root / "data").mkdir()
            (root / "cache").mkdir()

            with patch.dict(os.environ, env, clear=False):
                svc = Service(root / "ledger.sqlite3")
                try:
                    with patch(
                        "ecogym.episodes.models.probe_capabilities",
                        return_value={"hardware": {}, "groups": []},
                    ):
                        cat = svc.catalog()
                    defaults = cat["evolve_defaults"]
                    self.assertTrue(DEFAULT_MODEL_ACQUIRE_ENABLED)
                    self.assertFalse(defaults["model_tools_enabled"])
                    self.assertTrue(defaults["model_acquire_enabled"])
                    self.assertFalse(defaults["model_pretrained_enabled"])
                    self.assertTrue(defaults["model_training_enabled"])

                    captured: list[Any] = []

                    class _FakeEvolution:
                        def __init__(self, config: Any, ledger_path: Path) -> None:
                            self.config = config
                            self.ledger_path = ledger_path
                            captured.append(config)

                        def start(self, *, label: str = "") -> str:
                            return f"evo:test{len(captured):02d}"

                    with (
                        patch("ecogym.evolution.Evolution", _FakeEvolution),
                        patch.object(svc, "_launch"),
                    ):
                        # 1. Default Mode B (only model_tools_enabled=True) -> acquire=True, pretrained=False
                        res_auto = svc.start_evolution({
                            "suite": "microcosm.control.world_model@1",
                            "model_tools_enabled": True,
                        })
                        self.assertEqual(res_auto["run_id"], "evo:test01")
                        cfg_auto = captured[-1]
                        self.assertTrue(cfg_auto.model_tools_enabled)
                        if hasattr(cfg_auto, "model_acquire_enabled"):
                            self.assertTrue(cfg_auto.model_acquire_enabled)
                        self.assertFalse(cfg_auto.model_pretrained_enabled)
                        self.assertTrue(cfg_auto.model_training_enabled)

                        # 2. Explicit external pretrained ablation -> pretrained=True still works cleanly
                        res_pre = svc.start_evolution({
                            "suite": "microcosm.control.world_model@1",
                            "model_tools_enabled": True,
                            "model_pretrained_enabled": True,
                        })
                        self.assertEqual(res_pre["run_id"], "evo:test02")
                        cfg_pre = captured[-1]
                        self.assertTrue(cfg_pre.model_tools_enabled)
                        if hasattr(cfg_pre, "model_acquire_enabled"):
                            self.assertTrue(cfg_pre.model_acquire_enabled)
                        self.assertTrue(cfg_pre.model_pretrained_enabled)
                        self.assertTrue(cfg_pre.model_training_enabled)

                        # 3. Explicit pretrained-only ablation -> pretrained=True, training=False
                        res_pre_only = svc.start_evolution({
                            "suite": "microcosm.control.world_model@1",
                            "model_tools_enabled": True,
                            "model_pretrained_enabled": True,
                            "model_training_enabled": False,
                        })
                        self.assertEqual(res_pre_only["run_id"], "evo:test03")
                        cfg_pre_only = captured[-1]
                        self.assertTrue(cfg_pre_only.model_pretrained_enabled)
                        self.assertFalse(cfg_pre_only.model_training_enabled)

                    # 3b. Direct verification of start_evolution's model_acquire_enabled defaults
                    #     (True when model_tools_enabled=True, False when model_tools_enabled=False,
                    #      and False when explicitly disabled).
                    spy_kwargs: list[dict[str, Any]] = []

                    def _spy_evolve_config(**kw: Any) -> Any:
                        spy_kwargs.append(dict(kw))
                        return MagicMock(**kw)

                    with (
                        patch("ecogym.evolution.EvolveConfig", side_effect=_spy_evolve_config),
                        patch("ecogym.evolution.Evolution", _FakeEvolution),
                        patch.object(svc, "_launch"),
                    ):
                        svc.start_evolution({"suite": "microcosm.control.world_model@1"})
                        self.assertFalse(spy_kwargs[-1]["model_acquire_enabled"])
                        svc.start_evolution({
                            "suite": "microcosm.control.world_model@1",
                            "model_tools_enabled": False,
                        })
                        self.assertFalse(spy_kwargs[-1]["model_acquire_enabled"])
                        svc.start_evolution({
                            "suite": "microcosm.control.world_model@1",
                            "model_tools_enabled": True,
                        })
                        self.assertTrue(spy_kwargs[-1]["model_acquire_enabled"])
                        svc.start_evolution({
                            "suite": "microcosm.control.world_model@1",
                            "model_tools_enabled": True,
                            "model_acquire_enabled": False,
                        })
                        self.assertFalse(spy_kwargs[-1]["model_acquire_enabled"])

                    # 4. Unready suite (aquatics.usgs.hourly@1 lacking local data) blocked with HTTP 400 + clean ledger
                    with self.assertRaises(ApiError) as caught:
                        svc.start_evolution({
                            "suite": "aquatics.usgs.hourly@1",
                            "model_tools_enabled": True,
                        })
                    self.assertEqual(caught.exception.status, 400)
                    self.assertIn("usgs_river_hourly", str(caught.exception))
                    self.assertIn("python -m ecogym.domains.aquatics.fetch", str(caught.exception))
                    with Ledger(root / "ledger.sqlite3") as ledger:
                        self.assertEqual(ledger.runs(first="evolve_started"), [])
                finally:
                    svc.close()


class CliModeBDefaultsTests(unittest.TestCase):
    def test_setup_prefetch_weights_defaults_false_and_supports_opt_in(self) -> None:
        parser = build_parser()
        default_setup = parser.parse_args(["setup", "--with-models"])
        self.assertFalse(default_setup.prefetch_weights)
        explicit_off = parser.parse_args(["setup", "--with-models", "--no-prefetch-weights"])
        self.assertFalse(explicit_off.prefetch_weights)
        explicit_on = parser.parse_args(["setup", "--with-models", "--prefetch-weights"])
        self.assertTrue(explicit_on.prefetch_weights)

        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "runtime" / "python" / "bin" / "python"
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_res = {
                "python": str(Path(tmp) / "model-python" / "bin" / "python"),
                "venv": str(Path(tmp) / "model-python"),
                "profile": "core",
                "packages": ["numpy>=1.26", "torch"],
                "created": True,
                "prefetched": [],
                "prefetch_errors": {},
            }
            with (
                patch("ecogym.episodes.sandbox.runtime_python", return_value=fake_py),
                patch("ecogym.episodes.models.setup_model_runtime", return_value=fake_res) as mock_setup,
            ):
                code, out, err = _run_cli("setup", "--with-models", "--json")
            self.assertEqual(code, 0, err)
            mock_setup.assert_called_once_with(profile="core", prefetch_weights=False, force=False)
            self.assertEqual(json.loads(out)["model_runtime"]["prefetched"], [])

    def test_evolve_and_episode_mode_b_defaults_pretrained_false_training_true(self) -> None:
        parser = build_parser()
        evo_mode_b = parser.parse_args(["evolve", "run", "--suite", "demo@1", "--model-tools"])
        kw = _model_tool_kwargs(evo_mode_b)
        self.assertTrue(kw["model_tools_enabled"])
        self.assertTrue(kw["model_acquire_enabled"])
        self.assertFalse(kw["model_pretrained_enabled"])
        self.assertTrue(kw["model_training_enabled"])

        evo_no_acq = parser.parse_args([
            "evolve", "run", "--suite", "demo@1", "--model-tools", "--no-model-acquire",
        ])
        kw_no_acq = _model_tool_kwargs(evo_no_acq)
        self.assertTrue(kw_no_acq["model_tools_enabled"])
        self.assertFalse(kw_no_acq["model_acquire_enabled"])
        self.assertFalse(kw_no_acq["model_pretrained_enabled"])
        self.assertTrue(kw_no_acq["model_training_enabled"])

        evo_ablation = parser.parse_args([
            "evolve", "run", "--suite", "demo@1", "--model-tools", "--pretrained-models", "--model-acquire",
        ])
        kw_ab = _model_tool_kwargs(evo_ablation)
        self.assertTrue(kw_ab["model_tools_enabled"])
        self.assertTrue(kw_ab["model_acquire_enabled"])
        self.assertTrue(kw_ab["model_pretrained_enabled"])
        self.assertTrue(kw_ab["model_training_enabled"])

        ep_mode_b = parser.parse_args(["episode", "run", "synthetic@1", "--model-tools"])
        kw_ep = _model_tool_kwargs(ep_mode_b)
        self.assertTrue(kw_ep["model_tools_enabled"])
        self.assertTrue(kw_ep["model_acquire_enabled"])
        self.assertFalse(kw_ep["model_pretrained_enabled"])
        self.assertTrue(kw_ep["model_training_enabled"])

        ep_no_acq = parser.parse_args(["episode", "run", "synthetic@1", "--model-tools", "--no-model-acquire"])
        self.assertFalse(_model_tool_kwargs(ep_no_acq)["model_acquire_enabled"])

        # End-to-end CLI evolve run with --model-tools passes pretrained=False, training=True into EvolveConfig
        captured: dict[str, Any] = {}

        class _FakeEvolution:
            def __init__(self, config: Any, ledger: Path, on_event: Any = None) -> None:
                captured["config"] = config
                self.tasks = ["t1", "t2"]
                self.suite = MagicMock(gates=MagicMock(test="t", confidence=0.95))

            def start(self, label: str = "") -> str:
                return "evo:v16cli01"

            def view(self, run_id: str) -> dict[str, Any]:
                return {"seed": {"name": "seed", "digest": "0" * 64}}

            def run(self, run_id: str) -> dict[str, Any]:
                return {
                    "seed": "0" * 64, "final": "0" * 64, "adoptions": 0,
                    "episodes": 0, "attempts": 0, "tokens": 0,
                }

        with (
            patch("ecogym.task.suite.suite_spec", return_value=MagicMock(repeats=2)),
            patch("ecogym.evolution.Evolution", _FakeEvolution),
        ):
            code, _out, err = _run_cli("evolve", "run", "--suite", "demo@1", "--model-tools", "--json")
        self.assertEqual(code, 0, err)
        self.assertTrue(captured["config"].model_tools_enabled)
        if hasattr(captured["config"], "model_acquire_enabled"):
            self.assertTrue(captured["config"].model_acquire_enabled)
        self.assertFalse(captured["config"].model_pretrained_enabled)
        self.assertTrue(captured["config"].model_training_enabled)


class WebUiModeBDefaultsTests(unittest.TestCase):
    def test_client_js_syntax_and_mode_b_autonomous_defaults_and_labels(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")

        chk = subprocess.run([node, "--check", str(CLIENT_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(chk.returncode, 0, msg=chk.stderr)

        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");

let hookIdx = 0;
let states = [];
const resetHooks = () => { hookIdx = 0; states = []; };
const rerenderReset = () => { hookIdx = 0; };
const React = {
  Component: class {},
  Fragment: Symbol("Fragment"),
  createElement(type, props, ...children) {
    return { type, props: props || {}, children: children.flat(Infinity) };
  },
  useState(init) {
    const i = hookIdx++;
    if (!(i in states)) states[i] = typeof init === "function" ? init() : init;
    return [states[i], (v) => { states[i] = typeof v === "function" ? v(states[i]) : v; }];
  },
  useEffect() {},
  useRef(v) { return { current: v }; },
  useMemo(fn) { return fn(); },
  useCallback(fn) { return fn; },
};

let loadedDef = null;
const storage = new Map();
const fetchCalls = [];
const sandbox = {
  window: { __ModuleLoader__: { load(def) { loadedDef = def; } }, location: { hash: "" } },
  document: { hidden: false, querySelector: () => ({}), addEventListener() {}, removeEventListener() {} },
  localStorage: {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  },
  fetch: async (url, init) => {
    fetchCalls.push({ url, init });
    return {
      ok: true,
      status: 201,
      headers: { get: () => "application/json" },
      text: async () => '{"run_id":"evo:v16"}',
    };
  },
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { MODEL_TOOL_DEFAULTS, NewEvolutionForm, modelToolsSummary, "
    + "readText, callTarget, resultBrief }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

assert.strictEqual(exp.MODEL_TOOL_DEFAULTS.model_tools_enabled, false);
assert.strictEqual(exp.MODEL_TOOL_DEFAULTS.model_acquire_enabled, true);
assert.strictEqual(exp.MODEL_TOOL_DEFAULTS.model_pretrained_enabled, false);
assert.strictEqual(exp.MODEL_TOOL_DEFAULTS.model_training_enabled, true);

const expand = (node) => {
  if (node == null || typeof node === "boolean" || typeof node === "string" || typeof node === "number") return node;
  if (Array.isArray(node)) return node.map(expand);
  if (typeof node.type === "function") return expand(node.type({ ...(node.props || {}), children: node.children }));
  return { ...node, children: (node.children || []).map(expand) };
};
const renderText = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  return (node.children || []).map(renderText).join(" ");
};
const findAll = (node, pred, out = []) => {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { node.forEach((n) => findAll(n, pred, out)); return out; }
  if (pred(node)) out.push(node);
  (node.children || []).forEach((c) => findAll(c, pred, out));
  return out;
};

(async () => {
  const catalog = {
    suites: [{
      id: "ecology.control.cross_domain@1", title: "跨领域可控世界模型", recommended: true, repeats: 2,
      data_ready: true, train_data_ready: true, holdout_data_ready: true,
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
  };
  resetHooks();
  let tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  const modeBToggle = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_tools_enabled")[0];
  modeBToggle.props.onChange({ target: { checked: true } });
  rerenderReset();
  tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));

  const text = renderText(tree);
  const modeBDesc =
    "Mode B 自主模型工具（不预下载任何模型，由智能体在调研后自主决定设计训练新结构，" +
    "或按需安装开源框架/下载权重）";
  assert(text.includes(modeBDesc), text);
  assert(text.includes("允许按需安装框架与下载权重（model_acquire_enabled，默认开启"), text);
  assert(text.includes("可选消融：启用预置外部基座封装（model_pretrained_enabled，默认关闭）"), text);

  const trChk = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_training_enabled")[0];
  const acqChk = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_acquire_enabled")[0];
  const preChk = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_pretrained_enabled")[0];
  assert.strictEqual(trChk.props.checked, true);
  assert.strictEqual(acqChk.props.checked, true);
  assert.strictEqual(preChk.props.checked, false);

  await tree.props.onSubmit({ preventDefault: () => {} });
  const sentDefault = JSON.parse(fetchCalls[0].init.body);
  assert.strictEqual(sentDefault.model_tools_enabled, true);
  assert.strictEqual(sentDefault.model_acquire_enabled, true);
  assert.strictEqual(sentDefault.model_pretrained_enabled, false);
  assert.strictEqual(sentDefault.model_training_enabled, true);

  const summaryDefault = exp.modelToolsSummary(sentDefault);
  assert(summaryDefault.includes("Mode B 自主模型工具（不预下载任何模型"), summaryDefault);

  // Fresh form: toggling model_acquire_enabled OFF updates summary & submitted payload
  resetHooks();
  tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  const modeBToggle2 = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_tools_enabled")[0];
  modeBToggle2.props.onChange({ target: { checked: true } });
  rerenderReset();
  tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  const acqChk2 = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_acquire_enabled")[0];
  acqChk2.props.onChange({ target: { checked: false } });
  rerenderReset();
  tree = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  const acqOffChk = findAll(tree, (n) => n.type === "input" && n.props?.name === "model_acquire_enabled")[0];
  assert.strictEqual(acqOffChk.props.checked, false);
  await tree.props.onSubmit({ preventDefault: () => {} });
  const sentOffline = JSON.parse(fetchCalls[1].init.body);
  assert.strictEqual(sentOffline.model_acquire_enabled, false);
  assert(exp.modelToolsSummary(sentOffline).includes("关闭按需安装与下载"), exp.modelToolsSummary(sentOffline));

  // Verify evidence/tool helpers for dynamic acquisition
  assert(exp.readText({ kind: "evidence", key: "acquired_resources.md" }).includes("动态获取的框架与权重"));
  assert.strictEqual(
    exp.resultBrief("install_model_package", { ok: true, packages: ["timm", "einops"] }),
    "已装 2 个包",
  );
  assert.strictEqual(
    exp.resultBrief("download_model_weights", { ok: true, repo_id: "org/model", cached: false, files_count: 5 }),
    "已下载 · 5 文件",
  );
  process.exit(0);
})();
"""
        proc = subprocess.run([node, "-e", script, str(CLIENT_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


class V15ColabNotebooksTests(unittest.TestCase):
    def test_all_v15_notebooks_valid_json_and_all_code_cells_compile(self) -> None:
        _require_notebooks_or_skip(self, *ALL_V15_NOTEBOOKS)
        for nb_path in ALL_V15_NOTEBOOKS:
            with self.subTest(notebook=nb_path.name):
                self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
                nb = _load_notebook(nb_path)
                self.assertIn("cells", nb)
                self.assertGreaterEqual(len(nb["cells"]), 5)
                code_cells = 0
                for idx, cell in enumerate(nb["cells"]):
                    if cell.get("cell_type") == "code":
                        code_cells += 1
                        src = "".join(cell.get("source", []))
                        compile(src, f"{nb_path.name}:cell{idx}", "exec")
                self.assertGreaterEqual(code_cells, 4)

    def test_mode_b_l4_notebook_has_zero_pretrained_weights_and_has_gpu_sandbox_smoke(self) -> None:
        _require_notebooks_or_skip(self, V15_L4_NOTEBOOK)
        nb = _load_notebook(V15_L4_NOTEBOOK)
        full_code = "\n".join(
            "".join(cell.get("source", []))
            for cell in nb["cells"]
            if cell.get("cell_type") == "code"
        )
        full_text = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])

        # ZERO snapshot_download anywhere in the notebook
        self.assertNotIn("snapshot_download", full_text)

        # ZERO pre-installed foundation model packages or pretrained smoke assertions in any code cell
        forbidden_in_code = (
            "chronos-forecasting",
            "chronos3_cov",
            "chronos-2",
            "chronos-3",
            "tabicl",
            "tabpfn",
            "timesfm",
            "tirex-2",
            "tirex2",
            "HF_HOME",
        )
        for token in forbidden_in_code:
            self.assertNotIn(token, full_code, f"Forbidden pretrained package token {token!r} found in L4 code cells")

        # Cell 0 markdown accurately explains zero pre-downloads + Agent-decided self-design vs on-demand acquisition
        cell0 = _cell_source(nb, 0)
        self.assertIn("model_acquire_enabled=True", cell0)
        self.assertIn("ECOGYM_ACQUIRED_MODELS_DIR", cell0)
        self.assertIn("acquired_registry.json", cell0)
        self.assertIn("install_model_package", cell0)
        self.assertIn("download_model_weights", cell0)

        # Cell 2 installs generic operators + huggingface_hub (strictly as download client)
        # in both host venv and model-python, creates traversable acquired_models, and runs GPU smoke
        cell2 = _cell_source(nb, 2)
        self.assertNotIn("snapshot_download", cell2)
        for pkg in (
            "numpy>=1.26",
            "pandas",
            "scipy",
            "scikit-learn>=1.6,<1.10",
            "safetensors",
            "onnx",
            "onnxruntime",
            "lightgbm",
            "xgboost",
            "catboost",
            "torch",
            "torchdiffeq",
            "huggingface_hub",
        ):
            self.assertIn(f'"{pkg}"', cell2, f"Missing generic operator/client package {pkg!r} in L4 Cell 2")
        self.assertIn('"-e", str(REPO_DIR), "huggingface_hub"', cell2)
        self.assertIn('ACQUIRED_MODELS_DIR = Path("/opt/ecogym/acquired_models")', cell2)
        self.assertIn("os.chmod(ACQUIRED_MODELS_DIR, 0o755)", cell2)

        for smoke_marker in (
            "torch.cuda.is_available()",
            "/dev/nvidia*",
            "ecogym-agent",
            "setpriv",
            "/usr/lib64-nvidia",
            "onnxruntime",
            "safetensors",
            "torchdiffeq",
            "lightgbm",
            "xgboost",
            "catboost",
            "huggingface_hub",
        ):
            self.assertIn(smoke_marker, cell2, f"Missing autonomous GPU/operator smoke check marker {smoke_marker!r}")

        # Cell 3: traversable ECOGYM_ACQUIRED_MODELS_DIR outside 0700 ECOGYM_HOME, host-only optional HF_TOKEN,
        # atomic Drive backup of acquired_registry.json, and bounded concurrency env vars
        cell3 = _cell_source(nb, 3)
        self.assertIn('ACQUIRED_MODELS_DIR = Path("/opt/ecogym/acquired_models")', cell3)
        self.assertIn("os.chmod(ACQUIRED_MODELS_DIR, 0o755)", cell3)
        self.assertIn('"ECOGYM_ACQUIRED_MODELS_DIR": str(ACQUIRED_MODELS_DIR)', cell3)
        self.assertIn('base_env["HF_TOKEN"] = hf_token', cell3)
        self.assertIn("NEVER enters sandbox", cell3)
        self.assertIn("assert 'HF_TOKEN' not in os.environ", cell3)
        self.assertIn('ACQUIRED_MODELS_DIR / "registry.json"', cell3)
        self.assertIn('"acquired_registry.json"', cell3)
        self.assertIn('"ECOGYM_MAX_CONCURRENT_EPISODES": "6"', cell3)
        self.assertIn('"ECOGYM_UPSTREAM_MAX_INFLIGHT": "10"', cell3)

        # Cell 4 config: autonomous Mode B (tools=True, acquire=True, pretrained=False, training=True), concurrency=4
        cell4 = _cell_source(nb, 4)
        base_cfg, domain_cfgs = _extract_cell4_configs(cell4)
        self.assertTrue(base_cfg["model_tools_enabled"])
        self.assertTrue(base_cfg["model_acquire_enabled"])
        self.assertFalse(base_cfg["model_pretrained_enabled"])
        self.assertTrue(base_cfg["model_training_enabled"])
        for suite_id, cfg in domain_cfgs.items():
            self.assertTrue(cfg["model_tools_enabled"], suite_id)
            self.assertTrue(cfg["model_acquire_enabled"], suite_id)
            self.assertFalse(cfg["model_pretrained_enabled"], suite_id)
            self.assertTrue(cfg["model_training_enabled"], suite_id)
            self.assertEqual(cfg["concurrency"], 4, suite_id)

    def test_mode_a_cpu_notebooks_lower_concurrency_to_4_for_rpm_budget(self) -> None:
        _require_notebooks_or_skip(self, *V15_CPU_NOTEBOOKS)
        for nb_path in V15_CPU_NOTEBOOKS:
            with self.subTest(notebook=nb_path.name):
                nb = _load_notebook(nb_path)
                cell3 = _cell_source(nb, 3)
                self.assertIn('"ECOGYM_MAX_CONCURRENT_EPISODES": "6"', cell3)
                self.assertIn('"ECOGYM_UPSTREAM_MAX_INFLIGHT": "10"', cell3)

                cell4 = _cell_source(nb, 4)
                self.assertIn("429", cell4)
                base_cfg, domain_cfgs = _extract_cell4_configs(cell4)
                self.assertFalse(base_cfg["model_tools_enabled"])
                self.assertFalse(base_cfg["model_pretrained_enabled"])
                self.assertFalse(base_cfg["model_training_enabled"])
                for suite_id, cfg in domain_cfgs.items():
                    self.assertEqual(cfg["concurrency"], 4, f"{nb_path.name} {suite_id}")


class V16AllDomainsColabNotebooksTests(unittest.TestCase):
    """Validate both V16 AllDomains Colab notebooks (P0-1, P0-2, P1-9, P1-12)."""

    def test_both_v16_notebooks_valid_json_zero_outputs_zero_secrets_and_ast_valid(self) -> None:
        _require_notebooks_or_skip(self, *ALL_V16_NOTEBOOKS)
        import re

        secret_patterns = (
            re.compile(r"\bsk-[A-Za-z0-9]{16,}"),
            re.compile(r"\bhf_[A-Za-z0-9]{16,}"),
            re.compile(r"\bghp_[A-Za-z0-9]{16,}"),
            re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}"),
        )
        for nb_path in ALL_V16_NOTEBOOKS:
            with self.subTest(notebook=nb_path.name):
                self.assertTrue(nb_path.is_file(), f"Missing V16 notebook: {nb_path}")
                nb = _load_notebook(nb_path)
                self.assertIn("cells", nb)
                self.assertGreaterEqual(len(nb["cells"]), 5)
                code_cells = 0
                for idx, cell in enumerate(nb["cells"]):
                    src = "".join(cell.get("source", []))
                    for pat in secret_patterns:
                        self.assertIsNone(pat.search(src), f"Secret-like token found in {nb_path.name}:cell{idx}")
                    if cell.get("cell_type") == "code":
                        code_cells += 1
                        self.assertEqual(cell.get("outputs", []), [], f"Non-empty outputs in {nb_path.name}:cell{idx}")
                        self.assertIsNone(
                            cell.get("execution_count"),
                            f"Non-null execution_count in {nb_path.name}:cell{idx}",
                        )
                        tree = ast.parse(src, filename=f"{nb_path.name}:cell{idx}")
                        compile(tree, f"{nb_path.name}:cell{idx}", "exec")
                        # Also AST-validate embedded multiline Python helper strings
                        for node in ast.walk(tree):
                            if isinstance(node, ast.Assign):
                                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                                if (
                                    isinstance(node.value, ast.Constant)
                                    and isinstance(node.value.value, str)
                                    and any(
                                        name.endswith("_code") or name in ("trainer_check", "check_code")
                                        for name in targets
                                    )
                                ):
                                    ast.parse(node.value.value, filename=f"{nb_path.name}:cell{idx}:{targets[0]}")
                self.assertGreaterEqual(code_cells, 4)
                # EXPECTED_SRC_SHA must be a valid 64-hex SHA256 digest in Cell 2
                cell2 = _cell_source(nb, 2)
                m_sha = re.search(r'EXPECTED_SRC_SHA\s*=\s*"([0-9a-f]{64})"', cell2)
                self.assertIsNotNone(m_sha, f"EXPECTED_SRC_SHA missing or invalid in {nb_path.name}")

    def test_both_v16_notebooks_backup_and_restore_trajectories_and_verifications(self) -> None:
        _require_notebooks_or_skip(self, *ALL_V16_NOTEBOOKS)
        for nb_path in ALL_V16_NOTEBOOKS:
            with self.subTest(notebook=nb_path.name):
                nb = _load_notebook(nb_path)
                cell3 = _cell_source(nb, 3)
                # P0-1: Drive persistence of trajectories/ (workspace.tar.gz + *.npz + *.json) and verifications/
                for marker in (
                    "_is_compact_traj_artifact",
                    "_restore_trajectories_from_drive",
                    "workspace.tar.gz",
                    "verifications",
                    "verifications.tar.gz",
                    "_SYNCED_TRAJ_STATE",
                ):
                    self.assertIn(marker, cell3, f"Missing P0-1 persistence marker {marker!r} in {nb_path.name}")

    def test_v16_mode_a_cpu_notebook_cache_guard_gefs_and_5domain_configs(self) -> None:
        _require_notebooks_or_skip(self, V16_MODE_A_NOTEBOOK)
        nb = _load_notebook(V16_MODE_A_NOTEBOOK)
        cell2 = _cell_source(nb, 2)
        cell3 = _cell_source(nb, 3)
        cell4 = _cell_source(nb, 4)

        # P1-9: --include-gefs on aquatics fetch & strict all-5-domain + 15/15 readiness guard before caching
        self.assertIn("--include-gefs", cell2)
        self.assertIn("_all5_dirs_ok", cell2)
        self.assertIn("_all_suites_full_ready", cell2)
        self.assertIn("ecogym-data-all5.tar.gz", cell2)
        self.assertIn('"mode": f"mode_a_cpu_c{_eff_conc}"', cell3)
        self.assertIn('"concurrency": _eff_conc', cell3)
        self.assertNotIn('"mode": "v16_mode_a_c32"', cell3)
        self.assertIn('("ecology.control.cross_domain@2",', cell4)
        self.assertNotIn('("ecology.control.cross_domain@1",', cell4)

        # P1-9: Clean stale V14/V15 comments and include 5domain/4domain configs with Mode A flags OFF
        self.assertNotIn("V15:", cell4)
        self.assertNotIn("concurrency=4", cell4)
        base_cfg, domain_cfgs = _extract_cell4_configs(cell4)
        self.assertFalse(base_cfg["model_tools_enabled"])
        self.assertFalse(base_cfg["model_acquire_enabled"])
        self.assertFalse(base_cfg["model_pretrained_enabled"])
        self.assertFalse(base_cfg["model_training_enabled"])
        for expected_suite in (
            "ecology.world_model.5domain@1",
            "ecology.world_model.4domain@1",
            "ecology.control.cross_domain@1",
            "microcosm.control.world_model@1",
        ):
            self.assertIn(expected_suite, domain_cfgs)
            self.assertFalse(domain_cfgs[expected_suite]["model_tools_enabled"])
            self.assertFalse(domain_cfgs[expected_suite]["model_acquire_enabled"])

    def test_v16_mode_b_gpu_notebook_zero_prefetch_replay_autofetch_and_canary_security(self) -> None:
        _require_notebooks_or_skip(self, V16_MODE_B_NOTEBOOK)
        nb = _load_notebook(V16_MODE_B_NOTEBOOK)
        full_text = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
        full_code = "\n".join(
            "".join(cell.get("source", []))
            for cell in nb["cells"]
            if cell.get("cell_type") == "code"
        )
        # Zero pre-downloaded foundation model weights (V31 Pillar 6 adds best-effort non-fatal
        # chronos-forecasting package install in MODEL_VENV Cell 2 while keeping zero snapshot_download!)
        self.assertNotIn("snapshot_download", full_text)
        self.assertIn("chronos-forecasting", full_code)
        for forbidden in ("tabicl", "tabpfn", "timesfm", "tirex-2"):
            self.assertNotIn(forbidden, full_code, f"Forbidden token {forbidden!r} in Mode B V16 code")

        cell3 = _cell_source(nb, 3)
        cell4 = _cell_source(nb, 4)

        # P1-9: Auto-fetch fallback when ecogym-data-all5.tar.gz is absent (Cell 3)
        self.assertIn("ecogym.domains.aquatics.fetch", cell3)
        self.assertIn("--include-gefs", cell3)
        self.assertIn("ecogym.domains.hydrology.fetch", cell3)
        self.assertIn("ecogym.domains.bioreactor.fetch", cell3)
        self.assertIn("rdy_ok", cell3)

        # P0-2: Restore acquired_registry.json and replay packages + HF repos before ecogym serve
        self.assertIn("acquired_registry.json", cell3)
        self.assertIn("install_model_package", cell3)
        self.assertIn("download_model_weights", cell3)
        self.assertIn("ACQUIRED_REPLAY_SUMMARY", cell3)
        self.assertIn('"mode": f"mode_b_gpu_c{_eff_conc}"', cell3)
        self.assertIn('"concurrency": _eff_conc', cell3)
        self.assertNotIn('"mode": "v16_mode_b_gpu_c16"', cell3)
        self.assertIn('("ecology.control.cross_domain@2",', cell4)
        self.assertNotIn('("ecology.control.cross_domain@1",', cell4)

        # P1-12: Canary HF_TOKEN security check using custom_trainer_env(prog, allow_gpu=True)
        self.assertIn("custom_trainer_env", cell3)
        self.assertIn("hf_canary_secret_must_never_enter_sandbox", cell3)
        self.assertIn("HUGGING_FACE_HUB_TOKEN", cell3)

        # Cell 4 config: V31 Pillar 6 Mode B GPU defaults enable model_pretrained_enabled=True
        # (while Python library default remains False for offline/CI safety!)
        base_cfg, domain_cfgs = _extract_cell4_configs(cell4)
        self.assertTrue(base_cfg["model_tools_enabled"])
        self.assertTrue(base_cfg["model_acquire_enabled"])
        self.assertTrue(base_cfg["model_pretrained_enabled"])
        self.assertTrue(base_cfg["model_training_enabled"])
        for suite_id, cfg in domain_cfgs.items():
            self.assertTrue(cfg["model_tools_enabled"], suite_id)
            self.assertTrue(cfg["model_acquire_enabled"], suite_id)
            self.assertTrue(cfg["model_pretrained_enabled"], suite_id)
            self.assertTrue(cfg["model_training_enabled"], suite_id)

    def test_v16_notebooks_backup_restore_and_mode_b_replay_execute_end_to_end(self) -> None:
        """Execute actual Cell 3 backup/restore helpers from both V16 notebooks and Mode B replay_code."""
        _require_notebooks_or_skip(self, *ALL_V16_NOTEBOOKS)

        import sqlite3
        import sys
        import tarfile
        import threading
        import time

        # 1) Both notebooks: backup -> transient Drive error retry -> VM wipe -> restore
        for nb_path in ALL_V16_NOTEBOOKS:
            with self.subTest(notebook=nb_path.name), tempfile.TemporaryDirectory() as tmp:
                nb = _load_notebook(nb_path)
                cell3 = _cell_source(nb, 3)
                tree = ast.parse(cell3)
                fn_srcs = [
                    ast.get_source_segment(cell3, node)
                    for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name in ("_is_compact_traj_artifact", "_restore_trajectories_from_drive", "_sync_backup")
                ]
                self.assertEqual(len(fn_srcs), 3)

                base = Path(tmp)
                eco, snap, acq = base / "eco", base / "snap", base / "acq"
                drv_root = base / "drive" / "MyDrive"
                drv = drv_root / "persist"
                (eco / "harnesses" / "h1").mkdir(parents=True)
                (eco / "harnesses" / "h1" / "harness.toml").write_text("name='h1'\n", encoding="utf-8")
                (eco / "trajectories" / "ep1").mkdir(parents=True)
                (eco / "trajectories" / "ep1" / "workspace.tar.gz").write_bytes(b"ws-bytes")
                (eco / "trajectories" / "ep1" / "predictions.npz").write_bytes(b"pred-bytes")
                (eco / "trajectories" / "ep1" / "meta.json").write_text('{"ok":true}\n', encoding="utf-8")
                (eco / "trajectories" / "ep1" / "llm_calls.jsonl.gz").write_bytes(b"heavy-log")
                (eco / "verifications" / "r1" / "validation").mkdir(parents=True)
                (eco / "verifications" / "r1" / "validation" / "cand-t1-0.npz").write_bytes(b"seal-npz")
                (eco / "verifications" / "r1" / "validation.lock").write_text("lock", encoding="utf-8")
                snap.mkdir()
                acq.mkdir()
                drv.mkdir(parents=True)

                sim_code = "\n\n".join(fn_srcs).replace('"/content/drive/MyDrive"', repr(str(drv_root)))
                ns: dict[str, Any] = {
                    "Path": Path,
                    "os": os,
                    "shutil": shutil,
                    "sqlite3": sqlite3,
                    "tarfile": tarfile,
                    "json": json,
                    "time": time,
                    "ECOGYM_HOME": eco,
                    "SNAP_DIR": snap,
                    "ACQUIRED_MODELS_DIR": acq,
                    "DRIVE_PERSIST_DIR": drv,
                    "VM_BORN_FILE": base / "born",
                    "_BACKUP_LOCK": threading.Lock(),
                    "_SYNCED_TRAJ_STATE": {},
                    "_fetch_runs_summary_local": lambda: ["evo:1:running"],
                }
                exec(compile(sim_code, f"{nb_path.name}:sim", "exec"), ns)

                # Sync 1: transient Drive error while copying verifications.tar.gz
                orig_copy2 = shutil.copy2

                def flaky_copy(src: Any, dst: Any, *args: Any, _orig: Any = orig_copy2, **kwargs: Any) -> Any:
                    if "verifications.tar.gz" in str(dst):
                        raise OSError("transient Drive FUSE failure")
                    return _orig(src, dst, *args, **kwargs)

                with patch.object(shutil, "copy2", side_effect=flaky_copy):
                    r1 = ns["_sync_backup"](runs_summary=["evo:1:running"])
                self.assertIn("local_only", r1)
                self.assertFalse((drv / "verifications.tar.gz").is_file())

                # Sync 2: Drive recovers -> verifications.tar.gz MUST be retried and uploaded,
                # and meta.json must truthfully reflect actual mode + concurrency (never legacy c32/c16 tags)!
                with patch.dict(os.environ, {"ECOGYM_MAX_CONCURRENT_EPISODES": "8"}, clear=False):
                    r2 = ns["_sync_backup"](runs_summary=["evo:1:running"])
                self.assertIn("drive_ok", r2)
                meta_written = json.loads((drv / "meta.json").read_text(encoding="utf-8"))
                expected_mode = "mode_b_gpu_c8" if nb_path == V16_MODE_B_NOTEBOOK else "mode_a_cpu_c8"
                self.assertEqual(meta_written["mode"], expected_mode)
                self.assertEqual(meta_written["concurrency"], 8)
                self.assertTrue((drv / "verifications.tar.gz").is_file())
                self.assertTrue((drv / "trajectories" / "ep1" / "workspace.tar.gz").is_file())
                self.assertTrue((drv / "trajectories" / "ep1" / "predictions.npz").is_file())
                self.assertFalse((drv / "trajectories" / "ep1" / "llm_calls.jsonl.gz").exists())

                # Simulate fresh VM recycle: wipe local eco, restore from Drive
                shutil.rmtree(eco)
                eco.mkdir(parents=True)
                restored_n = ns["_restore_trajectories_from_drive"](drv / "trajectories", eco / "trajectories")
                self.assertEqual(restored_n, 3)
                self.assertEqual((eco / "trajectories" / "ep1" / "workspace.tar.gz").read_bytes(), b"ws-bytes")
                self.assertEqual((eco / "trajectories" / "ep1" / "predictions.npz").read_bytes(), b"pred-bytes")
                with tarfile.open(drv / "verifications.tar.gz", "r:gz") as tf:
                    tf.extractall(eco, filter="data")
                self.assertEqual(
                    (eco / "verifications" / "r1" / "validation" / "cand-t1-0.npz").read_bytes(),
                    b"seal-npz",
                )
                self.assertFalse((eco / "verifications" / "r1" / "validation.lock").exists())

                # P3 #4: Skip transient .tmp/.lock files and ensure tarfile errors never abort ledger Drive upload
                ledger_path = eco / "ledger.sqlite3"
                con = sqlite3.connect(str(ledger_path))
                try:
                    con.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, kind TEXT)")
                    con.execute("INSERT INTO events (kind) VALUES ('sync_ok')")
                    con.commit()
                finally:
                    con.close()
                (eco / "harnesses" / "h1").mkdir(parents=True, exist_ok=True)
                (eco / "harnesses" / "h1" / "harness.toml").write_text("name='h1'\n", encoding="utf-8")
                (eco / "harnesses" / "h1" / "staging.tmp").write_text("transient", encoding="utf-8")
                (eco / "harnesses" / "h1" / "write.lock").write_text("lock", encoding="utf-8")
                (eco / "model_artifacts" / "a1").mkdir(parents=True, exist_ok=True)
                (eco / "model_artifacts" / "a1" / "weights.safetensors").write_bytes(b"ok-weights")
                (eco / "model_artifacts" / "a1" / "weights.safetensors.tmp").write_bytes(b"partial")
                (eco / "model_artifacts" / "a1" / "artifact.lock").write_text("lock", encoding="utf-8")
                (drv / "ledger.sqlite3").unlink(missing_ok=True)

                r3 = ns["_sync_backup"](runs_summary=["evo:1:running"])
                self.assertIn("drive_ok", r3)
                self.assertTrue((drv / "ledger.sqlite3").is_file())
                with tarfile.open(drv / "harnesses.tar.gz", "r:gz") as tf:
                    h_names = tf.getnames()
                self.assertTrue(any(n.endswith("harness.toml") for n in h_names), h_names)
                self.assertFalse(any(n.endswith((".tmp", ".lock")) for n in h_names), h_names)
                if nb_path == V16_MODE_B_NOTEBOOK:
                    with tarfile.open(drv / "model_artifacts.tar.gz", "r:gz") as tf:
                        a_names = tf.getnames()
                    self.assertTrue(any(n.endswith("weights.safetensors") for n in a_names), a_names)
                    self.assertFalse(any(n.endswith((".tmp", ".lock")) for n in a_names), a_names)

                # Simulate catastrophic tarfile failure on live directories -> ledger.sqlite3 STILL uploads to Drive
                (drv / "ledger.sqlite3").unlink(missing_ok=True)
                with patch.object(tarfile, "open", side_effect=FileNotFoundError("concurrent file vanished")):
                    r4 = ns["_sync_backup"](runs_summary=["evo:1:running"])
                self.assertIn("drive_ok", r4)
                self.assertTrue((drv / "ledger.sqlite3").is_file())
                chk = sqlite3.connect(str(drv / "ledger.sqlite3"))
                try:
                    rows = chk.execute("SELECT kind FROM events").fetchall()
                finally:
                    chk.close()
                self.assertEqual(rows, [("sync_ok",)])

        # 2) Mode B replay_code: handles empty local_path (never scans CWD!), legacy @rev, and no reason stacking
        nb_b = _load_notebook(V16_MODE_B_NOTEBOOK)
        cell3_b = _cell_source(nb_b, 3)
        tree_b = ast.parse(cell3_b)
        replay_src = None
        for node in ast.walk(tree_b):
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if "replay_code" in targets and isinstance(node.value, ast.Constant):
                    replay_src = str(node.value.value)
                    break
        self.assertIsNotNone(replay_src)

        with tempfile.TemporaryDirectory() as tmp:
            acq_dir = Path(tmp) / "acquired_models"
            acq_dir.mkdir()
            (acq_dir / "registry.json").write_text(
                json.dumps({
                    "schema": "ecogym.acquired-resources/1",
                    "packages": {
                        "einops": {
                            "name": "einops",
                            "spec": "einops>=0.7",
                            "reason": "vm-restore: tensor ops",
                        },
                    },
                    "models": {
                        "org/empty-path": {
                            "repo_id": "org/empty-path",
                            "requested_revision": "",
                            "revision": "main",
                            "local_path": "",
                            "reason": "vm-restore: baseline",
                        },
                        "org/legacy-pinned@v1": {
                            "repo_id": "org/legacy-pinned",
                            "revision": "v1",
                            "local_path": str(acq_dir / "org__legacy-pinned@v1"),
                            "reason": "pinned legacy",
                        },
                    },
                }),
                encoding="utf-8",
            )
            dl_calls: list[dict[str, Any]] = []
            inst_calls: list[dict[str, Any]] = []

            def fake_inst(pkgs: Any, **kw: Any) -> dict[str, Any]:
                inst_calls.append({"pkgs": list(pkgs), **kw})
                return {"ok": True}

            def fake_dl(repo_id: str, **kw: Any) -> dict[str, Any]:
                dl_calls.append({"repo_id": repo_id, **kw})
                return {"ok": True}

            from ecogym.episodes.models import acquire as acq_mod

            buf = io.StringIO()
            with (
                patch.dict(
                    os.environ,
                    {
                        "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                        "ECOGYM_MODEL_RUNTIME_PYTHON": str(sys.executable),
                    },
                    clear=False,
                ),
                patch.object(acq_mod, "_probe_dist_versions", return_value={"einops": None}),
                patch.object(acq_mod, "install_model_package", side_effect=fake_inst),
                patch.object(acq_mod, "download_model_weights", side_effect=fake_dl),
                redirect_stdout(buf),
            ):
                exec(compile(replay_src or "", "mode_b_replay", "exec"), {})

            self.assertIn("packages(replayed=1,skipped=0,failed=0)", buf.getvalue())
            self.assertIn("models(replayed=2,skipped=0,failed=0)", buf.getvalue())
            self.assertEqual(inst_calls[0]["reason"], "vm-restore: tensor ops")
            by_repo = {c["repo_id"]: c for c in dl_calls}
            self.assertIn("org/empty-path", by_repo)
            self.assertIsNone(by_repo["org/empty-path"]["revision"])
            self.assertEqual(by_repo["org/empty-path"]["reason"], "vm-restore: baseline")
            self.assertEqual(by_repo["org/legacy-pinned"]["revision"], "v1")
            self.assertEqual(by_repo["org/legacy-pinned"]["reason"], "vm-restore: pinned legacy")


if __name__ == "__main__":
    unittest.main()
