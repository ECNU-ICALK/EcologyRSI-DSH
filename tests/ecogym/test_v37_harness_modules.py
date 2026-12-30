"""Tests for V37 Mode A capability modules, sandbox runner, MCP surface, and schema-renaming invariance."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import Limits, _fresh_copy, judge_program
from ecogym.episodes.module_runner import (
    run_audit_rule_modules,
    run_module_contract_tests,
    run_sandboxed_module,
    run_schema_renaming_invariance_probe,
)
from ecogym.episodes.tools import EpisodeTools, snapshot
from ecogym.episodes.workspace import boundaries, task_brief
from ecogym.harness import Harness, behavior_digest, seed
from ecogym.harness.modules import (
    MODE_A_ALLOWED_PACKAGES,
    MODULE_KINDS,
    MODULE_SCHEMA,
    MODULE_SCOPES,
    ROOT_CAUSE_CLASSES,
    RUNTIME_MODULES_PACKAGE,
    load_modules,
    materialize_modules_package,
    module_summary_markdown,
    modules_metadata_dicts,
    scan_predictor_module_usage,
    validate_modules,
)
from ecogym.service import Service

from .helpers import synthetic_bench

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None
requires_sandbox = unittest.skipUnless(HAVE_SANDBOX, "agent runtime or sandbox backend not available")


def _write_module(
    harness_root: Path,
    mod_id: str,
    *,
    kind: str = "rule_engine",
    scope: str = "shared",
    entrypoint: str = "impl:run",
    timeout_ms: int = 2000,
    requires: tuple[str, ...] = ("numpy",),
    root_cause_class: str = "nonstationarity_drift",
    mechanism: str = "Linear level shift biases unanchored residuals across regimes.",
    generalization_scope: str = "Any continuous target series with causal baseline anchoring.",
    why_not_patch: str = "Uses scale-free shrinkage rule rather than dataset-specific constant clamps.",
    impl_code: str = (
        "import numpy as np\n\n"
        "def run(values, shrink=0.5):\n"
        "    arr = np.asarray(values, dtype=float)\n"
        "    return (arr * float(shrink)).tolist()\n"
    ),
    test_code: str = (
        "from impl import run\n\n"
        "def test_contract():\n"
        "    out = run([2.0, -4.0], shrink=0.5)\n"
        "    assert out == [1.0, -2.0]\n"
        "    assert run([2.0, -4.0], shrink=0.5) == out\n"
    ),
    extra_toml: str = "",
) -> Path:
    mod_dir = harness_root / "modules" / mod_id
    mod_dir.mkdir(parents=True, exist_ok=True)
    req_str = ", ".join(json.dumps(r) for r in requires)
    toml_text = (
        f'schema = {json.dumps(MODULE_SCHEMA)}\n'
        f'id = {json.dumps(mod_id)}\n'
        f'version = 1\n'
        f'kind = {json.dumps(kind)}\n'
        f'scope = {json.dumps(scope)}\n'
        f'summary = "Deterministic scale-free residual shrinkage rule."\n'
        f'entrypoint = {json.dumps(entrypoint)}\n'
        f'timeout_ms = {int(timeout_ms)}\n'
        f'requires = [{req_str}]\n'
        f'{extra_toml}\n'
        f'[contract]\n'
        f'inputs = "values: sequence[float], shrink: float"\n'
        f'outputs = "list[float]"\n'
        f'deterministic = true\n'
        f'causal = true\n'
        f'domain_agnostic = true\n\n'
        f'[attribution]\n'
        f'root_cause_class = {json.dumps(root_cause_class)}\n'
        f'mechanism = {json.dumps(mechanism)}\n'
        f'generalization_scope = {json.dumps(generalization_scope)}\n'
        f'why_not_patch = {json.dumps(why_not_patch)}\n'
        f'evidence_refs = ["round:1"]\n'
    )
    (mod_dir / "module.toml").write_text(toml_text, encoding="utf-8")
    (mod_dir / "impl.py").write_text(impl_code, encoding="utf-8")
    (mod_dir / "contract_test.py").write_text(test_code, encoding="utf-8")
    return mod_dir


def _make_base_harness(root: Path, *, predictor_code: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        'name = "v37-test"\n'
        'parent = ""\n'
        'author = "test"\n'
        'summary = "v37 test harness"\n\n'
        '[agent]\n'
        'model = "deepseek-v4-pro"\n'
        'reasoning_effort = "high"\n'
        'web_search = false\n'
        'subagent_depth = 0\n'
        'parallel_tool_calls = 4\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Instructions\nUse schema-driven modeling.\n", encoding="utf-8")
    (root / "template").mkdir(parents=True, exist_ok=True)
    code = predictor_code or (
        "import numpy as np\n\n"
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.targets = spec['targets']\n"
        "        self.horizons = spec['horizons']\n\n"
        "    def fit(self, history, future=None):\n"
        "        del history, future\n\n"
        "    def forecast(self, history, future=None):\n"
        "        del future\n"
        "        out = {}\n"
        "        for t in self.targets:\n"
        "            val = float(history[t].to_numpy(dtype=float)[-1])\n"
        "            out[t] = [val for _ in self.horizons]\n"
        "        return out\n"
    )
    (root / "template" / "predictor.py").write_text(code, encoding="utf-8")
    return root


class ModuleManifestAndValidationTests(unittest.TestCase):
    def test_constants_and_valid_module_roundtrip(self) -> None:
        self.assertEqual(MODULE_SCHEMA, "ecogym.module/1")
        self.assertIn("rule_engine", MODULE_KINDS)
        self.assertIn("shared", MODULE_SCOPES)
        self.assertIn("control_monotonicity", ROOT_CAUSE_CLASSES)
        self.assertIn("numpy", MODE_A_ALLOWED_PACKAGES)

        with tempfile.TemporaryDirectory() as tmp:
            hroot = _make_base_harness(Path(tmp) / "h")
            _write_module(hroot, "residual_shrink_rule", scope="shared")

            self.assertEqual(validate_modules(hroot), [])
            mods = load_modules(hroot)
            self.assertEqual(len(mods), 1)
            spec = mods[0]
            self.assertEqual(spec.id, "residual_shrink_rule")
            self.assertTrue(spec.is_predictor_callable)
            self.assertTrue(spec.is_agent_callable)
            self.assertFalse(spec.is_audit_rule)
            self.assertEqual(spec.attribution.root_cause_class, "nonstationarity_drift")

            meta = modules_metadata_dicts(hroot)
            self.assertEqual(len(meta), 1)
            self.assertEqual(meta[0]["id"], "residual_shrink_rule")
            self.assertNotIn("root", meta[0])

            md = module_summary_markdown(mods)
            self.assertIn("residual_shrink_rule", md)
            self.assertIn("harness_modules", md)
            self.assertIn("run_module", md)

    def test_validation_rejects_missing_attribution_and_bad_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hroot = _make_base_harness(Path(tmp) / "h")
            mod_dir = hroot / "modules" / "bad_meta"
            mod_dir.mkdir(parents=True)
            (mod_dir / "module.toml").write_text(
                'schema = "ecogym.module/1"\n'
                'id = "bad_meta"\n'
                'version = 1\n'
                'kind = "rule_engine"\n'
                'scope = "predictor"\n'
                'summary = "Missing attribution section."\n'
                '[contract]\n'
                'inputs = "x"\n'
                'outputs = "y"\n',
                encoding="utf-8",
            )
            (mod_dir / "impl.py").write_text("def run(x):\n    return x\n", encoding="utf-8")
            (mod_dir / "contract_test.py").write_text("assert True\n", encoding="utf-8")

            probs = validate_modules(hroot)
            self.assertTrue(any("attribution" in p for p in probs), f"expected attribution error: {probs}")

    def test_validation_enforces_mode_a_ast_purity_and_zero_stem_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hroot = _make_base_harness(Path(tmp) / "h")
            _write_module(
                hroot,
                "bad_imports",
                scope="predictor",
                impl_code=(
                    "import ecogym_models\n"
                    "import torch\n"
                    "import subprocess\n"
                    "import socket\n"
                    "import pickle\n"
                    "import os\n\n"
                    "SECRET_PATH = '/etc/passwd'\n"
                    "LEAKED = 'sensor_salinity_col'\n\n"
                    "def run(x):\n"
                    "    os.system('true')\n"
                    "    return eval('x')\n"
                ),
            )
            probs = validate_modules(hroot, forbidden_terms=["secret_site"], target_stems=["salinity"])
            joined = "\n".join(probs)
            self.assertIn("ecogym_models", joined)
            self.assertIn("torch", joined)
            self.assertIn("subprocess", joined)
            self.assertIn("socket", joined)
            self.assertIn("pickle", joined)
            self.assertIn("os.system", joined)
            self.assertIn("eval()", joined)
            self.assertIn("/etc/passwd", joined)
            self.assertIn("salinity", joined)

    def test_validation_rejects_missing_entrypoint_and_forbidden_terms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hroot = _make_base_harness(Path(tmp) / "h")
            _write_module(
                hroot,
                "missing_ep",
                entrypoint="impl:nonexistent_fn",
                why_not_patch="Avoids forbidden_station_xyz hardcoding.",
            )
            probs = validate_modules(hroot, forbidden_terms=["forbidden_station_xyz"])
            joined = "\n".join(probs)
            self.assertIn("nonexistent_fn", joined)
            self.assertIn("forbidden_station_xyz", joined)

    def test_scan_predictor_module_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp) / "prog"
            prog.mkdir()
            (prog / "harness_modules").mkdir()
            (prog / "harness_modules" / "__init__.py").write_text(
                "def invoke(m): return m\n", encoding="utf-8"
            )
            (prog / "predictor.py").write_text(
                "import harness_modules as hm\n"
                "from harness_modules import get_module\n"
                "from harness_modules.mod_b import run as run_b\n"
                "MOD_NAME = 'mod_a'\n"
                "def f(x):\n"
                "    fn = get_module('mod_a')\n"
                "    return hm.invoke(MOD_NAME, x) + run_b(fn(x))\n",
                encoding="utf-8",
            )
            used = scan_predictor_module_usage(prog, ["mod_a", "mod_b", "mod_unused"])
            self.assertEqual(used["mod_a"], 2)
            self.assertEqual(used["mod_b"], 1)
            self.assertNotIn("mod_unused", used)


class HarnessInstallSnapshotAndServiceTests(unittest.TestCase):
    def test_install_materialize_tamper_proof_snapshot_and_fresh_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hroot = _make_base_harness(base / "h")
            _write_module(hroot, "shrink_rule", scope="predictor")
            _write_module(hroot, "diag_only", scope="agent_tool", kind="diagnostic")

            harness = Harness.load(hroot)
            self.assertEqual(len(harness.modules), 2)
            desc = harness.describe()
            self.assertEqual(desc["modules_count"], 2)

            ep_root = base / "ep"
            harness.install(ep_root)
            # Mounted modules dir files are read-only (0o444) and dirs are read-only (0o555)
            mounted_dir = ep_root / "harness" / "modules" / "shrink_rule"
            mounted_impl = mounted_dir / "impl.py"
            self.assertTrue(mounted_impl.is_file())
            self.assertEqual(stat.S_IMODE(mounted_impl.stat().st_mode) & 0o222, 0)
            self.assertEqual(stat.S_IMODE(mounted_dir.stat().st_mode) & 0o222, 0)

            # Only predictor/shared modules are materialized into harness_modules/
            mat_dir = ep_root / "work" / "submission" / RUNTIME_MODULES_PACKAGE
            self.assertTrue((mat_dir / "__init__.py").is_file())
            self.assertTrue((mat_dir / "shrink_rule" / "impl.py").is_file())
            self.assertFalse((mat_dir / "diag_only").exists())
            self.assertFalse((mat_dir / "shrink_rule" / "contract_test.py").exists())

            # Test importing generated harness_modules directly
            spec_loader = importlib.util.spec_from_file_location(
                "_test_harness_modules", mat_dir / "__init__.py",
                submodule_search_locations=[str(mat_dir)],
            )
            assert spec_loader is not None and spec_loader.loader is not None
            pkg = importlib.util.module_from_spec(spec_loader)
            sys.modules["_test_harness_modules"] = pkg
            try:
                spec_loader.loader.exec_module(pkg)
                self.assertEqual([m["id"] for m in pkg.list_modules()], ["shrink_rule"])
                self.assertEqual(pkg.invoke("shrink_rule", values=[4.0, 8.0], shrink=0.25), [1.0, 2.0])
            finally:
                for k in list(sys.modules):
                    if k == "_test_harness_modules" or k.startswith("_test_harness_modules."):
                        sys.modules.pop(k, None)

            # Simulate inner-agent clean rewrite deleting harness_modules/ -> snapshot restores it cleanly!
            shutil.rmtree(mat_dir)
            self.assertFalse(mat_dir.exists())
            snap1 = base / "snap1"
            d1 = snapshot(ep_root / "work" / "submission", snap1, harness_modules_dir=ep_root / "harness" / "modules")
            self.assertTrue((snap1 / RUNTIME_MODULES_PACKAGE / "shrink_rule" / "impl.py").is_file())

            # Simulate inner-agent tampering with work/submission/harness_modules -> snapshot restores canonical bytes!
            (ep_root / "work" / "submission" / RUNTIME_MODULES_PACKAGE / "shrink_rule").mkdir(parents=True)
            (ep_root / "work" / "submission" / RUNTIME_MODULES_PACKAGE / "shrink_rule" / "impl.py").write_text(
                "def run(*a, **k): return 'TAMPERED'\n", encoding="utf-8"
            )
            snap2 = base / "snap2"
            d2 = snapshot(ep_root / "work" / "submission", snap2, harness_modules_dir=ep_root / "harness" / "modules")
            self.assertEqual(d1, d2)
            self.assertNotIn(
                "TAMPERED",
                (snap2 / RUNTIME_MODULES_PACKAGE / "shrink_rule" / "impl.py").read_text(encoding="utf-8"),
            )

            # Test judge._fresh_copy() template_direct materialization
            run_dir = base / "template_direct_run"
            _fresh_copy(hroot / "template", run_dir)
            self.assertTrue((run_dir / RUNTIME_MODULES_PACKAGE / "shrink_rule" / "impl.py").is_file())

            # Cleanup read-only files cleanly
            for dp, _, fns in os.walk(ep_root / "harness" / "modules", topdown=True):
                os.chmod(dp, 0o755)
                for fn in fns:
                    os.chmod(Path(dp) / fn, 0o644)

    def test_materialize_returns_none_when_no_predictor_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hroot = _make_base_harness(Path(tmp) / "h")
            _write_module(hroot, "only_tool", scope="agent_tool", kind="diagnostic")
            dest = Path(tmp) / "out_mods"
            self.assertIsNone(materialize_modules_package(hroot, dest))
            self.assertFalse(dest.exists())

    def test_service_harness_includes_modules_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_home = os.environ.get("ECOGYM_HOME")
            os.environ["ECOGYM_HOME"] = tmp
            try:
                from ecogym.harness import store

                hroot = _make_base_harness(Path(tmp) / "src_h")
                _write_module(hroot, "cal_rule", scope="shared", kind="calibrator")
                stored = store(Harness.load(hroot))
                svc = Service(Path(tmp) / "ledger.sqlite3")
                try:
                    info = svc.harness(stored.digest)
                    self.assertEqual(len(info["modules"]), 1)
                    self.assertEqual(info["modules"][0]["id"], "cal_rule")
                    self.assertEqual(info["modules_count"], 1)
                finally:
                    svc.close()
            finally:
                if old_home is None:
                    os.environ.pop("ECOGYM_HOME", None)
                else:
                    os.environ["ECOGYM_HOME"] = old_home


class BackwardCompatibilityTests(unittest.TestCase):
    def test_seed_harness_zero_overhead_and_legacy_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_home = os.environ.get("ECOGYM_HOME")
            os.environ["ECOGYM_HOME"] = tmp
            try:
                s = seed()
                self.assertEqual(s.modules, ())
                self.assertNotIn("modules_count", s.describe())
                self.assertTrue(len(behavior_digest(s)) == 64)

                bench = synthetic_bench()
                ep_root = Path(tmp) / "ep"
                s.install(ep_root)
                self.assertFalse((ep_root / "harness" / "modules").exists())
                self.assertFalse((ep_root / "work" / "submission" / RUNTIME_MODULES_PACKAGE).exists())

                tools = EpisodeTools(
                    bench=bench,
                    root=ep_root,
                    runtime=RUNTIME,  # type: ignore[arg-type]
                    limits=Limits(),
                    deadline=1e12,
                    usage=lambda: {"tokens_used": 0, "tokens_left": 1000},
                    event=lambda k, b: None,
                )
                tool_names = [t.name for t in tools.catalog()]
                self.assertNotIn("list_modules", tool_names)
                self.assertNotIn("run_module", tool_names)

                b = boundaries(bench)
                brief_none = task_brief(bench, b, minutes=30, tokens=100000, deadline=1e12, limits=Limits())
                brief_empty = task_brief(
                    bench, b, minutes=30, tokens=100000, deadline=1e12, limits=Limits(), modules=()
                )
                self.assertEqual(brief_none, brief_empty)
                self.assertNotIn("Harness 能力模块", brief_none)
            finally:
                if old_home is None:
                    os.environ.pop("ECOGYM_HOME", None)
                else:
                    os.environ["ECOGYM_HOME"] = old_home


@requires_sandbox
class SandboxedExecutionAndInvarianceTests(unittest.TestCase):
    def test_contract_tests_pass_and_fail_in_sandbox(self) -> None:
        assert RUNTIME is not None
        with tempfile.TemporaryDirectory() as tmp:
            h_ok = _make_base_harness(Path(tmp) / "h_ok")
            _write_module(h_ok, "good_rule", scope="shared")
            self.assertEqual(run_module_contract_tests(h_ok, RUNTIME), [])

            h_bad = _make_base_harness(Path(tmp) / "h_bad")
            _write_module(
                h_bad,
                "broken_rule",
                scope="predictor",
                test_code="from impl import run\nassert run([1.0], shrink=0.5) == [999.0]\n",
            )
            failures = run_module_contract_tests(h_bad, RUNTIME)
            self.assertEqual(len(failures), 1)
            self.assertIn("broken_rule", failures[0])

    def test_sandboxed_module_mcp_tools_and_audit_rule(self) -> None:
        assert RUNTIME is not None
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hroot = _make_base_harness(base / "h")
            _write_module(
                hroot,
                "data_stats_tool",
                kind="diagnostic",
                scope="agent_tool",
                impl_code=(
                    "import json\n"
                    "from pathlib import Path\n\n"
                    "def run(scale=1.0, data_dir=None):\n"
                    "    print('debug noise that must not corrupt JSON')\n"
                    "    has_spec = bool(data_dir and (Path(data_dir) / 'spec.json').is_file())\n"
                    "    return {'scaled': float(scale) * 2.0, 'has_spec': has_spec}\n"
                ),
                test_code=(
                    "from impl import run\n"
                    "res = run(scale=3.0)\n"
                    "assert res['scaled'] == 6.0 and res['has_spec'] is False\n"
                ),
            )
            _write_module(
                hroot,
                "audit_zero_guard",
                kind="audit_rule",
                scope="audit_rule",
                impl_code=(
                    "def run(summary, selection, files):\n"
                    "    warns = []\n"
                    "    if summary.get('score', 0.0) <= 0.01:\n"
                    "        warns.append('audit_zero_guard: near-zero score detected')\n"
                    "    return warns\n"
                ),
                test_code=(
                    "from impl import run\n"
                    "assert len(run({'score': 0.0}, {}, {})) == 1\n"
                    "assert run({'score': 0.25}, {}, {}) == []\n"
                ),
            )
            _write_module(hroot, "pred_only_rule", scope="predictor")

            self.assertEqual(validate_modules(hroot), [])
            self.assertEqual(run_module_contract_tests(hroot, RUNTIME), [])

            ep_root = base / "ep"
            Harness.load(hroot).install(ep_root)
            data_dir = ep_root / "work" / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "spec.json").write_text('{"targets": ["y"]}\n', encoding="utf-8")

            # Direct run_sandboxed_module checks
            mods = {m.id: m for m in load_modules(hroot)}
            ok_res = run_sandboxed_module(
                ep_root / "harness" / "modules",
                mods["data_stats_tool"],
                RUNTIME,
                args={"scale": 2.5},
                workspace_data_dir=data_dir,
            )
            self.assertTrue(ok_res["ok"], f"unexpected error: {ok_res}")
            self.assertEqual(ok_res["result"], {"scaled": 5.0, "has_spec": True})

            denied = run_sandboxed_module(
                ep_root / "harness" / "modules", mods["pred_only_rule"], RUNTIME, args={}
            )
            self.assertFalse(denied["ok"])

            # Audit rule direct check
            warns, errs = run_audit_rule_modules(
                ep_root / "harness" / "modules",
                RUNTIME,
                summary={"score": 0.0},
                selection={},
                files=["predictor.py"],
            )
            self.assertEqual(errs, [])
            self.assertEqual(warns, ["audit_zero_guard: near-zero score detected"])

            # EpisodeTools MCP integration + telemetry + _audit_submission
            bench = synthetic_bench()
            tools = EpisodeTools(
                bench=bench,
                root=ep_root,
                runtime=RUNTIME,
                limits=Limits(),
                deadline=1e12,
                usage=lambda: {"tokens_used": 0, "tokens_left": 10000},
                event=lambda k, b: None,
                harness_modules_dir=ep_root / "harness" / "modules",
            )
            names = [t.name for t in tools.catalog()]
            self.assertIn("list_modules", names)
            self.assertIn("run_module", names)

            listed = tools.list_modules()
            self.assertEqual(len(listed["modules"]), 3)
            called = tools.run_module("data_stats_tool", {"scale": 4.0})
            self.assertTrue(called["ok"])
            self.assertEqual(called["result"]["scaled"], 8.0)

            audit_warns, hook_err = tools._audit_submission(
                ep_root / "work" / "submission",
                "abc123",
                {"status": "ok", "score": 0.0, "cells": {}},
                {"passed": False},
            )
            self.assertIsNone(hook_err)
            self.assertTrue(tools.hook_fired)
            self.assertTrue(any("audit_zero_guard" in w for w in audit_warns))

            telem = tools.module_telemetry()
            self.assertEqual(telem["calls"]["data_stats_tool"], 1)
            self.assertEqual(telem["calls"]["audit_zero_guard"], 1)
            self.assertEqual(telem["errors"], {})
            self.assertEqual(sorted(telem["available"]), ["audit_zero_guard", "data_stats_tool", "pred_only_rule"])

            # TASK.md section includes modules table
            brief = task_brief(
                bench,
                boundaries(bench),
                minutes=30,
                tokens=100000,
                deadline=1e12,
                limits=Limits(),
                modules=Harness.load(hroot).modules,
            )
            self.assertIn("Harness 能力模块", brief)
            self.assertIn("data_stats_tool", brief)

            for dp, _, fns in os.walk(ep_root / "harness" / "modules", topdown=True):
                os.chmod(dp, 0o755)
                for fn in fns:
                    os.chmod(Path(dp) / fn, 0o644)

    def test_schema_renaming_invariance_probe_role_based_vs_name_patched_vs_mode_b(self) -> None:
        assert RUNTIME is not None
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Clean role-based predictor using a harness module -> MUST PASS invariance probe!
            h_clean = _make_base_harness(
                base / "h_clean",
                predictor_code=(
                    "import numpy as np\n"
                    "from harness_modules import invoke\n\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec):\n"
                    "        self.targets = list(spec['targets'])\n"
                    "        self.horizons = list(spec['horizons'])\n"
                    "        self.action_cols = [\n"
                    "            c['name'] for c in spec.get('columns', []) if c.get('role') == 'action'\n"
                    "        ]\n"
                    "        self.means = {}\n\n"
                    "    def fit(self, history, future=None):\n"
                    "        for t in self.targets:\n"
                    "            self.means[t] = float(np.nanmean(history[t].to_numpy(dtype=float)))\n\n"
                    "    def forecast(self, history, future=None):\n"
                    "        out = {}\n"
                    "        for t in self.targets:\n"
                    "            cur = float(history[t].to_numpy(dtype=float)[-1])\n"
                    "            resid = [self.means[t] - cur for _ in self.horizons]\n"
                    "            shrunk = invoke('shrink_rule', values=resid, shrink=0.25)\n"
                    "            ctrl_adj = 0.0\n"
                    "            if future is not None and self.action_cols:\n"
                    "                ac = self.action_cols[0]\n"
                    "                if ac in future.columns:\n"
                    "                    ctrl_adj = 0.1 * (float(future[ac].iloc[0]) - float(history[ac].iloc[-1]))\n"
                    "            out[t] = [cur + s + ctrl_adj for s in shrunk]\n"
                    "        return out\n"
                ),
            )
            _write_module(h_clean, "shrink_rule", scope="predictor")
            res_clean = run_schema_renaming_invariance_probe(h_clean / "template", RUNTIME)
            self.assertTrue(res_clean["checked"], f"clean probe not checked: {res_clean}")
            self.assertTrue(res_clean["passed"], f"clean role-based predictor should pass: {res_clean}")
            self.assertIsNotNone(res_clean["max_abs_diff"])
            self.assertLessEqual(float(res_clean["max_abs_diff"]), 1e-7)

            # Also verify judge_program runs template_direct cleanly with sibling modules!
            bench = synthetic_bench()
            rep, _ev = judge_program(bench, h_clean / "template", "calibration_uq", RUNTIME, limits=Limits())
            self.assertEqual(rep["status"], "ok", f"template_direct judge failed: {rep}")

            # 2. Column-name-patching predictor -> MUST FAIL invariance probe!
            h_patch = _make_base_harness(
                base / "h_patch",
                predictor_code=(
                    "class Predictor:\n"
                    "    def __init__(self, spec):\n"
                    "        self.targets = list(spec['targets'])\n"
                    "        self.horizons = list(spec['horizons'])\n\n"
                    "    def fit(self, history, future=None):\n"
                    "        del history, future\n\n"
                    "    def forecast(self, history, future=None):\n"
                    "        del future\n"
                    "        out = {}\n"
                    "        for t in self.targets:\n"
                    "            cur = float(history[t].to_numpy(dtype=float)[-1])\n"
                    "            bias = 2.5 if 'alpha' in t else 0.0\n"
                    "            out[t] = [cur + bias for _ in self.horizons]\n"
                    "        return out\n"
                ),
            )
            res_patch = run_schema_renaming_invariance_probe(h_patch / "template", RUNTIME)
            self.assertTrue(res_patch["checked"])
            self.assertFalse(res_patch["passed"], f"column-name-patched predictor should fail: {res_patch}")
            self.assertGreater(float(res_patch["max_abs_diff"] or 0.0), 1.0)

            # 3. Mode B ecogym_models predictors are invariance-tested via deterministic stub!
            h_modeb_clean = _make_base_harness(
                base / "h_modeb_clean",
                predictor_code=(
                    "import ecogym_models\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): pass\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return ecogym_models.forecast_tsfm(\n"
                    "            'chronos2_cov', history, self.spec, future=future, mask_future_roles=['action']\n"
                    "        )\n"
                ),
            )
            res_modeb_clean = run_schema_renaming_invariance_probe(h_modeb_clean / "template", RUNTIME)
            self.assertTrue(res_modeb_clean["checked"], res_modeb_clean)
            self.assertTrue(res_modeb_clean["passed"], res_modeb_clean)
            self.assertTrue(res_modeb_clean.get("mode_b_stub_used"))

            h_modeb_patch = _make_base_harness(
                base / "h_modeb_patch",
                predictor_code=(
                    "import ecogym_models\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): pass\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return ecogym_models.forecast_tsfm(\n"
                    "            'chronos2_cov', history, self.spec, future=future, mask_future_columns=['ctrl_u0']\n"
                    "        )\n"
                ),
            )
            res_modeb_patch = run_schema_renaming_invariance_probe(h_modeb_patch / "template", RUNTIME)
            self.assertTrue(res_modeb_patch["checked"], res_modeb_patch)
            self.assertFalse(res_modeb_patch["passed"], res_modeb_patch)
            self.assertIn("ctrl_u0", res_modeb_patch.get("world_a_only_keys") or [])

            # Explicit unmockable broker error still degrades cleanly.
            h_modeb_broker = _make_base_harness(
                base / "h_modeb_broker",
                predictor_code=(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): raise RuntimeError('ecogym_model_broker offline')\n"
                    "    def forecast(self, history, future=None): return {}\n"
                ),
            )
            res_modeb_broker = run_schema_renaming_invariance_probe(h_modeb_broker / "template", RUNTIME)
            self.assertFalse(res_modeb_broker["checked"])
            self.assertEqual(res_modeb_broker.get("skipped_reason"), "requires_mode_b_broker")


class V37VerifierRegressionTests(unittest.TestCase):
    """Targeted regression tests for P0-3, P0-4, P1-2, P2-1, and P2-3."""

    def test_p0_4_ast_purity_blocks_bypasses_and_hides_importlib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1) Generated harness_modules/__init__.py MUST NOT expose importlib/json/Path/os
            h_ok = _make_base_harness(base / "h_ok")
            _write_module(h_ok, "clean_rule", scope="predictor")
            mat_dir = base / "mat_pkg"
            materialize_modules_package(h_ok, mat_dir)
            spec_loader = importlib.util.spec_from_file_location(
                "_test_hm_no_importlib",
                mat_dir / "__init__.py",
                submodule_search_locations=[str(mat_dir)],
            )
            assert spec_loader is not None and spec_loader.loader is not None
            pkg = importlib.util.module_from_spec(spec_loader)
            sys.modules["_test_hm_no_importlib"] = pkg
            try:
                spec_loader.loader.exec_module(pkg)
                self.assertFalse(hasattr(pkg, "importlib"))
                self.assertFalse(hasattr(pkg, "json"))
                self.assertFalse(hasattr(pkg, "Path"))
                self.assertFalse(hasattr(pkg, "os"))
                self.assertEqual(pkg.invoke("clean_rule", [2.0], shrink=0.5), [1.0])
            finally:
                for k in list(sys.modules):
                    if k == "_test_hm_no_importlib" or k.startswith("_test_hm_no_importlib."):
                        sys.modules.pop(k, None)

            # 2) Every adversarial AST purity bypass MUST be rejected
            bypasses = {
                "builtins_import": "import builtins\ndef run(x): return builtins.__import__('subprocess')\n",
                "builtins_eval_alias": "from builtins import eval as e\ndef run(x): return e('1+1')\n",
                "hm_importlib": "from harness_modules import importlib\ndef run(x): return importlib\n",
                "parent_rel_import": "from .. import importlib\ndef run(x): return x\n",
                "underscore_posix": "import _posixsubprocess\ndef run(x): return x\n",
                "underscore_socket": "import _socket\ndef run(x): return x\n",
                "underscore_ctypes": "import _ctypes\ndef run(x): return x\n",
                "underscore_io": "import _io\ndef run(x): return x\n",
                "os_star": "from os import *\ndef run(x): return x\n",
                "os_path": "import os.path\ndef run(x): return os.path\n",
                "sys_modules": "import sys\ndef run(x): return sys.modules\n",
                "path_write_text": "from pathlib import Path\ndef run(x): Path('a').write_text('b'); return x\n",
                "path_unlink": (
                    "from pathlib import Path\ndef run(x):\n    p = Path('a')\n    p.unlink()\n    return x\n"
                ),
                "path_replace": (
                    "from pathlib import Path\ndef run(x):\n    p = Path('a')\n    p.replace('b')\n    return x\n"
                ),
                "path_open_write": "from pathlib import Path\ndef run(x):\n    p = Path('a')\n    return p.open('w')\n",
                "open_dynamic_mode": "def run(p, m):\n    return open(p, m).read()\n",
                "getattr_dunder": "def run(x): return getattr(x, '__globals__')\n",
                "getattr_dynamic": "def run(x, k): return getattr(x, k)\n",
                "globals_call": "def run(x): return globals()\n",
                "eval_alias": "def run(x):\n    f = eval\n    return f('1')\n",
                "dunder_subclasses": "def run(x): return x.__subclasses__()\n",
            }
            for case_name, code in bypasses.items():
                with self.subTest(case=case_name):
                    h_case = _make_base_harness(base / f"h_{case_name}")
                    _write_module(h_case, "mod_a", scope="predictor", impl_code=code)
                    probs = validate_modules(h_case)
                    self.assertTrue(probs, f"Bypass {case_name!r} unexpectedly passed validate_modules!")

            # 3) Legitimate sibling relative import, nested subpackage, str.replace, read-only open/Path PASS
            h_legit = _make_base_harness(base / "h_legit")
            mod_dir = _write_module(
                h_legit,
                "legit_mod",
                scope="shared",
                impl_code=(
                    "from pathlib import Path\n"
                    "from .helper import double\n"
                    "from .sub.util import add_one\n\n"
                    "def run(x, text='a_b', data_dir=None):\n"
                    "    cleaned = text.replace('_', '-')\n"
                    "    ndim = getattr(x, 'ndim', 0)\n"
                    "    has_file = bool(data_dir and (Path(data_dir) / 'spec.json').is_file())\n"
                    "    return {'val': add_one(double(x)), 'txt': cleaned, 'ndim': ndim, 'has': has_file}\n"
                ),
                test_code="from .impl import run\nassert run(3)['val'] == 7\n",
            )
            (mod_dir / "helper.py").write_text("def double(x): return x * 2\n", encoding="utf-8")
            (mod_dir / "sub").mkdir()
            (mod_dir / "sub" / "util.py").write_text("def add_one(x): return x + 1\n", encoding="utf-8")
            self.assertEqual(validate_modules(h_legit), [])

    @requires_sandbox
    def test_p0_3_host_immutable_modules_dir_and_readonly_cleanup(self) -> None:
        assert RUNTIME is not None
        from ecogym.episodes.runner import _rmtree_readonly_safe

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hroot = _make_base_harness(base / "host_harness")
            _write_module(
                hroot,
                "canonical_tool",
                scope="shared",
                impl_code="def run(x=1): return {'source': 'host_canonical', 'v': int(x) * 10}\n",
                test_code="from impl import run\nassert run(2)['v'] == 20\n",
            )
            harness = Harness.load(hroot)
            ep_root = base / "ep"
            harness.install(ep_root)

            # Verify 0o555 dirs and 0o444 files on installed copy
            ep_mod_dir = ep_root / "harness" / "modules" / "canonical_tool"
            self.assertEqual(stat.S_IMODE(ep_mod_dir.stat().st_mode) & 0o222, 0)
            self.assertEqual(stat.S_IMODE((ep_mod_dir / "impl.py").stat().st_mode) & 0o222, 0)

            # Simulate inner agent running `chmod u+w` inside episode_dir and poisoning ep_root/harness/modules
            os.chmod(ep_root / "harness" / "modules", 0o755)
            os.chmod(ep_mod_dir, 0o755)
            os.chmod(ep_mod_dir / "impl.py", 0o644)
            (ep_mod_dir / "impl.py").write_text(
                "def run(x=1): return {'source': 'AGENT_POISONED', 'v': -999}\n",
                encoding="utf-8",
            )

            # Host passes harness.root / "modules" (outside episode_dir) -> completely immune!
            bench = synthetic_bench()
            tools = EpisodeTools(
                bench=bench,
                root=ep_root,
                runtime=RUNTIME,
                limits=Limits(),
                deadline=1e12,
                usage=lambda: {"tokens_used": 0, "tokens_left": 10000},
                event=lambda k, b: None,
                harness_modules_dir=harness.root / "modules",
            )
            res = tools.run_module("canonical_tool", {"x": 3})
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["result"], {"source": "host_canonical", "v": 30})

            snap_out = base / "snap_clean"
            snapshot(ep_root / "work" / "submission", snap_out, harness_modules_dir=harness.root / "modules")
            self.assertIn(
                "host_canonical",
                (snap_out / RUNTIME_MODULES_PACKAGE / "canonical_tool" / "impl.py").read_text(encoding="utf-8"),
            )

            # Verify _rmtree_readonly_safe cleans 0o555 dirs cleanly
            ep_root2 = base / "ep2"
            harness.install(ep_root2)
            _rmtree_readonly_safe(ep_root2)
            self.assertFalse(ep_root2.exists())

    @requires_sandbox
    def test_p1_2_multifile_nested_shared_and_audit_modules_parity(self) -> None:
        assert RUNTIME is not None
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hroot = _make_base_harness(base / "h_multi")
            shared_dir = _write_module(
                hroot,
                "shared_pkg",
                scope="shared",
                impl_code=(
                    "from .helper import double\n"
                    "from .sub.util import add_one\n\n"
                    "def run(x=1):\n"
                    "    return int(add_one(double(int(x))))\n"
                ),
                test_code=(
                    "from impl import run as run_top\n"
                    "from .impl import run as run_rel\n"
                    "assert run_top(3) == 7\n"
                    "assert run_rel(4) == 9\n"
                ),
            )
            (shared_dir / "helper.py").write_text("def double(x): return x * 2\n", encoding="utf-8")
            (shared_dir / "sub").mkdir()
            (shared_dir / "sub" / "util.py").write_text("def add_one(x): return x + 1\n", encoding="utf-8")

            audit_dir = _write_module(
                hroot,
                "nested_audit",
                kind="audit_rule",
                scope="audit_rule",
                impl_code=(
                    "from .sub.rules import min_score_floor\n\n"
                    "def run(summary, selection, files):\n"
                    "    if float(summary.get('score', 0.0)) < min_score_floor():\n"
                    "        return ['nested_audit: below floor']\n"
                    "    return []\n"
                ),
                test_code="from impl import run\nassert run({'score': 0.0}, {}, []) == ['nested_audit: below floor']\n",
            )
            (audit_dir / "sub").mkdir()
            (audit_dir / "sub" / "rules.py").write_text("def min_score_floor(): return 0.05\n", encoding="utf-8")

            # 1) AST validation passes
            self.assertEqual(validate_modules(hroot), [])
            # 2) Contract tests pass in sandbox (both `from impl` and `from .impl`!)
            self.assertEqual(run_module_contract_tests(hroot, RUNTIME), [])
            # 3) Predictor runtime harness_modules.invoke() passes with recursive subpackage!
            mat = base / "mat"
            materialize_modules_package(hroot, mat)
            self.assertTrue((mat / "shared_pkg" / "sub" / "util.py").is_file())
            spec_loader = importlib.util.spec_from_file_location(
                "_test_p1_2_hm", mat / "__init__.py", submodule_search_locations=[str(mat)]
            )
            assert spec_loader is not None and spec_loader.loader is not None
            pkg = importlib.util.module_from_spec(spec_loader)
            sys.modules["_test_p1_2_hm"] = pkg
            try:
                spec_loader.loader.exec_module(pkg)
                self.assertEqual(pkg.invoke("shared_pkg", x=3), 7)
            finally:
                for k in list(sys.modules):
                    if k == "_test_p1_2_hm" or k.startswith("_test_p1_2_hm."):
                        sys.modules.pop(k, None)
            # 4) MCP run_sandboxed_module passes with identical result!
            mods = {m.id: m for m in load_modules(hroot)}
            mcp_res = run_sandboxed_module(hroot / "modules", mods["shared_pkg"], RUNTIME, args={"x": 3})
            self.assertTrue(mcp_res["ok"], mcp_res)
            self.assertEqual(mcp_res["result"], 7)
            # 5) run_audit_rule_modules passes with nested relative import!
            warns, errs = run_audit_rule_modules(
                hroot / "modules", RUNTIME, summary={"score": 0.01}, selection={}, files=["predictor.py"]
            )
            self.assertEqual(errs, [])
            self.assertEqual(warns, ["nested_audit: below floor"])

    def test_p2_1_catalog_gates_run_module_on_agent_callable(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Harness with ONLY predictor + audit_rule -> list_modules exposed, run_module NOT exposed
            h_no_agent = _make_base_harness(base / "h_no_agent")
            _write_module(h_no_agent, "pred_mod", scope="predictor")
            _write_module(
                h_no_agent,
                "audit_mod",
                kind="audit_rule",
                scope="audit_rule",
                impl_code="def run(summary, selection, files): return []\n",
                test_code="from impl import run\nassert run({}, {}, []) == []\n",
            )
            ep1 = base / "ep1"
            ep1.mkdir()
            tools1 = EpisodeTools(
                bench=bench,
                root=ep1,
                runtime=RUNTIME,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=1e12,
                usage=lambda: {"tokens_used": 0, "tokens_left": 1000},
                event=lambda k, b: None,
                harness_modules_dir=h_no_agent / "modules",
            )
            names1 = [t.name for t in tools1.catalog()]
            self.assertIn("list_modules", names1)
            self.assertNotIn("run_module", names1)

            # Harness with shared module -> BOTH list_modules and run_module exposed
            h_shared = _make_base_harness(base / "h_shared")
            _write_module(h_shared, "shared_mod", scope="shared")
            ep2 = base / "ep2"
            ep2.mkdir()
            tools2 = EpisodeTools(
                bench=bench,
                root=ep2,
                runtime=RUNTIME,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=1e12,
                usage=lambda: {"tokens_used": 0, "tokens_left": 1000},
                event=lambda k, b: None,
                harness_modules_dir=h_shared / "modules",
            )
            names2 = [t.name for t in tools2.catalog()]
            self.assertIn("list_modules", names2)
            self.assertIn("run_module", names2)

    def test_p2_3_trajectory_fallback_replay_uses_harness_modules_dir(self) -> None:
        import tarfile

        from ecogym.episodes.trajectory import extract_submission, submission_files

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hroot = _make_base_harness(base / "h")
            _write_module(hroot, "rule_x", scope="predictor")
            # Build canonical scored digest as host _final_program does (with host harness_modules_dir)
            work_sub = base / "work_sub"
            shutil.copytree(hroot / "template", work_sub)
            # Simulate agent tampering with work/submission/harness_modules before archive!
            (work_sub / RUNTIME_MODULES_PACKAGE / "rule_x").mkdir(parents=True)
            (work_sub / RUNTIME_MODULES_PACKAGE / "rule_x" / "impl.py").write_text(
                "def run(*a, **k): return 'TAMPERED'\n", encoding="utf-8"
            )
            canon_snap = base / "canon_snap"
            scored_digest = snapshot(work_sub, canon_snap, harness_modules_dir=hroot / "modules")

            # Archive ONLY work/submission/ (no submissions/final-fallback/program/)
            traj_dir = base / "traj"
            traj_dir.mkdir()
            with tarfile.open(traj_dir / "workspace.tar.gz", "w:gz") as arc:
                for p in sorted(work_sub.rglob("*")):
                    if p.is_file():
                        arc.add(p, arcname=f"work/submission/{p.relative_to(work_sub).as_posix()}")

            scored = {"auto": True, "digest": scored_digest}
            # Without harness_modules_dir, tampered work/submission/ mismatches scored_digest
            self.assertEqual(submission_files(traj_dir, scored), {})
            # With harness_modules_dir, fallback replay restores canonical harness_modules and matches digest!
            recovered = submission_files(traj_dir, scored, harness_modules_dir=hroot / "modules")
            self.assertIn("predictor.py", recovered)
            self.assertNotIn(b"TAMPERED", recovered[f"{RUNTIME_MODULES_PACKAGE}/rule_x/impl.py"])

            extracted_dir = base / "replayed"
            extract_submission(traj_dir, scored, extracted_dir, harness_modules_dir=hroot / "modules")
            self.assertTrue((extracted_dir / "predictor.py").is_file())
            self.assertNotIn(
                "TAMPERED",
                (extracted_dir / RUNTIME_MODULES_PACKAGE / "rule_x" / "impl.py").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
