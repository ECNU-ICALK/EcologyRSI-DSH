"""V22 review regression tests for Web UI, ``evolution/process.py``, and ``MANIFEST.in`` (#204 P1 #2, P2 #3-#5)."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from ecogym.evolution.fold import fold
from ecogym.evolution.process import _condensed, evolver_session, summarize
from ecogym.kernel.ledger import Ledger

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_JS = REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
MANIFEST_IN = REPO_ROOT / "MANIFEST.in"


def _write_transcript(traj_dir: Path, prompt_text: str, reply_text: str) -> None:
    traj_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "seq": 1,
        "at": "2026-12-20T12:10:00Z",
        "path": "/v1/chat/completions",
        "status": 200,
        "model": "deepseek-official/deepseek-chat",
        "request": {
            "messages": [{"role": "user", "content": prompt_text}],
        },
        "reply": {
            "message": {"role": "assistant", "content": reply_text},
            "finish_reason": "stop",
        },
    }
    with gzip.open(traj_dir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _run_client_vm(js_body: str, payload: dict[str, Any] | None = None) -> Any:
    """Execute ``client.js`` in an isolated Node VM with lightweight React hooks + fetch stub."""

    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node binary not available")
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[1], "utf8");
const PAYLOAD = JSON.parse(fs.readFileSync(0, "utf8") || "{}");

let hookStates = [];
let hookIdx = 0;
let pendingEffects = [];
const resetHooks = () => { hookStates = []; hookIdx = 0; pendingEffects = []; };
const beginRender = () => { hookIdx = 0; };
const flushEffects = () => {
  const list = pendingEffects.splice(0, pendingEffects.length);
  for (const fn of list) { try { fn(); } catch {} }
};

const React = {
  Fragment: Symbol("Fragment"),
  createElement: (type, props, ...children) => ({ type, props: props || {}, children: children.flat(Infinity) }),
  Component: class { constructor(p) { this.props = p; this.state = {}; } setState() {} },
  useState: (init) => {
    const i = hookIdx++;
    if (!(i in hookStates)) hookStates[i] = typeof init === "function" ? init() : init;
    return [hookStates[i], (val) => { hookStates[i] = typeof val === "function" ? val(hookStates[i]) : val; }];
  },
  useEffect: (fn) => { pendingEffects.push(fn); },
  useRef: (init) => {
    const i = hookIdx++;
    if (!(i in hookStates)) hookStates[i] = { current: init };
    return hookStates[i];
  },
  useMemo: (fn) => fn(),
  useCallback: (fn) => fn,
};

const store = new Map();
const localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};
let fetchImpl = async () => ({
  ok: true, status: 200,
  headers: { get: () => "application/json" },
  json: async () => ({}),
  text: async () => "{}",
});
class FakeEventSource {
  constructor() {}
  addEventListener() {}
  close() {}
}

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
  localStorage, URL, URLSearchParams, EventSource: FakeEventSource,
  fetch: (...args) => fetchImpl(...args),
  console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp,
  Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;

const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { Api, BootstrapCard, EvolverStep, EvolverPage, CheckView, ToolAction, "
    + "resultBrief, EpisodePage, diagnosticsTelemetry, modelToolErrorTelemetry }; "
    + "return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

const expand = (node) => {
  if (node == null || typeof node === "boolean") return null;
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(expand).filter((x) => x !== null);
  if (typeof node.type === "function") {
    if (node.type.prototype && node.type.prototype.render) {
      const inst = new node.type({ ...(node.props || {}), children: node.children });
      return expand(inst.render());
    }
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
const setFetch = (fn) => { fetchImpl = fn; };
const tick = () => new Promise((r) => setTimeout(r, 10));

(async () => {
  const out = await (async () => {
    __BODY__
  })();
  process.stdout.write(JSON.stringify(out ?? {}), () => process.exit(0));
})().catch((err) => {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
});
""".replace("__BODY__", js_body)
    done = subprocess.run(
        [node, "-e", harness, str(CLIENT_JS)],
        input=json.dumps(payload or {}),
        capture_output=True,
        text=True,
        timeout=25,
    )
    if done.returncode != 0:
        raise AssertionError(
            f"Client VM test failed (rc={done.returncode}):\nSTDOUT:\n{done.stdout}\nSTDERR:\n{done.stderr}"
        )
    return json.loads(done.stdout or "{}")


class TestProcessBootstrapIsolationAndNotes(unittest.TestCase):
    """#204 P2 #3: ``_bootstrap_evolver_session`` isolates non-graduated Gen 1 state & per-step notes."""

    def test_non_graduated_in_progress_gen1_never_bleeds_into_bootstrap_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:non_grad_inprog"
            t_b1 = root / "t_b1"
            t_b2 = root / "t_b2"
            _write_transcript(t_b1, "boot 1 prompt", "Boot 1 reply")
            _write_transcript(t_b2, "boot 2 prompt", "Boot 2 reply")

            with Ledger(ledger_path) as ledger:
                ledger.append(
                    run_id,
                    "evolve_started",
                    {
                        "suite": {"id": "cd@1", "digest": "s" * 64, "train": ["t1"], "holdout": []},
                        "seed": {"name": "seed", "digest": "seed_dig"},
                        "config": {"suite": "cd@1", "harness": "seed_dig"},
                    },
                )
                ledger.append(run_id, "bootstrap_step_started", {"step": 1, "max_steps": 3, "incumbent": "seed_dig"})
                ledger.append(run_id, "evolver_note", {"generation": 1, "text": "boot step 1 note"})
                ledger.append(
                    run_id,
                    "evolver_finished",
                    {
                        "generation": 1,
                        "bootstrap_step": 1,
                        "status": "finished",
                        "model": "test-model",
                        "final_text": "boot 1 done",
                        "trajectory": {"dir": str(t_b1)},
                    },
                )
                ledger.append(
                    run_id,
                    "bootstrap_step_finished",
                    {
                        "step": 1,
                        "max_steps": 3,
                        "candidates": [{"name": "a", "label": "b1a", "status": "rejected", "digest": "d_b1a"}],
                        "completed": False,
                        "graduated": False,
                    },
                )
                ledger.append(run_id, "bootstrap_step_started", {"step": 2, "max_steps": 3, "incumbent": "seed_dig"})
                ledger.append(run_id, "evolver_note", {"generation": 1, "text": "boot step 2 note"})
                ledger.append(
                    run_id,
                    "evolver_finished",
                    {
                        "generation": 1,
                        "bootstrap_step": 2,
                        "status": "finished",
                        "model": "test-model",
                        "final_text": "boot 2 done",
                        "trajectory": {"dir": str(t_b2)},
                    },
                )
                ledger.append(
                    run_id,
                    "bootstrap_step_finished",
                    {
                        "step": 2,
                        "max_steps": 3,
                        "candidates": [{"name": "a", "label": "b2a", "status": "rejected", "digest": "d_b2a"}],
                        "completed": True,
                        "graduated": False,
                        "exit_reason": "no_progress",
                    },
                )
                # Normal Gen 1 starts after non-graduated bootstrap, but evolver_finished has NOT arrived yet
                # (so round_["evolver"] is None while round_ already has its own note & candidate).
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed_dig"})
                ledger.append(run_id, "evolver_note", {"generation": 1, "text": "gen 1 in-progress note"})
                ledger.append(
                    run_id,
                    "candidate_proposed",
                    {"generation": 1, "name": "g1_only", "digest": "d_g1_only", "summary": "gen 1 cand"},
                )
                view = fold(ledger.events(run_id))

            self.assertFalse(view.get("bootstrap_graduated"))
            self.assertIsNone(view["rounds"][-1]["evolver"])

            for label, sess in (
                ("stage='bootstrap'", evolver_session(view, 1, stage="bootstrap")),
                ("bootstrap=True", evolver_session(view, 1, bootstrap=True)),
                ("gen='bootstrap'", evolver_session(view, "bootstrap")),
                ("implicit fallback", evolver_session(view, 1)),
            ):
                assert sess is not None, label
                self.assertTrue(sess["bootstrap"], label)
                self.assertEqual(sess["bootstrap_step"], 2, label)
                self.assertEqual([n["text"] for n in sess["notes"]], ["boot step 2 note"], label)
                self.assertEqual([c.get("label") for c in sess["candidates"]], ["b2a"], label)
                self.assertNotIn("g1_only", [c.get("name") for c in sess["candidates"]], label)

            sess1 = evolver_session(view, 1, stage="bootstrap_1")
            assert sess1 is not None
            self.assertEqual(sess1["bootstrap_step"], 1)
            self.assertEqual([n["text"] for n in sess1["notes"]], ["boot step 1 note"])
            self.assertEqual([c.get("label") for c in sess1["candidates"]], ["b1a"])

    def test_graduated_multistep_bootstrap_scopes_notes_per_step_including_empty_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:grad_notes"
            t_b1 = root / "t_b1"
            t_b2 = root / "t_b2"
            t_b3 = root / "t_b3"
            _write_transcript(t_b1, "p1", "r1")
            _write_transcript(t_b2, "p2", "r2")
            _write_transcript(t_b3, "p3", "r3")

            with Ledger(ledger_path) as ledger:
                ledger.append(
                    run_id,
                    "evolve_started",
                    {"seed": {"name": "seed", "digest": "seed_dig"}, "config": {"harness": "seed_dig"}},
                )
                # Step 1 has NO notes (tests that empty per-step notes do NOT fall back to merged round notes).
                ledger.append(run_id, "bootstrap_step_started", {"step": 1, "max_steps": 3, "incumbent": "seed_dig"})
                ledger.append(
                    run_id,
                    "evolver_finished",
                    {"generation": 1, "bootstrap_step": 1, "status": "finished", "final_text": "s1",
                     "trajectory": {"dir": str(t_b1)}},
                )
                ledger.append(
                    run_id,
                    "bootstrap_step_finished",
                    {"step": 1, "max_steps": 3, "candidates": [{"name": "a", "label": "b1a", "digest": "d1"}],
                     "completed": False, "graduated": False},
                )
                # Step 2 has one note
                ledger.append(run_id, "bootstrap_step_started", {"step": 2, "max_steps": 3, "incumbent": "seed_dig"})
                ledger.append(run_id, "evolver_note", {"generation": 1, "text": "only step 2 note"})
                ledger.append(
                    run_id,
                    "evolver_finished",
                    {"generation": 1, "bootstrap_step": 2, "status": "finished", "final_text": "s2",
                     "trajectory": {"dir": str(t_b2)}},
                )
                ledger.append(
                    run_id,
                    "bootstrap_step_finished",
                    {"step": 2, "max_steps": 3, "candidates": [{"name": "a", "label": "b2a", "digest": "d2"}],
                     "completed": False, "graduated": False},
                )
                # Step 3 has its own note and graduates
                ledger.append(run_id, "bootstrap_step_started", {"step": 3, "max_steps": 3, "incumbent": "seed_dig"})
                ledger.append(run_id, "evolver_note", {"generation": 1, "text": "only step 3 note"})
                ledger.append(
                    run_id,
                    "evolver_finished",
                    {"generation": 1, "bootstrap_step": 3, "status": "finished", "final_text": "s3",
                     "trajectory": {"dir": str(t_b3)}},
                )
                ledger.append(
                    run_id,
                    "bootstrap_step_finished",
                    {"step": 3, "max_steps": 3, "candidates": [{"name": "a", "label": "b3a", "digest": "d3"}],
                     "completed": True, "graduated": True},
                )
                ledger.append(
                    run_id,
                    "round_started",
                    {"generation": 1, "incumbent": "seed_dig", "bootstrap_graduation": True},
                )
                ledger.append(
                    run_id,
                    "candidate_proposed",
                    {"generation": 1, "name": "a", "digest": "d3", "summary": "graduated final"},
                )
                ledger.append(run_id, "round_finished", {"generation": 1, "incumbent": "d3", "outcome": "adopted"})
                view = fold(ledger.events(run_id))

            # Fold merged steps 2 & 3 into round["notes"]
            self.assertEqual([n["text"] for n in view["rounds"][-1]["notes"]], ["only step 2 note", "only step 3 note"])

            # Requesting explicit steps must isolate each step's own notes (no cross-step bleed).
            s1 = evolver_session(view, 1, stage="bootstrap_1")
            s2 = evolver_session(view, 1, stage="bootstrap_2")
            s3 = evolver_session(view, 1, stage="bootstrap_3")
            s_all = evolver_session(view, 1)
            assert s1 is not None and s2 is not None and s3 is not None and s_all is not None

            self.assertEqual(s1["notes"], [])
            self.assertEqual([n["text"] for n in s2["notes"]], ["only step 2 note"])
            self.assertEqual([n["text"] for n in s3["notes"]], ["only step 3 note"])
            self.assertEqual([n["text"] for n in s_all["notes"]], ["only step 2 note", "only step 3 note"])
            self.assertEqual([c["name"] for c in s_all["candidates"]], ["a"])

    def test_boot_round_gated_by_plan_flag_and_view_bootstrap_graduated(self) -> None:
        base_step = {
            "step": 1,
            "evolver": {"generation": 1, "bootstrap_step": 1, "status": "finished", "final_text": "boot ok"},
            "candidates": [{"name": "a", "label": "b1a", "digest": "d_step"}],
            "notes": [{"kind": "finding", "text": "step note"}],
        }
        view_plan_flag = {
            "run_id": "evo:plan_flag",
            "bootstrap_graduated": False,
            "bootstrap_steps": [base_step],
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "seed",
                    "evolver": None,
                    "plan": {"bootstrap_graduation": True},
                    "candidates": [{"name": "a", "status": "proposed", "digest": "d_round", "summary": "plan grad"}],
                    "notes": [{"kind": "finding", "text": "round grad note"}],
                }
            ],
        }
        sess_plan = evolver_session(view_plan_flag, 1)
        assert sess_plan is not None
        self.assertEqual(sess_plan["candidates"][0]["digest"], "d_round")
        self.assertEqual([n["text"] for n in sess_plan["notes"]], ["round grad note"])

        view_grad_flag = {
            "run_id": "evo:view_grad",
            "bootstrap_graduated": True,
            "bootstrap_steps": [base_step],
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "seed",
                    "evolver": None,
                    "candidates": [{"name": "a", "status": "proposed", "digest": "d_round", "summary": "view grad"}],
                    "notes": [{"kind": "finding", "text": "view grad note"}],
                }
            ],
        }
        sess_grad = evolver_session(view_grad_flag, 1)
        assert sess_grad is not None
        self.assertEqual(sess_grad["candidates"][0]["digest"], "d_round")
        self.assertEqual([n["text"] for n in sess_grad["notes"]], ["view grad note"])


class TestProcessCondensedTelemetry(unittest.TestCase):
    """#204 P2 #4: ``process.py:_condensed`` preserves compact ``diagnostics`` & ``model_tool_error*``."""

    def test_condensed_check_candidate_preserves_diagnostics_and_model_tool_errors(self) -> None:
        raw = {
            "name": "a",
            "ok": True,
            "status": "proposed",
            "digest": "abc123",
            "summary": "cand a",
            "base": None,
            "problems": [],
            "warnings": ["w1"],
            "changes": [{"path": "template/predictor.py", "status": "modified", "added": 10, "removed": 2}],
            "smoke": {
                "status": "ok",
                "score": 0.25,
                "incumbent_score": 0.20,
                "coverage": 1.0,
                "tasks": {"mc.b1@2": {"status": "ok", "score": 0.25, "incumbent_score": 0.20}},
                "diagnostics": {
                    "tasks": 2,
                    "passed": False,
                    "max_violation_rate": 0.195,
                    "nonzero_tasks": {"mc.b1@2": 0.195},
                    "by_check": {
                        "pre_clip_zero_inoculation": {
                            "violations": 78,
                            "total": 400,
                            "violation_rate": 0.195,
                            "tasks": ["mc.b1@2"],
                        },
                        "pre_clip_bounds": {
                            "violations": 0,
                            "total": 1000,
                            "violation_rate": 0.0,
                            "tasks": [],
                        },
                    },
                    "error_tasks": {"gh.cuc@1": "missing"},
                },
                "model_tool_error_count": 3,
                "model_tool_errors": ["ValueError: bad shape", "RuntimeError: cuda OOM"],
                "last_model_tool_error": "RuntimeError: cuda OOM",
                "diagnostic_warning": "⚠ 违例率超限",
            },
        }
        condensed = _condensed("check_candidate", raw, "")
        smoke = condensed["smoke"]
        assert isinstance(smoke, dict)
        self.assertEqual(smoke["diagnostics"]["passed"], False)
        self.assertAlmostEqual(smoke["diagnostics"]["max_violation_rate"], 0.195)
        self.assertNotIn("nonzero_tasks", smoke["diagnostics"])
        self.assertEqual(
            smoke["diagnostics"]["by_check"]["pre_clip_zero_inoculation"],
            {"violations": 78, "total": 400, "violation_rate": 0.195, "tasks": ["mc.b1@2"]},
        )
        self.assertEqual(smoke["diagnostics"]["error_tasks"], {"gh.cuc@1": "missing"})
        self.assertEqual(smoke["model_tool_error_count"], 3)
        self.assertEqual(smoke["model_tool_errors"], ["ValueError: bad shape", "RuntimeError: cuda OOM"])
        self.assertEqual(smoke["last_model_tool_error"], "RuntimeError: cuda OOM")
        self.assertEqual(smoke["diagnostic_warning"], "⚠ 违例率超限")

        # Clean smoke with zero model_tool_error_count stays clean without error keys
        clean = _condensed(
            "check_candidate",
            {"name": "b", "ok": True, "status": "proposed", "smoke": {"status": "ok", "score": 0.3,
                                                                      "model_tool_error_count": 0}},
            "",
        )
        self.assertNotIn("model_tool_error_count", clean["smoke"])
        self.assertNotIn("model_tool_errors", clean["smoke"])

    def test_condensed_screen_templates_and_summarize_preserve_telemetry(self) -> None:
        raw_screen = {
            "incumbent_mean": 0.15,
            "left": 8,
            "seconds": 42.5,
            "variants": [
                {
                    "name": "v_noisy",
                    "status": "ok",
                    "mean": 0.22,
                    "gain": 0.07,
                    "better": 3,
                    "worse": 0,
                    "worst": 0.01,
                    "diagnostics": {
                        "tasks": 3,
                        "passed": False,
                        "max_violation_rate": 0.125,
                        "nonzero_tasks": {"mc.b1@2": 0.125},
                        "by_check": {
                            "pre_clip_zero_inoculation": {
                                "violations": 25,
                                "total": 200,
                                "violation_rate": 0.125,
                                "tasks": ["mc.b1@2"],
                            }
                        },
                        "error_tasks": {"bio.t@1": "error"},
                    },
                    "diagnostic_warning": "⚠ pre_clip_zero_inoculation=12.5%",
                    "model_tool_error_count": 2,
                    "model_tool_errors": ["KeyError: missing col"],
                    "last_model_tool_error": "KeyError: missing col",
                },
                {
                    "name": "v_clean",
                    "status": "ok",
                    "mean": 0.19,
                    "gain": 0.04,
                    "better": 2,
                    "worse": 1,
                    "worst": -0.01,
                    "model_tool_error_count": 0,
                },
            ],
        }
        condensed = _condensed("screen_templates", raw_screen, "")
        v1, v2 = condensed["variants"]
        self.assertEqual(v1["name"], "v_noisy")
        self.assertEqual(v1["diagnostics"]["passed"], False)
        self.assertAlmostEqual(v1["diagnostics"]["max_violation_rate"], 0.125)
        self.assertIn("pre_clip_zero_inoculation", v1["diagnostics"]["by_check"])
        self.assertEqual(v1["diagnostics"]["error_tasks"], {"bio.t@1": "error"})
        self.assertEqual(v1["diagnostic_warning"], "⚠ pre_clip_zero_inoculation=12.5%")
        self.assertEqual(v1["model_tool_error_count"], 2)
        self.assertEqual(v1["model_tool_errors"], ["KeyError: missing col"])
        self.assertEqual(v1["last_model_tool_error"], "KeyError: missing col")
        self.assertNotIn("model_tool_error_count", v2)
        self.assertNotIn("diagnostics", v2)

        threads = [
            {
                "label": "main",
                "steps": [
                    {
                        "kind": "call",
                        "id": "c1",
                        "step": 1,
                        "name": "mcp__ecogym__screen_templates",
                        "arguments": {"variants": ["v_noisy", "v_clean"]},
                    },
                    {"kind": "result", "id": "c1", "step": 1, "data": raw_screen, "text": ""},
                ],
            }
        ]
        summary = summarize(threads)
        self.assertEqual(len(summary["timeline"]), 1)
        tl_v1 = summary["timeline"][0]["result"]["variants"][0]
        self.assertIn("pre_clip_zero_inoculation", tl_v1["diagnostics"]["by_check"])
        self.assertEqual(tl_v1["model_tool_error_count"], 2)


class TestManifestCoverage(unittest.TestCase):
    """#204 P2 #5: ``MANIFEST.in`` includes top-level ``tests/test_*.py`` files in ``sdist``."""

    def test_manifest_uses_recursive_include_tests(self) -> None:
        lines = [line.strip() for line in MANIFEST_IN.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertIn("recursive-include tests *.py *.json", lines)
        self.assertNotIn("include tests/__init__.py", lines)
        self.assertNotIn("recursive-include tests/ecogym *.py *.json", lines)
        # Verify top-level V22 tests and nested tests exist under tests/
        self.assertTrue((REPO_ROOT / "tests" / "test_sequence_predict_artifact.py").is_file())
        self.assertTrue((REPO_ROOT / "tests" / "test_v22_diag_retry_api.py").is_file())
        self.assertTrue((REPO_ROOT / "tests" / "test_v22_review_web_process.py").is_file())
        self.assertTrue(any((REPO_ROOT / "tests" / "ecogym").glob("*.py")))


class TestClientJsBootstrapAndTelemetry(unittest.TestCase):
    """#204 P1 #2 & P2 #4: ``client.js`` syntax, bootstrap navigation, NaN safety, and telemetry rendering."""

    def test_client_js_node_syntax_check(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node binary not available")
        proc = subprocess.run([node, "--check", str(CLIENT_JS)], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=f"node --check failed:\n{proc.stderr}")

    def test_bootstrap_card_links_and_non_clickable_fallback(self) -> None:
        out = _run_client_vm(
            r"""
            const navCalls = [];
            const go = (target) => navCalls.push(target);
            const view = {
              run_id: "evo:bootcard",
              bootstrap_completed: true,
              bootstrap_graduated: false,
              bootstrap_exit_reason: "no_progress",
              bootstrap_steps: [
                {
                  step: 1, max_steps: 3, finished: true, graduated: false,
                  best_score: 0.12, step_gain: 0.12, candidates: [{ name: "a" }], frontier: [],
                  evolver: { generation: 1, seconds: 40, trajectory: { dir: "/tmp/boot1" } },
                },
                {
                  step: 2, max_steps: 3, finished: true, graduated: false,
                  best_score: 0.12, step_gain: 0.0, candidates: [], frontier: [],
                  evolver: { generation: 1, seconds: 35 },
                },
              ],
            };
            resetHooks();
            beginRender();
            const tree = expand(exp.BootstrapCard({ view, go }));
            const links = findAll(tree, (n) => n.type === "a");
            assert.strictEqual(links.length, 1, "only step with trajectory.dir should be clickable");
            assert(renderText(links[0]).includes("Step 1/3"), renderText(links[0]));
            links[0].props.onClick({ preventDefault: () => {} });
            assert.strictEqual(navCalls.length, 1);
            assert.strictEqual(navCalls[0].page, "evolver");
            assert.strictEqual(navCalls[0].id, "evo:bootcard|1|bootstrap_1");
            assert.strictEqual(navCalls[0].back.id, "evo:bootcard");

            // Calling BootstrapCard without `go` remains safe (backward compatible).
            resetHooks();
            beginRender();
            const noGoTree = expand(exp.BootstrapCard({ view }));
            assert.strictEqual(findAll(noGoTree, (n) => n.type === "a").length, 0);
            assert(renderText(noGoTree).includes("Step 1/3") && renderText(noGoTree).includes("Step 2/3"));
            return { ok: true, id: navCalls[0].id };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["id"], "evo:bootcard|1|bootstrap_1")

    def test_evolver_step_emits_bootstrap_prefix_and_keeps_non_graduated_bootstrap_accessible(self) -> None:
        out = _run_client_vm(
            r"""
            const fetchedUrls = [];
            setFetch(async (url) => {
              fetchedUrls.push(String(url));
              return {
                ok: true, status: 200,
                headers: { get: () => "application/json" },
                json: async () => ({ recorded: true, reads: [], turns: 4 }),
                text: async () => JSON.stringify({ recorded: true, reads: [], turns: 4 }),
              };
            });
            const navCalls = [];
            const go = (target) => navCalls.push(target);
            const bootSteps = [
              {
                step: 1, max_steps: 3, best_score: 0.08, step_gain: 0.08, graduated: false,
                notes: [{ kind: "finding", text: "boot1-only-note" }],
                evolver: { generation: 1, bootstrap_step: 1, status: "finished", seconds: 30,
                           trajectory: { dir: "/tmp/b1" }, final_text: "boot 1 summary" },
              },
              {
                step: 2, max_steps: 3, best_score: 0.15, step_gain: 0.07, graduated: false,
                notes: [{ kind: "finding", text: "boot2-only-note" }],
                evolver: { generation: 1, bootstrap_step: 2, status: "finished", seconds: 45,
                           trajectory: { dir: "/tmp/b2" }, final_text: "boot 2 summary" },
              },
            ];

            // 1) Non-graduated Gen 1 with its own round.evolver still exposes clickable bootstrap chips!
            const nonGradView = { run_id: "evo:ng1", active: false, bootstrap_steps: bootSteps };
            const nonGradRound = {
              generation: 1, finished: true,
              evolver: { status: "finished", seconds: 60, final_text: "normal gen1 summary",
                         trajectory: { dir: "/tmp/g1" } },
              notes: [{ kind: "finding", text: "gen1-note" }],
            };
            resetHooks();
            beginRender();
            const ngTree = expand(exp.EvolverStep({ view: nonGradView, round: nonGradRound, go, back: null }));
            const ngText = renderText(ngTree);
            assert(ngText.includes("normal gen1 summary"), ngText);
            assert(ngText.includes("前序模板引导"), ngText);
            const bootBtns = findAll(ngTree, (n) => n.type === "button" && renderText(n).includes("引导第"));
            assert.strictEqual(bootBtns.length, 2, `expected 2 bootstrap buttons, got ${bootBtns.length}`);
            bootBtns[0].props.onClick();
            bootBtns[1].props.onClick();
            assert.strictEqual(navCalls[0].id, "evo:ng1|1|bootstrap_1");
            assert.strictEqual(navCalls[1].id, "evo:ng1|1|bootstrap_2");

            // 2) Non-graduated Gen 1 still in progress (round.evolver === null):
            //    no false graduation text, chips still accessible!
            const inProgRound = { generation: 1, finished: false, evolver: null, notes: [] };
            resetHooks();
            beginRender();
            const ipTree = expand(exp.EvolverStep({
              view: { ...nonGradView, active: true }, round: inProgRound, go, back: null,
            }));
            const ipText = renderText(ipTree);
            assert(!ipText.includes("本代由模板引导直接晋级"), `must not falsely show graduation: ${ipText}`);
            assert(ipText.includes("评审智能体正在阅读证据"), ipText);
            const ipBtns = findAll(ipTree, (n) => n.type === "button" && renderText(n).includes("引导第"));
            assert.strictEqual(ipBtns.length, 2);
            ipBtns[1].props.onClick();
            assert.strictEqual(navCalls[2].id, "evo:ng1|1|bootstrap_2");

            // 3) Graduated Gen 1: fetches ?stage=bootstrap_2 and emits bootstrap_2 (never bare 2)
            const gradRound = {
              generation: 1, finished: true, evolver: null, bootstrap_graduation: true,
              bootstrap_steps: bootSteps,
              notes: [{ kind: "finding", text: "boot1-only-note" }, { kind: "finding", text: "boot2-only-note" }],
            };
            resetHooks();
            beginRender();
            const gTree = expand(exp.EvolverStep({
              view: { run_id: "evo:g1", active: false }, round: gradRound, go, back: null,
            }));
            flushEffects();
            await tick();
            const gText = renderText(gTree);
            assert(
              gText.includes("boot2-only-note") && !gText.includes("boot1-only-note"),
              `expected step-scoped notes: ${gText}`,
            );
            const gLinks = findAll(gTree, (n) => n.type === "a");
            assert.strictEqual(gLinks.length, 1);
            gLinks[0].props.onClick({ preventDefault: () => {} });
            assert.strictEqual(navCalls[3].id, "evo:g1|1|bootstrap_2");
            assert(
              fetchedUrls.some((u) => u.includes("stage=bootstrap_2")),
              `expected stage=bootstrap_2 fetch, got ${fetchedUrls}`,
            );

            // 4) Gen 2 does NOT display Gen 1's bootstrap steps
            resetHooks();
            beginRender();
            const g2Tree = expand(exp.EvolverStep({
              view: nonGradView,
              round: { generation: 2, finished: true, evolver: { status: "finished", seconds: 20, final_text: "g2" } },
              go,
              back: null,
            }));
            assert(!renderText(g2Tree).includes("前序模板引导"));
            return { ok: true, navIds: navCalls.map((c) => c.id), fetchedUrls };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(
            out["navIds"],
            [
                "evo:ng1|1|bootstrap_1",
                "evo:ng1|1|bootstrap_2",
                "evo:ng1|1|bootstrap_2",
                "evo:g1|1|bootstrap_2",
            ],
        )

    def test_evolver_page_bootstrap_tokens_no_nan_and_prefixed_chips(self) -> None:
        out = _run_client_vm(
            r"""
            const mockSession = (stepNum) => ({
              run_id: "evo:epb",
              generation: 1,
              incumbent: "abcdef123456",
              started_at: "2026-12-20T12:00:00Z",
              bootstrap: true,
              bootstrap_step: stepNum,
              bootstrap_steps: [
                { step: 1, max_steps: 3, best_score: 0.11 },
                { step: 2, max_steps: 3, best_score: 0.24 },
              ],
              session: { status: "finished", model: "deepseek-chat", seconds: 50, tokens: 10000, llm_calls: 5 },
              final_text: `Step ${stepNum} summary`,
              notes: [], candidates: [], reads: [], timeline: [], threads: [], turns: 5, recorded: true,
            });

            // 1) id = "evo:epb|1|bootstrap_2": no NaN, Step 2 chip active, Step 1 click emits bootstrap_1
            let respData = mockSession(2);
            setFetch(async () => ({
              ok: true, status: 200,
              headers: { get: () => "application/json" },
              json: async () => respData,
              text: async () => JSON.stringify(respData),
            }));
            const navs = [];
            const go = (target) => navs.push(target);

            resetHooks();
            beginRender();
            exp.EvolverPage({ id: "evo:epb|1|bootstrap_2", go, catalog: {}, back: null });
            flushEffects();
            await tick();
            beginRender();
            const tree2 = expand(exp.EvolverPage({ id: "evo:epb|1|bootstrap_2", go, catalog: {}, back: null }));
            const txt2 = renderText(tree2);
            assert(!txt2.includes("NaN"), `Unexpected NaN: ${txt2}`);
            assert(txt2.includes("模板引导第 2 步"), `Missing step 2 label: ${txt2}`);
            const isChip = (n) => n.type === "button" && String(n.props.className || "").includes("eg-chip");
            const isBack = (n) => n.type === "button" && String(n.props.className || "").includes("eg-back");
            const chips = findAll(tree2, isChip);
            assert.strictEqual(chips.length, 2);
            assert(!String(chips[0].props.className).includes("eg-chip-active"));
            assert(String(chips[1].props.className).includes("eg-chip-active"));
            chips[0].props.onClick();
            assert.strictEqual(navs[0].page, "evolver");
            assert.strictEqual(navs[0].id, "evo:epb|1|bootstrap_1");

            // 2) id = "evo:epb|b1" (loading & loaded): no NaN in back target/label, chip 2 emits numeric gen "1"
            respData = mockSession(1);
            resetHooks();
            beginRender();
            const loadingTree = expand(exp.EvolverPage({ id: "evo:epb|b1", go, catalog: {}, back: null }));
            const loadingTxt = renderText(loadingTree);
            assert(!loadingTxt.includes("NaN") && !loadingTxt.includes("第 b1 代"), loadingTxt);
            const loadingBackBtn = findAll(loadingTree, isBack)[0];
            loadingBackBtn.props.onClick();
            assert.strictEqual(navs[1].page, "evolution");
            assert.strictEqual(navs[1].id, "evo:epb");
            assert(!navs[1].focus || !Number.isNaN(navs[1].focus.generation), JSON.stringify(navs[1]));

            flushEffects();
            await tick();
            beginRender();
            const loadedB1 = expand(exp.EvolverPage({ id: "evo:epb|b1", go, catalog: {}, back: null }));
            const b1Txt = renderText(loadedB1);
            assert(!b1Txt.includes("NaN") && b1Txt.includes("← 返回运行的第 1 代"), b1Txt);
            const loadedBackBtn = findAll(loadedB1, isBack)[0];
            loadedBackBtn.props.onClick();
            assert.strictEqual(navs[2].focus.generation, 1);
            const b1Chips = findAll(loadedB1, isChip);
            b1Chips[1].props.onClick();
            assert.strictEqual(navs[3].id, "evo:epb|1|bootstrap_2", `must normalize gen to 1, got ${navs[3].id}`);

            // 3) id = "evo:epb|bootstrap" loading state never shows "第 bootstrap 代" or NaN
            resetHooks();
            beginRender();
            const loadingBoot = expand(exp.EvolverPage({ id: "evo:epb|bootstrap", go, catalog: {}, back: null }));
            const lbTxt = renderText(loadingBoot);
            assert(!lbTxt.includes("NaN") && !lbTxt.includes("第 bootstrap 代"), lbTxt);
            return { ok: true, navIds: [navs[0].id, navs[3].id] };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["navIds"], ["evo:epb|1|bootstrap_1", "evo:epb|1|bootstrap_2"])

    def test_telemetry_rendering_in_check_view_tool_action_result_brief_and_episode_page(self) -> None:
        out = _run_client_vm(
            r"""
            const catalog = {
              tasks: [
                { id: "mc.b1@2", title: "Microcosm B1", targets: ["log_sp1"], horizons: [1] },
                { id: "gh.cuc@1", title: "Greenhouse Cuc", targets: ["air_temp"], horizons: [1] },
              ],
            };

            // 1) CheckView renders by_check violations, error_tasks, and silent RPC errors even when status === "ok"
            const candWithIssues = {
              name: "a",
              status: "proposed",
              problems: [],
              warnings: [],
              smoke: {
                status: "ok",
                score: 0.25,
                incumbent_score: 0.20,
                coverage: 1.0,
                tasks: {
                  "mc.b1@2": {
                    status: "ok", score: 0.25, incumbent_score: 0.20,
                    diagnostics: {
                      passed: false, violation_rate: 0.195,
                      by_check: { pre_clip_zero_inoculation: { violations: 78, total: 400, violation_rate: 0.195 } },
                    },
                    model_tool_error_count: 2,
                    model_tool_errors: ["ValueError: bad future shape"],
                  },
                },
                diagnostics: {
                  passed: false,
                  max_violation_rate: 0.195,
                  by_check: {
                    pre_clip_zero_inoculation: {
                      violations: 78, total: 400, violation_rate: 0.195, tasks: ["mc.b1@2"],
                    },
                    pre_clip_bounds: { violations: 0, total: 1000, violation_rate: 0.0, tasks: [] },
                  },
                  error_tasks: { "gh.cuc@1": "missing" },
                },
                model_tool_error_count: 2,
                model_tool_errors: ["ValueError: bad future shape"],
              },
            };
            resetHooks();
            beginRender();
            const checkTxt = renderText(expand(exp.CheckView({ candidate: candWithIssues, catalog })));
            assert(checkTxt.includes("诊断违例 19.5%"), checkTxt);
            assert(checkTxt.includes("pre_clip_zero_inoculation 19.5% (78/400)"), checkTxt);
            assert(
              !checkTxt.includes("pre_clip_bounds"),
              `zero-violation check should not clutter warning: ${checkTxt}`,
            );
            assert(checkTxt.includes("missing"), checkTxt);
            assert(checkTxt.includes("模型工具 RPC 错误 ×2"), checkTxt);
            assert(checkTxt.includes("ValueError: bad future shape"), checkTxt);

            // Clean candidate CheckView has zero diagnostic/RPC warning badges
            resetHooks();
            beginRender();
            const cleanCheckTxt = renderText(expand(exp.CheckView({
              candidate: { name: "b", status: "proposed", smoke: { status: "ok", score: 0.3, coverage: 1.0 } },
              catalog,
            })));
            assert(!cleanCheckTxt.includes("RPC 错误") && !cleanCheckTxt.includes("诊断违例"), cleanCheckTxt);

            // 2) ToolAction & resultBrief for check_candidate and screen_templates
            const checkResult = {
              name: "a", ok: true, status: "proposed",
              smoke: candWithIssues.smoke,
              problems: [], warnings: [], changes: [],
            };
            const checkBrief = exp.resultBrief("check_candidate", checkResult);
            assert(checkBrief.includes("诊断违例 19.5%") && checkBrief.includes("RPC错误×2"), checkBrief);
            const checkActTxt = renderText(expand(exp.ToolAction({
              item: { tool: "check_candidate", arguments: { name: "a" }, result: checkResult },
              catalog,
            })));
            assert(checkActTxt.includes("pre_clip_zero_inoculation 19.5% (78/400)"), checkActTxt);
            assert(
              checkActTxt.includes("RPC 错误 ×2") && checkActTxt.includes("ValueError: bad future shape"),
              checkActTxt,
            );

            const screenResult = {
              incumbent_mean: 0.15, seconds: 25,
              variants: [
                {
                  name: "v1", status: "ok", mean: 0.22, gain: 0.07, better: 2, worse: 0,
                  diagnostics: {
                    passed: false, max_violation_rate: 0.125,
                    by_check: { pre_clip_zero_inoculation: { violations: 25, total: 200, violation_rate: 0.125 } },
                  },
                  model_tool_error_count: 3,
                  model_tool_errors: ["RuntimeError: worker timeout"],
                },
              ],
            };
            const screenBrief = exp.resultBrief("screen_templates", screenResult);
            assert(screenBrief.includes("诊断违例 1 个") && screenBrief.includes("RPC错误 1 个"), screenBrief);
            const screenActTxt = renderText(expand(exp.ToolAction({
              item: { tool: "screen_templates", arguments: { variants: ["v1"] }, result: screenResult },
              catalog,
            })));
            assert(
              screenActTxt.includes("诊断违例 1 个变体") && screenActTxt.includes("RPC 错误 1 个变体"),
              screenActTxt,
            );
            assert(screenActTxt.includes("pre_clip_zero_inoculation 12.5% (25/200)"), screenActTxt);
            assert(screenActTxt.includes("RuntimeError: worker timeout"), screenActTxt);

            // 3) EpisodePage renders scored RPC errors, scored diagnostics.by_check, and local timeline RPC errors
            const epPayload = {
              episode: "ep:diag_rpc", task_id: "mc.b1@2", status: "finished", model: "deepseek-chat",
              started_at: "2026-12-20T12:00:00Z", minutes: 20,
              harness: { digest: "abcdef123456", name: "cand" },
              scored: {
                status: "ok", score: 0.21, interval: [0.18, 0.24], origins: 50, n: 1, cells: [],
                model_tool_error_count: 4,
                model_tool_errors: ["ValueError: artifact schema mismatch"],
                diagnostics: {
                  passed: false, violation_rate: 0.08,
                  by_check: { pre_clip_zero_inoculation: { violations: 16, total: 200, violation_rate: 0.08 } },
                },
              },
              finished: { status: "finished", seconds: 300, tokens: 5000, llm_calls: 5 },
              evaluations: [
                {
                  at: "2026-12-20T12:03:00Z",
                  local: {
                    status: "ok", score: 0.22,
                    model_tool_error_count: 1,
                    last_model_tool_error: "KeyError: future_col",
                  },
                },
              ],
              submissions: [], notes: [], questions: [],
            };
            setFetch(async () => ({
              ok: true, status: 200,
              headers: { get: () => "application/json" },
              json: async () => epPayload,
              text: async () => JSON.stringify(epPayload),
            }));
            resetHooks();
            beginRender();
            exp.EpisodePage({ id: "ep:diag_rpc", go: () => {}, catalog });
            flushEffects();
            await tick();
            beginRender();
            const epTxt = renderText(expand(exp.EpisodePage({ id: "ep:diag_rpc", go: () => {}, catalog })));
            assert(epTxt.includes("RPC 错误 ×4"), epTxt);
            assert(epTxt.includes("隐藏期模型工具 RPC 错误（4 次）"), epTxt);
            assert(epTxt.includes("ValueError: artifact schema mismatch"), epTxt);
            assert(epTxt.includes("pre_clip_zero_inoculation 8.0% (16/200)"), epTxt);
            assert(epTxt.includes("KeyError: future_col"), epTxt);
            return { ok: true };
            """
        )
        self.assertTrue(out["ok"])


if __name__ == "__main__":
    unittest.main()
