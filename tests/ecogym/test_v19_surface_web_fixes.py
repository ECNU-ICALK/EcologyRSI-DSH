"""V19 surface/web/CLI regression tests for all 13 non-Colab fixes from audit #87."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ecogym.cli import main as cli_main
from ecogym.evolution.fold import fold
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service
from ecogym.web import configure_remote, plugin_dir, status

ROOT = Path(__file__).resolve().parents[2]
INDEX_JS = plugin_dir() / "lib" / "index.js"
CLIENT_JS = plugin_dir() / "lib" / "client.js"


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        code = cli_main(list(argv))
    return code, out_buf.getvalue(), err_buf.getvalue()


def _run_node_module(script: str, *, timeout: float = 20.0) -> str:
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node not installed")
    done = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if done.returncode != 0:
        raise AssertionError(
            f"Node script failed (rc={done.returncode}):\nSTDOUT:\n{done.stdout}\nSTDERR:\n{done.stderr}"
        )
    return done.stdout


def _run_client_vm(js_body: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a Node VM harness against client.js with stateful React hooks + useEffect runner."""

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

let hookStates = [];
let hookRefs = [];
let hookEffects = [];
let pendingEffects = [];
let stateIdx = 0;
let refIdx = 0;
let effectIdx = 0;
let onStateChange = null;

const resetHooks = () => {
  for (const eff of hookEffects) {
    if (eff && typeof eff.cleanup === "function") eff.cleanup();
  }
  hookStates = [];
  hookRefs = [];
  hookEffects = [];
  pendingEffects = [];
  stateIdx = 0;
  refIdx = 0;
  effectIdx = 0;
};
const beginRender = () => {
  stateIdx = 0;
  refIdx = 0;
  effectIdx = 0;
  pendingEffects = [];
};
const flushEffects = () => {
  const queue = pendingEffects.slice();
  pendingEffects = [];
  for (const item of queue) {
    if (typeof item.prevCleanup === "function") item.prevCleanup();
    const cleanup = item.fn();
    hookEffects[item.idx] = { deps: item.deps, cleanup: typeof cleanup === "function" ? cleanup : null };
  }
};
const depsChanged = (prev, next) => {
  if (!prev || !next) return true;
  if (prev.length !== next.length) return true;
  for (let i = 0; i < prev.length; i += 1) {
    if (!Object.is(prev[i], next[i])) return true;
  }
  return false;
};

const React = {
  Fragment: Symbol("Fragment"),
  Component: class {
    constructor(props) { this.props = props || {}; this.state = {}; }
    setState(v) { this.state = { ...this.state, ...(typeof v === "function" ? v(this.state) : v) }; }
  },
  createElement: (type, props, ...children) => ({
    type,
    props: props || {},
    children: children.flat(Infinity),
  }),
  useState: (init) => {
    const idx = stateIdx++;
    if (!(idx in hookStates)) hookStates[idx] = typeof init === "function" ? init() : init;
    return [
      hookStates[idx],
      (v) => {
        const next = typeof v === "function" ? v(hookStates[idx]) : v;
        if (!Object.is(next, hookStates[idx])) {
          hookStates[idx] = next;
          if (onStateChange) onStateChange();
        }
      },
    ];
  },
  useEffect: (fn, deps) => {
    const idx = effectIdx++;
    const prev = hookEffects[idx];
    if (!prev || depsChanged(prev.deps, deps)) {
      pendingEffects.push({ idx, fn, deps, prevCleanup: prev?.cleanup || null });
    }
  },
  useMemo: (fn) => fn(),
  useRef: (v) => {
    const idx = refIdx++;
    if (!(idx in hookRefs)) hookRefs[idx] = { current: v };
    return hookRefs[idx];
  },
  useCallback: (fn) => fn,
};

let fetchImpl = async () => ({
  ok: true,
  status: 200,
  headers: { get: () => "application/json" },
  json: async () => ({}),
  text: async () => "{}",
});

const eventSources = [];
class FakeEventSource {
  constructor(url) {
    this.url = url;
    this.listeners = new Map();
    this.closed = false;
    eventSources.push(this);
  }
  addEventListener(name, fn) {
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(fn);
  }
  emit(name, data) {
    const list = this.listeners.get(name) || [];
    for (const fn of list) fn({ data: typeof data === "string" ? data : JSON.stringify(data) });
  }
  close() { this.closed = true; }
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
  "exports.__test = { Api, toRoundEntry, liveRoundSummary, Scoreboard, EvolverStep, EvolverPage, "
    + "TaskEvolutionMatrix, useResource, useCatalog, useModelCheck, modelChecks, invalidateBackendCaches, "
    + "EcogymPanel, getCatalogCache: () => catalogCache, setCatalogCache: (v) => { catalogCache = v; } }; "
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
const tickMicro = () => new Promise((r) => setTimeout(r, 0));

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


class V19ServiceFixesTests(unittest.TestCase):
    """Regression tests for service.py fixes (#4, #5, #6)."""

    def test_episode_syncs_read_model_before_orphaned_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            past = (datetime.now(UTC) - timedelta(seconds=120)).isoformat()
            now_iso = datetime.now(UTC).isoformat()
            run_id = "evo:ext001"
            ep_id = "ep:extep001"
            with Ledger(ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "suite": {"id": "demo@1", "train": ["t1"], "holdout": []},
                    "seed": {"name": "seed", "digest": "a" * 64},
                    "config": {"suite": "demo@1"},
                    "owner": {"pid": os.getpid(), "host": "other-host"},
                    "started_at": past,
                })
                ledger.append(run_id, "heartbeat", {"at": now_iso})
                ledger.append(ep_id, "episode_started", {
                    "task_id": "t1",
                    "harness": {"name": "seed", "digest": "a" * 64},
                    "model": "deepseek-official/deepseek-chat",
                    "context": {"evolution": run_id, "generation": 0, "role": "incumbent"},
                })
                # Force episode_started timestamp before Service.started
                with sqlite3.connect(ledger_path) as conn:
                    conn.execute("UPDATE events SET at = ? WHERE run_id = ?", (past, ep_id))

            # Cold service: _evo_views is empty until episode() syncs read model
            svc = Service(ledger_path)
            try:
                self.assertEqual(svc._evo_views, {})
                rec = svc.episode(ep_id)
                self.assertFalse(
                    rec["orphaned"],
                    "Cold service.episode() must sync _evo_views so a live external run's episode is not orphaned",
                )

                # Warm service: external CLI terminates the run in the ledger directly
                with Ledger(ledger_path) as ledger:
                    ledger.append(run_id, "evolve_failed", {"error": "stopped externally", "stopped": True})

                # Calling episode() directly without episodes() must re-sync and report orphaned=True
                rec_after = svc.episode(ep_id)
                self.assertTrue(
                    rec_after["orphaned"],
                    "Warm service.episode() must re-sync _evo_views after external run termination",
                )
            finally:
                svc.close(timeout=2.0)

    def test_close_drains_inflight_start_evolution_and_records_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            svc = Service(ledger_path)
            entered = threading.Event()
            release = threading.Event()
            started_run_id: list[str] = []
            start_error: list[BaseException] = []

            class FakeEvolution:
                def __init__(self, config: Any, path: Path) -> None:
                    self.config = config
                    self.ledger_path = path
                    self.stop_reason = None
                    self.cancel = threading.Event()

                def start(self, *, label: str = "") -> str:
                    rid = "evo:inflight01"
                    with Ledger(self.ledger_path) as ledger:
                        ledger.append(rid, "evolve_started", {
                            "suite": {"id": "demo@1", "train": ["t1"], "holdout": []},
                            "seed": {"name": "seed", "digest": "a" * 64},
                            "config": {"suite": "demo@1"},
                            "label": label,
                        })
                    started_run_id.append(rid)
                    entered.set()
                    release.wait(timeout=5.0)
                    return rid

                def run(self, run_id: str, stop: Any = None) -> None:
                    raise AssertionError("run() must never be launched after close() started")

            fake_suite = type("FakeSuite", (), {"id": "demo@1", "repeats": 1})()
            with (
                patch("ecogym.evolution.Evolution", FakeEvolution),
                patch("ecogym.task.suite.suite_spec", return_value=fake_suite),
                patch("ecogym.service._suite_readiness", return_value={"train_data_ready": True}),
            ):
                def run_start() -> None:
                    try:
                        svc.start_evolution({"suite": "demo@1", "label": "race-test"})
                    except BaseException as exc:
                        start_error.append(exc)

                t_start = threading.Thread(target=run_start, daemon=True)
                t_start.start()
                self.assertTrue(entered.wait(timeout=3.0), "start_evolution never reached Evolution.start()")

                close_result: list[bool] = []
                t_close = threading.Thread(target=lambda: close_result.append(svc.close(timeout=5.0)), daemon=True)
                t_close.start()
                time.sleep(0.12)
                self.assertTrue(t_close.is_alive(), "Service.close() must wait for in-flight start_evolution()")

                release.set()
                t_start.join(timeout=3.0)
                t_close.join(timeout=3.0)

            self.assertEqual(close_result, [True])
            self.assertEqual(len(start_error), 1)
            self.assertIsInstance(start_error[0], ApiError)
            self.assertEqual(len(started_run_id), 1)
            with Ledger(ledger_path) as ledger:
                view = fold(ledger.events(started_run_id[0]))
            self.assertEqual(view["status"], "stopped")
            self.assertEqual(view.get("stop_reason"), "shutdown")

            # Also verify bounded timeout returns False if an in-flight start never drains
            svc2 = Service(ledger_path)
            with svc2._jobs:
                svc2._starting.add("starting:stuck")
            self.assertFalse(svc2.close(timeout=0.05))

    def test_resume_stopped_probes_incumbent_model_not_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            seed_digest = "1" * 64
            incumbent_digest = "2" * 64
            run_id = "evo:outage01"
            with Ledger(ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "suite": {"id": "greenhouse_v1@1", "train": ["t1"], "holdout": []},
                    "seed": {"name": "seed", "digest": seed_digest},
                    "config": {"suite": "greenhouse_v1@1", "model": None, "evolver_model": "route-a/model-a"},
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": seed_digest})
                ledger.append(run_id, "candidate_proposed", {
                    "generation": 1, "name": "A", "digest": incumbent_digest, "summary": "switch model",
                })
                ledger.append(run_id, "harness_adopted", {
                    "generation": 1, "name": "A", "digest": incumbent_digest, "delta": 0.05,
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 1, "incumbent": incumbent_digest, "outcome": "adopted", "adopted": "A",
                })
                ledger.append(run_id, "evolve_failed", {
                    "error": "upstream down",
                    "stopped": False,
                    "reason": "service_down",
                })

            svc = Service(ledger_path)
            try:
                seen_harnesses: list[str] = []

                def fake_run_models(config: Any, harness_ref: str) -> list[str]:
                    seen_harnesses.append(harness_ref)
                    if harness_ref == incumbent_digest:
                        return ["route-b/model-b"]
                    return ["route-a/model-a"]

                def fake_answers(ref: str) -> tuple[str, str]:
                    if ref == "route-b/model-b":
                        return ("down", "503")
                    return ("ok", "ok")

                with (
                    patch("ecogym.evolution.loop.run_models", side_effect=fake_run_models),
                    patch("ecogym.episodes.providers.answers", side_effect=fake_answers),
                ):
                    found = svc.resume_stopped(dry=True)

                self.assertEqual(seen_harnesses, [incumbent_digest])
                self.assertEqual(len(found), 1)
                self.assertFalse(found[0]["resumed"])
                self.assertEqual(found[0]["waiting_for"], ["route-b/model-b"])
            finally:
                svc.close(timeout=2.0)


class V19WebInitFixesTests(unittest.TestCase):
    """Regression tests for web/__init__.py fixes (#7)."""

    def test_status_guards_missing_null_directory_and_nondict_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "dsh-plugin.json"
            real_py = Path(tmp) / "fake_python"
            real_py.write_text("#!/bin/sh\n", encoding="utf-8")

            env = {"ECOGYM_DSH_SETTINGS": str(settings_file), "DSH_HOME": tmp}
            with patch.dict(os.environ, env):
                # 1) Remote-only settings without "python" key must NOT check Path("").exists() -> True
                configure_remote(url="https://demo.trycloudflare.com", token="tok-secret")
                st = status(profile="web")
                self.assertIsNone(st["python"])
                self.assertFalse(st["python_found"])

                # 2) Explicit "python": null must not raise TypeError
                settings_file.write_text(json.dumps({"python": None, "home": tmp}), encoding="utf-8")
                st_null = status(profile="web")
                self.assertIsNone(st_null["python"])
                self.assertFalse(st_null["python_found"])

                # 3) Empty/whitespace or directory path must report python_found=False
                settings_file.write_text(json.dumps({"python": "   ", "home": tmp}), encoding="utf-8")
                self.assertFalse(status(profile="web")["python_found"])
                settings_file.write_text(json.dumps({"python": tmp, "home": tmp}), encoding="utf-8")
                self.assertFalse(status(profile="web")["python_found"])

                # 4) Non-dict JSON (e.g. list) must not raise AttributeError
                settings_file.write_text("[]\n", encoding="utf-8")
                st_list = status(profile="web")
                self.assertIsNone(st_list["settings"])
                self.assertIsNone(st_list["python"])
                self.assertFalse(st_list["python_found"])

                # 5) Real file reports python_found=True
                settings_file.write_text(json.dumps({"python": str(real_py), "home": tmp}), encoding="utf-8")
                st_ok = status(profile="web")
                self.assertEqual(st_ok["python"], str(real_py))
                self.assertTrue(st_ok["python_found"])

                # 6) Respects ECOGYM_HOME / ECOGYM_RUNTIME_PYTHON when unset in settings and guards OSError
                alt_home = Path(tmp) / "alt_home"
                alt_rt = alt_home / "runtime" / "python" / "bin" / "python"
                alt_rt.parent.mkdir(parents=True, exist_ok=True)
                alt_rt.write_text("#!/bin/sh\n", encoding="utf-8")
                settings_file.write_text(json.dumps({"remote_url": "https://demo.trycloudflare.com"}), encoding="utf-8")
                with patch.dict(
                    os.environ,
                    {"ECOGYM_HOME": str(alt_home), "ECOGYM_RUNTIME_PYTHON": ""},
                    clear=False,
                ):
                    st_env = status(profile="web")
                self.assertEqual(st_env["home"], str(alt_home))
                self.assertEqual(st_env["agent_runtime"], str(alt_rt))
                self.assertTrue(st_env["agent_runtime_found"])
                with (
                    patch.object(Path, "is_file", side_effect=PermissionError("denied")),
                    patch.object(Path, "exists", side_effect=PermissionError("denied")),
                ):
                    settings_file.write_text(json.dumps({"python": str(real_py), "home": tmp}), encoding="utf-8")
                    st_perm = status(profile="web")
                self.assertFalse(st_perm["python_found"])
                self.assertFalse(st_perm["agent_runtime_found"])

    def test_configure_remote_writes_token_atomically_with_0600(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "dsh-plugin.json"
            open_calls: list[tuple[str, int, int]] = []
            replace_calls: list[tuple[Path, Path]] = []
            real_open = os.open
            real_replace = os.replace

            def spy_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
                open_calls.append((str(path), flags, mode))
                return real_open(path, flags, mode, *args, **kwargs)

            def spy_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
                replace_calls.append((Path(src), Path(dst)))
                return real_replace(src, dst, *args, **kwargs)

            with (
                patch.dict(os.environ, {"ECOGYM_DSH_SETTINGS": str(settings_file)}),
                patch("ecogym.web.os.open", side_effect=spy_open),
                patch("ecogym.web.os.replace", side_effect=spy_replace),
            ):
                res = configure_remote(url="https://secure.trycloudflare.com", token="secret-tok-999")

            self.assertTrue(res["remote_token_configured"])
            self.assertEqual(stat.S_IMODE(settings_file.stat().st_mode), 0o600)
            self.assertEqual(len(open_calls), 1)
            self.assertEqual(open_calls[0][2], 0o600)
            self.assertEqual(len(replace_calls), 1)
            self.assertEqual(replace_calls[0][1], settings_file)
            # No leftover temp files
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["dsh-plugin.json"])


class V19CliJsonFixesTests(unittest.TestCase):
    """Regression tests for cli.py --json fixes (#9)."""

    def test_episode_run_json_omits_banner_and_emits_pure_json(self) -> None:
        fake_result = {
            "episode": "ep:mock01",
            "status": "finished",
            "seconds": 1.2,
            "tokens": 100,
            "metered_tokens": 100,
            "llm_calls": 1,
            "submissions": 1,
            "trajectory": {"dir": "/tmp/mock"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            ledger = str(Path(tmp) / "ledger.sqlite3")
            with patch("ecogym.episodes.runner.run_episode", return_value=fake_result):
                code, out, _ = _run_cli(
                    "episode", "run", "greenhouse.agc2018.cucumber.climate@1", "--ledger", ledger, "--json",
                )
            self.assertEqual(code, 0)
            parsed = json.loads(out)
            self.assertEqual(parsed["episode"], "ep:mock01")
            self.assertNotIn("this runs the agent end to end", out)

            with patch("ecogym.episodes.runner.run_episode", return_value=fake_result):
                code_txt, out_txt, _ = _run_cli(
                    "episode", "run", "greenhouse.agc2018.cucumber.climate@1", "--ledger", ledger,
                )
            self.assertEqual(code_txt, 0)
            self.assertIn("this runs the agent end to end", out_txt)

    def test_runs_verify_and_expert_commands_honor_json_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                ledger.append("run:demo01", "run_started", {
                    "task_id": "greenhouse.agc2018.cucumber.climate@1",
                    "proposer": {"name": "random"},
                    "seed": {"digest": "a" * 64},
                })
                ledger.append("ep:q01", "episode_started", {
                    "task_id": "greenhouse.agc2018.cucumber.climate@1",
                    "harness": {"name": "seed", "digest": "a" * 64},
                    "context": {"role": "incumbent"},
                })
                q_ev = ledger.append("ep:q01", "expert_question", {
                    "question": "What diurnal lag works best?",
                    "context": "Testing JSON output",
                })
            qid = f"ep:q01#{q_ev.seq}"

            # 1) runs --json
            code, out, _ = _run_cli("runs", "--ledger", str(ledger_path), "--json")
            self.assertEqual(code, 0)
            runs_data = json.loads(out)
            self.assertIsInstance(runs_data, list)
            self.assertEqual(len(runs_data), 1)
            self.assertEqual(runs_data[0]["run_id"], "run:demo01")

            # 2) verify --json (valid)
            code, out, _ = _run_cli("verify", "--ledger", str(ledger_path), "--json")
            self.assertEqual(code, 0)
            verify_ok = json.loads(out)
            self.assertTrue(verify_ok["ok"])
            self.assertEqual(verify_ok["events"], 3)
            self.assertEqual(verify_ok["ledger"], str(ledger_path))

            # 3) expert note --json
            code, out, _ = _run_cli(
                "expert", "note", "*", "use physical bounds", "--ledger", str(ledger_path), "--json",
            )
            self.assertEqual(code, 0)
            note_data = json.loads(out)
            self.assertEqual(note_data["scope"], "*")
            self.assertEqual(note_data["text"], "use physical bounds")
            self.assertIn("seq", note_data)

            # 4) expert answer --json
            code, out, _ = _run_cli("expert", "answer", qid, "use 24h lag", "--ledger", str(ledger_path), "--json")
            self.assertEqual(code, 0)
            ans_data = json.loads(out)
            self.assertEqual(ans_data["question"], qid)
            self.assertEqual(ans_data["text"], "use 24h lag")
            self.assertIn("seq", ans_data)

            # 5) verify --json (tampered/corrupted chain -> rc=1 + structured JSON)
            with sqlite3.connect(ledger_path) as conn:
                conn.execute("UPDATE events SET body = '{\"tampered\":true}' WHERE seq = 1")
            code, out, _ = _run_cli("verify", "--ledger", str(ledger_path), "--json")
            self.assertEqual(code, 1)
            verify_bad = json.loads(out)
            self.assertFalse(verify_bad["ok"])
            self.assertIn("error", verify_bad)


class V19WebPluginIndexFixesTests(unittest.TestCase):
    """Node-based regression tests for web/plugin/lib/index.js fixes (#1, #8)."""

    def test_index_js_syntax(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        subprocess.run([node, "--check", str(INDEX_JS)], check=True)
        subprocess.run([node, "--check", str(CLIENT_JS)], check=True)

    def test_forward_handles_upstream_mid_stream_disconnect_for_json_and_sse(self) -> None:
        script = f"""
import assert from "node:assert/strict";
import http from "node:http";
import {{ apply, API }} from {json.dumps(INDEX_JS.as_uri())};

const upstream = http.createServer((req, res) => {{
  if (req.url === "/api/ok") {{
    res.writeHead(200, {{ "content-type": "application/json" }});
    res.end(JSON.stringify({{ ok: true }}));
    return;
  }}
  if (req.url === "/api/drop-json") {{
    res.writeHead(200, {{ "content-type": "application/json", "content-length": "500" }});
    res.write('{{\\"partial\\":true');
    setTimeout(() => res.socket.destroy(), 30);
    return;
  }}
  if (req.url === "/api/events") {{
    res.writeHead(200, {{ "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-cache" }});
    res.write('event: sync\\ndata: {{\\"seq\\":1}}\\n\\n');
    setTimeout(() => res.socket.destroy(), 40);
    return;
  }}
  res.writeHead(404);
  res.end();
}});
await new Promise((r) => upstream.listen(0, "127.0.0.1", r));
const upPort = upstream.address().port;

let routeHandler = null;
const cleanups = [];
const ctx = {{
  get: (key) => (key === "connection" ? {{ requestRejection: () => undefined }} : null),
  webServer: {{
    register: (entry) => {{ routeHandler = entry.handler; return () => {{}}; }},
  }},
  effect: (fn) => {{ const c = fn(); if (typeof c === "function") cleanups.push(c); }},
}};
apply(ctx, {{ remote_url: `http://127.0.0.1:${{upPort}}`, remote_token: "tok" }});

const proxy = http.createServer((req, res) => routeHandler(req, res));
await new Promise((r) => proxy.listen(0, "127.0.0.1", r));
const proxyPort = proxy.address().port;

const withDeadline = (promise, ms, label) => Promise.race([
  promise,
  new Promise((_, reject) => setTimeout(() => reject(new Error(`${{label}} hung past ${{ms}}ms`)), ms)),
]);

try {{
  // 1) Normal JSON completes cleanly
  const okBody = await withDeadline(new Promise((resolve, reject) => {{
    http.get(`http://127.0.0.1:${{proxyPort}}${{API}}/ok`, (res) => {{
      let buf = "";
      res.on("data", (d) => {{ buf += d; }});
      res.on("end", () => resolve({{ status: res.statusCode, body: JSON.parse(buf) }}));
      res.on("error", reject);
    }}).on("error", reject);
  }}), 2000, "ok-json");
  assert.equal(okBody.status, 200);
  assert.deepEqual(okBody.body, {{ ok: true }});

  // 2) Upstream mid-stream JSON drop must tear down downstream promptly (never hang)
  const jsonDropped = await withDeadline(new Promise((resolve) => {{
    let settled = false;
    const finish = (reason) => {{ if (!settled) {{ settled = true; resolve(reason); }} }};
    const req = http.get(`http://127.0.0.1:${{proxyPort}}${{API}}/drop-json`, (res) => {{
      res.on("data", () => {{}});
      res.on("error", () => finish("res-error"));
      res.on("aborted", () => finish("res-aborted"));
      res.on("close", () => finish(res.complete ? "unexpected-complete" : "res-close-incomplete"));
      res.on("end", () => finish("unexpected-end"));
    }});
    req.on("error", () => finish("req-error"));
  }}), 2000, "drop-json");
  assert.notEqual(jsonDropped, "unexpected-complete");
  assert.notEqual(jsonDropped, "unexpected-end");

  // 3) Upstream mid-stream SSE drop must tear down downstream after delivering initial frame
  const sseResult = await withDeadline(new Promise((resolve) => {{
    let settled = false;
    let buf = "";
    const finish = (reason) => {{ if (!settled) {{ settled = true; resolve({{ reason, buf }}); }} }};
    const req = http.get(`http://127.0.0.1:${{proxyPort}}${{API}}/events`, (res) => {{
      res.on("data", (d) => {{ buf += d; }});
      res.on("error", () => finish("res-error"));
      res.on("aborted", () => finish("res-aborted"));
      res.on("close", () => finish("res-close"));
    }});
    req.on("error", () => finish("req-error"));
  }}), 2000, "drop-sse");
  assert.ok(sseResult.buf.includes("event: sync"), `expected SSE frame, got: ${{sseResult.buf}}`);

  console.log("MIDSTREAM_DISCONNECT_OK");
}} finally {{
  for (const c of cleanups) c();
  await new Promise((r) => proxy.close(r));
  await new Promise((r) => upstream.close(r));
}}
"""
        out = _run_node_module(script)
        self.assertIn("MIDSTREAM_DISCONNECT_OK", out)

    def test_handle_enforces_prefix_after_normalization_and_guards_bad_url(self) -> None:
        script = f"""
import assert from "node:assert/strict";
import {{ apply, API }} from {json.dumps(INDEX_JS.as_uri())};

let routeHandler = null;
const cleanups = [];
const ctx = {{
  get: (key) => (key === "connection" ? {{ requestRejection: () => undefined }} : null),
  webServer: {{
    register: (entry) => {{ routeHandler = entry.handler; return () => {{}}; }},
  }},
  effect: (fn) => {{ const c = fn(); if (typeof c === "function") cleanups.push(c); }},
}};
apply(ctx, {{ remote_url: "http://127.0.0.1:9" }});

async function callHandler(url) {{
  let status = null;
  let body = "";
  const req = {{ url, method: "GET", headers: {{}} }};
  const res = {{
    writeHead(code) {{ status = code; }},
    end(chunk) {{ if (chunk) body += String(chunk); }},
  }};
  await routeHandler(req, res);
  return {{ status, body: body ? JSON.parse(body) : null }};
}}

try {{
  // 1) Dot-segment traversal escaping /api/ecogym must return 404 (not /_status 200)
  const trav = await callHandler(`${{API}}/../../1234567890/_status`);
  assert.equal(trav.status, 404);

  // 2) Sibling prefix /api/ecogym2/_status must return 404
  const sibling = await callHandler(`${{API}}2/_status`);
  assert.equal(sibling.status, 404);

  // 3) Malformed URL causing new URL() to throw must return 400 (not unhandled TypeError)
  const bad = await callHandler("http://[invalid");
  assert.equal(bad.status, 400);

  // 4) Legitimate /api/ecogym/_status still returns 200
  const ok = await callHandler(`${{API}}/_status`);
  assert.equal(ok.status, 200);
  assert.equal(ok.body.state, "ready");

  console.log("PATH_NORM_OK");
}} finally {{
  for (const c of cleanups) c();
}}
"""
        out = _run_node_module(script)
        self.assertIn("PATH_NORM_OK", out)


class V19ClientJsFixesTests(unittest.TestCase):
    """Node VM regression tests for client.js fixes (#2, #3, #10, #11, #12, #13)."""

    def test_to_round_entry_and_live_scoreboard_extract_harness_digest(self) -> None:
        out = _run_client_vm(
            r"""
            const seedDigest = "aaaa111122223333";
            const candDigest = "bbbb444455556666";
            const ep1 = {
              episode: "ep:1",
              task_id: "t1",
              harness: { name: "seed", digest: seedDigest },
              context: { role: "incumbent", replicate: 0 },
              status: "finished",
              score: 0.10,
              score_status: "ok",
            };
            const ep2 = {
              episode: "ep:2",
              task_id: "t2",
              harness: { name: "seed", digest: seedDigest }, // distinct object, same digest
              context: { role: "incumbent", replicate: 0 },
              status: "finished",
              score: 0.20,
              score_status: "ok",
            };
            const ep3 = {
              episode: "ep:3",
              task_id: "t1",
              harness: { name: "A", digest: candDigest },
              context: { role: "candidate", candidate: "A", replicate: 0 },
              status: "finished",
              score: 0.30,
              score_status: "ok",
            };
            const epStr = {
              episode: "ep:4",
              task_id: "t2",
              harness: candDigest,
              context: { role: "candidate", candidate: "A", replicate: 0 },
              status: "finished",
              score: 0.40,
              score_status: "ok",
            };

            assert.strictEqual(exp.toRoundEntry(ep1).harness, seedDigest);
            assert.strictEqual(exp.toRoundEntry(epStr).harness, candDigest);
            assert.strictEqual(exp.toRoundEntry({ episode: "ep:x", task_id: "t1", harness: null }).harness, null);

            const round = {
              generation: 1,
              incumbent: seedDigest,
              finished: false,
              episodes: [],
              plan: { candidates: ["A"] },
              candidates: [{ name: "A", digest: candDigest, status: "proposed" }],
            };
            const view = {
              run_id: "evo:live1",
              suite: { id: "s@1", train: ["t1", "t2"] },
              seed: { name: "seed", digest: seedDigest },
              incumbent: seedDigest,
              rounds: [round],
              adoptions: [],
              task_references: {},
            };
            const liveInfo = exp.liveRoundSummary(view, round, [ep1, ep2, ep3, epStr]);
            resetHooks();
            beginRender();
            const tree = expand(exp.Scoreboard({ view, catalog: {}, liveInfo }));
            const text = renderText(tree);
            assert(!text.includes("[object"), `Scoreboard leaked object string: ${text}`);
            assert(text.includes("aaaa11112222"), `Missing seed digest short: ${text}`);
            assert(text.includes("bbbb44445555"), `Missing cand digest short: ${text}`);
            assert(text.includes("在任"), `Missing incumbent tag: ${text}`);
            assert(text.includes("进行中"), `Missing live candidate tag: ${text}`);
            const rows = findAll(
              tree,
              (n) => n.type === "tr" && n.props && n.props.key && !String(n.props.key).startsWith("ref-"),
            );
            assert.strictEqual(rows.length, 2, `Expected 2 grouped digest rows, got ${rows.length}`);
            return { rows: rows.length, ok: true };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["rows"], 2)

    def test_evolver_step_falls_back_to_bootstrap_evolvers_and_steps(self) -> None:
        out = _run_client_vm(
            r"""
            const navCalls = [];
            const go = (dest) => navCalls.push(dest);
            const bootStep1 = {
              step: 1,
              max_steps: 3,
              best_score: 0.11,
              step_gain: 0.03,
              graduated: false,
              evolver: {
                generation: 1,
                bootstrap_step: 1,
                status: "finished",
                model: "deepseek-official/deepseek-chat",
                seconds: 42,
                tokens: 12000,
                llm_calls: 6,
                final_text: "Bootstrap step 1 improved baseline.",
                trajectory: { dir: "/tmp/boot-step-1" },
              },
            };
            const bootStep2 = {
              step: 2,
              max_steps: 3,
              best_score: 0.19,
              step_gain: 0.08,
              graduated: true,
              evolver: {
                generation: 1,
                bootstrap_step: 2,
                status: "finished",
                model: "deepseek-official/deepseek-chat",
                seconds: 55,
                tokens: 18500,
                llm_calls: 9,
                final_text: "Bootstrap step 2 graduated candidate to Gen 1.",
                trajectory: { dir: "/tmp/boot-step-2" },
              },
            };
            const round = {
              generation: 1,
              finished: true,
              evolver: null,
              bootstrap_graduation: { best_score: 0.19 },
              bootstrap_steps: [bootStep1, bootStep2],
              bootstrap_evolvers: [bootStep1.evolver, bootStep2.evolver],
              notes: [],
            };
            const view = { run_id: "evo:boot1", active: false, rounds: [round] };

            resetHooks();
            beginRender();
            const tree = expand(exp.EvolverStep({ view, round, go, back: null }));
            const text = renderText(tree);
            assert(!text.includes("这一代没有评审记录"), `Unexpected empty-record hint: ${text}`);
            assert(text.includes("模板引导第 2/3 步"), `Missing bootstrap step meta: ${text}`);
            assert(text.includes("Bootstrap step 2 graduated"), `Missing evolver summary text: ${text}`);
            assert(text.includes("引导第 1 步") && text.includes("引导第 2 步"), `Missing step chips: ${text}`);
            assert(text.includes("看评审的每一步"), `Missing transcript link: ${text}`);

            const links = findAll(tree, (n) => n.type === "a");
            assert.strictEqual(links.length, 1);
            links[0].props.onClick({ preventDefault: () => {} });
            assert.strictEqual(navCalls[0].page, "evolver");
            assert.strictEqual(navCalls[0].id, "evo:boot1|1|bootstrap_2");

            // Also test single-entry bootstrap_evolvers without bootstrap_steps
            const singleRound = {
              generation: 1,
              finished: true,
              evolver: null,
              bootstrap_evolvers: [bootStep1.evolver],
              notes: [],
            };
            resetHooks();
            beginRender();
            const singleTree = expand(exp.EvolverStep({
              view: { run_id: "evo:boot2", active: false },
              round: singleRound,
              go,
              back: null,
            }));
            assert(renderText(singleTree).includes("Bootstrap step 1 improved baseline"));
            const singleLinks = findAll(singleTree, (n) => n.type === "a");
            singleLinks[0].props.onClick({ preventDefault: () => {} });
            assert.strictEqual(navCalls[1].id, "evo:boot2|1|bootstrap_1");

            // Empty finished round with neither evolver nor bootstrap_evolvers keeps original message
            resetHooks();
            beginRender();
            const emptyTree = expand(exp.EvolverStep({
              view: { run_id: "evo:empty", active: false },
              round: { generation: 2, finished: true, evolver: null },
              go,
              back: null,
            }));
            assert(renderText(emptyTree).includes("这一代没有评审记录"));
            return { navIds: navCalls.map((c) => c.id), ok: true };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["navIds"], ["evo:boot1|1|bootstrap_2", "evo:boot2|1|bootstrap_1"])

    def test_use_resource_discards_stale_overlapping_response_and_error(self) -> None:
        out = _run_client_vm(
            r"""
            const deferred = [];
            setFetch(() => new Promise((resolve, reject) => {
              deferred.push({ resolve, reject });
            }));

            let latest = null;
            const renderHook = () => {
              beginRender();
              latest = exp.useResource("evolutions/evo:1", { interval: 5000, enabled: true });
              flushEffects();
            };
            resetHooks();
            renderHook();
            assert.strictEqual(deferred.length, 1, "initial load should start fetch #1");
            assert.strictEqual(eventSources.length, 1, "should subscribe to SSE");

            // Trigger SSE update -> 300ms debounce starts fetch #2 while fetch #1 is still in flight
            eventSources[0].emit("update", { seq: 2 });
            await new Promise((r) => setTimeout(r, 350));
            assert.strictEqual(deferred.length, 2, "SSE push should start fetch #2");

            // Newer fetch #2 resolves first
            deferred[1].resolve({
              ok: true,
              status: 200,
              text: async () => JSON.stringify({ version: 2, generation: 3 }),
            });
            await tickMicro();
            renderHook();
            assert.deepStrictEqual(latest.data, { version: 2, generation: 3 });

            // Now older fetch #1 resolves with stale payload -> MUST be ignored!
            deferred[0].resolve({
              ok: true,
              status: 200,
              text: async () => JSON.stringify({ version: 1, generation: 1 }),
            });
            await tickMicro();
            renderHook();
            assert.deepStrictEqual(latest.data, { version: 2, generation: 3 }, "stale response regressed state!");

            // Also verify stale error does not clobber newer data
            eventSources[0].emit("update", { seq: 3 });
            await new Promise((r) => setTimeout(r, 350));
            assert.strictEqual(deferred.length, 3);
            eventSources[0].emit("update", { seq: 4 });
            await new Promise((r) => setTimeout(r, 350));
            assert.strictEqual(deferred.length, 4);
            deferred[3].resolve({
              ok: true,
              status: 200,
              text: async () => JSON.stringify({ version: 4, generation: 4 }),
            });
            await tickMicro();
            deferred[2].reject(new Error("stale network drop"));
            await tickMicro();
            renderHook();
            assert.deepStrictEqual(latest.data, { version: 4, generation: 4 });
            assert.strictEqual(latest.error, null, "stale error must not overwrite newer state");

            resetHooks();
            return { finalVersion: latest.data.version, ok: true };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["finalVersion"], 4)

    def test_catalog_and_model_checks_invalidated_on_not_ready_and_restart(self) -> None:
        out = _run_client_vm(
            r"""
            let catalogCalls = 0;
            setFetch(async (url) => {
              if (url.endsWith("/catalog")) {
                catalogCalls += 1;
                const body = catalogCalls === 1
                  ? { version: "v1", suites: [{ id: "s1", data_ready: false }] }
                  : { version: "v2", suites: [{ id: "s1", data_ready: true }] };
                return { ok: true, status: 200, text: async () => JSON.stringify(body) };
              }
              return { ok: true, status: 200, text: async () => "{}" };
            });

            let state = null;
            const renderCatalog = (ready, key = 0) => {
              beginRender();
              state = exp.useCatalog(ready, key);
              flushEffects();
            };

            resetHooks();
            exp.invalidateBackendCaches();
            renderCatalog(true, "0|local|1||t1");
            await tickMicro();
            renderCatalog(true, "0|local|1||t1");
            assert.strictEqual(catalogCalls, 1);
            assert.strictEqual(state.catalog.suites[0].data_ready, false);

            // Populate modelChecks cache
            exp.modelChecks.set("deepseek-official/deepseek-chat", { ok: true, note: "ok" });
            assert.strictEqual(exp.modelChecks.size, 1);

            // Backend drops to ready=false -> must clear catalogCache AND modelChecks
            renderCatalog(false, "");
            assert.strictEqual(exp.getCatalogCache(), null, "catalogCache must clear when ready drops to false");
            assert.strictEqual(exp.modelChecks.size, 0, "modelChecks must clear when ready drops to false");

            // Backend returns to ready=true -> must re-fetch fresh catalog
            renderCatalog(true, "0|local|2||t2");
            await tickMicro();
            renderCatalog(true, "0|local|2||t2");
            assert.strictEqual(catalogCalls, 2, "must re-fetch catalog after ready transition");
            assert.strictEqual(state.catalog.suites[0].data_ready, true);

            // Direct reloadKey bump while ready stays true (e.g. remote switch restart) also refreshes
            exp.modelChecks.set("route-x/m1", { ok: true, note: "ok" });
            renderCatalog(true, "1|remote||https://new|t3");
            await tickMicro();
            renderCatalog(true, "1|remote||https://new|t3");
            assert.strictEqual(catalogCalls, 3);
            assert.strictEqual(exp.modelChecks.size, 0);

            resetHooks();
            return { catalogCalls, ok: true };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["catalogCalls"], 3)

    def test_task_evolution_matrix_deduplicates_carried_leaders_and_finalists(self) -> None:
        out = _run_client_vm(
            r"""
            const viewBase = {
              run_id: "evo:mat1",
              suite: { id: "s@1", train: ["t1", "t2"] },
              seed: { name: "seed", digest: "d0" },
              incumbent: "d0",
              gates: { min_delta: 0.005 },
            };

            // Case A: Live relay Stage 2 (round.plan is null)
            const relayRound = {
              generation: 1,
              incumbent: "d0",
              finished: false,
              plan: null,
              episodes: [],
              candidates: [],
              relay_stages: [
                {
                  stage: 1,
                  finished: true,
                  tasks: ["t1"],
                  ranking: [
                    { name: "A", digest: "dA", paired: 1, mean_delta: 0.04, mean_score: 0.24, advanced: true,
                      task_deltas: [{ task: "t1", candidate: 0.24, incumbent: 0.20, delta: 0.04 }] },
                  ],
                },
                { stage: 2, finished: false, plan_id: "p2", tasks: ["t1", "t2"] },
              ],
            };
            const liveRelay = {
              generation: 1,
              candidates: new Map([
                ["A", {
                  candidate: { name: "A", digest: "dA", carried_leader: true },
                  delta: 0.04, interval: [0.04, 0.04], side: "above",
                  taskPoints: [{ task: "t1", candidate: 0.24, incumbent: 0.20, delta: 0.04 }],
                }],
                ["B", {
                  candidate: { name: "B", digest: "dB", carried_leader: false },
                  delta: 0.06, interval: [0.06, 0.06], side: "above",
                  taskPoints: [{ task: "t1", candidate: 0.26, incumbent: 0.20, delta: 0.06 }],
                }],
              ]),
            };
            resetHooks();
            beginRender();
            const matRelay = expand(exp.TaskEvolutionMatrix({
              view: { ...viewBase, rounds: [{ generation: 0, finished: true, episodes: [] }, relayRound] },
              catalog: {},
              onPick: () => {},
              liveInfo: liveRelay,
            }));
            const relayButtons = findAll(matRelay, (n) => n.type === "button" && n.props.className === "eg-where")
              .map((n) => renderText(n));
            assert.deepStrictEqual(
              relayButtons, ["g1A", "g1B"], `Expected deduplicated [g1A, g1B], got ${relayButtons}`,
            );
            const relayTags = findAll(
              matRelay, (n) => n.props && n.props.className === "eg-tag",
            ).map((n) => renderText(n));
            assert.deepStrictEqual(relayTags, ["快筛", "暂估"], `Expected [快筛, 暂估], got ${relayTags}`);

            // Case B: Live final gate after relay (round.plan is active) -> promoted finalist replaces 快筛 with 暂估
            const finalGateRound = {
              generation: 1,
              incumbent: "d0",
              finished: false,
              plan: { candidates: ["A"] },
              episodes: [],
              candidates: [{ name: "A", digest: "dA", status: "proposed" }],
              relay_stages: [
                {
                  stage: 1,
                  finished: true,
                  tasks: ["t1"],
                  ranking: [
                    { name: "A", digest: "dA", paired: 1, mean_delta: 0.04, mean_score: 0.24, advanced: true,
                      task_deltas: [{ task: "t1", candidate: 0.24, incumbent: 0.20, delta: 0.04 }] },
                    { name: "B", digest: "dB", paired: 1, mean_delta: -0.02, mean_score: 0.18, advanced: false,
                      task_deltas: [{ task: "t1", candidate: 0.18, incumbent: 0.20, delta: -0.02 }] },
                  ],
                },
              ],
            };
            const liveFinal = {
              generation: 1,
              candidates: new Map([
                ["A", {
                  candidate: { name: "A", digest: "dA", carried_leader: false },
                  delta: 0.05, interval: [0.03, 0.07], side: "above",
                  taskPoints: [
                    { task: "t1", candidate: 0.25, incumbent: 0.20, delta: 0.05 },
                    { task: "t2", candidate: 0.30, incumbent: 0.25, delta: 0.05 },
                  ],
                }],
              ]),
            };
            resetHooks();
            beginRender();
            const matFinal = expand(exp.TaskEvolutionMatrix({
              view: { ...viewBase, rounds: [{ generation: 0, finished: true, episodes: [] }, finalGateRound] },
              catalog: {},
              onPick: () => {},
              liveInfo: liveFinal,
            }));
            const finalButtons = findAll(matFinal, (n) => n.type === "button" && n.props.className === "eg-where")
              .map((n) => renderText(n));
            assert.deepStrictEqual(
              finalButtons, ["g1A", "g1B"], `Expected 2 unique columns [g1A, g1B], got ${finalButtons}`,
            );
            const finalTags = findAll(
              matFinal, (n) => n.props && n.props.className === "eg-tag",
            ).map((n) => renderText(n));
            assert.deepStrictEqual(finalTags, ["暂估", "快筛"], `Finalist A must upgrade 快筛->暂估, got ${finalTags}`);

            return { relayButtons, finalButtons, finalTags, ok: true };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["finalTags"], ["暂估", "快筛"])

    def test_ecogym_panel_exposes_restart_backend_button_when_ready(self) -> None:
        out = _run_client_vm(
            r"""
            const requests = [];
            let catalogCount = 0;
            setFetch(async (url, init = {}) => {
              requests.push({ url, method: init.method || "GET", headers: init.headers || {} });
              if (url.endsWith("/_status")) {
                return {
                  ok: true,
                  status: 200,
                  text: async () => JSON.stringify({
                    state: "ready",
                    mode: "local",
                    pid: 4242,
                    ready_at: "2026-12-19T10:00:00Z",
                  }),
                };
              }
              if (url.endsWith("/catalog")) {
                catalogCount += 1;
                return {
                  ok: true,
                  status: 200,
                  text: async () => JSON.stringify({ version: `c${catalogCount}`, suites: [], tasks: [] }),
                };
              }
              if (url.endsWith("/_restart")) {
                return {
                  ok: true,
                  status: 202,
                  text: async () => JSON.stringify({ state: "starting" }),
                };
              }
              return { ok: true, status: 200, text: async () => JSON.stringify([]) };
            });

            resetHooks();
            exp.invalidateBackendCaches();
            const renderPanel = () => {
              beginRender();
              const tree = expand(exp.EcogymPanel());
              flushEffects();
              return tree;
            };
            renderPanel();
            await tickMicro();
            await tickMicro();
            const treeReady = renderPanel();
            await tickMicro();
            const treeAfterCat = renderPanel();

            const restartBtns = findAll(
              treeAfterCat,
              (n) => n.type === "button" && renderText(n).includes("重新启动后端"),
            );
            assert.strictEqual(
              restartBtns.length,
              1,
              `Expected 重新启动后端 button when ready===true, found ${restartBtns.length}`,
            );

            // Seed modelChecks and verify clicking 重新启动后端 calls POST /_restart and clears caches
            exp.modelChecks.set("deepseek-official/deepseek-chat", { ok: true, note: "ok" });
            assert.ok(exp.getCatalogCache(), "catalogCache should be populated before restart");
            await restartBtns[0].props.onClick();
            assert.strictEqual(exp.getCatalogCache(), null, "restart() must clear catalogCache");
            assert.strictEqual(exp.modelChecks.size, 0, "restart() must clear modelChecks");

            const restartReq = requests.find((r) => r.url.endsWith("/_restart"));
            assert.ok(restartReq, "Expected POST /api/ecogym/_restart request");
            assert.strictEqual(restartReq.method, "POST");
            assert.strictEqual(restartReq.headers["x-ecogym"], "1");

            // Re-rendering after restart should re-fetch catalog
            renderPanel();
            await tickMicro();
            assert.ok(catalogCount >= 2, `Expected catalog re-fetch after restart, got ${catalogCount}`);
            resetHooks();
            return { catalogCount, restartMethod: restartReq.method, ok: true };
            """
        )
        self.assertTrue(out["ok"])
        self.assertEqual(out["restartMethod"], "POST")
        self.assertGreaterEqual(out["catalogCount"], 2)


if __name__ == "__main__":
    unittest.main()
