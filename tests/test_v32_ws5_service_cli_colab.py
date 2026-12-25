"""V32 WS-5 regression tests: Service, CLI, Kernel Ledger, Web UI & Colab Release Pipeline.

Covers all 6 WS-5 root-cause fixes:
  - O19: Service.resumable() expired/near-expired deadline_unix guard + Colab Cell 3 --no-auto-resume
         + Colab Cell 4 includes "failed" in auto-resume status check
  - O20: verify_evolution() rejects while evolution thread is _alive (auto_verify_on_finish race),
         Service.close() never appends evolve_failed after evolve_finished, and client.js Verification
         treats (status === "finished" && active) as busy
  - F6:  Service._resume() releases self._jobs across I/O/preflight/claim_resume and validates
         overridden model/evolver_model via providers.check() before writing evolve_resumed
  - F7:  Ledger._INITIALIZED POSIX inode reuse safety (0-byte / missing schema) and Ledger.verify()
         in_transaction guard in finally
  - O21: MIN_STAGE_MINUTES=20 parity across Service.catalog(), client.js relayCount/forms/ConfigCard,
         and CLI warnings/help + V31 CLI flags (--deadline-unix, --holdout-verify-reserve-seconds,
         --auto-verify-on-finish, --resume model/deadline overrides, --allow-mixed-scope)
  - O22: build_colab_release.py 6 V31_VARIANTS (including MC2 Mode A & Mode B), --check --allow-missing-dist,
         v16..v32 persist dir search + NEON weather patch copy/overlay, Cell 4 resume_body concurrency
         without model clobbering, Mode B vCPU/env-adaptive judges/inflight, graceful serve shutdown wait,
         and non-silent _tar_live_dir warnings
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from ecogym.cli import build_parser, cmd_evolve_run, cmd_evolve_verify
from ecogym.domains import load_domains
from ecogym.episodes import providers
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import EvolveConfig
from ecogym.evolution.relay import MIN_STAGE_MINUTES
from ecogym.kernel.ledger import _INITIALIZED, Ledger
from ecogym.service import AUTO_RESUME_DEADLINE_MARGIN_SECONDS, ApiError, Service

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_JS = REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
RELEASE_SCRIPT = REPO_ROOT / "scripts" / "build_colab_release.py"
MODE_A_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
MODE_B_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"


def _load_release_module() -> Any:
    spec = importlib.util.spec_from_file_location("_test_v32_ws5_build_colab_release", str(RELEASE_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _seed_evolution(
    ledger_path: Path,
    run_id: str,
    *,
    status: str = "stopped",
    stop_reason: str = "shutdown",
    config_overrides: dict[str, Any] | None = None,
) -> None:
    cfg_kw: dict[str, Any] = {
        "suite": "greenhouse.wide.climate@2",
        "auto_resume": True,
        "model": "token-plan/Sage-S2.1-Flash",
        "evolver_model": "token-plan/Sage-S2.1-Flash",
    }
    if config_overrides:
        cfg_kw.update(config_overrides)
    cfg = EvolveConfig(**cfg_kw)
    with Ledger(ledger_path) as ledger:
        ledger.append(
            run_id,
            "evolve_started",
            {
                "label": "ws5-test",
                "config": cfg.to_dict(),
                "suite": {"id": cfg.suite, "title": "test", "digest": "abc", "train": [], "holdout_tasks": 0},
                "seed": {"digest": "deadbeef0000", "name": "seed", "summary": "seed"},
                "owner": {"pid": 999999, "host": socket.gethostname()},
            },
        )
        if status == "stopped":
            ledger.append(run_id, "evolve_failed", {"error": "stopped", "stopped": True, "reason": stop_reason})
        elif status == "failed":
            ledger.append(run_id, "evolve_failed", {"error": "outage", "stopped": False, "reason": stop_reason})
        elif status == "finished":
            ledger.append(
                run_id,
                "evolve_finished",
                {"seed": "deadbeef0000", "final": "deadbeef0000", "adoptions": 0, "episodes": 0},
            )


def _run_client_node(js_body: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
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
const resetHooks = () => { states = []; stateIdx = 0; refs = []; refIdx = 0; };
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
  useEffect: () => {},
  useMemo: (fn) => fn(),
  useRef: (v) => {
    const idx = refIdx++;
    if (!(idx in refs)) refs[idx] = { current: v };
    return refs[idx];
  },
  useCallback: (fn) => fn,
};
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
  fetch: async () => ({
    ok: true, status: 200,
    headers: { get: () => "application/json" },
    json: async () => ({}), text: async () => "{}",
  }),
  console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp,
  Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { relayCount, minStageMinutes, DEFAULT_MIN_STAGE_MINUTES, "
    + "Verification, ConfigCard, NewEvolutionForm }; "
    + "return module.exports;"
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
let result = {};
""" + js_body + "\nprocess.stdout.write(JSON.stringify(result));\n"
    proc = subprocess.run(
        [node, "-e", harness, str(CLIENT_JS)],
        input=json.dumps(payload or {}),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node JS harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout or "{}")


class TestO19AutoResumeDeadlineGuard(unittest.TestCase):
    """O19: Service.resumable() rejects expired/near-expired deadline_unix so auto_resume never kills Colab runs."""

    def test_resumable_returns_none_when_deadline_expired_or_within_reserve_margin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            now = time.time()
            _seed_evolution(
                lp,
                "evo:expired_shutdown",
                status="stopped",
                stop_reason="shutdown",
                config_overrides={"deadline_unix": now - 600.0, "auto_verify_on_finish": True},
            )
            _seed_evolution(
                lp,
                "evo:expired_outage",
                status="failed",
                stop_reason="service_down",
                config_overrides={"deadline_unix": now - 60.0, "auto_verify_on_finish": True},
            )
            _seed_evolution(
                lp,
                "evo:near_reserve",
                status="stopped",
                stop_reason="shutdown",
                config_overrides={
                    "deadline_unix": now + 2400.0 + AUTO_RESUME_DEADLINE_MARGIN_SECONDS - 10.0,
                    "holdout_verify_reserve_seconds": 2400.0,
                    "auto_verify_on_finish": True,
                },
            )
            _seed_evolution(
                lp,
                "evo:plenty_time",
                status="stopped",
                stop_reason="shutdown",
                config_overrides={
                    "deadline_unix": now + 7200.0,
                    "holdout_verify_reserve_seconds": 2400.0,
                    "auto_verify_on_finish": True,
                },
            )
            _seed_evolution(
                lp,
                "evo:no_verify_within_default_reserve",
                status="stopped",
                stop_reason="shutdown",
                config_overrides={
                    "deadline_unix": now + 1800.0,
                    "holdout_verify_reserve_seconds": 2400.0,
                    "auto_verify_on_finish": False,
                },
            )
            _seed_evolution(
                lp,
                "evo:no_verify_within_margin",
                status="stopped",
                stop_reason="shutdown",
                config_overrides={
                    "deadline_unix": now + AUTO_RESUME_DEADLINE_MARGIN_SECONDS - 10.0,
                    "holdout_verify_reserve_seconds": 2400.0,
                    "auto_verify_on_finish": False,
                },
            )
            _seed_evolution(
                lp,
                "evo:no_deadline",
                status="failed",
                stop_reason="service_down",
                config_overrides={"deadline_unix": None},
            )
            svc = Service(lp)
            try:
                with Ledger(lp) as ledger:
                    views = {
                        rid: fold(ledger.events(rid))
                        for rid in (
                            "evo:expired_shutdown",
                            "evo:expired_outage",
                            "evo:near_reserve",
                            "evo:plenty_time",
                            "evo:no_verify_within_default_reserve",
                            "evo:no_verify_within_margin",
                            "evo:no_deadline",
                        )
                    }
                self.assertIsNone(svc.resumable(views["evo:expired_shutdown"]))
                self.assertIsNone(svc.resumable(views["evo:expired_outage"]))
                self.assertIsNone(svc.resumable(views["evo:near_reserve"]))
                self.assertEqual(svc.resumable(views["evo:plenty_time"]), "shutdown")
                # When auto_verify_on_finish=False, reserve is 0.0 (matching loop._holdout_verify_reserve_seconds)
                # while AUTO_RESUME_DEADLINE_MARGIN_SECONDS still protects imminent deadlines.
                self.assertEqual(svc.resumable(views["evo:no_verify_within_default_reserve"]), "shutdown")
                self.assertIsNone(svc.resumable(views["evo:no_verify_within_margin"]))
                self.assertEqual(svc.resumable(views["evo:no_deadline"]), "service_down")

                # Respects ECOGYM_HOLDOUT_RESERVE_MINUTES override only when auto_verify_on_finish=True
                with patch.dict(os.environ, {"ECOGYM_HOLDOUT_RESERVE_MINUTES": "180"}, clear=False):
                    self.assertIsNone(svc.resumable(views["evo:plenty_time"]))
                    self.assertEqual(svc.resumable(views["evo:no_verify_within_default_reserve"]), "shutdown")
            finally:
                svc.close(timeout=2.0)


class TestO20VerifyRaceAndClosePostFinishSafety(unittest.TestCase):
    """O20: Block verify_evolution while _alive, prevent close() post-finish evolve_failed, and mark UI busy."""

    def test_verify_evolution_conflicts_while_evolution_thread_alive_after_finish(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evolution(lp, "evo:autoverify", status="finished")
            svc = Service(lp)
            gate = threading.Event()
            worker = threading.Thread(target=gate.wait, daemon=True)
            worker.start()
            try:
                with svc._jobs:
                    svc._threads["evo:autoverify"] = worker
                    svc._stops["evo:autoverify"] = threading.Event()
                    svc._evolutions["evo:autoverify"] = SimpleNamespace(
                        stop_reason=None, cancel=threading.Event()
                    )

                for payload in (
                    {"kind": "holdout"},
                    {"kind": "sealed", "stage": "validation"},
                    {"kind": "adoptions"},
                ):
                    with self.subTest(payload=payload), self.assertRaises(ApiError) as caught:
                        svc.verify_evolution("evo:autoverify", payload)
                    self.assertEqual(caught.exception.status.value, 409)
            finally:
                gate.set()
                worker.join(timeout=2.0)
                svc.close(timeout=2.0)

    def test_close_does_not_append_evolve_failed_after_evolve_finished(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evolution(lp, "evo:done_still_verifying", status="finished")
            _seed_evolution(lp, "evo:still_running", status="running")

            svc = Service(lp)
            gate = threading.Event()
            t_done = threading.Thread(target=gate.wait, daemon=True)
            t_run = threading.Thread(target=gate.wait, daemon=True)
            t_done.start()
            t_run.start()
            try:
                with Ledger(lp) as ledger:
                    done_before = len(ledger.events("evo:done_still_verifying"))
                    run_before = len(ledger.events("evo:still_running"))

                with svc._jobs:
                    svc._threads["evo:done_still_verifying"] = t_done
                    svc._stops["evo:done_still_verifying"] = threading.Event()
                    svc._evolutions["evo:done_still_verifying"] = SimpleNamespace(
                        stop_reason=None, cancel=threading.Event()
                    )
                    svc._threads["evo:still_running"] = t_run
                    svc._stops["evo:still_running"] = threading.Event()
                    svc._evolutions["evo:still_running"] = SimpleNamespace(
                        stop_reason=None, cancel=threading.Event()
                    )

                closed_cleanly = svc.close(timeout=0.05)
                self.assertFalse(closed_cleanly)

                with Ledger(lp) as ledger:
                    ledger.verify()
                    done_evs = ledger.events("evo:done_still_verifying")
                    run_evs = ledger.events("evo:still_running")

                # Finished run MUST NOT get a spurious post-finish evolve_failed event
                self.assertEqual(len(done_evs), done_before)
                self.assertEqual(fold(done_evs)["status"], "finished")
                self.assertFalse(any(ev.kind == "evolve_failed" for ev in done_evs))

                # Unfinished running run DOES get fallback stopped/shutdown evolve_failed
                self.assertEqual(len(run_evs), run_before + 1)
                self.assertEqual(run_evs[-1].kind, "evolve_failed")
                self.assertEqual(fold(run_evs)["status"], "stopped")
                self.assertEqual(fold(run_evs)["stop_reason"], "shutdown")
            finally:
                gate.set()
                t_done.join(timeout=2.0)
                t_run.join(timeout=2.0)

    def test_client_js_verification_marks_finished_and_active_as_busy(self) -> None:
        out = _run_client_node(
            r"""
            resetHooks();
            const view = {
              run_id: "evo:auto_v",
              status: "finished",
              active: true,
              verifying: false,
              suite: { holdout_tasks: 2 },
              gates: { test: "signed_rank" },
              verification: { holdout: null, sealed: {} },
            };
            const tree = expand(exp.Verification({
              view,
              catalog: { min_stage_minutes: 20 },
              ask: async () => true,
              act: () => {},
            }));
            const text = renderText(tree);
            const buttons = findAll(tree, (n) => n.type === "button");
            result = {
              hasBusyTag: text.includes("验证进行中"),
              buttonDisabledStates: buttons.map((b) => Boolean(b.props?.disabled)),
            };
            """
        )
        self.assertTrue(out["hasBusyTag"], out)
        self.assertTrue(out["buttonDisabledStates"], out)
        self.assertTrue(all(out["buttonDisabledStates"]), out)


class TestF6ResumeLockAndModelValidation(unittest.TestCase):
    """F6: Service._resume() validates overridden models via providers.check() and releases _jobs during preflight."""

    @classmethod
    def setUpClass(cls) -> None:
        load_domains()

    def test_invalid_override_model_rejected_before_claim_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evolution(lp, "evo:badmod", status="stopped", stop_reason="user")
            svc = Service(lp)
            try:
                with Ledger(lp) as ledger:
                    seq_before = ledger.last_seq()

                for bad_override in (
                    {"model": "no-such-provider/no-such-model"},
                    {"evolver_model": "no-such-provider/no-such-model"},
                ):
                    with (
                        self.subTest(bad_override=bad_override),
                        patch("ecogym.evolution.loop.claim_resume") as mock_claim,
                        patch.object(svc, "_launch", side_effect=AssertionError("must not launch")),
                        self.assertRaises(ApiError) as caught,
                    ):
                        svc.resume_evolution("evo:badmod", bad_override)
                    self.assertEqual(caught.exception.status.value, 400)
                    mock_claim.assert_not_called()

                with Ledger(lp) as ledger:
                    self.assertEqual(ledger.last_seq(), seq_before)
            finally:
                svc.close(timeout=2.0)

    def test_resume_preflight_does_not_hold_jobs_lock_and_blocks_duplicate_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evolution(lp, "evo:slowpreflight", status="stopped", stop_reason="user")
            svc = Service(lp)
            entered_preflight = threading.Event()
            release_preflight = threading.Event()
            errors: list[BaseException] = []

            def slow_preflight(_cfg: Any) -> None:
                entered_preflight.set()
                release_preflight.wait(timeout=5.0)

            def do_resume() -> None:
                try:
                    svc.resume_evolution("evo:slowpreflight", {"concurrency": 6})
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            try:
                with (
                    patch("ecogym.evolution.loop._preflight_model_tools", side_effect=slow_preflight),
                    patch.object(svc, "_launch"),
                ):
                    t = threading.Thread(target=do_resume, daemon=True)
                    t.start()
                    self.assertTrue(entered_preflight.wait(timeout=3.0))

                    # _jobs MUST NOT be held during preflight: _alive() and evolutions() return immediately
                    acquired = svc._jobs.acquire(blocking=False)
                    self.assertTrue(acquired, "self._jobs was held across _resume() preflight!")
                    if acquired:
                        svc._jobs.release()
                    self.assertFalse(svc._alive("evo:slowpreflight"))

                    # Duplicate concurrent resume on same run_id is rejected with 409 CONFLICT
                    with self.assertRaises(ApiError) as dup_err:
                        svc.resume_evolution("evo:slowpreflight", {"concurrency": 6})
                    self.assertEqual(dup_err.exception.status.value, 409)

                    # Concurrent verify_evolution on in-flight resuming run is also rejected with 409
                    with self.assertRaises(ApiError) as ver_err:
                        svc.verify_evolution("evo:slowpreflight", {"kind": "holdout"})
                    self.assertEqual(ver_err.exception.status.value, 409)

                    release_preflight.set()
                    t.join(timeout=5.0)
                    self.assertFalse(t.is_alive())
                    self.assertEqual(errors, [])
            finally:
                release_preflight.set()
                svc.close(timeout=2.0)


class TestF7LedgerInodeReuseAndVerifyRollback(unittest.TestCase):
    """F7: Ledger._INITIALIZED survives POSIX inode reuse (0-byte / schema-less) and verify() guards in_transaction."""

    def test_recreated_zero_byte_inode_reinitializes_schema_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                ledger.append("run:1", "note", {"v": 1})
                key = ledger._file_key()
            self.assertIsNotNone(key)
            self.assertIn(key, _INITIALIZED)

            # Truncate in-place to 0 bytes -> exact same (resolved_path, st_dev, st_ino) as POSIX inode reuse!
            for sidecar in (Path(f"{lp}-wal"), Path(f"{lp}-shm"), Path(f"{lp}-journal")):
                sidecar.unlink(missing_ok=True)
            os.truncate(lp, 0)
            self.assertEqual(os.stat(lp).st_size, 0)

            with Ledger(lp) as ledger2:
                self.assertEqual(ledger2._file_key(), key)
                ledger2.append("run:2", "note", {"v": 2})
                self.assertEqual(ledger2.verify(), 1)
                self.assertEqual([ev.run_id for ev in ledger2.events()], ["run:2"])

    def test_nonempty_db_without_events_table_on_cached_inode_reinitializes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            con = sqlite3.connect(str(lp))
            try:
                con.execute("CREATE TABLE unrelated (x INTEGER)")
                con.execute("INSERT INTO unrelated VALUES (1)")
                con.commit()
            finally:
                con.close()
            st = os.stat(lp)
            fake_key = (str(lp.resolve()), st.st_dev, st.st_ino)
            _INITIALIZED.add(fake_key)
            try:
                with Ledger(lp) as ledger:
                    ledger.append("run:fresh", "note", {"ok": True})
                    self.assertEqual(ledger.verify(), 1)
            finally:
                _INITIALIZED.discard(fake_key)

    def test_verify_finally_does_not_mask_error_when_transaction_already_ended(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                ledger.append("run:1", "note", {"a": 1})

                class _AutoRollbackDB:
                    def __init__(self, real_db: sqlite3.Connection) -> None:
                        self._real = real_db
                        self.in_transaction = False
                        self.commits = 0

                    def execute(self, sql: str, *args: Any) -> Any:
                        if sql == "BEGIN":
                            self.in_transaction = True
                            return self._real.execute(sql, *args)
                        if sql == "COMMIT":
                            self.commits += 1
                            self.in_transaction = False
                            return self._real.execute(sql, *args)
                        # Simulate SQLite auto-rolling back transaction on an I/O / corruption error
                        if self._real.in_transaction:
                            self._real.execute("ROLLBACK")
                        self.in_transaction = False
                        raise sqlite3.DatabaseError("simulated disk error after auto-rollback")

                fake_db = _AutoRollbackDB(ledger._db)
                orig_db = ledger._db
                ledger._db = fake_db  # type: ignore[assignment]
                try:
                    with self.assertRaisesRegex(sqlite3.DatabaseError, "simulated disk error"):
                        ledger.verify()
                    self.assertEqual(fake_db.commits, 0)
                finally:
                    ledger._db = orig_db


class TestO21MinStageMinutesAndV31CliFlags(unittest.TestCase):
    """O21: MIN_STAGE_MINUTES=20 across catalog/UI/CLI + V31 CLI flags & --allow-mixed-scope."""

    @classmethod
    def setUpClass(cls) -> None:
        load_domains()

    def test_service_catalog_exposes_min_stage_minutes_20(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            svc = Service(Path(td) / "ledger.sqlite3")
            try:
                with patch("ecogym.episodes.models.probe_capabilities", return_value={"hardware": {}, "groups": []}):
                    cat = svc.catalog()
                self.assertEqual(cat["min_stage_minutes"], MIN_STAGE_MINUTES)
                self.assertEqual(cat["min_stage_minutes"], 20.0)
            finally:
                svc.close(timeout=2.0)

    def test_client_js_syntax_and_relay_count_20m_contract(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")
        chk = subprocess.run([node, "--check", str(CLIENT_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        out = _run_client_node(
            r"""
            resetHooks();
            const cfgCardText = renderText(expand(exp.ConfigCard({
              view: {
                config: {
                  generations: 10, candidates: 2, repeats: 2, minutes: 35, tokens: 6000000,
                  evolver_model: "token-plan/Sage-S2.1-Flash-Data", evolver_minutes: 60, evolver_tokens: 8000000,
                  concurrency: 12, retries: 2, outage_minutes: 180, relay_stages: 2, beam_width: 2,
                },
                suite: { train: ["t1","t2","t3","t4","t5","t6","t7","t8"] },
                gates: { test: "signed_rank", confidence: 0.95 },
              },
              catalog: { min_stage_minutes: 20 },
              go: () => {},
            })));
            result = {
              defaultMinStage: exp.DEFAULT_MIN_STAGE_MINUTES,
              num_60_2: exp.relayCount(60, 2),
              num_65_2: exp.relayCount(65, 2),
              num_35_2: exp.relayCount(35, 2),
              obj_60_2: exp.relayCount({ relay_stages: 2, evolver_minutes: 60 }),
              obj_65_2: exp.relayCount({ relay_stages: 2, evolver_minutes: 65 }),
              obj_35_2: exp.relayCount({ relay_stages: 2, evolver_minutes: 35 }),
              obj_cat_override: exp.relayCount({ relay_stages: 2, evolver_minutes: 60 }, { min_stage_minutes: 35 }),
              cfgCardHas2Stage: cfgCardText.includes("2 阶段接力"),
              cfgCardHasStale35Warn: cfgCardText.includes("不够每阶段 35 分钟"),
            };
            """
        )
        self.assertEqual(out["defaultMinStage"], 20)
        self.assertEqual(out["num_60_2"], 2)
        self.assertEqual(out["num_65_2"], 2)
        self.assertEqual(out["num_35_2"], 1)
        self.assertEqual(out["obj_60_2"], 2)
        self.assertEqual(out["obj_65_2"], 2)
        self.assertEqual(out["obj_35_2"], 1)
        self.assertEqual(out["obj_cat_override"], 1)
        self.assertTrue(out["cfgCardHas2Stage"], out)
        self.assertFalse(out["cfgCardHasStale35Warn"], out)

    def test_cli_v31_flags_help_resume_overrides_and_allow_mixed_scope(self) -> None:
        parser = build_parser()
        # 1) Help text uses MIN_STAGE_MINUTES (20), not stale 35
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
            parser.parse_args(["evolve", "run", "--help"])
        help_text = " ".join(buf.getvalue().split())
        self.assertIn("needs 20 of the evolver minutes", help_text)
        self.assertNotIn("needs 35 of the evolver minutes", help_text)

        # 2) Fresh run parses V31 deadline / reserve / auto-verify / auto-resume flags
        ns_fresh = parser.parse_args([
            "evolve", "run",
            "--suite", "microcosm.control.world_model@1",
            "--deadline-unix", "1800000000",
            "--holdout-verify-reserve-seconds", "1800",
            "--auto-verify-on-finish",
            "--no-auto-resume",
            "--json",
        ])
        self.assertEqual(ns_fresh.deadline_unix, 1800000000.0)
        self.assertEqual(ns_fresh.holdout_verify_reserve_seconds, 1800.0)
        self.assertTrue(ns_fresh.auto_verify_on_finish)
        self.assertFalse(ns_fresh.auto_resume)

        captured_cfgs: list[EvolveConfig] = []

        class _FakeEvo:
            def __init__(self, config: EvolveConfig, ledger_path: Path, on_event: Any = None) -> None:
                self.config = config
                self.ledger_path = ledger_path
                self.tasks = [SimpleNamespace(id="t1")]
                self.suite = SimpleNamespace(gates=SimpleNamespace(test="t", confidence=0.95))
                captured_cfgs.append(config)

            def start(self, *, label: str = "") -> str:
                return "evo:fresh01"

            def run(self, run_id: str) -> dict[str, Any]:
                return {"seed": "a" * 12, "final": "a" * 12, "adoptions": 0, "episodes": 0, "tokens": 0}

        with (
            tempfile.TemporaryDirectory() as td,
            patch("ecogym.evolution.Evolution", _FakeEvo),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ns_fresh.ledger = Path(td) / "ledger.sqlite3"
            self.assertEqual(cmd_evolve_run(ns_fresh), 0)
        self.assertEqual(len(captured_cfgs), 1)
        self.assertEqual(captured_cfgs[0].deadline_unix, 1800000000.0)
        self.assertEqual(captured_cfgs[0].holdout_verify_reserve_seconds, 1800.0)
        self.assertTrue(captured_cfgs[0].auto_verify_on_finish)
        self.assertEqual(captured_cfgs[0].evolver_model, "deepseek-v4-pro")

        # 3) --resume passes model/evolver_model/deadline/reserve/auto_verify overrides & validates model before claim
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evolution(lp, "evo:cliresume1", status="stopped", stop_reason="user")

            # Bad overridden model fails BEFORE claim_resume
            ns_bad = parser.parse_args([
                "evolve", "run", "--ledger", str(lp), "--resume", "evo:cliresume1",
                "--model", "bad-provider/bad-model", "--json",
            ])
            with (
                patch("ecogym.evolution.loop.claim_resume") as mock_claim,
                self.assertRaises(SystemExit),
            ):
                cmd_evolve_run(ns_bad)
            mock_claim.assert_not_called()

            # Valid overrides pass through to claim_resume
            ns_ok = parser.parse_args([
                "evolve", "run", "--ledger", str(lp), "--resume", "evo:cliresume1",
                "--model", "token-plan/Sage-S2.1-Flash-Data",
                "--evolver-model", "token-plan/Sage-S2.1-Flash-Data",
                "--deadline-unix", "1800001234",
                "--holdout-verify-reserve-seconds", "1500",
                "--auto-verify-on-finish",
                "--concurrency", "10",
                "--json",
            ])
            with (
                patch.object(providers, "check", side_effect=lambda ref: ref) as mock_check,
                patch("ecogym.evolution.Evolution", _FakeEvo),
                patch("ecogym.evolution.loop.claim_resume") as mock_claim_ok,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cmd_evolve_run(ns_ok), 0)
            mock_check.assert_called_once_with("token-plan/Sage-S2.1-Flash-Data")
            mock_claim_ok.assert_called_once_with(
                lp,
                "evo:cliresume1",
                by="cli",
                force=False,
                concurrency=10,
                model="token-plan/Sage-S2.1-Flash-Data",
                evolver_model="token-plan/Sage-S2.1-Flash-Data",
                deadline_unix=1800001234.0,
                holdout_verify_reserve_seconds=1500.0,
                auto_verify_on_finish=True,
            )

            # 4) evolve verify --sealed --allow-mixed-scope wires allow_mixed_scope=True
            ns_ver = parser.parse_args([
                "evolve", "verify", "evo:cliresume1", "--ledger", str(lp),
                "--sealed", "validation", "--allow-mixed-scope", "--json",
            ])
            with (
                patch("ecogym.evolution.verify_sealed", return_value={"versions": {}, "means": {}}) as mock_vs,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cmd_evolve_verify(ns_ver), 0)
            mock_vs.assert_called_once_with(lp, "evo:cliresume1", "validation", allow_mixed_scope=True)

            # --holdout --allow-mixed-scope exits cleanly with an error
            ns_ver_bad = parser.parse_args([
                "evolve", "verify", "evo:cliresume1", "--ledger", str(lp),
                "--holdout", "--allow-mixed-scope",
            ])
            with self.assertRaises(SystemExit):
                cmd_evolve_verify(ns_ver_bad)


class TestO22ColabReleaseAndTemplateContracts(unittest.TestCase):
    """O22: 6 V31_VARIANTS (incl. MC2), --check --allow-missing-dist, and Colab template execution contracts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rel = _load_release_module()

    def test_release_script_check_allow_missing_dist_and_six_variants_roundtrip(self) -> None:
        # 1) CLI --check --allow-missing-dist succeeds on live repo
        proc = subprocess.run(
            [sys.executable, str(RELEASE_SCRIPT), "--check", "--allow-missing-dist"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertEqual(json.loads(proc.stdout)["status"], "ok")

        # 2) All 6 variants (including MC2 Mode A & Mode B) build and validate cleanly in temp workspace
        slugs = [v.slug for v in self.rel.V31_VARIANTS]
        self.assertEqual(len(slugs), 6)
        self.assertIn("MC2_ModeA_CPU_C12", slugs)
        self.assertIn("MC2_ModeB_GPU_C8", slugs)

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / "colab").mkdir(parents=True)
            for tpl_rel in (self.rel.MODE_A_TEMPLATE, self.rel.MODE_B_TEMPLATE):
                shutil.copy2(REPO_ROOT / tpl_rel, troot / tpl_rel)
            for top_file in self.rel.TARBALL_TOP_FILES:
                shutil.copy2(REPO_ROOT / top_file, troot / top_file)
            for rel_dir in self.rel.CORE_PURITY_DOMAIN_DIRS:
                d = troot / rel_dir
                d.mkdir(parents=True, exist_ok=True)
                (d / "__init__.py").write_text('"""Clean."""\nX = 1\n', encoding="utf-8")
            for extra_rel in self.rel.CORE_PURITY_EXTRA_FILES:
                dst = troot / extra_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / extra_rel, dst)

            info = self.rel.build_release(troot, release_tag="v31", git_sha="feed123")
            self.assertEqual(len(info["notebooks"]), 6)
            self.assertTrue(any("MC2_ModeA_CPU_C12" in p for p in info["notebooks"]), info["notebooks"])
            self.assertTrue(any("MC2_ModeB_GPU_C8" in p for p in info["notebooks"]), info["notebooks"])
            self.assertEqual(self.rel.check_release(troot, release_tag="v31", require_dist=True), [])

    def test_colab_templates_persist_search_shutdown_wait_resume_body_and_tar_warning(self) -> None:
        for nb_path, is_mode_b in ((MODE_A_NB, False), (MODE_B_NB, True)):
            with self.subTest(notebook=nb_path.name):
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c1 = "".join(nb["cells"][1]["source"])
                c2 = "".join(nb["cells"][2]["source"])
                c3 = "".join(nb["cells"][3]["source"])
                c4 = "".join(nb["cells"][4]["source"])

                # 1) Cell 1 _find_bundle_in_persist_dirs searches v16..v32 newest-first for NEON weather & all5 data
                tree1 = ast.parse(c1)
                fn_find = next(
                    ast.get_source_segment(c1, node)
                    for node in tree1.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_find_bundle_in_persist_dirs"
                )
                with tempfile.TemporaryDirectory() as tmp:
                    persist_root = Path(tmp) / "EcologyRSI_Colab_Persist"
                    cur_dir = persist_root / "v31_feed123_lake1_mode_a_cpu_c12"
                    v27_dir = persist_root / "v27_66c0f85_lake1_mode_b_gpu_c8"
                    v28_dir = persist_root / "v28_858cb7d_lake1_mode_a_cpu_c12"
                    v31_other = persist_root / "v31_e851ad1_gh1_mode_a_cpu_c12"
                    for d in (cur_dir, v27_dir, v28_dir, v31_other):
                        (d / "_bundles").mkdir(parents=True)
                    (v27_dir / "_bundles" / "ecogym-data-all5.tar.gz").write_bytes(b"v27")
                    (v31_other / "_bundles" / "ecogym-data-all5.tar.gz").write_bytes(b"v31")
                    (v28_dir / "_bundles" / "ecogym-neon-weather-v28.tar.gz").write_bytes(b"nw28")
                    (cur_dir / "_bundles" / "ecogym-neon-weather-v28.tar.gz").write_bytes(b"cur")

                    import re as _re

                    ns1: dict[str, Any] = {
                        "Path": Path,
                        "re": _re,
                        "_PERSIST_ROOT": persist_root,
                        "DRIVE_PERSIST_DIR": cur_dir,
                    }
                    exec(compile(fn_find or "", f"{nb_path.name}:c1_find", "exec"), ns1)
                    found_all5 = ns1["_find_bundle_in_persist_dirs"]("ecogym-data-all5.tar.gz")
                    found_nw = ns1["_find_bundle_in_persist_dirs"]("ecogym-neon-weather-v28.tar.gz")
                    self.assertEqual(found_all5, v31_other / "_bundles" / "ecogym-data-all5.tar.gz")
                    self.assertEqual(found_nw, v28_dir / "_bundles" / "ecogym-neon-weather-v28.tar.gz")

                # 2) Cell 2 & Cell 3 wait cleanly for ecogym serve exit before deleting repo / rebinding port
                self.assertIn("def _stop_processes_and_wait(", c2)
                self.assertIn("_stop_processes_and_wait(", c2)
                self.assertIn("def _stop_processes_and_wait(", c3)
                self.assertIn("_stop_processes_and_wait(", c3)

                # 3) Cell 3 launches ecogym serve with --no-auto-resume
                self.assertIn('"--no-auto-resume"', c3)

                # 4) Mode A Cell 3 overlays neon_weather_patch and asserts full train/holdout readiness;
                #    Mode B Cell 3 adapts ECOGYM_MAX_JUDGES / ECOGYM_UPSTREAM_MAX_INFLIGHT to vCPU/env
                if not is_mode_b:
                    self.assertIn("neon_weather_patch", c3)
                    self.assertIn("train_ready_n == len(suite_objs) and holdout_ready_n == len(suite_objs)", c3)
                else:
                    self.assertIn('os.environ.get("ECOGYM_MAX_JUDGES"', c3)
                    self.assertIn('os.environ.get("ECOGYM_UPSTREAM_MAX_INFLIGHT"', c3)
                    self.assertNotIn('"ECOGYM_MAX_JUDGES": "6"', c3)
                    self.assertNotIn('"ECOGYM_UPSTREAM_MAX_INFLIGHT": "16"', c3)

                # 5) Cell 3 _tar_live_dir logs a warning on tarfile failure instead of silently swallowing it
                tree3 = ast.parse(c3)
                fn_srcs = [
                    ast.get_source_segment(c3, node)
                    for node in tree3.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name in ("_is_compact_traj_artifact", "_sync_backup")
                ]
                with tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    eco, snap, acq = base / "eco", base / "snap", base / "acq"
                    drv_root = base / "drive" / "MyDrive"
                    drv = drv_root / "persist"
                    (eco / "harnesses" / "h1").mkdir(parents=True)
                    (eco / "harnesses" / "h1" / "harness.toml").write_text("name='h1'\n", encoding="utf-8")
                    snap.mkdir()
                    acq.mkdir()
                    drv.mkdir(parents=True)
                    sim_code = "\n\n".join(s or "" for s in fn_srcs).replace(
                        '"/content/drive/MyDrive"', repr(str(drv_root))
                    )
                    ns3: dict[str, Any] = {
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
                        "_fetch_runs_summary_local": lambda: [],
                    }
                    exec(compile(sim_code, f"{nb_path.name}:c3_sync", "exec"), ns3)
                    out_buf = io.StringIO()
                    with (
                        patch.object(tarfile, "open", side_effect=OSError("disk full")),
                        contextlib.redirect_stdout(out_buf),
                    ):
                        ns3["_sync_backup"](runs_summary=[])
                    self.assertIn("WARN: _tar_live_dir(harnesses) failed: OSError: disk full", out_buf.getvalue())

                # 6) Cell 4 includes "failed" in resume status check & sends concurrency without hardcoding model
                self.assertIn('latest_status in ("running", "stopped", "failed")', c4)
                self.assertIn('"concurrency": ECOGYM_CONCURRENCY', c4)
                resume_block = c4[c4.index("resume_body = {") : c4.index("if need_force:")]
                self.assertNotIn('"Sage-S2.1-Flash-Data"', resume_block)
                self.assertNotIn("Sage-S2.1-Flash-Data", resume_block)


if __name__ == "__main__":
    unittest.main()
