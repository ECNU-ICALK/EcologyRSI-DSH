"""Final delivery review regression tests (V32 holistic review & hardening).

Verifies:
  1. SSoT wave-based holdout reserve parity between ``Evolution._holdout_verify_reserve_seconds`` and
     ``Service.resumable`` via ``compute_holdout_verify_reserve_seconds``.
  2. ``Service.verify_evolution`` HTTP API parity for ``allow_mixed_scope`` (forward on sealed, 400 on
     non-sealed).
  3. Colab Mode A & Mode B templates: Cell 1 ``ver >= 16`` persist dir search (no ``<= 32`` ceiling)
     and Cell 4 automatic interrupted holdout-verification recovery (including incomplete holdout & 409
     handling).
  4. ``client.js`` ``RunSummary`` passes ``catalog`` into ``phaseOf(view, catalog)``.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.cli import build_parser, cmd_evolve_verify
from ecogym.episodes.judge import Limits
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import verify as verify_mod
from ecogym.evolution.evolver import EvolverTools
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import EvolveConfig, compute_holdout_verify_reserve_seconds
from ecogym.harness import Harness
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.service import AUTO_RESUME_DEADLINE_MARGIN_SECONDS, ApiError, Service
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_JS = REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
MODE_A_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
MODE_B_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"


def _seed_evo(
    ledger_path: Path,
    run_id: str,
    *,
    status: str = "stopped",
    stop_reason: str = "shutdown",
    holdout_tasks: int = 0,
    with_finished_round: bool = False,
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
                "label": "final-review-test",
                "config": cfg.to_dict(),
                "suite": {
                    "id": cfg.suite,
                    "title": "test",
                    "digest": "abc",
                    "train": [],
                    "holdout_tasks": holdout_tasks,
                },
                "seed": {"digest": "deadbeef0000", "name": "seed", "summary": "seed"},
                "owner": {"pid": 999999, "host": socket.gethostname()},
            },
        )
        if with_finished_round:
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "deadbeef0000"})
            ledger.append(
                run_id,
                "round_finished",
                {"generation": 0, "incumbent": "deadbeef0000", "incumbent_after": "deadbeef0000"},
            )
        if status == "stopped":
            ledger.append(run_id, "evolve_failed", {"error": "stopped", "stopped": True, "reason": stop_reason})
        elif status == "finished":
            ledger.append(
                run_id,
                "evolve_finished",
                {"seed": "deadbeef0000", "final": "deadbeef0000", "adoptions": 0, "episodes": 0},
            )


class TestWaveReserveSSoTAndVerifyParity(unittest.TestCase):
    def test_wave_holdout_reserve_parity_in_service_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            now = time.time()
            # Standard Colab config: minutes=35, concurrency=8, holdout_tasks=2 -> wave reserve = 35*60+900 = 3000s
            # Remaining = 2850s is > 2400+300=2700s (old static bug), yet < 3000+300=3300s (true wave reserve)!
            _seed_evo(
                lp,
                "evo:wave_blocked",
                status="stopped",
                stop_reason="shutdown",
                holdout_tasks=2,
                with_finished_round=True,
                config_overrides={
                    "minutes": 35.0,
                    "concurrency": 8,
                    "holdout_verify_reserve_seconds": 2400.0,
                    "auto_verify_on_finish": True,
                    "deadline_unix": now + 2850.0,
                },
            )
            # Same wave config with plenty of time (> 3000 + 300 = 3300s) -> resumable
            _seed_evo(
                lp,
                "evo:wave_allowed",
                status="stopped",
                stop_reason="shutdown",
                holdout_tasks=2,
                with_finished_round=True,
                config_overrides={
                    "minutes": 35.0,
                    "concurrency": 8,
                    "holdout_verify_reserve_seconds": 2400.0,
                    "auto_verify_on_finish": True,
                    "deadline_unix": now + 3600.0,
                },
            )
            # Low concurrency, 4 holdout tasks, 2 arms -> 4 waves * 45m + 15m = 195m -> capped at 5400s
            _seed_evo(
                lp,
                "evo:wave_capped",
                status="stopped",
                stop_reason="shutdown",
                holdout_tasks=4,
                with_finished_round=True,
                config_overrides={
                    "minutes": 45.0,
                    "concurrency": 2,
                    "holdout_verify_reserve_seconds": 2400.0,
                    "auto_verify_on_finish": True,
                    "deadline_unix": now + 5400.0 + AUTO_RESUME_DEADLINE_MARGIN_SECONDS - 60.0,
                },
            )

            svc = Service(lp)
            try:
                with Ledger(lp) as ledger:
                    v_blk = fold(ledger.events("evo:wave_blocked"))
                    v_ok = fold(ledger.events("evo:wave_allowed"))
                    v_cap = fold(ledger.events("evo:wave_capped"))
                cfg_blk = EvolveConfig.from_dict(v_blk["config"])
                cfg_cap = EvolveConfig.from_dict(v_cap["config"])
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("ECOGYM_HOLDOUT_RESERVE_MINUTES", None)
                    # V40 RC-P0-1 SSoT: C=8, 2 arms, 2 holdout -> target R=4 -> 2 waves -> 2*2100 + 900 = 5100s
                    self.assertEqual(
                        compute_holdout_verify_reserve_seconds(cfg_blk, v_blk, assume_two_arms=True),
                        5100.0,
                    )
                    self.assertEqual(
                        compute_holdout_verify_reserve_seconds(cfg_cap, v_cap, assume_two_arms=True),
                        5400.0,
                    )
                    self.assertIsNone(svc.resumable(v_blk))
                    self.assertEqual(svc.resumable(v_ok), "shutdown")
                    self.assertIsNone(svc.resumable(v_cap))

                # Env override ECOGYM_HOLDOUT_RESERVE_MINUTES=10 -> 600s -> wave_blocked becomes resumable
                with patch.dict(os.environ, {"ECOGYM_HOLDOUT_RESERVE_MINUTES": "10"}):
                    self.assertEqual(
                        compute_holdout_verify_reserve_seconds(cfg_blk, v_blk, assume_two_arms=True),
                        600.0,
                    )
                    self.assertEqual(svc.resumable(v_blk), "shutdown")

                # auto_verify_on_finish=False -> reserve=0 even with holdout tasks
                cfg_no_auto = EvolveConfig.from_dict({**v_blk["config"], "auto_verify_on_finish": False})
                self.assertEqual(
                    compute_holdout_verify_reserve_seconds(cfg_no_auto, v_blk, assume_two_arms=True),
                    0.0,
                )
                # Fallback when view["suite"] provides "holdout" list instead of "holdout_tasks" int
                v_list_suite = {**v_blk, "suite": {"id": "s", "holdout": ["h1", "h2"]}}
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("ECOGYM_HOLDOUT_RESERVE_MINUTES", None)
                    self.assertEqual(
                        compute_holdout_verify_reserve_seconds(cfg_blk, v_list_suite, assume_two_arms=True),
                        5100.0,
                    )
            finally:
                svc.close()

    def test_verify_evolution_forwards_allow_mixed_scope_and_rejects_on_non_sealed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evo(lp, "evo:ver1", status="finished")
            svc = Service(lp)
            try:
                # Reject allow_mixed_scope=True on holdout and adoptions
                for bad_kind in ("holdout", "adoptions"):
                    with self.assertRaises(ApiError) as ctx:
                        svc.verify_evolution("evo:ver1", {"kind": bad_kind, "allow_mixed_scope": True})
                    self.assertEqual(ctx.exception.status, HTTPStatus.BAD_REQUEST)

                # Forward allow_mixed_scope=True and default False on sealed
                calls: list[dict[str, Any]] = []
                done = threading.Event()

                def _fake_verify_sealed(
                    ledger_path: Path,
                    run_id: str,
                    stage: str,
                    *,
                    cancel: Any = None,
                    allow_mixed_scope: bool = False,
                ) -> dict[str, Any]:
                    calls.append({
                        "run_id": run_id,
                        "stage": stage,
                        "allow_mixed_scope": allow_mixed_scope,
                    })
                    done.set()
                    return {}

                with patch("ecogym.evolution.verify_sealed", side_effect=_fake_verify_sealed):
                    resp = svc.verify_evolution(
                        "evo:ver1",
                        {"kind": "sealed", "stage": "validation", "allow_mixed_scope": True},
                    )
                    self.assertEqual(resp, {"run_id": "evo:ver1", "verifying": "validation"})
                    self.assertTrue(done.wait(timeout=5.0))
                    # Wait for worker thread cleanup
                    for _ in range(50):
                        if not svc._alive("evo:ver1", verifying=True):
                            break
                        time.sleep(0.02)

                    done.clear()
                    resp2 = svc.verify_evolution("evo:ver1", {"kind": "sealed", "stage": "final_test"})
                    self.assertEqual(resp2, {"run_id": "evo:ver1", "verifying": "final_test"})
                    self.assertTrue(done.wait(timeout=5.0))
                    for _ in range(50):
                        if not svc._alive("evo:ver1", verifying=True):
                            break
                        time.sleep(0.02)

                self.assertEqual(
                    calls,
                    [
                        {"run_id": "evo:ver1", "stage": "validation", "allow_mixed_scope": True},
                        {"run_id": "evo:ver1", "stage": "final_test", "allow_mixed_scope": False},
                    ],
                )
            finally:
                svc.close()


class TestColabInterruptedHoldoutRecoveryAndPersistSearch(unittest.TestCase):
    def test_cell1_persist_search_supports_v33_plus_and_ignores_pre_v16(self) -> None:
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c1 = "".join(nb["cells"][1]["source"])
                tree = ast.parse(c1)
                fn_src = next(
                    ast.get_source_segment(c1, node)
                    for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_find_bundle_in_persist_dirs"
                )
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "EcologyRSI_Colab_Persist"
                    cur = root / "v34_cur_gh1"
                    v15 = root / "v15_old_gh1"
                    v31 = root / "v31_abc_gh1"
                    v33 = root / "v33_def_gh1"
                    for d in (cur, v15, v31, v33):
                        (d / "_bundles").mkdir(parents=True)
                    (v15 / "_bundles" / "only_v15.tar.gz").write_bytes(b"15")
                    (v31 / "_bundles" / "ecogym-data-all5.tar.gz").write_bytes(b"31")
                    (v33 / "_bundles" / "ecogym-data-all5.tar.gz").write_bytes(b"33")
                    ns: dict[str, Any] = {
                        "Path": Path,
                        "re": re,
                        "_PERSIST_ROOT": root,
                        "DRIVE_PERSIST_DIR": cur,
                    }
                    exec(compile(fn_src or "", f"{nb_path.name}:c1", "exec"), ns)
                    self.assertIsNone(ns["_find_bundle_in_persist_dirs"]("only_v15.tar.gz"))
                    self.assertEqual(
                        ns["_find_bundle_in_persist_dirs"]("ecogym-data-all5.tar.gz"),
                        v33 / "_bundles" / "ecogym-data-all5.tar.gz",
                    )

    def test_cell4_auto_triggers_holdout_verify_when_finished_and_unverified_or_incomplete(self) -> None:
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c4 = "".join(nb["cells"][4]["source"])
                tree = ast.parse(c4)
                # Extract Cell 4's top-level recovery/rollover helper defs and `if AUTO_START_IF_MISSING:` block
                # (which V45 LC-6d wraps inside `try: ... finally: INIT_SYNC`).
                helper_names = {
                    "_needs_holdout_recovery",
                    "_eligible_for_rollover",
                    "_format_effective_evo_label",
                    "_clamp_vm_deadline",
                    "_format_http_error",
                    "_print_rollover_deferred_notice",
                    "_report_rollover_outcomes",
                }
                helper_segs = [
                    ast.get_source_segment(c4, node)
                    for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name in helper_names
                ]
                start_if = next(
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and node.test.id == "AUTO_START_IF_MISSING"
                )
                start_seg = ast.get_source_segment(c4, start_if)
                assert start_seg is not None
                import textwrap

                block_src = "\n\n".join([*(s for s in helper_segs if s), textwrap.dedent(start_seg)])

                def _run_block(
                    latest_run: dict[str, Any],
                    *,
                    verify_409: bool = False,
                    _src: str = block_src,
                    _name: str = nb_path.name,
                ) -> list[tuple[str, str, Any]]:
                    api_calls: list[tuple[str, str, Any]] = []

                    def _fake_api(method: str, path: str, body: Any = None, timeout: float = 20.0) -> Any:
                        api_calls.append((method, path, body))
                        if verify_409 and path.endswith("/verify"):
                            raise urllib.error.HTTPError(path, 409, "Conflict", {}, io.BytesIO(b""))
                        return {"ok": True}

                    ns: dict[str, Any] = {
                        "AUTO_START_IF_MISSING": True,
                        "TARGET_EVOS": [("greenhouse.control.climate@1", "lbl")],
                        "by_suite": {"greenhouse.control.climate@1": [latest_run]},
                        "launched_count": 0,
                        "STAGGER_LAUNCH_SECONDS": 0,
                        "VM_BORN_FILE": Path("/tmp/unused_vm_born_ts"),
                        "VM_BORN_TS": time.time(),
                        "EVO_START_FILE": Path("/tmp/unused_evo_start_ts"),
                        "ECOGYM_COLAB_MAX_HOURS": 24.0,
                        "ECOGYM_VM_HARD_CAP_HOURS": 23.0,
                        "ECOGYM_MIN_ROLLOVER_VM_HOURS": 4.0,
                        "_VM_LIFECYCLE_FIELDS": {
                            "vm_born_ts": time.time(),
                            "vm_hard_cap_hours": 23.0,
                            "min_rollover_vm_hours": 4.0,
                        },
                        "_deferred_rollover_runs": set(),
                        "_startup_errors": [],
                        "ECOGYM_AUTO_ROLLOVER": False,
                        "ECOGYM_MAX_ROLLOVERS": 8,
                        "ECOGYM_CHAIN_HARNESS": "",
                        "ECOGYM_CONCURRENCY": 8,
                        "DOMAIN_EVOLVE_CFGS": {},
                        "os": os,
                        "re": __import__("re"),
                        "time": time,
                        "json": json,
                        "urllib": urllib,
                        "_api": _fake_api,
                    }
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(_src, f"{_name}:c4_block", "exec"), ns)
                    return api_calls

                expected_verify_body = {"kind": "holdout", "concurrency": 8, "force": True}
                # 1) Finished with holdout_tasks=2 and verified.holdout=False -> triggers POST /verify
                calls_unver = _run_block({
                    "run_id": "evo:fin1",
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": False, "sealed": [], "incomplete": []},
                })
                self.assertEqual(calls_unver, [("POST", "/api/evolutions/evo:fin1/verify", expected_verify_body)])

                # 2) Finished with incomplete holdout verification -> triggers POST /verify to finish missing tasks
                calls_inc = _run_block({
                    "run_id": "evo:fin2",
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": True, "sealed": [], "incomplete": ["holdout"]},
                })
                self.assertEqual(calls_inc, [("POST", "/api/evolutions/evo:fin2/verify", expected_verify_body)])

                # 3) Finished with complete holdout -> no verify call
                calls_done = _run_block({
                    "run_id": "evo:fin3",
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": True, "sealed": [], "incomplete": []},
                })
                self.assertEqual(calls_done, [])

                # 4) Finished and already verifying -> no duplicate verify call
                calls_busy = _run_block({
                    "run_id": "evo:fin4",
                    "status": "finished",
                    "active": False,
                    "verifying": True,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": False, "sealed": [], "incomplete": []},
                })
                self.assertEqual(calls_busy, [])

                # 5) 409 Conflict from /verify is swallowed gracefully
                calls_409 = _run_block(
                    {
                        "run_id": "evo:fin5",
                        "status": "finished",
                        "active": False,
                        "verifying": False,
                        "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                        "verified": {"holdout": False, "sealed": [], "incomplete": []},
                    },
                    verify_409=True,
                )
                self.assertEqual(calls_409, [("POST", "/api/evolutions/evo:fin5/verify", expected_verify_body)])

                # 6) Finished with holdout_tasks=0 -> never triggers /verify
                calls_no_holdout = _run_block({
                    "run_id": "evo:fin6",
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 0},
                    "verified": {"holdout": False, "sealed": [], "incomplete": []},
                })
                self.assertEqual(calls_no_holdout, [])

                # 7) Finished with permanent LeakageError recorded -> skip blind re-trigger
                calls_leak = _run_block({
                    "run_id": "evo:fin7",
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "error": "verification failed: LeakageError: holdout isolation violated",
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": False, "sealed": [], "incomplete": []},
                })
                self.assertEqual(calls_leak, [])


class TestClientJsRunSummaryCatalogPropagation(unittest.TestCase):
    def test_run_summary_passes_catalog_to_phase_of(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")
        js = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};
const React = {
  Fragment: Symbol("Fragment"),
  Component: class {},
  createElement: (type, props, ...children) => ({
    type, props: props || {}, children: children.flat(Infinity),
  }),
  useState: (init) => [typeof init === "function" ? init() : init, () => {}],
  useEffect: () => {},
  useMemo: (fn) => fn(),
  useRef: (v) => ({ current: v }),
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
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage, URL, URLSearchParams,
  fetch: async () => ({
    ok: true, status: 200, headers: { get: () => "application/json" },
    json: async () => ({}), text: async () => "{}",
  }),
  console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { RunSummary, phaseOf }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;
const renderText = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  if (typeof node.type === "function") return renderText(node.type({ ...(node.props || {}), children: node.children }));
  return (node.children || []).map(renderText).join(" ");
};
const liveView = {
  run_id: "evo:live1",
  status: "running",
  active: true,
  suite: { id: "s1", title: "Suite", train: ["t1", "t2"] },
  seed: { digest: "aaa", name: "seed" },
  incumbent: "aaa",
  config: { generations: 5, candidates: 2, repeats: 2, relay_stages: 2, evolver_minutes: 60 },
  rounds: [{ generation: 1, finished: false, relay_stages: [{ stage: 1, finished: false }] }],
  adoptions: [],
};
const txt30 = renderText(exp.RunSummary({ view: liveView, catalog: { min_stage_minutes: 30 }, go: () => {} }));
const txt40 = renderText(exp.RunSummary({ view: liveView, catalog: { min_stage_minutes: 40 }, go: () => {} }));
process.stdout.write(JSON.stringify({ txt30, txt40 }));
"""
        proc = subprocess.run(
            [node, "-e", js, str(CLIENT_JS)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        out = json.loads(proc.stdout)
        # With min_stage_minutes=30, 60/30=2 stages -> headline reports relay stage 1/2
        self.assertIn("接力阶段 1/2", out["txt30"])
        # With min_stage_minutes=40, floor(60/40)=1 stage -> non-relay headline (no 1/2)
        self.assertNotIn("接力阶段 1/2", out["txt40"])

    def test_verification_and_versions_table_handle_infra_invalid_holdout(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")
        js = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};
const React = {
  Fragment: Symbol("Fragment"),
  Component: class {},
  createElement: (type, props, ...children) => ({
    type, props: props || {}, children: children.flat(Infinity),
  }),
  useState: (init) => [typeof init === "function" ? init() : init, () => {}],
  useEffect: () => {},
  useMemo: (fn) => fn(),
  useRef: (v) => ({ current: v }),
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
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage, URL, URLSearchParams,
  fetch: async () => ({
    ok: true, status: 200, headers: { get: () => "application/json" },
    json: async () => ({}), text: async () => "{}",
  }),
  console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { Verification, VersionsTable, MISSING_REASONS }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;
const renderText = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  if (typeof node.type === "function") return renderText(node.type({ ...(node.props || {}), children: node.children }));
  return (node.children || []).map(renderText).join(" ");
};
const holdoutBody = {
  tasks: ["h1", "h2"],
  complete: false,
  means: { seed: 0.25 },
  missing: [{ version: "seed", task: "h1", reason: "infra_invalid_episode", detail: "provider_starved" }],
  versions: {
    seed: {
      digest: "aaa",
      episodes: {
        h1: { episode: "ep:bad", status: "timeout", score: -0.912, infra_valid: false },
        h2: { episode: "ep:ok", status: "finished", score: 0.25 },
      },
    },
  },
};
const view = {
  run_id: "evo:inv1",
  status: "finished",
  active: false,
  verifying: false,
  suite: { holdout_tasks: 2 },
  gates: { test: "signed_rank" },
  verification: { holdout: holdoutBody, sealed: {} },
};
const vText = renderText(exp.Verification({ view, catalog: { tasks: [] }, ask: async () => false, act: () => {} }));
const tText = renderText(exp.VersionsTable({ body: holdoutBody, field: "episodes", catalog: { tasks: [] } }));
process.stdout.write(JSON.stringify({
  vText,
  tText,
  missingLabel: exp.MISSING_REASONS.infra_invalid_episode || null,
}));
"""
        proc = subprocess.run(
            [node, "-e", js, str(CLIENT_JS)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        out = json.loads(proc.stdout)
        self.assertIsNotNone(out["missingLabel"])
        self.assertIn("1 个任务没有可用成绩", out["vText"])
        self.assertIn("+0.250", out["tText"])
        self.assertNotIn("-0.912", out["tText"])


class TestHoldoutRecoveryForceErrorsAndDedupMetrics(unittest.TestCase):
    def test_verify_holdout_force_reclaims_preempted_vm_and_dead_same_host_pid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lp = root / "ledger.sqlite3"
            pred_ok = root / "ok.npz"
            pred_ok.write_bytes(b"ok-pred")
            cfg = EvolveConfig(
                suite="greenhouse.wide.climate@2",
                model="token-plan/Sage-S2.1-Flash",
                evolver_model="token-plan/Sage-S2.1-Flash",
                minutes=35.0,
                concurrency=4,
                auto_verify_on_finish=True,
            )
            with Ledger(lp) as db:
                db.append("evo:preempt", "evolve_started", {
                    "label": "vm-preempt",
                    "config": cfg.to_dict(),
                    "suite": {"id": cfg.suite, "title": "t", "digest": "sdig", "train": [], "holdout_tasks": 2},
                    "seed": {"digest": "seed1234", "name": "seed", "summary": "seed"},
                })
                db.append("evo:preempt", "evolve_finished", {
                    "seed": "seed1234", "final": "seed1234", "adoptions": 0, "episodes": 0,
                })
                # Task h1: already completed validly on VM #1 -> MUST be reused even with force=True
                assert db.claim_exposure("exp-h1", task="h1", stage="holdout", method="seed1234", run_id="evo:preempt")
                db.append("ep:h1_done", "episode_started", {
                    "task_id": "h1",
                    "harness": {"digest": "seed1234"},
                    "model": cfg.model,
                    "minutes": cfg.minutes,
                    "tokens": cfg.tokens,
                    "local_selection": cfg.local_selection,
                    "context": {
                        "evolution": "evo:preempt", "role": "holdout", "version": "seed",
                        "exposure": "exp-h1", "attempt": 0,
                    },
                })
                db.append("ep:h1_done", "episode_scored", {
                    "digest": "prog1", "score": 0.4, "interval": None,
                    "predictions": "ok.npz", "predictions_digest": verify_mod.file_digest(pred_ok),
                    "judge_protocol": verify_mod.JUDGE_PROTOCOL, "status": "ok",
                })
                db.append("ep:h1_done", "episode_finished", {
                    "status": "finished", "trajectory": {"dir": str(root)},
                })
                # Task h2: VM #1 died mid-episode (remote host, status="running")
                assert db.claim_exposure("exp-h2", task="h2", stage="holdout", method="seed1234", run_id="evo:preempt")
                db.append("ep:h2_orphan", "episode_started", {
                    "task_id": "h2",
                    "harness": {"digest": "seed1234"},
                    "model": cfg.model,
                    "minutes": cfg.minutes,
                    "tokens": cfg.tokens,
                    "local_selection": cfg.local_selection,
                    "owner": {"pid": 424242, "host": "dead-colab-vm-1"},
                    "context": {
                        "evolution": "evo:preempt", "role": "holdout", "version": "seed",
                        "exposure": "exp-h2", "attempt": 0,
                    },
                })

            fake_suite = SimpleNamespace(
                id=cfg.suite,
                digest="sdig",
                gates=SimpleNamespace(
                    require_probes=False, min_probe_pass_rate=None, max_diagnostic_violation_rate=None
                ),
                tasks=lambda part: [SimpleNamespace(id="h1"), SimpleNamespace(id="h2")] if part == "holdout" else [],
            )

            def _open(tid: str, benches: dict[str, Any]) -> None:
                benches[tid] = SimpleNamespace(task=SimpleNamespace(id=tid, probes=None, diagnostics=None))

            ran_tasks: list[str] = []

            def _fake_run(ep_cfg: Any, ledger_path: Path, **kwargs: Any) -> dict[str, Any]:
                ran_tasks.append(ep_cfg.task)
                p = root / f"{ep_cfg.task}_new.npz"
                p.write_bytes(b"recovered")
                return {
                    "episode": f"ep:{ep_cfg.task}_new",
                    "task": ep_cfg.task,
                    "harness": ep_cfg.harness,
                    "status": "finished",
                    "predictions": str(p),
                    "score": 0.6,
                    "scored": {
                        "interval": None,
                        "judge_protocol": verify_mod.JUDGE_PROTOCOL,
                        "predictions_digest": verify_mod.file_digest(p),
                        "status": "ok",
                    },
                }

            with (
                patch.object(verify_mod, "suite_spec", return_value=fake_suite),
                patch.object(verify_mod, "_open", side_effect=_open),
                patch.object(verify_mod, "exposure_key", side_effect=lambda b, *a, **kw: f"exp-{b.task.id}"),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "load_predictions", return_value=object()),
                patch.object(verify_mod, "_compare", return_value=None),
                patch.object(verify_mod, "run_episode", side_effect=_fake_run),
            ):
                # Without force, remote-host running episode is still protected
                with self.assertRaises(PermissionError):
                    verify_mod.verify_holdout(lp, "evo:preempt", concurrency=1, force=False)
                self.assertEqual(ran_tasks, [])

                # With force=True, h1 is reused (never re-run) and h2 is immediately recovered!
                body = verify_mod.verify_holdout(lp, "evo:preempt", concurrency=1, force=True)
                self.assertTrue(body["complete"])
                self.assertEqual(ran_tasks, ["h2"])
                self.assertEqual(body["versions"]["seed"]["episodes"]["h1"]["episode"], "ep:h1_done")
                self.assertEqual(body["versions"]["seed"]["episodes"]["h2"]["episode"], "ep:h2_new")
                self.assertAlmostEqual(body["means"]["seed"], 0.5)

    def test_verify_holdout_same_host_dead_pid_and_unstarted_claim_force(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lp = root / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="greenhouse.wide.climate@2",
                model="token-plan/Sage-S2.1-Flash",
                evolver_model="token-plan/Sage-S2.1-Flash",
                minutes=35.0,
                concurrency=2,
            )
            with Ledger(lp) as db:
                db.append("evo:samehost", "evolve_started", {
                    "label": "same-host-crash",
                    "config": cfg.to_dict(),
                    "suite": {"id": cfg.suite, "title": "t", "digest": "sdig", "train": [], "holdout_tasks": 1},
                    "seed": {"digest": "seed1234", "name": "seed", "summary": "seed"},
                })
                db.append("evo:samehost", "evolve_finished", {
                    "seed": "seed1234", "final": "seed1234", "adoptions": 0, "episodes": 0,
                })
                assert db.claim_exposure("exp-h1", task="h1", stage="holdout", method="seed1234", run_id="evo:samehost")
                db.append("ep:dead_local", "episode_started", {
                    "task_id": "h1",
                    "harness": {"digest": "seed1234"},
                    "model": cfg.model,
                    "minutes": cfg.minutes,
                    "tokens": cfg.tokens,
                    "local_selection": cfg.local_selection,
                    "owner": {"pid": 99999999, "host": socket.gethostname()},
                    "context": {
                        "evolution": "evo:samehost", "role": "holdout", "version": "seed",
                        "exposure": "exp-h1", "attempt": 0,
                    },
                })
                # Second run: unstarted claim (no episode_started yet) within CLAIM_GRACE
                db.append("evo:unstarted", "evolve_started", {
                    "label": "unstarted-claim",
                    "config": cfg.to_dict(),
                    "suite": {"id": cfg.suite, "title": "t", "digest": "sdig", "train": [], "holdout_tasks": 1},
                    "seed": {"digest": "seed5678", "name": "seed", "summary": "seed"},
                })
                db.append("evo:unstarted", "evolve_finished", {
                    "seed": "seed5678", "final": "seed5678", "adoptions": 0, "episodes": 0,
                })
                assert db.claim_exposure(
                    "exp-u1", task="h1", stage="holdout", method="seed5678", run_id="evo:unstarted"
                )

            fake_suite = SimpleNamespace(
                id=cfg.suite,
                digest="sdig",
                gates=SimpleNamespace(
                    require_probes=False, min_probe_pass_rate=None, max_diagnostic_violation_rate=None
                ),
                tasks=lambda part: [SimpleNamespace(id="h1")] if part == "holdout" else [],
            )

            def _open(tid: str, benches: dict[str, Any]) -> None:
                benches[tid] = SimpleNamespace(task=SimpleNamespace(id=tid, probes=None, diagnostics=None))

            def _fake_run(ep_cfg: Any, ledger_path: Path, **kwargs: Any) -> dict[str, Any]:
                p = root / f"{ep_cfg.harness}_h1.npz"
                p.write_bytes(b"ok")
                return {
                    "episode": f"ep:{ep_cfg.harness}_ok",
                    "task": ep_cfg.task,
                    "harness": ep_cfg.harness,
                    "status": "finished",
                    "predictions": str(p),
                    "score": 0.35,
                    "scored": {
                        "interval": None,
                        "judge_protocol": verify_mod.JUDGE_PROTOCOL,
                        "predictions_digest": verify_mod.file_digest(p),
                        "status": "ok",
                    },
                }

            with (
                patch.object(verify_mod, "suite_spec", return_value=fake_suite),
                patch.object(verify_mod, "_open", side_effect=_open),
                patch.object(verify_mod, "_pid_alive", return_value=False),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "load_predictions", return_value=object()),
                patch.object(verify_mod, "_compare", return_value=None),
                patch.object(verify_mod, "run_episode", side_effect=_fake_run),
            ):
                # Same-host dead PID recovers automatically even with force=False
                with patch.object(verify_mod, "exposure_key", return_value="exp-h1"):
                    res1 = verify_mod.verify_holdout(lp, "evo:samehost", concurrency=1, force=False)
                self.assertTrue(res1["complete"])

                # Unstarted claim blocks without force, recovers immediately with force=True
                with patch.object(verify_mod, "exposure_key", return_value="exp-u1"):
                    with self.assertRaises(PermissionError):
                        verify_mod.verify_holdout(lp, "evo:unstarted", concurrency=1, force=False)
                    res2 = verify_mod.verify_holdout(lp, "evo:unstarted", concurrency=1, force=True)
                self.assertTrue(res2["complete"])

    def test_verify_means_excludes_infra_invalid_and_unusable_entries(self) -> None:
        means = verify_mod._means({
            "seed": {
                "t1": {"score": -0.95, "infra_valid": False, "score_status": "ok"},
                "t2": {"score": -0.80, "score_status": "timeout", "score_rejudged": False},
                "t3": {"score": 0.30, "score_status": "ok"},
                "t4": {"score": float("nan"), "score_status": "ok"},
            },
            "final": {
                "t1": {"score": -0.50, "infra_valid": False},
            },
        })
        self.assertAlmostEqual(means["seed"], 0.30)
        self.assertIsNone(means["final"])

    def test_service_verify_forwards_force_concurrency_and_evolutions_surfaces_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evo(lp, "evo:ver2", status="finished", holdout_tasks=2)
            svc = Service(lp)
            try:
                # Reject force / concurrency on non-holdout kinds and invalid concurrency values
                for bad_body in (
                    {"kind": "sealed", "stage": "validation", "force": True},
                    {"kind": "adoptions", "force": True},
                    {"kind": "sealed", "stage": "validation", "concurrency": 4},
                    {"kind": "holdout", "concurrency": 0},
                    {"kind": "holdout", "concurrency": "abc"},
                ):
                    with self.assertRaises(ApiError) as ctx:
                        svc.verify_evolution("evo:ver2", bad_body)
                    self.assertEqual(ctx.exception.status, HTTPStatus.BAD_REQUEST)

                seen: list[dict[str, Any]] = []
                done = threading.Event()

                def _fake_holdout(
                    ledger_path: Path,
                    run_id: str,
                    *,
                    concurrency: int | None = None,
                    cancel: Any = None,
                    force: bool = False,
                ) -> dict[str, Any]:
                    seen.append({"run_id": run_id, "concurrency": concurrency, "force": force})
                    done.set()
                    if force and concurrency == 99:
                        raise RuntimeError("boom_verify")
                    return {}

                with patch("ecogym.evolution.verify_holdout", side_effect=_fake_holdout):
                    svc.verify_evolution("evo:ver2", {"kind": "holdout", "concurrency": 6, "force": True})
                    self.assertTrue(done.wait(timeout=5.0))
                    for _ in range(50):
                        if not svc._alive("evo:ver2", verifying=True):
                            break
                        time.sleep(0.02)
                    self.assertEqual(seen[-1], {"run_id": "evo:ver2", "concurrency": 6, "force": True})

                    # Trigger background failure and verify GET /api/evolutions surfaces the error too
                    done.clear()
                    svc.verify_evolution("evo:ver2", {"kind": "holdout", "concurrency": 99, "force": True})
                    self.assertTrue(done.wait(timeout=5.0))
                    for _ in range(50):
                        if not svc._alive("evo:ver2", verifying=True):
                            break
                        time.sleep(0.02)
                listing = svc.evolutions()
                detail = svc.evolution("evo:ver2")
                self.assertIn("boom_verify", str(listing[0].get("error") or ""))
                self.assertIn("boom_verify", str(detail.get("error") or ""))
            finally:
                svc.close(timeout=2.0)

    def test_cli_evolve_verify_force_concurrency_and_hides_infra_invalid_cells(self) -> None:
        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_evo(lp, "evo:cliv1", status="finished", holdout_tasks=2)
            ns_ok = parser.parse_args([
                "evolve", "verify", "evo:cliv1", "--holdout", "--force", "--concurrency", "4",
                "--ledger", str(lp),
            ])
            captured: dict[str, Any] = {}

            def _fake_vh(
                ledger_path: Path,
                run_id: str,
                *,
                concurrency: int | None = None,
                force: bool = False,
            ) -> dict[str, Any]:
                captured.update(run_id=run_id, concurrency=concurrency, force=force)
                return {
                    "versions": {
                        "seed": {
                            "digest": "deadbeef0000",
                            "episodes": {
                                "h1": {
                                    "status": "timeout",
                                    "score": -0.999,
                                    "infra_valid": False,
                                    "score_status": "ok",
                                },
                                "h2": {"status": "finished", "score": 0.421, "score_status": "ok"},
                            },
                        },
                    },
                    "means": {"seed": 0.421},
                    "complete": False,
                    "missing": [{"version": "seed", "task": "h1", "reason": "infra_invalid_episode"}],
                }

            buf = io.StringIO()
            with patch("ecogym.evolution.verify_holdout", side_effect=_fake_vh), contextlib.redirect_stdout(buf):
                rc = cmd_evolve_verify(ns_ok)
            self.assertEqual(rc, 0)
            self.assertEqual(captured, {"run_id": "evo:cliv1", "concurrency": 4, "force": True})
            out = buf.getvalue()
            self.assertIn("h2 +0.421", out)
            self.assertNotIn("-0.999", out)

            ns_bad = parser.parse_args([
                "evolve", "verify", "evo:cliv1", "--sealed", "validation", "--force", "--ledger", str(lp),
            ])
            with self.assertRaises(SystemExit):
                cmd_evolve_verify(ns_bad)

    def test_train_standalone_model_dedup_hit_preserves_cached_probe_and_diag_metrics(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="s.dd_probe@1", dataset="g1"),
            frame=synthetic_frame(days=45, seed=7),
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arts = ArtifactStore(root / "arts")
            inc_dir = root / "inc"
            (inc_dir / "template").mkdir(parents=True)
            (inc_dir / "harness.toml").write_text(
                'name = "inc"\nsummary = "test inc"\n\n[agent]\nmodel = "deepseek-v4-flash"\n',
                encoding="utf-8",
            )
            (inc_dir / "instructions.md").write_text("# inc\n", encoding="utf-8")
            (inc_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n    def fit(self, *a, **kw): pass\n    def forecast(self, *a, **kw): return {}\n",
                encoding="utf-8",
            )
            h_inc = Harness.load(inc_dir)
            (root / "work" / "evidence").mkdir(parents=True, exist_ok=True)

            class _FakeBroker:
                def __init__(self) -> None:
                    self.calls = 0

                def train_standalone(self, **kwargs: Any) -> dict[str, Any]:
                    self.calls += 1
                    buf = io.BytesIO()
                    np.savez(buf, w=np.ones((2,), dtype=np.float32))
                    man = arts.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=buf.getvalue(),
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=list(kwargs["train_tasks"]),
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        code_digest="b" * 64,
                        metrics={"val_loss": 0.1},
                        device_used="cpu",
                    )
                    return {"artifact_digest": man["digest"], "manifest": man, "device_used": "cpu"}

            broker = _FakeBroker()
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_pretrained_enabled=False,
                model_max_trains_per_gen=4,
                model_device="cpu",
            )
            ctx = ModelToolsContext(config=cfg, artifacts=arts, broker=broker, train_budget_remaining=4)
            tools = EvolverTools(
                root=root,
                incumbent=h_inc,
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=ctx,
            )
            eval_calls = 0

            def _fake_probe_eval(*_a: Any, scope: str = "full", **_kw: Any) -> dict[str, Any]:
                nonlocal eval_calls
                eval_calls += 1
                return {
                    "status": "ok",
                    "scope": scope,
                    "mean": 0.42,
                    "gain": 0.05,
                    "probes": {
                        "pass_rate": 0.9167,
                        "passed": True,
                        "all_probes_passed": False,
                        "evaluated_tasks": 8,
                    },
                    "task_diagnostics": {"s.dd_probe@1": {"violation_rate": 0.01}},
                }

            fake_prep = ({"X_train": np.zeros((4, 2)), "y_train": np.zeros((4, 1))}, False, {"control_blind": False})
            with evolver_mod._STANDALONE_TRAIN_DEDUP_LOCK:
                evolver_mod._STANDALONE_TRAIN_CACHE.clear()
            with (
                patch.object(tools, "_prepare_standalone_train_data", return_value=fake_prep),
                patch.object(tools, "_evaluate_probe_template", side_effect=_fake_probe_eval),
            ):
                r1 = tools.train_standalone_model(
                    name="m_probe_full",
                    kind="tabular_regressor",
                    trainer_or_script="tabm",
                    config={"seed": 11},
                    control_blind=False,
                    eval_scope="full",
                )
                r2 = tools.train_standalone_model(
                    name="m_probe_dup",
                    kind="tabular_regressor",
                    trainer_or_script="tabm",
                    config={"seed": 11},
                    control_blind=False,
                    eval_scope="fast",
                )
            self.assertEqual(broker.calls, 1)
            self.assertEqual(eval_calls, 1)
            self.assertTrue(r2.get("dedup_hit"))
            self.assertEqual(r1["artifact_digest"], r2["artifact_digest"])
            ev2 = r2["evaluation"]
            self.assertTrue(ev2.get("dedup_reused"))
            self.assertAlmostEqual(ev2["probe_pass_rate"], 0.9167, places=4)
            self.assertTrue(ev2["probe_passed"])
            self.assertFalse(ev2["all_probes_passed"])
            self.assertEqual(ev2["probe_evaluated_tasks"], 8)
            self.assertEqual(ev2["probes"]["pass_rate"], 0.9167)
            self.assertTrue(ev2["probes"]["passed"])
            self.assertEqual(ev2["probes"]["evaluated_tasks"], 8)
            self.assertIn("s.dd_probe@1", ev2["task_diagnostics"])


if __name__ == "__main__":
    unittest.main()
