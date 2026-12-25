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
from typing import Any
from unittest.mock import patch

from ecogym.evolution.fold import fold
from ecogym.evolution.loop import EvolveConfig, compute_holdout_verify_reserve_seconds
from ecogym.kernel.ledger import Ledger
from ecogym.service import AUTO_RESUME_DEADLINE_MARGIN_SECONDS, ApiError, Service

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
                    self.assertEqual(
                        compute_holdout_verify_reserve_seconds(cfg_blk, v_blk, assume_two_arms=True),
                        3000.0,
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
                        3000.0,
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
                # Extract the `if AUTO_START_IF_MISSING:` block from Cell 4 and execute it directly against mock _api
                start_if = next(
                    node
                    for node in tree.body
                    if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and node.test.id == "AUTO_START_IF_MISSING"
                )
                block_src = ast.get_source_segment(c4, start_if)
                assert block_src is not None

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
                        "ECOGYM_COLAB_MAX_HOURS": 10.5,
                        "ECOGYM_CONCURRENCY": 8,
                        "DOMAIN_EVOLVE_CFGS": {},
                        "os": os,
                        "time": time,
                        "json": json,
                        "urllib": urllib,
                        "_api": _fake_api,
                    }
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(_src, f"{_name}:c4_block", "exec"), ns)
                    return api_calls

                # 1) Finished with holdout_tasks=2 and verified.holdout=False -> triggers POST /verify
                calls_unver = _run_block({
                    "run_id": "evo:fin1",
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": False, "sealed": [], "incomplete": []},
                })
                self.assertEqual(calls_unver, [("POST", "/api/evolutions/evo:fin1/verify", {"kind": "holdout"})])

                # 2) Finished with incomplete holdout verification -> triggers POST /verify to finish missing tasks
                calls_inc = _run_block({
                    "run_id": "evo:fin2",
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": True, "sealed": [], "incomplete": ["holdout"]},
                })
                self.assertEqual(calls_inc, [("POST", "/api/evolutions/evo:fin2/verify", {"kind": "holdout"})])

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
                self.assertEqual(calls_409, [("POST", "/api/evolutions/evo:fin5/verify", {"kind": "holdout"})])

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


if __name__ == "__main__":
    unittest.main()
