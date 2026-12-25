"""Comprehensive unit tests covering every V16 final-review fix (P0-3 through P2-17)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from ecogym.cli import _model_tool_kwargs, build_parser
from ecogym.domains import load_domains
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import acquire, broker
from ecogym.episodes.models.acquire import (
    _CORE_PROTECTED_PACKAGES,
    AcquiredResourceRegistry,
    _model_registry_key,
    _run_subprocess_bounded,
    _tree_stats,
    download_model_weights,
    install_model_package,
)
from ecogym.episodes.models.artifacts import scan_harness_model_tools
from ecogym.episodes.models.broker import ModelBroker, _read_pipe_line_bounded, _ResidentWorker
from ecogym.episodes.models.client_shim import _CLIENT_SHIM_SOURCE
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.workspace import boundaries as workspace_bounds
from ecogym.episodes.workspace import task_brief
from ecogym.evaluation.suite import evaluate_probe_gate
from ecogym.evolution import evolver, verify
from ecogym.evolution.discovery import AUTONOMOUS_MODE_B_DISCOVERY_PROMPT, method_guidance
from ecogym.evolution.evolver import EvolverTools, render_acquired_resources_md
from ecogym.evolution.experience import extract_change_profile
from ecogym.evolution.fold import fold
from ecogym.evolution.pareto import extract_model_families, operator_schedule_section
from ecogym.harness import Harness
from ecogym.kernel.ledger import Event, Ledger
from ecogym.service import Service
from ecogym.task.suite import SuiteGates, suite_specs
from tests.ecogym.helpers import synthetic_bench, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[2]
CLIENT_JS = REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"


class _FakeSandboxWorker:
    """Deterministic fake _SandboxedInferenceWorker for testing ref-counted LRU eviction races."""

    def __init__(self, key: str, events: list[str]) -> None:
        self.key = key
        self.events = events
        self._closed = False
        self.stopped = threading.Event()
        self.stop_calls = 0

    def is_alive(self) -> bool:
        return not self._closed

    def stop(self) -> None:
        self._closed = True
        self.stop_calls += 1
        self.stopped.set()
        self.events.append(f"stop:{self.key}")


class BrokerLruPipeAndRecycleTests(unittest.TestCase):
    """P0-3 & P1-11: ref-counted sandbox worker LRU, select() pipe reader, and worker recycling."""

    def test_refcounted_sandbox_lru_defers_stop_until_inflight_releases_and_respawns(self) -> None:
        b = ModelBroker()
        events: list[str] = []
        created: dict[str, list[_FakeSandboxWorker]] = {}

        def _factory(key: str):
            def _make() -> _FakeSandboxWorker:
                w = _FakeSandboxWorker(key, events)
                created.setdefault(key, []).append(w)
                events.append(f"create:{key}#{len(created[key])}")
                return w

            return _make

        with patch.object(broker, "_SANDBOX_INFER_LRU_MAX", 2):
            # Thread A borrows k1 and holds it across evictions triggered by k2 and k3
            borrowed_k1 = threading.Event()
            release_k1 = threading.Event()
            thread_a_errors: list[BaseException] = []
            k1_worker_ref: list[_FakeSandboxWorker] = []

            def _thread_a() -> None:
                try:
                    with b._borrow_sandbox_worker(("custom", "k1"), _factory("k1")) as w1:
                        k1_worker_ref.append(w1)
                        borrowed_k1.set()
                        release_k1.wait(timeout=5.0)
                        # While still borrowed, worker MUST NOT have been stopped!
                        self.assertFalse(w1.stopped.is_set(), "Worker stopped while borrowed by another thread!")
                except BaseException as exc:  # pragma: no cover
                    thread_a_errors.append(exc)

            ta = threading.Thread(target=_thread_a)
            ta.start()
            self.assertTrue(borrowed_k1.wait(timeout=5.0))

            # Insert k2 and k3 -> evicts idle k2 or busy k1 cleanly so LRU stays <= 2!
            # First borrow k2 (hold it briefly while k3 enters so k1 is definitely evicted while busy)
            borrowed_k2 = threading.Event()
            release_k2 = threading.Event()
            k2_worker_ref: list[_FakeSandboxWorker] = []

            def _thread_b() -> None:
                with b._borrow_sandbox_worker(("custom", "k2"), _factory("k2")) as w2:
                    k2_worker_ref.append(w2)
                    borrowed_k2.set()
                    release_k2.wait(timeout=5.0)

            tb = threading.Thread(target=_thread_b)
            tb.start()
            self.assertTrue(borrowed_k2.wait(timeout=5.0))

            # Both k1 and k2 are in-use when k3 arrives -> oldest (k1) is evicted from LRU & retired (NOT stopped!)
            with b._borrow_sandbox_worker(("model_def", "k3"), _factory("k3")) as w3:
                self.assertIsNotNone(w3)

            self.assertLessEqual(len(b._sandbox_infer_lru), 2)
            self.assertNotIn(("custom", "k1"), b._sandbox_infer_lru)
            w1 = k1_worker_ref[0]
            self.assertFalse(w1.stopped.is_set(), "Evicted busy worker must NOT stop before borrower exits")
            self.assertIn(id(w1), b._sandbox_infer_retired)

            # Release Thread B (k2 stays in LRU) and Thread A (retired k1 stops immediately!)
            release_k2.set()
            tb.join(timeout=5.0)
            release_k1.set()
            ta.join(timeout=5.0)
            self.assertFalse(thread_a_errors, thread_a_errors)
            self.assertTrue(w1.stopped.is_set())
            self.assertEqual(w1.stop_calls, 1)
            self.assertNotIn(id(w1), b._sandbox_infer_retired)

            # Borrowing k1 again lazily respawns a fresh worker and evicts idle k2 immediately
            with b._borrow_sandbox_worker(("custom", "k1"), _factory("k1")) as w1_new:
                self.assertIsNot(w1_new, w1)
                self.assertEqual(len(created["k1"]), 2)
            self.assertTrue(created["k2"][0].stopped.is_set())
            self.assertLessEqual(len(b._sandbox_infer_lru), 2)
            b.close()
            self.assertTrue(created["k3"][0].stopped.is_set())
            self.assertTrue(created["k1"][1].stopped.is_set())

    def test_read_pipe_line_bounded_uses_select_with_zero_threads_and_enforces_limits(self) -> None:
        r_fd, w_fd = os.pipe()
        r_stream = os.fdopen(r_fd, "rb", buffering=0)
        buf = bytearray()
        cancelled_cb = MagicMock()
        try:
            os.write(w_fd, b'{"ok": 1}\n{"ok": 2}\n')
            with patch("threading.Thread", side_effect=AssertionError("must not spawn OS thread")):
                done1, l1 = _read_pipe_line_bounded(
                    r_stream, buf, timeout=1.0, cancel=None, on_cancel=cancelled_cb, cancel_msg="cancelled"
                )
                done2, l2 = _read_pipe_line_bounded(
                    r_stream, buf, timeout=1.0, cancel=None, on_cancel=cancelled_cb, cancel_msg="cancelled"
                )
            self.assertTrue(done1)
            self.assertEqual(l1, b'{"ok": 1}\n')
            self.assertTrue(done2)
            self.assertEqual(l2, b'{"ok": 2}\n')

            # Timeout on empty open pipe returns (False, None) without spawning threads
            with patch("threading.Thread", side_effect=AssertionError("must not spawn OS thread")):
                done_to, l_to = _read_pipe_line_bounded(
                    r_stream, buf, timeout=0.5, cancel=None, on_cancel=cancelled_cb, cancel_msg="cancelled"
                )
            self.assertFalse(done_to)
            self.assertIsNone(l_to)

            # Cancellation fires on_cancel and raises RuntimeError without spawning threads
            ev = threading.Event()
            ev.set()
            with (
                patch("threading.Thread", side_effect=AssertionError("must not spawn OS thread")),
                self.assertRaises(RuntimeError),
            ):
                _read_pipe_line_bounded(
                    r_stream, buf, timeout=1.0, cancel=ev, on_cancel=cancelled_cb, cancel_msg="cancelled"
                )
            cancelled_cb.assert_called_once()

            # Clean EOF returns (True, b"")
            os.close(w_fd)
            w_fd = -1
            buf.clear()
            with patch("threading.Thread", side_effect=AssertionError("must not spawn OS thread")):
                done_eof, l_eof = _read_pipe_line_bounded(
                    r_stream, buf, timeout=1.0, cancel=None, on_cancel=cancelled_cb, cancel_msg="cancelled"
                )
            self.assertTrue(done_eof)
            self.assertEqual(l_eof, b"")
        finally:
            r_stream.close()
            if w_fd >= 0:
                os.close(w_fd)

    def test_resident_worker_and_broker_recycle_after_package_install(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ipc_root = Path(tmp)
            b = ModelBroker()
            w_idle = _ResidentWorker(Path(sys.executable), "cpu", ipc_root)
            w_busy = _ResidentWorker(Path(sys.executable), "cuda", ipc_root)
            fake_proc_idle = MagicMock()
            fake_proc_idle.poll.return_value = None
            fake_proc_busy = MagicMock()
            fake_proc_busy.poll.return_value = None
            w_idle._proc = fake_proc_idle
            w_busy._proc = fake_proc_busy
            b._worker = w_idle
            b._gpu_worker = w_busy

            # Hold busy worker's lock so recycle defers stopping it
            self.assertTrue(w_busy._lock.acquire(blocking=False))
            try:
                stats = b.recycle_workers_after_package_install()
            finally:
                w_busy._lock.release()

            self.assertEqual(stats["resident_recycled"], 1)
            self.assertEqual(stats["resident_deferred"], 1)
            self.assertIsNone(w_idle._proc)
            self.assertTrue(w_busy._pending_recycle)
            b.close()

    def test_broker_recycle_defers_while_active_session_holds_handles_and_recycles_on_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ipc_root = Path(tmp)
            b = ModelBroker()
            w_cpu = _ResidentWorker(
                Path(sys.executable),
                "cpu",
                ipc_root,
                on_reset=lambda: b._clear_lane_session_handles("cpu"),
                can_recycle=lambda: not b._lane_has_active_handles("cpu"),
            )
            fake_proc = MagicMock()
            fake_proc.poll.return_value = None
            fake_proc.stdin = MagicMock()
            fake_proc.stdout = MagicMock()
            fake_proc.stderr = MagicMock()
            w_cpu._proc = fake_proc
            b._worker = w_cpu

            # Active session holds a fitted tabular handle while w_cpu._lock is FREE (between fit & predict)
            with b._handles_lock:
                b._session_handles["sess-active"] = {
                    "h1": {"kind": "tabular", "lane": "cpu", "handle": "h1"},
                }

            stats = b.recycle_workers_after_package_install()
            self.assertEqual(stats["resident_recycled"], 0)
            self.assertEqual(stats["resident_deferred"], 1)
            self.assertIsNotNone(w_cpu._proc, "Must NOT kill resident worker while an active session holds handles")
            with b._handles_lock:
                self.assertIn("h1", b._session_handles.get("sess-active", {}))

            # Closing the final active session on that lane automatically recycles the deferred worker
            with patch.object(b, "_flush_pending_closes", return_value=1):
                b.close_session("sess-active")
            self.assertIsNone(w_cpu._proc, "Deferred worker should recycle once active session handles close")
            b.close()

    def test_resident_worker_recycle_respects_can_recycle_and_tracks_inflight_fit_deferral(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ipc_root = Path(tmp)
            b = ModelBroker()
            try:
                w_cpu = _ResidentWorker(
                    Path(sys.executable),
                    "cpu",
                    ipc_root,
                    on_reset=lambda: b._clear_lane_session_handles("cpu"),
                    can_recycle=lambda: not b._lane_has_active_handles("cpu"),
                )
                fake_proc = MagicMock()
                fake_proc.poll.return_value = None
                fake_proc.stdin = MagicMock()
                fake_proc.stdout = MagicMock()
                fake_proc.stderr = MagicMock()
                w_cpu._proc = fake_proc
                b._worker = w_cpu

                # 1) Direct w_cpu.recycle() MUST defer when can_recycle() is False (TOCTOU handle protection)
                with b._handles_lock:
                    b._session_handles["sess-live"] = {"h0": {"kind": "tabular", "lane": "cpu"}}
                self.assertFalse(w_cpu.recycle())
                self.assertTrue(w_cpu._pending_recycle)
                self.assertIsNotNone(
                    w_cpu._proc,
                    "_ResidentWorker.recycle() must not kill while can_recycle() is False",
                )
                with b._handles_lock:
                    b._session_handles.clear()
                w_cpu._pending_recycle = False

                # 2) recycle_workers_after_package_install() while fit_tabular holds w_cpu._lock (before handle
                #    registration) MUST track the lane in _pending_recycle_lanes so close_session() recycles it!
                w_cpu._lock.acquire()
                try:
                    stats = b.recycle_workers_after_package_install()
                finally:
                    w_cpu._lock.release()
                self.assertEqual(stats["resident_recycled"], 0)
                self.assertEqual(stats["resident_deferred"], 1)
                self.assertTrue(w_cpu._pending_recycle)
                with b._handles_lock:
                    self.assertIn("cpu", b._pending_recycle_lanes)
                    b._session_handles["sess-inflight"] = {"h1": {"kind": "tabular", "lane": "cpu"}}

                with patch.object(b, "_flush_pending_closes", return_value=0):
                    b.close_session("sess-inflight")
                self.assertIsNone(w_cpu._proc, "In-flight fit deferral must recycle once final session closes")
            finally:
                b.close()


class DynamicAcquisitionHardeningTests(unittest.TestCase):
    """P0-4 & P1-11: process-wide locks, bounded subprocess, core ABI pinning, (repo, rev) keying & quota."""

    def test_install_pins_all_core_abi_packages_and_recycles_broker_workers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py = root / "venv" / "bin" / "python"
            py.parent.mkdir(parents=True)
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py, 0o755)
            reg_dir = root / "acquired"
            reg_dir.mkdir()

            probed = {
                "torch": "2.4.1",
                "numpy": "1.26.4",
                "scipy": "1.14.1",
                "scikit-learn": "1.6.1",
                "onnxruntime": "1.20.0",
                "safetensors": "0.4.5",
            }
            captured_constraints: list[str] = []

            def fake_subproc(cmd: list[str], **kwargs):
                if "-c" in cmd:
                    c_path = Path(cmd[cmd.index("-c") + 1])
                    captured_constraints.append(c_path.read_text(encoding="utf-8"))
                return (
                    subprocess.CompletedProcess(cmd, 0, stdout="Successfully installed einops-0.8.0\n", stderr=""),
                    False,
                    False,
                )

            with (
                patch.object(acquire, "_probe_dist_versions", return_value=probed),
                patch.object(acquire, "_run_subprocess_bounded", side_effect=fake_subproc),
                patch.object(
                    acquire,
                    "smoke_check_installed_packages",
                    return_value={"checked": 1, "status": "passed", "passed": True, "failed": [], "results": []},
                ),
                patch("ecogym.episodes.models.broker.recycle_global_broker_workers") as mock_recycle,
            ):
                res = install_model_package(
                    ["einops>=0.7"],
                    model_python=py,
                    root=reg_dir,
                    protect_torch=True,
                )

            self.assertTrue(res["ok"], res)
            self.assertEqual(res["protected_torch"], "2.4.1")
            self.assertEqual(len(captured_constraints), 1)
            ctext = captured_constraints[0]
            # V28: strict ABI exact pins for torch/numpy/onnxruntime; semver range guards for scipy/sklearn/safetensors
            for pkg in ("torch", "numpy", "onnxruntime"):
                self.assertIn(f"{pkg}=={probed[pkg]}", ctext)
            self.assertIn("scipy>=1.10,<2.0", ctext)
            self.assertIn("scikit-learn>=1.5,<2.0", ctext)
            self.assertIn("safetensors>=0.4,<1.0", ctext)
            for pkg, ver in probed.items():
                self.assertEqual(res["protected_packages"][pkg], ver)
            self.assertEqual(set(probed.keys()), set(_CORE_PROTECTED_PACKAGES))
            mock_recycle.assert_called_once()

    def test_process_wide_install_lock_serializes_concurrent_threads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py = root / "venv" / "bin" / "python"
            py.parent.mkdir(parents=True)
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py, 0o755)
            reg_dir = root / "acquired"
            reg_dir.mkdir()

            active = 0
            max_active = 0
            guard = threading.Lock()

            def slow_subproc(cmd: list[str], **kwargs):
                nonlocal active, max_active
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.08)
                with guard:
                    active -= 1
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""), False, False

            results: list[dict] = []

            def _worker(pkg: str) -> None:
                results.append(
                    install_model_package(
                        [pkg],
                        model_python=py,
                        root=reg_dir,
                        protect_torch=False,
                    )
                )

            with (
                patch.object(
                    acquire,
                    "_probe_dist_versions",
                    side_effect=lambda _py, names: {n: "1.0.0" for n in names},
                ),
                patch.object(acquire, "_run_subprocess_bounded", side_effect=slow_subproc),
                patch.object(
                    acquire,
                    "smoke_check_installed_packages",
                    return_value={"checked": 1, "status": "passed", "passed": True, "failed": [], "results": []},
                ),
                patch("ecogym.episodes.models.broker.recycle_global_broker_workers"),
            ):
                t1 = threading.Thread(target=_worker, args=("einops",))
                t2 = threading.Thread(target=_worker, args=("timm",))
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)

            self.assertEqual(max_active, 1, "Process-wide _INSTALL_LOCK failed to serialize concurrent installs")
            self.assertEqual(len(results), 2)
            self.assertTrue(all(r["ok"] for r in results), results)

    def test_run_subprocess_bounded_enforces_timeout_and_cancel(self) -> None:
        # 1) Timeout kills long-running child and reports timed_out=True
        proc, timed_out, cancelled = _run_subprocess_bounded(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout=0.5,
        )
        self.assertIsNone(proc)
        self.assertTrue(timed_out)
        self.assertFalse(cancelled)

        # 2) Cancel event kills child process group promptly and reports cancelled=True
        cancel = threading.Event()

        def _trigger() -> None:
            time.sleep(0.1)
            cancel.set()

        t = threading.Thread(target=_trigger)
        t.start()
        t0 = time.monotonic()
        proc2, timed_out2, cancelled2 = _run_subprocess_bounded(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout=10.0,
            cancel=cancel,
        )
        elapsed = time.monotonic() - t0
        t.join(timeout=2.0)
        self.assertIsNone(proc2)
        self.assertFalse(timed_out2)
        self.assertTrue(cancelled2)
        self.assertLess(elapsed, 2.0)

    def test_hf_info_and_download_use_bounded_subprocess_when_not_inmemory_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            calls: list[list[str]] = []

            def fake_bounded(cmd: list[str], **kwargs):
                calls.append(list(cmd))
                if "model_info" in " ".join(cmd):
                    payload = json.dumps({
                        "sha": "abc12345",
                        "siblings": [{"rfilename": "weights.safetensors", "size": 128}],
                    })
                    return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=""), False, False
                (stage / "weights.safetensors").write_bytes(b"\x00" * 128)
                return (
                    subprocess.CompletedProcess(
                        cmd, 0, stdout=json.dumps({"ok": True, "local_dir": str(stage)}), stderr=""
                    ),
                    False,
                    False,
                )

            with (
                patch.object(acquire, "_is_synthetic_inmemory_hf", return_value=False),
                patch.object(acquire, "_run_subprocess_bounded", side_effect=fake_bounded),
            ):
                info = acquire._fetch_hf_model_info(
                    "org/demo-model",
                    revision=None,
                    allow_patterns=None,
                    ignore_patterns=None,
                    model_python=Path(sys.executable),
                    timeout=15.0,
                )
                self.assertIsNotNone(info)
                self.assertEqual(info["sha"], "abc12345")
                ok, err = acquire._download_hf_snapshot(
                    "org/demo-model",
                    revision=None,
                    allow_patterns=["*.safetensors"],
                    ignore_patterns=None,
                    local_dir=stage,
                    model_python=Path(sys.executable),
                    timeout=30.0,
                )
                self.assertTrue(ok, err)
            self.assertEqual(len(calls), 2)

    def test_registry_keys_by_repo_and_revision_and_tree_stats_excludes_backup_and_fresh_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) _tree_stats returns (total_bytes, files_count) and excludes .backup-* and .staging-*
            (root / "real.bin").write_bytes(b"a" * 100)
            bkp = root / ".backup-old"
            bkp.mkdir()
            (bkp / "stale.bin").write_bytes(b"b" * 9999)
            stg = root / ".staging-tmp"
            stg.mkdir()
            (stg / "tmp.bin").write_bytes(b"c" * 8888)
            n_bytes, n_files = _tree_stats(root)
            self.assertEqual(n_bytes, 100)
            self.assertEqual(n_files, 1)

            # 2) Keying by (repo_id, revision): unpinned + pinned coexist cleanly in registry.json
            self.assertEqual(_model_registry_key("org/demo", None), "org/demo")
            self.assertEqual(_model_registry_key("org/demo", "v1"), "org/demo@v1")
            reg_dir = root / "acq"
            reg_dir.mkdir()

            def fake_info(repo_id: str, *, revision: str | None = None, **kwargs):
                return {
                    "gated": False,
                    "private": False,
                    "sha": f"sha-{revision or 'main'}",
                    "files": [{"rfilename": "model.safetensors", "size": 50}],
                }

            def fake_dl(repo_id: str, *, revision: str | None, local_dir: Path, **kwargs):
                local_dir.mkdir(parents=True, exist_ok=True)
                (local_dir / "model.safetensors").write_bytes(b"x" * 50)
                return True, ""

            with (
                patch.object(acquire, "_fetch_hf_model_info", side_effect=fake_info),
                patch.object(acquire, "_download_hf_snapshot", side_effect=fake_dl),
            ):
                r_default = download_model_weights("org/demo", root=reg_dir, max_total_gb=1.0)
                r_rev = download_model_weights("org/demo", revision="v1", root=reg_dir, max_total_gb=1.0)

            self.assertTrue(r_default["ok"], r_default)
            self.assertTrue(r_rev["ok"], r_rev)
            self.assertNotEqual(r_default["local_path"], r_rev["local_path"])
            reg = AcquiredResourceRegistry(reg_dir)
            self.assertIsNotNone(reg.get_model("org/demo"))
            self.assertIsNotNone(reg.get_model("org/demo", revision="v1"))
            shim_ns: dict[str, object] = {}
            exec(compile(_CLIENT_SHIM_SOURCE, "ecogym_models.py", "exec"), shim_ns)
            shim_acquired_model_path = shim_ns["acquired_model_path"]
            with patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(reg_dir)}):
                self.assertEqual(Path(shim_acquired_model_path("org/demo")), Path(r_default["local_path"]))
                self.assertEqual(
                    Path(shim_acquired_model_path("org/demo", revision="v1")),
                    Path(r_rev["local_path"]),
                )

            # 3) Fresh post-download quota catches deceptive metadata (metadata claims 10B, disk writes 5000B)
            def lying_info(repo_id: str, *, revision: str | None = None, **kwargs):
                return {
                    "gated": False,
                    "private": False,
                    "sha": "sha-big",
                    "files": [{"rfilename": "big.bin", "size": 10}],
                }

            def big_dl(repo_id: str, *, revision: str | None, local_dir: Path, **kwargs):
                local_dir.mkdir(parents=True, exist_ok=True)
                (local_dir / "big.bin").write_bytes(b"z" * 5000)
                return True, ""

            with (
                patch.object(acquire, "_fetch_hf_model_info", side_effect=lying_info),
                patch.object(acquire, "_download_hf_snapshot", side_effect=big_dl),
            ):
                r_quota = download_model_weights(
                    "org/huge",
                    root=reg_dir,
                    max_repo_gb=1.0,
                    max_total_gb=1000 / (1024**3),  # ~1000 bytes total cap
                )
            self.assertFalse(r_quota["ok"])
            self.assertIn("quota", str(r_quota.get("error", "")).lower())

    def test_hf_info_tolerates_noisy_stdout_and_unbounded_cancel_none_kills_process_group(self) -> None:
        # 1) Sentinel-framed and trailing-noise stdout both parse cleanly
        noisy_sentinel = subprocess.CompletedProcess(
            ["py"],
            0,
            stdout=(
                "Downloading metadata...\n"
                '__ECOGYM_HF_JSON__:{"sha": "deadbeef", "siblings": [{"rfilename": "w.safetensors", "size": 64}]}\n'
                "UserWarning: atexit cleanup message\n"
            ),
            stderr="",
        )
        with (
            patch.object(acquire, "_is_synthetic_inmemory_hf", return_value=False),
            patch.object(acquire, "_run_subprocess_bounded", return_value=(noisy_sentinel, False, False)),
        ):
            info = acquire._fetch_hf_model_info(
                "org/demo",
                revision=None,
                allow_patterns=None,
                ignore_patterns=None,
                model_python=Path(sys.executable),
            )
        self.assertIsNotNone(info)
        self.assertEqual(info["sha"], "deadbeef")
        self.assertEqual(info["estimated_bytes"], 64)

        noisy_legacy = subprocess.CompletedProcess(
            ["py"],
            0,
            stdout='{"sha": "cafe1234", "siblings": []}\nUserWarning: trailing log\n',
            stderr="",
        )
        with (
            patch.object(acquire, "_is_synthetic_inmemory_hf", return_value=False),
            patch.object(acquire, "_run_subprocess_bounded", return_value=(noisy_legacy, False, False)),
        ):
            info2 = acquire._fetch_hf_model_info(
                "org/demo",
                revision=None,
                allow_patterns=None,
                ignore_patterns=None,
                model_python=Path(sys.executable),
            )
        self.assertIsNotNone(info2)
        self.assertEqual(info2["sha"], "cafe1234")

        # 2) cancel=None timeout kills spawned grandchild process group (zero orphans)
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "gc.pid"
            script = (
                "import subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)']); "
                f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
                "time.sleep(20)"
            )
            proc, timed_out, cancelled = _run_subprocess_bounded(
                [sys.executable, "-c", script],
                timeout=0.6,
                cancel=None,
            )
            self.assertIsNone(proc)
            self.assertTrue(timed_out)
            self.assertFalse(cancelled)
            time.sleep(0.15)
            if pid_file.is_file():
                gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
                try:
                    os.kill(gc_pid, 0)
                    alive = True
                    os.kill(gc_pid, 9)
                except ProcessLookupError:
                    alive = False
                self.assertFalse(alive, f"Grandchild pid {gc_pid} leaked after _run_subprocess_bounded timeout")

    def test_install_model_package_sets_uv_link_mode_copy_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py = root / "venv" / "bin" / "python"
            py.parent.mkdir(parents=True)
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py, 0o755)
            reg_dir = root / "acquired"
            reg_dir.mkdir()
            seen_envs: list[dict[str, str] | None] = []

            def fake_subproc(cmd: list[str], **kwargs: Any):
                seen_envs.append(kwargs.get("env"))
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""), False, False

            clean_env = {k: v for k, v in os.environ.items() if k != "UV_LINK_MODE"}
            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch.object(acquire.shutil, "which", return_value="/usr/local/bin/uv"),
                patch.object(acquire, "_probe_dist_versions", return_value={"einops": "0.8.0"}),
                patch.object(acquire, "_run_subprocess_bounded", side_effect=fake_subproc),
                patch.object(
                    acquire,
                    "smoke_check_installed_packages",
                    return_value={"checked": 1, "status": "passed", "passed": True, "failed": [], "results": []},
                ),
                patch("ecogym.episodes.models.broker.recycle_global_broker_workers"),
            ):
                res = install_model_package(["einops"], model_python=py, root=reg_dir, protect_torch=False)
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(seen_envs), 1)
            self.assertIsInstance(seen_envs[0], dict)
            self.assertEqual((seen_envs[0] or {}).get("UV_LINK_MODE"), "copy")

    def test_evolver_acquire_tools_forward_closing_cancel_even_when_external_cancel_is_none(self) -> None:
        tools = evolver.EvolverTools.__new__(evolver.EvolverTools)
        tools.closing = threading.Event()
        tools.cancel = None
        tools.generation = 1
        tools.relay_stage = None
        tools.runtime = MagicMock(model_python=Path(sys.executable))
        tools.event = MagicMock()
        tools._acquire_md_lock = threading.Lock()
        tools._open = lambda: None  # type: ignore[method-assign]
        tools._model_tools_enabled = lambda: True  # type: ignore[method-assign]
        tools._model_acquire_enabled = lambda: True  # type: ignore[method-assign]
        tools._refresh_acquired_resources_md = lambda: None  # type: ignore[method-assign]
        tools._clock_hint = lambda **kw: {}  # type: ignore[method-assign]

        seen: dict[str, Any] = {}

        def fake_inst(pkgs: Any, *, model_python: Any = None, reason: str = "", cancel: Any = None) -> dict[str, Any]:
            seen["inst_cancel"] = cancel
            return {"ok": True, "packages": list(pkgs)}

        def fake_dl(
            repo: str,
            *,
            revision: Any = None,
            allow_patterns: Any = None,
            ignore_patterns: Any = None,
            reason: str = "",
            model_python: Any = None,
            cancel: Any = None,
        ) -> dict[str, Any]:
            seen["dl_cancel"] = cancel
            return {"ok": True, "repo_id": repo}

        fake_mod = MagicMock(install_model_package=fake_inst, download_model_weights=fake_dl)
        with patch.object(evolver, "_import_acquire_module", return_value=fake_mod):
            tools.install_model_package(["einops"])
            tools.download_model_weights("org/demo")
        self.assertIs(seen.get("inst_cancel"), tools.closing)
        self.assertIs(seen.get("dl_cancel"), tools.closing)


class CustomTrainerGovernorTests(unittest.TestCase):
    """P0-5: _run_custom_trainer_script wraps subprocess execution in GPU or CPU governor slot."""

    def test_custom_trainer_acquires_gpu_or_cpu_governor_slot(self) -> None:
        task = synthetic_task(id="t1")
        bench = synthetic_bench(task)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_dir = root / "inc"
            h_dir.mkdir()
            (h_dir / "harness.toml").write_text(
                'name = "inc"\nsummary = "test"\n[agent]\nmodel = "deepseek-v4-flash"\n', encoding="utf-8"
            )
            (h_dir / "instructions.md").write_text("# hi\n", encoding="utf-8")
            (h_dir / "template").mkdir()
            (h_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n    def __init__(self, spec): pass\n    def fit(self, h, future=None): pass\n"
                "    def forecast(self, h, future=None): return {}\n",
                encoding="utf-8",
            )
            inc = Harness.load(h_dir)

            for dev, expect_gpu in (("cuda", True), ("cpu", False)):
                with self.subTest(device=dev):
                    work = root / f"work_{dev}"
                    work.mkdir()
                    (work / "my_train.py").write_text("print('hi')\n", encoding="utf-8")
                    mc = ModelToolsContext(
                        config=ModelToolsConfig(
                            model_tools_enabled=True,
                            model_training_enabled=True,
                            model_device=dev,
                        ),
                    )
                    tools = EvolverTools(
                        root=work,
                        incumbent=inc,
                        names=("a",),
                        tag="g1",
                        smoke=bench,
                        runtime=SimpleNamespace(python=Path(sys.executable)),
                        limits=Limits(),
                        forbidden=(),
                        deadline=time.monotonic() + 60.0,
                        usage=lambda: {},
                        event=lambda k, b: None,
                        generation=1,
                        model_context=mc,
                    )
                    tools.work.mkdir(parents=True, exist_ok=True)
                    (tools.work / "my_train.py").write_text("print('hi')\n", encoding="utf-8")
                    slot_events: list[str] = []

                    @contextlib.contextmanager
                    def _fake_slot(label: str, _events: list[str] = slot_events):
                        _events.append(f"enter:{label}")
                        try:
                            yield
                        finally:
                            _events.append(f"exit:{label}")

                    fake_gpu_gov = MagicMock()
                    fake_gpu_gov.slot.side_effect = lambda *a, _f=_fake_slot, **kw: _f("gpu")
                    fake_cpu_gov = MagicMock()
                    fake_cpu_gov.slot.side_effect = lambda *a, _f=_fake_slot, **kw: _f("cpu")

                    def fake_popen(
                        cmd,
                        _expect_gpu: bool = expect_gpu,
                        _events: list[str] = slot_events,
                        **kwargs,
                    ):
                        expected = "enter:gpu" if _expect_gpu else "enter:cpu"
                        self.assertIn(expected, _events)
                        p = MagicMock()
                        p.pid = 999999
                        p.poll.return_value = 1
                        p.returncode = 1
                        p.stdout = io.BytesIO(b"")
                        p.stderr = io.BytesIO(b"deliberate-fail")
                        return p

                    with (
                        patch("ecogym.evolution.evolver.gpu_governor", return_value=fake_gpu_gov),
                        patch("ecogym.evolution.evolver.cpu_model_governor", return_value=fake_cpu_gov),
                        patch("ecogym.evolution.evolver.subprocess.Popen", side_effect=fake_popen),
                        patch(
                            "ecogym.evolution.evolver.confine_custom_trainer",
                            return_value=[sys.executable, "-c", ""],
                        ),
                        patch("ecogym.evolution.evolver.custom_trainer_env", return_value={}),
                        self.assertRaises(ToolError),
                    ):
                        tools._run_custom_trainer_script(
                            script_rel="my_train.py",
                            name="demo",
                            kind="torch",
                            train_data=[],
                            train_task_ids=[task.id],
                            feature_schema={},
                            config={},
                            timeout=10.0,
                        )
                    if expect_gpu:
                        self.assertEqual(slot_events, ["enter:gpu", "exit:gpu"])
                    else:
                        self.assertEqual(slot_events, ["enter:cpu", "exit:cpu"])

    def test_custom_trainer_governor_wait_observes_run_cancel_even_before_closing(self) -> None:
        from ecogym.episodes.agent import Cancelled
        from ecogym.episodes.governor import gpu_governor

        task = synthetic_task(id="t1")
        bench = synthetic_bench(task)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_dir = root / "inc"
            (h_dir / "template").mkdir(parents=True)
            (h_dir / "harness.toml").write_text('name = "inc"\nsummary = "test"\n', encoding="utf-8")
            (h_dir / "instructions.md").write_text("# hi\n", encoding="utf-8")
            (h_dir / "template" / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            inc = Harness.load(h_dir)

            run_cancel = threading.Event()
            tools = EvolverTools(
                root=root / "work",
                incumbent=inc,
                names=("a",),
                tag="g1",
                smoke=bench,
                runtime=SimpleNamespace(python=Path(sys.executable)),
                limits=Limits(),
                forbidden=(),
                deadline=time.monotonic() + 60.0,
                usage=lambda: {},
                event=lambda k, b: None,
                generation=1,
                cancel=run_cancel,
                model_context=ModelToolsContext(
                    config=ModelToolsConfig(
                        model_tools_enabled=True,
                        model_training_enabled=True,
                        model_device="cuda",
                    ),
                ),
            )
            tools.work.mkdir(parents=True, exist_ok=True)
            (tools.work / "my_train.py").write_text("print('hi')\n", encoding="utf-8")

            gov = gpu_governor()
            held_slots = [gov.slot() for _ in range(gov.capacity)]
            for cm in held_slots:
                cm.__enter__()
            caught: list[type[BaseException]] = []
            try:
                def _worker() -> None:
                    try:
                        with (
                            patch(
                                "ecogym.evolution.evolver.confine_custom_trainer",
                                return_value=[sys.executable, "-c", ""],
                            ),
                            patch("ecogym.evolution.evolver.custom_trainer_env", return_value={}),
                        ):
                            tools._run_custom_trainer_script(
                                script_rel="my_train.py",
                                name="demo",
                                kind="torch",
                                train_data=[],
                                train_task_ids=[task.id],
                                feature_schema={},
                                config={},
                                timeout=5.0,
                            )
                    except BaseException as exc:
                        caught.append(type(exc))

                th = threading.Thread(target=_worker)
                th.start()
                time.sleep(0.15)
                # Set ONLY run-level self.cancel while self.closing remains unset
                run_cancel.set()
                th.join(timeout=2.0)
                self.assertFalse(th.is_alive(), "Governor slot wait ignored run-level self.cancel")
                self.assertEqual(caught, [Cancelled])
            finally:
                tools.closing.set()
                for cm in reversed(held_slots):
                    cm.__exit__(None, None, None)


class ProbeSuiteCalibrationAndNonRegressionTests(unittest.TestCase):
    """P0-6 & P1-13: all require_probes=True suites explicitly calibrated + non-regression floor."""

    def test_every_require_probes_suite_has_explicit_min_probe_pass_rate_and_tol(self) -> None:
        load_domains()
        specs_by_id = {s.id: s for s in suite_specs()}
        probe_suites = [s for s in specs_by_id.values() if s.gates.require_probes]
        self.assertGreaterEqual(len(probe_suites), 9)
        for s in probe_suites:
            with self.subTest(suite=s.id):
                self.assertIsNotNone(
                    s.gates.min_probe_pass_rate,
                    f"Suite {s.id} has require_probes=True but missing explicit min_probe_pass_rate",
                )
                self.assertAlmostEqual(s.gates.min_probe_pass_rate or 0.0, 0.70)
                self.assertAlmostEqual(s.gates.probe_regression_tol, 0.02)

        # Verify all 6 newly calibrated suites explicitly
        for sid in (
            "ecology.world_model.5domain@1",
            "ecology.world_model.4domain@1",
            "greenhouse.control.compact@1",
            "hydrology.resopsus.control@1",
            "aquatics.neon.daily@1",
            "aquatics.usgs.hourly@1",
        ):
            self.assertIn(sid, specs_by_id)
            self.assertTrue(specs_by_id[sid].gates.require_probes, sid)
            self.assertAlmostEqual(specs_by_id[sid].gates.min_probe_pass_rate or 0.0, 0.70, msg=sid)
            self.assertAlmostEqual(specs_by_id[sid].gates.probe_regression_tol, 0.02, msg=sid)

    def test_evaluate_probe_gate_non_regression_floor_boundaries(self) -> None:
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        # inc=0.92 -> req=0.90: 0.89 fails, 0.90 passes
        v_fail = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.89, "probe_status": "failed", "failed_probes": ["p"]}},
            gates,
            incumbent_pass_rate=0.92,
        )
        self.assertFalse(v_fail.passed)
        self.assertAlmostEqual(v_fail.required_pass_rate or 0.0, 0.90)

        v_pass = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.90, "probe_status": "failed", "failed_probes": ["p"]}},
            gates,
            incumbent_pass_rate=0.92,
        )
        self.assertTrue(v_pass.passed)
        self.assertAlmostEqual(v_pass.required_pass_rate or 0.0, 0.90)

        # inc=1.0 -> V21 caps permanent calibrated probe ratchet at 0.90 (still blocks < 0.90, unblocks >= 0.90)
        v_top = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.97, "probe_status": "failed", "failed_probes": ["p"]}},
            gates,
            incumbent_pass_rate=1.0,
        )
        self.assertTrue(v_top.passed)
        self.assertAlmostEqual(v_top.required_pass_rate or 0.0, 0.90)

        v_top_fail = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.89, "probe_status": "failed", "failed_probes": ["p"]}},
            gates,
            incumbent_pass_rate=1.0,
        )
        self.assertFalse(v_top_fail.passed)
        self.assertAlmostEqual(v_top_fail.required_pass_rate or 0.0, 0.90)

        # inc=0.71 -> max(0.70, 0.69) = 0.70
        v_edge = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.70, "probe_status": "failed", "failed_probes": ["p"]}},
            gates,
            incumbent_pass_rate=0.71,
        )
        self.assertTrue(v_edge.passed)
        self.assertAlmostEqual(v_edge.required_pass_rate or 0.0, 0.70)


class FitCustomModelFamilyDetectionTests(unittest.TestCase):
    """P0-7: fit_custom_model / predict_custom_model recognized across artifacts, pareto, experience & evolver."""

    def test_fit_custom_model_recognized_as_mode_b_custom_model_family(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h_dir = Path(tmp) / "h_custom"
            (h_dir / "template").mkdir(parents=True)
            (h_dir / "harness.toml").write_text('name = "c"\nsummary = "custom"\n', encoding="utf-8")
            (h_dir / "instructions.md").write_text("# hi\n", encoding="utf-8")
            (h_dir / "template" / "predictor.py").write_text(
                "import ecogym_models\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.handle = None\n"
                "    def fit(self, history, future=None):\n"
                "        self.handle = ecogym_models.fit_custom_model('model_code', {'x': [1.0]})\n"
                "    def forecast(self, history, future=None):\n"
                "        return ecogym_models.predict_custom_model(self.handle, {'x': [2.0]})\n",
                encoding="utf-8",
            )
            scanned = scan_harness_model_tools(h_dir)
            self.assertTrue(scanned["uses_model_tools"])
            self.assertIn("custom_model", scanned["families"])

            fams = extract_model_families(h_dir)
            self.assertIn("custom_model", fams)

            # operator_schedule_section must NOT falsely warn that Mode B is unused
            sec = operator_schedule_section(
                ("a", "b"),
                incumbent_families=fams,
                used_families=fams,
                generation=2,
                mode_b=True,
                mode_b_training=True,
            )
            self.assertNotIn("尚无使用 `ecogym_models`", sec)

            # experience.extract_change_profile attributes causal_model_training from template/ AST
            prof = extract_change_profile(
                changes=[{
                    "path": "template/predictor.py",
                    "patch": "+ handle = ecogym_models.fit_custom_model('code', payload)\n"
                    "+ out = ecogym_models.predict_custom_model(handle, x)\n",
                }],
                template_dir=h_dir / "template",
            )
            self.assertIn("causal_model_training", prof["mechanism_tags"])


class VerifyHoldoutAndDiagnosticProbesTests(unittest.TestCase):
    """P0-8 & P1-13: verify_holdout forwards model_acquire_enabled & non-blocking probes; sealed forbids probes."""

    def test_verify_holdout_forwards_model_acquire_enabled_and_records_non_blocking_probes(self) -> None:
        task = synthetic_task(id="t_hold", probes=({"name": "p1", "expected_sign": 1},))
        bench = SimpleNamespace(task=task)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            traj_dir = root / "traj"
            traj_dir.mkdir()
            pred_path = traj_dir / "predictions.npz"
            pred_path.write_bytes(b"fake")
            pred_digest = hashlib.sha256(b"fake").hexdigest()

            h_dir = root / "h0"
            (h_dir / "template").mkdir(parents=True)
            (h_dir / "harness.toml").write_text('name = "h0"\nsummary = "h0"\n', encoding="utf-8")
            (h_dir / "instructions.md").write_text("# h0\n", encoding="utf-8")
            (h_dir / "template" / "predictor.py").write_text("class Predictor:\n pass\n", encoding="utf-8")
            h0 = Harness.load(h_dir)

            with Ledger(ledger_path) as ledger:
                ledger.append("evo:test1", "evolve_started", {
                    "suite": {"id": "s@1", "digest": "d" * 64, "train": ["t_train"], "holdout": ["t_hold"]},
                    "seed": {"name": "h0", "digest": h0.digest},
                    "config": {
                        "suite": "s@1",
                        "harness": h0.digest,
                        "model_tools_enabled": True,
                        "model_acquire_enabled": False,
                        "model_pretrained_enabled": False,
                        "model_training_enabled": True,
                    },
                })
                ledger.append("evo:test1", "evolve_finished", {"final": h0.digest, "adoptions": 0})

            seen_ep_configs: list[Any] = []

            def fake_run_episode(ep_cfg, ldg, **kwargs):
                seen_ep_configs.append(ep_cfg)
                eid = f"ep:{len(seen_ep_configs)}"
                with Ledger(ldg) as l2:
                    l2.append(eid, "episode_started", {"task": ep_cfg.task, "harness": ep_cfg.harness})
                    l2.append(eid, "episode_finished", {"trajectory": {"dir": str(traj_dir)}})
                return {
                    "episode": eid,
                    "status": "finished",
                    "score": 0.25,
                    "predictions": str(pred_path),
                    "scored": {
                        "status": "ok",
                        "rejudged": False,
                        "predictions_digest": pred_digest,
                        "judge_protocol": verify.judge_protocol_for(True),
                    },
                }

            fake_eval = SimpleNamespace(score=0.25, cells=())
            fake_probe_out = {
                "probe_status": "failed",
                "probe_pass_rate": 0.0,
                "probe_passed": False,
                "failed_probes": ["p1"],
            }

            fake_suite = SimpleNamespace(
                id="s@1",
                digest="d" * 64,
                train=("t_train",),
                holdout=("t_hold",),
                tasks=lambda kind: (task,) if kind == "holdout" else (),
                gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
            )
            fake_ctx = MagicMock()
            def fake_open(tid: str, out: dict[str, Any]) -> Any:
                out[tid] = bench
                return bench

            with (
                patch.object(verify, "suite_spec", return_value=fake_suite),
                patch.object(verify, "versions", return_value=[("final", h0.digest)]),
                patch.object(verify, "holdout_leakage", return_value=[]),
                patch.object(verify, "_open", side_effect=fake_open),
                patch.object(verify, "exposure_key", return_value="exp:k1"),
                patch.object(verify, "run_episode", side_effect=fake_run_episode),
                patch.object(verify, "load_predictions", return_value=fake_eval),
                patch.object(verify, "_compare", return_value={"adopted": False, "reason": "same"}),
                patch.object(verify, "discover_runtime", return_value=SimpleNamespace(python=Path(sys.executable))),
                patch.object(verify, "extract_submission"),
                patch(
                    "ecogym.evolution.evolver.run_program_counterfactual_probes",
                    return_value=fake_probe_out,
                ) as mock_probes,
                patch.object(verify.ModelToolsContext, "from_config", return_value=fake_ctx),
            ):
                body = verify.verify_holdout(ledger_path, "evo:test1")

            # P0-8: model_acquire_enabled=False forwarded faithfully into EpisodeConfig
            self.assertEqual(len(seen_ep_configs), 1)
            self.assertFalse(seen_ep_configs[0].model_acquire_enabled)
            # P1-13: diagnostic probes ran on holdout SCORED_STAGE and are strictly non-blocking even at 0.0%
            mock_probes.assert_called_once()
            self.assertEqual(mock_probes.call_args.args[2], verify.SCORED_STAGE)
            self.assertTrue(body["complete"])
            dp = body.get("diagnostic_probes")
            self.assertIsNotNone(dp)
            self.assertTrue(dp["non_blocking"])
            self.assertEqual(dp["stage"], verify.SCORED_STAGE)
            self.assertEqual(dp["mean_pass_rate"]["final"], 0.0)

    def test_sealed_stage_guard_never_allows_probes(self) -> None:
        with patch.object(verify, "SEALED_STAGES", (verify.SCORED_STAGE, "validation", "final_test")):
            out = verify._collect_holdout_diagnostic_probes(
                Path("/nonexistent"),
                {},
                {},
                {"t1": SimpleNamespace(task=SimpleNamespace(probes=({"name": "p"},)))},
                MagicMock(),
            )
        self.assertIsNone(out)

    def test_collect_holdout_diagnostic_probes_runs_with_real_extract_submission(self) -> None:
        """End-to-end unmocked extract_submission test against a real workspace.tar.gz trajectory."""

        from ecogym.episodes import trajectory
        from ecogym.episodes.tools import snapshot

        task = synthetic_task(id="t_hold_real", probes=({"name": "p1", "expected_sign": 1},))
        bench = SimpleNamespace(task=task)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            ep_work = root / "ep_work"
            sub_dir = ep_work / "submissions" / "001" / "program"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            snap_tmp = root / "snap_check"
            snap_tmp.mkdir()
            prog_digest = snapshot(sub_dir, snap_tmp)
            traj_dir = root / "trajectories" / "ep-real-holdout"
            trajectory.store(ep_work, traj_dir, node=None)

            with Ledger(ledger_path) as ledger:
                ledger.append("ep:real1", "episode_started", {"task": task.id, "harness": "h" * 64})
                ledger.append("ep:real1", "episode_scored", {
                    "score": 0.42,
                    "status": "ok",
                    "digest": prog_digest,
                    "n": 1,
                    "predictions_digest": "p" * 64,
                })
                ledger.append("ep:real1", "episode_finished", {
                    "status": "finished",
                    "trajectory": {"dir": str(traj_dir)},
                })

            seen_prog_files: list[bool] = []

            def fake_probes(_bench, prog_dir: Path, stage: str, *args, **kwargs):
                self.assertEqual(stage, verify.SCORED_STAGE)
                seen_prog_files.append((prog_dir / "predictor.py").is_file())
                return {
                    "probe_status": "ok",
                    "probe_pass_rate": 0.85,
                    "probe_passed": True,
                    "failed_probes": [],
                }

            results = {"final": {task.id: {"episode": "ep:real1", "score": 0.42}}}
            evaluations = {"final": {task.id: (SimpleNamespace(score=0.42),)}}
            with (
                patch.object(verify, "discover_runtime", return_value=SimpleNamespace(python=Path(sys.executable))),
                patch("ecogym.evolution.evolver.run_program_counterfactual_probes", side_effect=fake_probes),
            ):
                out = verify._collect_holdout_diagnostic_probes(
                    ledger_path,
                    results,
                    evaluations,
                    {task.id: bench},
                    SimpleNamespace(limits=None),
                )
            self.assertIsNotNone(out)
            self.assertEqual(seen_prog_files, [True])
            self.assertEqual(out["by_version"]["final"][task.id]["probe_status"], "ok")
            self.assertAlmostEqual(out["mean_pass_rate"]["final"], 0.85)
            self.assertAlmostEqual(results["final"][task.id]["diagnostic_probe_pass_rate"], 0.85)


class WebUiFoldServiceAndCliFixesTests(unittest.TestCase):
    """P1-10: fold acquired resources, expose registry in API, train_data_ready UI & CLI gating."""

    def test_fold_collects_evolver_resource_acquired_events(self) -> None:
        events = [
            Event(seq=1, run_id="evo:1", kind="evolve_started", at="2026-12-16T00:00:01Z", body={
                "suite": {"id": "s@1", "train": ["t1"]},
                "seed": {"name": "h0", "digest": "a" * 64},
                "config": {"suite": "s@1", "harness": "seed"},
            }, hash="1" * 64),
            Event(seq=2, run_id="evo:1", kind="round_started", at="2026-12-16T00:00:02Z", body={
                "generation": 1, "incumbent": "a" * 64,
            }, hash="2" * 64),
            Event(seq=3, run_id="evo:1", kind="evolver_resource_acquired", at="2026-12-16T00:00:03Z", body={
                "kind": "package", "packages": ["timm>=1.0"], "ok": True,
            }, hash="3" * 64),
            Event(seq=4, run_id="evo:1", kind="evolver_resource_acquired", at="2026-12-16T00:00:04Z", body={
                "kind": "weights", "repo_id": "org/eco-ts", "revision": "main", "ok": True, "total_bytes": 4096,
            }, hash="4" * 64),
        ]
        view = fold(events)
        self.assertEqual(len(view["acquired_resources"]), 2)
        self.assertEqual(view["acquired_resources"][0]["kind"], "package")
        self.assertEqual(view["acquired_resources"][1]["repo_id"], "org/eco-ts")
        self.assertEqual(len(view["rounds"][0]["acquired_resources"]), 2)

    def test_service_models_tools_endpoint_and_catalog_expose_acquired_resources(self) -> None:
        load_domains()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq = root / "acquired_models"
            acq.mkdir()
            reg = AcquiredResourceRegistry(acq)
            reg.record_package("einops", spec="einops>=0.7", version="0.8.0", reason="test")
            reg.record_model("org/eco-ts", local_path=acq / "org__eco-ts", size_bytes=2048, files_count=3)

            env = {
                "ECOGYM_HOME": str(root),
                "ECOGYM_DATA_ROOT": str(root / "data"),
                "ECOGYM_CACHE_DIR": str(root / "cache"),
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq),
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
                        tools_resp = svc.model_tools()
                        cat = svc.catalog()
                    for payload in (tools_resp, cat["model_tools"]):
                        ar = payload.get("acquired_resources")
                        self.assertIsInstance(ar, dict)
                        self.assertEqual(ar["acquired_models_dir"], str(acq))
                        self.assertIn("einops", [p["name"] for p in ar["packages"]])
                        self.assertIn("org/eco-ts", [m["repo_id"] for m in ar["models"]])
                        self.assertEqual(ar["models"][0]["size_bytes"], 2048)
                finally:
                    svc.close()

    def test_cli_gates_model_acquire_false_when_model_tools_disabled(self) -> None:
        parser = build_parser()
        # Even if user passes --model-acquire without --model-tools, acquire is gated False
        args = parser.parse_args(["evolve", "run", "--suite", "demo@1", "--model-acquire"])
        kw = _model_tool_kwargs(args)
        self.assertFalse(kw["model_tools_enabled"])
        self.assertFalse(kw["model_acquire_enabled"])

    def test_service_start_evolution_gates_model_acquire_false_when_model_tools_disabled(self) -> None:
        load_domains()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "cache").mkdir()
            env = {
                "ECOGYM_HOME": str(root),
                "ECOGYM_DATA_ROOT": str(root / "data"),
                "ECOGYM_CACHE_DIR": str(root / "cache"),
            }
            captured_cfgs: list[Any] = []

            class _FakeEvo:
                def __init__(self, config: Any, ledger_path: Path) -> None:
                    self.config = config
                    captured_cfgs.append(config)

                def start(self, *, label: str = "") -> str:
                    return "evo:gate01"

            with patch.dict(os.environ, env, clear=False):
                svc = Service(root / "ledger.sqlite3")
                try:
                    with (
                        patch("ecogym.evolution.Evolution", _FakeEvo),
                        patch.object(svc, "_launch"),
                    ):
                        svc.start_evolution({
                            "suite": "microcosm.control.world_model@1",
                            "model_tools_enabled": False,
                            "model_acquire_enabled": True,
                        })
                    self.assertEqual(len(captured_cfgs), 1)
                    self.assertFalse(captured_cfgs[0].model_tools_enabled)
                    self.assertFalse(captured_cfgs[0].model_acquire_enabled)
                finally:
                    svc.close()

    def test_client_js_train_data_ready_non_blocking_holdout_and_acquired_resources_ui(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")

        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");

let hookIdx = 0;
let states = [];
const resetHooks = () => { hookIdx = 0; states = []; };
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
const sandbox = {
  window: { __ModuleLoader__: { load(def) { loadedDef = def; } }, location: { hash: "" } },
  document: { hidden: false, querySelector: () => ({}), addEventListener() {}, removeEventListener() {} },
  localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
  fetch: async () => ({ ok: true, status: 201, headers: { get: () => "application/json" }, text: async () => "{}" }),
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { NewEvolutionForm, ModelToolsPanel }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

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

const baseDefaults = {
  harness: "seed", generations: 3, candidates: 1, repeats: 2, minutes: 30,
  tokens: 5000000, model: "", evolver_minutes: 45, evolver_tokens: 6000000,
  evolver_model: "deepseek-v4-pro", concurrency: 4, retries: 1, outage_minutes: 120,
  auto_resume: true, check_adoptions: false, method_research: "autonomous",
  local_selection: "walk_forward/1", template_fast_track: false,
  auto_fast_track: true, early_prune: true, beam_width: 1, reuse_incumbent: false,
  use_prior_runs: false, relay_stages: 1, relay_batch: 0, relay_candidates: 0,
};

// 1) train_data_ready=true, holdout_data_ready=false, data_ready=false -> submit MUST BE ENABLED with holdout warning
resetHooks();
const catHoldoutMissing = {
  suites: [{
    id: "demo.suite@1", title: "Demo", recommended: true, repeats: 2,
    data_ready: false, train_data_ready: true, holdout_data_ready: false,
    train_missing_datasets: [], holdout_missing_datasets: ["bioreactor_jena"],
    train: ["t1"], holdout_tasks: 1,
    gates: { test: "t", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
  }],
  evolve_defaults: baseDefaults,
  models: { routes: [] },
};
let tree1 = expand(exp.NewEvolutionForm({ go: () => {}, catalog: catHoldoutMissing }));
const submit1 = findAll(tree1, (n) => n.type === "button" && renderText(n).includes("开始进化"))[0];
assert(submit1, "Expected enabled '开始进化' button when train_data_ready=true");
assert.strictEqual(Boolean(submit1.props.disabled), false, "Submit should NOT be blocked when train_data_ready=true");
assert(renderText(tree1).includes("不阻塞当前启动训练进化"), "Expected non-blocking holdout warning");

// 2) train_data_ready=false -> submit MUST BE DISABLED
resetHooks();
const catTrainMissing = {
  suites: [{
    id: "demo.suite@1", title: "Demo", recommended: true, repeats: 2,
    data_ready: false, train_data_ready: false, holdout_data_ready: false,
    train_missing_datasets: ["usgs_river_hourly"],
    train: ["t1"], holdout_tasks: 1,
    gates: { test: "t", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
  }],
  evolve_defaults: baseDefaults,
  models: { routes: [] },
};
let tree2 = expand(exp.NewEvolutionForm({ go: () => {}, catalog: catTrainMissing }));
const submit2 = findAll(tree2, (n) => n.type === "button" && renderText(n).includes("需先拉取数据"))[0];
assert(submit2, "Expected disabled '需先拉取数据' button when train_data_ready=false");
assert.strictEqual(Boolean(submit2.props.disabled), true, "Submit MUST be disabled when train_data_ready=false");

// 3) ModelToolsPanel renders acquired_resources (packages + models)
resetHooks();
const panel = expand(exp.ModelToolsPanel({
  catalog: {
    model_tools: {
      hardware: { gpu_name: "NVIDIA L4", cuda_available: true, vram_gb: 22.0 },
      runtime_ready: true,
      groups: [],
      acquired_resources: {
        packages: [{ name: "einops", spec: "einops>=0.7" }],
        models: [{ repo_id: "org/eco-ts", revision: "main", total_bytes: 1048576 }],
        total_bytes: 1048576,
      },
    },
  },
  values: {
    model_tools_enabled: true, model_acquire_enabled: true,
    model_pretrained_enabled: false, model_training_enabled: true,
    enabled_models: [], model_device: "auto", model_train_seconds: 300, model_max_trains_per_gen: 3,
  },
  setValues: () => {},
}));
const ptxt = renderText(panel);
assert(ptxt.includes("einops"), ptxt);
assert(ptxt.includes("org/eco-ts"), ptxt);
process.exit(0);
"""
        proc = subprocess.run([node, "-e", script, str(CLIENT_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    def test_client_js_mode_a_submit_preserves_mode_b_acquire_default_in_local_storage(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")

        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");

let hookIdx = 0;
let states = [];
const resetHooks = () => { hookIdx = 0; states = []; };
const rerender = () => { hookIdx = 0; };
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
const sentBodies = [];
const sandbox = {
  window: { __ModuleLoader__: { load(def) { loadedDef = def; } }, location: { hash: "" } },
  document: { hidden: false, querySelector: () => ({}), addEventListener() {}, removeEventListener() {} },
  localStorage: {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  },
  fetch: async (url, init) => {
    sentBodies.push(JSON.parse(init.body));
    return {
      ok: true,
      status: 201,
      headers: { get: () => "application/json" },
      text: async () => '{"run_id":"evo:m1"}',
    };
  },
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { NewEvolutionForm, SAVED }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

const expand = (node) => {
  if (node == null || typeof node !== "object") return node;
  if (Array.isArray(node)) return node.map(expand);
  if (typeof node.type === "function") return expand(node.type({ ...(node.props || {}), children: node.children }));
  return { ...node, children: (node.children || []).map(expand) };
};
const findAll = (node, pred, out = []) => {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { node.forEach((n) => findAll(n, pred, out)); return out; }
  if (pred(node)) out.push(node);
  (node.children || []).forEach((c) => findAll(c, pred, out));
  return out;
};

const catalog = {
  suites: [{
    id: "microcosm.control.world_model@1", title: "Microcosm", recommended: true, repeats: 2,
    data_ready: true, train_data_ready: true, holdout_data_ready: true,
    train: ["t1"], holdout_tasks: 1,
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

(async () => {
  // 1) Submitting Mode A gates API payload model_acquire_enabled=false while preserving draft default=true
  resetHooks();
  let t1 = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  await t1.props.onSubmit({ preventDefault: () => {} });
  assert.strictEqual(sentBodies[0].model_tools_enabled, false);
  assert.strictEqual(sentBodies[0].model_acquire_enabled, false);
  assert.strictEqual(JSON.parse(storage.get(exp.SAVED)).model_acquire_enabled, true);

  // 2) Reopening form and toggling Mode B ON keeps model_acquire_enabled=true
  resetHooks();
  let t2 = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  const toggle = findAll(t2, (n) => n.type === "input" && n.props?.name === "model_tools_enabled")[0];
  toggle.props.onChange({ target: { checked: true } });
  rerender();
  t2 = expand(exp.NewEvolutionForm({ go: () => {}, catalog }));
  const acqChk = findAll(t2, (n) => n.type === "input" && n.props?.name === "model_acquire_enabled")[0];
  assert.strictEqual(acqChk.props.checked, true);
  process.exit(0);
})();
"""
        proc = subprocess.run([node, "-e", script, str(CLIENT_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


class GuidanceDiscoveryAndFetchParityTests(unittest.TestCase):
    """P1-12, P1-14, P2-17: offline guidance, discovery-builder contract, fetch --root/--dest & shim cleanup."""

    def test_offline_acquired_model_guidance_clarifies_model_python_execution_location(self) -> None:
        task = synthetic_task(id="t1")
        bench = synthetic_bench(task)
        mc = ModelToolsContext(
            config=ModelToolsConfig(model_tools_enabled=True, model_acquire_enabled=True, model_training_enabled=True),
        )
        tb = task_brief(
            bench,
            workspace_bounds(bench),
            minutes=10.0,
            tokens=100_000,
            deadline=time.time() + 600.0,
            limits=Limits(),
            model_context=mc,
        )
        self.assertIn("fit_custom_model", tb)
        self.assertIn("train_standalone_model", tb)
        self.assertIn("predictor.py", tb)

        with tempfile.TemporaryDirectory() as tmp:
            reg_dir = Path(tmp)
            reg = AcquiredResourceRegistry(reg_dir)
            reg.record_model("org/demo", local_path=reg_dir / "org__demo", size_bytes=1024, files_count=2)
            md = render_acquired_resources_md(reg.snapshot())
            self.assertIn("fit_custom_model", md)
            self.assertIn("model_def.py", md)
            self.assertIn("train_standalone_model", md)

    def test_discovery_prompt_and_guidance_reconcile_builder_web_search_isolation(self) -> None:
        self.assertIn("pypi_packages", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)
        self.assertIn("hf_repo_id", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)
        self.assertIn("owner/repo", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)

        g = method_guidance(
            "autonomous",
            generation=1,
            registry=None,
            search=False,
            view={},
            discovery={"status": "complete", "records": [], "sources_returned": 2},
            mode_b_training=True,
            mode_b_acquire=True,
        )
        self.assertIn("不重复开放 `web_search`", g)
        self.assertIn("install_model_package", g)
        self.assertIn("download_model_weights", g)

        evolver_md = (REPO_ROOT / "src" / "ecogym" / "evolution" / "evolver.md").read_text(encoding="utf-8")
        # V31 Pillar 4: evolver.md points concisely to EVOLVE.md & template/model_tools.json for Mode B
        self.assertIn("EVOLVE.md", evolver_md)
        self.assertIn("model_tools.json", evolver_md)
        self.assertIn("ecotk.models", evolver_md)

    def test_fetch_cli_supports_both_root_and_dest_aliases_and_dead_shims_removed(self) -> None:
        from ecogym import cli
        from ecogym.domains.aquatics import fetch as aq_fetch
        from ecogym.domains.bioreactor import fetch as bio_fetch
        from ecogym.domains.hydrology import fetch as hyd_fetch

        # Aquatics accepts both --root and --dest
        a1 = aq_fetch._parse_args(["--root", "/tmp/d1"])
        a2 = aq_fetch._parse_args(["--dest", "/tmp/d2"])
        self.assertEqual(a1.root, Path("/tmp/d1"))
        self.assertEqual(a2.root, Path("/tmp/d2"))

        # Hydrology accepts both --dest and --root
        for flag, expected in (("--dest", Path("/tmp/h1")), ("--root", Path("/tmp/h2"))):
            with patch.object(hyd_fetch, "fetch_resopsus", return_value={"ep1": 10}) as mocked:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = hyd_fetch.main([flag, str(expected)])
                self.assertEqual(rc, 0)
                self.assertEqual(mocked.call_args.kwargs["dest_root"], expected)

        # Bioreactor accepts both --dest and --root
        for flag, expected in (("--dest", Path("/tmp/b1")), ("--root", Path("/tmp/b2"))):
            with patch.object(bio_fetch, "fetch_jena_wwtp", return_value=expected / "out.csv") as mocked:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = bio_fetch.main([flag, str(expected)])
                self.assertEqual(rc, 0)
                self.assertEqual(mocked.call_args.kwargs["dest_root"], expected)

        # Dead shims removed (P2-17)
        self.assertFalse(hasattr(evolver, "_FallbackProbeGateVerdict"))
        self.assertFalse(hasattr(evolver, "_evaluate_probe_gate_compat"))
        self.assertFalse(hasattr(cli, "_model_tool_kwargs_for"))


if __name__ == "__main__":
    unittest.main()
