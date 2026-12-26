"""Regression tests for V22 review findings across episodes security, sandbox, judge, gateway, tools, and export."""

from __future__ import annotations

import contextlib
import gzip
import http.client
import http.server
import itertools
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import export as export_mod
from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes import workspace as workspace_mod
from ecogym.episodes.gateway import Gateway, _trailing_non_mcp_tool_turn
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.judge import (
    SCORED_STAGE,
    Limits,
    ProbeScenario,
    _execute_judge_tool_call,
    _prepare_ipc_file,
    judge_program,
    run_predictor,
    stage_stream,
)
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.runner import _follow_up, _make_budget_hint_callback, _provider_starved
from ecogym.episodes.tools import (
    _summary,
    aggregate_runtime_blackbox_warnings,
    apply_probe_non_regression_guard,
    runtime_blackbox_warnings,
)
from ecogym.evaluation.harness import Bench
from ecogym.harness import AgentOptions
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench, synthetic_frame


def _synthetic_bench(*, days: int = 20) -> Bench:
    return synthetic_bench(frame=synthetic_frame(days=max(20, days)))


def _discover_test_runtime() -> sbx.Runtime | None:
    try:
        return sbx.discover_runtime()
    except (sbx.SandboxUnavailable, OSError):
        return None


def _install_stub_judge_shim(run_dir: Path) -> None:
    """Minimal predictor-side ecogym_models shim that sends tool_call over _ecogym_judge_rpc."""

    (run_dir / "ecogym_models.py").write_text(
        "import _ecogym_judge_rpc as _rpc\n"
        "def predict_tabular(handle, X):\n"
        "    resp = _rpc.call('predict_tabular', {'handle': handle, 'rows': len(X)})\n"
        "    if not resp.get('ok'):\n"
        "        raise RuntimeError(resp.get('error') or 'predict_tabular failed')\n"
        "    return resp['result']\n",
        encoding="utf-8",
    )


def _post_json(
    port: int, path: str, token: str, payload: dict, *, timeout: float = 5.0
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        raw = json.dumps(payload).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=raw,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(raw)),
            },
        )
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, dict(resp.getheaders()), body
    finally:
        conn.close()


class _FakePwdEntry:
    def __init__(self, pw_name: str, pw_uid: int, pw_gid: int) -> None:
        self.pw_name = pw_name
        self.pw_uid = pw_uid
        self.pw_gid = pw_gid


# ---------------------------------------------------------------------------
# 1. [P0 #1] Mode B _ecogym_ipc symlink sandbox escape
# ---------------------------------------------------------------------------


class JudgeIpcSymlinkSecurityTests(unittest.TestCase):
    def test_prepare_ipc_file_rejects_symlinks_non_regular_and_uses_fd_fchown_fchmod(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            host_secret = base / "ledger.sqlite3"
            host_secret.write_text("TOP_SECRET", encoding="utf-8")
            os.chmod(host_secret, 0o600)

            host_dir = base / "host_dir"
            host_dir.mkdir(mode=0o700)
            host_npz = host_dir / "leak.npz"
            host_npz.write_bytes(b"secret")
            os.chmod(host_npz, 0o600)

            # 1) Symlinked ipc_dir pointing to host_dir MUST be rejected without touching host_npz.
            symlink_ipc = base / "symlink_ipc"
            symlink_ipc.symlink_to(host_dir)
            self.assertIsNone(_prepare_ipc_file(symlink_ipc, "leak.npz"))
            self.assertEqual(stat.S_IMODE(host_npz.lstat().st_mode), 0o600)

            # 2) Real ipc_dir containing symlink file, subdir, and FIFO -> all rejected!
            real_ipc = base / "_ecogym_ipc"
            real_ipc.mkdir()
            (real_ipc / "evil.npz").symlink_to(host_secret)
            (real_ipc / "subdir.npz").mkdir()
            fifo_path = real_ipc / "fifo.npz"
            os.mkfifo(fifo_path)

            self.assertIsNone(_prepare_ipc_file(real_ipc, "evil.npz", expected_ipc=real_ipc))
            self.assertEqual(stat.S_IMODE(host_secret.lstat().st_mode), 0o600)
            self.assertIsNone(_prepare_ipc_file(real_ipc, "subdir.npz", expected_ipc=real_ipc))
            self.assertIsNone(_prepare_ipc_file(real_ipc, "fifo.npz", expected_ipc=real_ipc))
            self.assertIsNone(_prepare_ipc_file(real_ipc, "../ledger.sqlite3", expected_ipc=real_ipc))

            # 3) Mismatched expected_ipc rejected even for a real regular file.
            reg = real_ipc / "good.npz"
            reg.write_bytes(b"ok")
            os.chmod(reg, 0o600)
            self.assertIsNone(_prepare_ipc_file(real_ipc, "good.npz", expected_ipc=base / "other_ipc"))
            self.assertEqual(stat.S_IMODE(reg.lstat().st_mode), 0o600)

            # 4) Valid regular file uses fd-based fchown/fchmod (never path-based os.chmod).
            fchown_calls: list[tuple[int, int, int]] = []
            with (
                patch.object(sbx, "active_backend", return_value=sbx._USER_ISOLATION),
                patch.object(sbx._USER_ISOLATION, "available", return_value=True),
                patch.object(sbx, "_sandbox_identity", return_value=("ecogym-agent", 65432, 65432)),
                patch.object(
                    sbx.os, "fchown", side_effect=lambda fd, uid, gid: fchown_calls.append((fd, uid, gid))
                ),
                patch.object(judge_mod.os, "chmod", side_effect=AssertionError("path-based os.chmod must not run")),
            ):
                out = _prepare_ipc_file(real_ipc, "good.npz", expected_ipc=real_ipc)
            self.assertEqual(out, reg.resolve())
            self.assertEqual(len(fchown_calls), 1)
            self.assertEqual(fchown_calls[0][1:], (65432, 65432))
            self.assertEqual(stat.S_IMODE(reg.lstat().st_mode) & 0o644, 0o644)

    def test_execute_judge_tool_call_rejects_symlink_ipc_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real_target = base / "outside"
            real_target.mkdir()
            ipc_link = base / "_ecogym_ipc"
            ipc_link.symlink_to(real_target)
            called: list[tuple] = []
            broker = SimpleNamespace(handle_judge_call=lambda *a, **k: called.append((a, k)) or {"ok": True})
            bench = _synthetic_bench(days=12)
            stream, _ = stage_stream(bench, SCORED_STAGE)
            resp = _execute_judge_tool_call(
                broker=broker,
                model_context=None,
                request={"method": "predict_tabular", "payload": {}},
                session_id="s1",
                ipc_dir=ipc_link,
                expected_ipc=base / "_ecogym_ipc",
                stream=stream,
                step="1h",
                spec={"targets": ["y"], "horizons": [1, 6]},
                position=0,
                timeout=5.0,
                cancel=None,
            )
            self.assertFalse(resp["ok"])
            self.assertIn("IPC", resp["error"])
            self.assertEqual(called, [])

    def test_live_predictor_symlink_swap_of_ecogym_ipc_is_rejected_before_broker(self) -> None:
        rt = _discover_test_runtime()
        if rt is None or not sbx.available():
            self.skipTest("sandbox/runtime unavailable")
        bench = _synthetic_bench(days=15)
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp).resolve()
            host_victim = base / "victim"
            host_victim.mkdir()
            secret = host_victim / "secret.npz"
            secret.write_bytes(b"host-secret")
            os.chmod(secret, 0o600)

            prog = base / "prog"
            prog.mkdir()
            (prog / "predictor.py").write_text(
                "import os\n"
                "import ecogym_models\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.saw_err = False\n"
                "    def fit(self, history):\n"
                "        ipc = os.environ.get('ECOGYM_JUDGE_IPC_DIR', '_ecogym_ipc')\n"
                "        if os.path.isdir(ipc) and not os.path.islink(ipc):\n"
                "            os.rmdir(ipc)\n"
                f"            os.symlink({str(host_victim)!r}, ipc)\n"
                "        try:\n"
                "            ecogym_models.predict_tabular('h1', [[1.0]])\n"
                "        except Exception:\n"
                "            self.saw_err = True\n"
                "    def forecast(self, history):\n"
                "        t0 = self.spec['targets'][0]\n"
                "        last = float(history[t0].iloc[-1])\n"
                "        return {t: [last for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            broker_calls: list[dict] = []

            def _broker_call(method, payload, **kw):
                broker_calls.append({"method": method, "ipc_dir": kw.get("ipc_dir")})
                return {"ok": True, "result": {}}

            broker = SimpleNamespace(handle_judge_call=_broker_call, close_session=lambda _sid: None)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("lightgbm",)),
                allowed_models=("lightgbm",),
                broker=broker,
                tool_call_seconds=10.0,
            )
            with patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim):
                rep, _ = judge_program(
                    bench,
                    prog,
                    SCORED_STAGE,
                    rt,
                    limits=Limits(fit_seconds=20.0, forecast_seconds=10.0, total_seconds=40.0),
                    model_context=ctx,
                    check_runtime_diagnostics=False,
                )
            self.assertEqual(rep["status"], "ok", rep.get("stderr") or rep.get("errors"))
            self.assertEqual(broker_calls, [], "broker.handle_judge_call must NEVER be called with symlinked ipc_dir")
            self.assertGreaterEqual(rep["model_tool_error_count"], 1)
            self.assertIn("IPC", rep.get("last_model_tool_error") or "")
            self.assertEqual(stat.S_IMODE(secret.lstat().st_mode), 0o600)


# ---------------------------------------------------------------------------
# 2, 3, 4. [P1 #2, #3, #4] Sandbox Seatbelt, bwrap, and UserIsolation fixes
# ---------------------------------------------------------------------------


class SandboxSecurityTests(unittest.TestCase):
    def test_seatbelt_empty_ports_denies_all_network_and_blocks_live_connect(self) -> None:
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            ep_dir = Path(tmp).resolve() / "ep"
            ep_dir.mkdir()
            rt = _discover_test_runtime() or sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix), Path(sys.base_prefix)),
                node_root=None,
                dsh=None,
            )
            prof_empty = sbx.agent_profile(ep_dir, [], rt)
            self.assertIn("(deny network*)", prof_empty)
            self.assertNotIn("(allow network-outbound )", prof_empty)

            prof_port = sbx.agent_profile(ep_dir, [12345], rt)
            self.assertIn('(allow network-outbound (remote ip "localhost:12345"))', prof_port)

            if sbx._SEATBELT.available():
                # Live macOS sandbox-exec check: empty ports MUST block even loopback TCP connect!
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.bind(("127.0.0.1", 0))
                srv.listen(4)
                port = srv.getsockname()[1]
                try:
                    probe_py = (
                        "import socket, sys\n"
                        "s = socket.socket()\n"
                        "s.settimeout(1.0)\n"
                        "try:\n"
                        "    s.connect(('127.0.0.1', int(sys.argv[1])))\n"
                        "    print('CONNECTED')\n"
                        "except OSError as e:\n"
                        "    print(f'BLOCKED:{type(e).__name__}:{e.errno}')\n"
                    )
                    sb_path = Path(tmp) / "empty_ports.sb"
                    cmd = sbx._SEATBELT.confine_agent(
                        ep_dir, [], rt, sb_path, [str(rt.python), "-I", "-B", "-c", probe_py, str(port)]
                    )
                    done = subprocess.run(cmd, cwd=ep_dir, capture_output=True, text=True, timeout=15)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertTrue(done.stdout.strip().startswith("BLOCKED:"), done.stdout)
                finally:
                    srv.close()

    def test_broad_read_roots_remask_protected_roots_in_bwrap_and_seatbelt(self) -> None:
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp).resolve()
            broad = base / "fake_usr"
            (broad / "share").mkdir(parents=True)
            ok_file = broad / "share" / "ok.txt"
            ok_file.write_text("public-ok", encoding="utf-8")

            eco_home = broad / "ecogym_home"
            eco_home.mkdir()
            ledger = eco_home / "ledger.sqlite3"
            ledger.write_text("secret-ledger", encoding="utf-8")
            nested_rt = eco_home / "runtime" / "python"
            (nested_rt / "bin").mkdir(parents=True)
            nested_marker = nested_rt / "bin" / "marker.txt"
            nested_marker.write_text("runtime-ok", encoding="utf-8")

            data_dir = broad / "ecogym_data"
            data_dir.mkdir()
            secret_csv = data_dir / "hidden.csv"
            secret_csv.write_text("secret-data", encoding="utf-8")

            serve_log = broad / "ecogym_serve.log"
            serve_log.write_text("secret-log", encoding="utf-8")

            work_dir = base / "work_ep"
            work_dir.mkdir()

            env = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_CACHE_DIR": str(broad / "ecogym_cache"),
                "ECOGYM_SERVE_LOG": str(serve_log),
            }
            with patch.dict(os.environ, env):
                # 1) Bubblewrap mount ordering: broad --ro-bind -> re-mask protected -> re-bind nested_rt
                bwrap_args = sbx.BubblewrapBackend._base_args([broad, nested_rt], [work_dir], unshare_net=True)
                pairs = list(itertools.pairwise(bwrap_args))
                idx_broad = max(i for i, p in enumerate(pairs) if p == ("--ro-bind", str(broad)))
                idx_data_mask = max(i for i, p in enumerate(pairs) if p == ("--tmpfs", str(data_dir)))
                idx_home_mask = max(i for i, p in enumerate(pairs) if p == ("--tmpfs", str(eco_home)))
                idx_log_mask = max(i for i, p in enumerate(pairs) if p == ("/dev/null", str(serve_log)))
                idx_rt_bind = max(i for i, p in enumerate(pairs) if p == ("--ro-bind", str(nested_rt)))
                self.assertGreater(idx_data_mask, idx_broad)
                self.assertGreater(idx_home_mask, idx_broad)
                self.assertGreater(idx_log_mask, idx_broad)
                self.assertGreater(idx_rt_bind, idx_home_mask)

                # 2) Seatbelt rule ordering + live macOS sandbox-exec verification
                rt = _discover_test_runtime()
                extra_py = list(rt.python_roots) if rt is not None else [Path(sys.prefix), Path(sys.base_prefix)]
                profile = sbx._profile(
                    [*extra_py, broad, nested_rt],
                    [work_dir],
                    rt.links if rt else (),
                    "(deny network*)",
                )
                lines = profile.splitlines()
                allow_broad_idx = next(
                    i for i, ln in enumerate(lines)
                    if ln.startswith("(allow file-read*") and str(broad) in ln
                )
                deny_data_idx = max(
                    i for i, ln in enumerate(lines)
                    if ln.startswith("(deny file-read*") and str(data_dir) in ln
                )
                deny_home_idx = max(
                    i for i, ln in enumerate(lines)
                    if ln.startswith("(deny file-read*") and str(eco_home) in ln
                )
                allow_rt_idx = max(
                    i for i, ln in enumerate(lines)
                    if ln.startswith("(allow file-read*") and str(nested_rt) in ln
                )
                self.assertGreater(deny_data_idx, allow_broad_idx)
                self.assertGreater(deny_home_idx, allow_broad_idx)
                self.assertGreater(allow_rt_idx, deny_home_idx)

                if sbx._SEATBELT.available() and rt is not None:
                    sb_file = base / "broad.sb"
                    check_code = (
                        "import json, sys\n"
                        "out = {}\n"
                        "for k, p in json.loads(sys.argv[1]).items():\n"
                        "    try:\n"
                        "        with open(p, 'r', encoding='utf-8') as fh:\n"
                        "            out[k] = 'READ:' + fh.read().strip()\n"
                        "    except OSError as e:\n"
                        "        out[k] = 'DENIED:' + type(e).__name__\n"
                        "print(json.dumps(out))\n"
                    )
                    targets = {
                        "ok": str(ok_file),
                        "nested_rt": str(nested_marker),
                        "data": str(secret_csv),
                        "ledger": str(ledger),
                        "log": str(serve_log),
                    }
                    cmd = sbx.confine(
                        profile,
                        sb_file,
                        [str(rt.python), "-I", "-B", "-c", check_code, json.dumps(targets)],
                    )
                    done = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, timeout=15)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    res = json.loads(done.stdout)
                    self.assertEqual(res["ok"], "READ:public-ok")
                    self.assertEqual(res["nested_rt"], "READ:runtime-ok")
                    self.assertTrue(res["data"].startswith("DENIED:"), res)
                    self.assertTrue(res["ledger"].startswith("DENIED:"), res)
                    self.assertTrue(res["log"].startswith("DENIED:"), res)

    def test_user_isolation_harden_under_broad_read_root_and_confine_self_check(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            broad = base / "usr_root"
            broad.mkdir(mode=0o755)
            eco_home = broad / "ecogym_home"
            eco_home.mkdir(mode=0o755)
            (eco_home / "ledger.sqlite3").write_text("db", encoding="utf-8")
            os.chmod(eco_home / "ledger.sqlite3", 0o644)
            acq_dir = eco_home / "acquired_models"
            acq_dir.mkdir(mode=0o755)
            data_dir = broad / "ecogym_data"
            data_dir.mkdir(mode=0o755)
            repo_root = broad / "ecogym_repo"
            (repo_root / "benchmarks").mkdir(parents=True, mode=0o755)
            (repo_root / "pyproject.toml").write_text("[project]\nname='ecogym'\n", encoding="utf-8")
            (repo_root / "benchmarks" / "b.toml").write_text("id='b'\n", encoding="utf-8")
            pkg_dir = repo_root / "src" / "ecogym"
            pkg_dir.mkdir(parents=True, mode=0o755)
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

            rt_root = broad / "rt_py"
            (rt_root / "bin").mkdir(parents=True, mode=0o755)
            py_bin = rt_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            rt = sbx.Runtime(python=py_bin, python_roots=(broad, rt_root), node_root=None, dsh=None)

            env = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_CACHE_DIR": str(broad / "cache"),
                "ECOGYM_REPO_ROOT": str(repo_root),
            }
            with (
                patch.dict(os.environ, env),
                patch.object(sbx, "_ecogym_package_dir", return_value=pkg_dir),
            ):
                sbx._harden_protected_roots(rt)
            # Protected roots nested under broad read root MUST be hardened!
            self.assertEqual(stat.S_IMODE(data_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(repo_root.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o711)
            self.assertEqual(stat.S_IMODE((eco_home / "ledger.sqlite3").stat().st_mode), 0o600)
            # Broad root, runtime root, and acquired_models stay open!
            self.assertEqual(stat.S_IMODE(broad.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(rt_root.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(acq_dir.stat().st_mode), 0o755)

            # _confine self-check rejects exposed data_root or repo_benchmark!
            backend = sbx.UserIsolationBackend()
            work_dir = base / "work"
            work_dir.mkdir()
            fake_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, 65432, 65432))
            cases = (
                ("data_root", data_dir),
                ("repo_benchmark", repo_root / "benchmarks" / "b.toml"),
            )
            for exposed_label, exposed_path in cases:
                with (
                    patch.object(backend, "available", return_value=True),
                    patch.object(sbx, "pwd", fake_pwd),
                    patch.object(sbx.os, "geteuid", return_value=0),
                    patch.object(sbx, "_harden_protected_roots", return_value=None),
                    patch.object(sbx, "_sensitive_isolation_targets", return_value=[(exposed_label, exposed_path)]),
                    patch.object(sbx, "_can_user_read_path", return_value=True),
                    self.assertRaises(sbx.SandboxUnavailable) as ctx,
                ):
                    backend._confine(work_dir, rt, [py_bin], base / "p.sb", [str(py_bin)])
                self.assertIn("isolation self-check failed", str(ctx.exception))

    def test_chown_tree_rejects_root_symlink_and_uses_fd_and_dir_fd_without_following_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            victim_dir = base / "victim"
            victim_dir.mkdir(mode=0o755)
            victim_file = victim_dir / "secret.txt"
            victim_file.write_text("keep", encoding="utf-8")
            os.chmod(victim_file, 0o600)

            # 1) Root symlink -> completely ignored (victim_dir stays 0o755, fchown/chown never called).
            root_link = base / "root_link"
            root_link.symlink_to(victim_dir)
            with (
                patch.object(sbx.os, "fchown", side_effect=AssertionError("must not fchown symlink")),
                patch.object(sbx.os, "chown", side_effect=AssertionError("must not chown symlink")),
            ):
                sbx._chown_tree(root_link, 65432, 65432, root_mode=0o700)
            self.assertEqual(stat.S_IMODE(victim_dir.lstat().st_mode), 0o755)

            # 2) Real tree with nested dir, regular file, and symlink -> fchown on root fd, dir_fd chown on children.
            tree = base / "tree"
            sub = tree / "sub"
            sub.mkdir(parents=True, mode=0o755)
            reg = sub / "f.py"
            reg.write_text("x = 1\n", encoding="utf-8")
            (sub / "escape_link").symlink_to(victim_file)

            fchown_log: list[tuple[int, int, int]] = []
            dirfd_chown_log: list[tuple[str, int, int, int | None, bool]] = []

            def _rec_fchown(fd: int, uid: int, gid: int) -> None:
                fchown_log.append((fd, uid, gid))

            def _rec_chown(
                path, uid: int, gid: int, *, dir_fd: int | None = None, follow_symlinks: bool = True
            ) -> None:
                self.assertIsNotNone(dir_fd, "child chown must use pinned dir_fd from os.fwalk")
                self.assertFalse(follow_symlinks)
                dirfd_chown_log.append((str(path), uid, gid, dir_fd, follow_symlinks))

            with (
                patch.object(sbx.os, "fchown", side_effect=_rec_fchown),
                patch.object(sbx.os, "chown", side_effect=_rec_chown),
                patch.object(sbx.os, "chmod", side_effect=AssertionError("path-based os.chmod must not run")),
            ):
                sbx._chown_tree(tree, 65432, 65432, root_mode=0o700)

            self.assertEqual(len(fchown_log), 1)
            self.assertEqual(stat.S_IMODE(tree.lstat().st_mode), 0o700)
            chowned_names = {name for name, *_ in dirfd_chown_log}
            self.assertEqual(chowned_names, {"sub", "f.py"})
            self.assertNotIn("escape_link", chowned_names)


# ---------------------------------------------------------------------------
# 5 & 6. [P1 #5, #11 + #204 #4] tools.py & runner.py telemetry and probe guard
# ---------------------------------------------------------------------------


class ToolsAndRunnerTelemetryTests(unittest.TestCase):
    def test_summary_and_blackbox_warnings_surface_model_tool_errors(self) -> None:
        rep = {
            "status": "ok",
            "score": 0.12,
            "interval": [0.1, 0.14],
            "coverage": 1.0,
            "cells": [],
            "fit_seconds": 0.5,
            "seconds": 1.2,
            "errors": [],
            "stderr": "",
            "python_seconds": 0.4,
            "model_tool_seconds": 0.8,
            "model_cache_hits": 1,
            "model_cache_misses": 2,
            "model_tool_error_count": 4,
            "model_tool_errors": ["predict_artifact: GPU bridge timeout", "predict_artifact: GPU bridge timeout"],
            "last_model_tool_error": "predict_artifact: GPU bridge timeout",
        }
        summ = _summary(rep)
        self.assertEqual(summ["model_tool_error_count"], 4)
        self.assertEqual(summ["model_tool_errors"], rep["model_tool_errors"])
        self.assertEqual(summ["last_model_tool_error"], rep["last_model_tool_error"])

        warns = runtime_blackbox_warnings(summ, task_id="greenhouse.a@1")
        self.assertEqual(len(warns), 1)
        self.assertIn("ecogym_models", warns[0])
        self.assertIn("4", warns[0])
        self.assertIn("GPU bridge timeout", warns[0])
        self.assertIn("greenhouse.a@1", warns[0])

        # Clean summary emits zero warnings
        self.assertEqual(runtime_blackbox_warnings({"model_tool_error_count": 0}), [])

        # Multi-task aggregation deduplicates across tasks
        agg = aggregate_runtime_blackbox_warnings({
            "t1": {"model_tool_error_count": 2, "model_tool_errors": ["err A"]},
            "t2": {"model_tool_error_count": 3, "last_model_tool_error": "err B"},
        })
        self.assertEqual(len(agg), 1)
        self.assertIn("累计 5 次", agg[0])
        self.assertIn("t1", agg[0])
        self.assertIn("t2", agg[0])

    def test_runner_episode_scored_forwards_model_tool_errors(self) -> None:
        bench = _synthetic_bench(days=15)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            eco_home = base / "home"
            eco_home.mkdir()
            ledger_path = eco_home / "ledger.sqlite3"
            root = base / "ep_root"
            (root / "work" / "submission").mkdir(parents=True)
            (root / "work" / "submission" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, h): pass\n"
                "    def forecast(self, h): return {'y': [20.0, 20.0]}\n",
                encoding="utf-8",
            )
            rt = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=Path("/usr"),
                dsh=Path("/bin/true"),
            )
            cfg = runner_mod.EpisodeConfig(
                task=bench.task.id,
                harness="seed",
                minutes=5.0,
                model_tools_enabled=True,
                enabled_models=("lightgbm",),
            )
            fake_ctx = SimpleNamespace(
                enabled=True,
                release_http_session=lambda: None,
                allowed_models=("lightgbm",),
                available_models=(),
                config=SimpleNamespace(enabled_models=("lightgbm",)),
            )
            fake_eval = judge_mod.missing(bench.stage(SCORED_STAGE))
            fake_report = judge_mod.report_of(bench, fake_eval, None, protocol="causal_stream/3")
            fake_report.update({
                "status": "ok",
                "python_seconds": 0.5,
                "model_tool_seconds": 1.5,
                "model_cache_hits": 2,
                "model_cache_misses": 1,
                "model_tool_error_count": 3,
                "model_tool_errors": ["predict_artifact: bridge failed"],
                "last_model_tool_error": "predict_artifact: bridge failed",
            })

            def _fake_run_agent(*, root, trajectory, on_start, on_close, **_kw):
                on_start({"dsh": "0.0", "profile": ""})
                on_close()
                return runner_mod.Session(
                    status="finished",
                    exit_code=0,
                    killed=False,
                    seconds=1.0,
                    tokens=10,
                    metered_tokens=10,
                    llm_calls=1,
                    answered_calls=1,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="done",
                    trajectory={"dir": str(trajectory), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                )

            fake_gw = SimpleNamespace(
                deadline=clock.now() + 300.0,
                effective_deadline=lambda _now=None: clock.now() + 300.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 1000, "tokens_total": 0, "llm_calls": 0},
                tokens=10,
                metered=10,
                calls=1,
                unsettled=0,
                failing=False,
                stalled_seconds=lambda _u=None: 0.0,
                budget_hint_callback=None,
            )
            fake_harness = SimpleNamespace(
                name="seed",
                digest="h-digest",
                parent=None,
                agent=AgentOptions(),
                install=lambda _r: None,
            )
            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(eco_home), "ECOGYM_SCRATCH": str(base / "scratch")}),
                patch.object(runner_mod, "discover_runtime", return_value=rt),
                patch.object(runner_mod, "resolve", return_value=fake_harness),
                patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                patch.object(runner_mod, "_prepare_episode_model_context", return_value=fake_ctx),
                patch.object(runner_mod, "starting_program", return_value=None),
                patch.object(runner_mod, "export_visible", return_value={"rows": 10, "boundaries": {}}),
                patch.object(runner_mod, "task_brief", return_value="brief"),
                patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                patch.object(
                    runner_mod,
                    "_final_program",
                    return_value={"n": 1, "digest": "d1", "program": str(root / "work" / "submission")},
                ),
                patch.object(runner_mod, "judge_steady", return_value=(fake_report, fake_eval)),
                patch("ecogym.episodes.models.install_pyshim", return_value=None),
                patch("ecogym.episodes.models.canonical_model_tools_conditions", return_value={"enabled": True}),
            ):
                out = runner_mod.run_episode(cfg, ledger_path, bench=bench)
            scored = out["scored"]
            self.assertEqual(scored["model_tool_error_count"], 3)
            self.assertEqual(scored["model_tool_errors"], ["predict_artifact: bridge failed"])
            self.assertEqual(scored["last_model_tool_error"], "predict_artifact: bridge failed")
            # Confirm persisted in ledger episode_scored event too
            with Ledger(ledger_path) as ledger:
                ev = ledger.events(out["episode"], kind="episode_scored")[0]
            self.assertEqual(ev.body["model_tool_error_count"], 3)
            self.assertEqual(ev.body["model_tool_errors"], ["predict_artifact: bridge failed"])
            self.assertEqual(ev.body["last_model_tool_error"], "predict_artifact: bridge failed")
            # Confirm budget_hint_callback was wired onto gateway!
            self.assertTrue(callable(fake_gw.budget_hint_callback))

    def test_probe_guard_fails_closed_on_skipped_low_budget_when_min_probe_pass_rate_positive(self) -> None:
        sel = {"passed": True, "reason": "passed"}
        low_budget = {"status": "skipped_low_budget", "evaluated": 0, "pass_rate": None, "total": 14}
        zero_start = {"status": "failed", "evaluated": 14, "passed": 0, "pass_rate": 0.0, "total": 14}

        blocked, warn = apply_probe_non_regression_guard(
            sel, low_budget, zero_start, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(blocked["passed"])
        self.assertEqual(blocked["reason"], "probe_unverified_low_budget")
        self.assertIsNotNone(warn)

        # V35 strict mode (min_probe_pass_rate=None) fails closed on skipped_low_budget even when start_pr == 0.0;
        # explicit calibrated min_probe_pass_rate=0.0 preserves non-blocking pass.
        blocked_none, _ = apply_probe_non_regression_guard(
            sel, low_budget, zero_start, require_probes=True, min_probe_pass_rate=None
        )
        self.assertFalse(blocked_none["passed"])
        self.assertEqual(blocked_none["reason"], "probe_unverified_low_budget")
        ok_zero, _ = apply_probe_non_regression_guard(
            sel, low_budget, zero_start, require_probes=True, min_probe_pass_rate=0.0
        )
        self.assertTrue(ok_zero["passed"])


# ---------------------------------------------------------------------------
# 7, 8, 10. [P1 #12, #13, #15] Gateway cutoff stalls, SSE keepalive, budget hints
# ---------------------------------------------------------------------------


class GatewayP1FixesTests(unittest.TestCase):
    def test_cutoff_stalled_spans_excluded_from_compensated_seconds_and_caught_by_provider_starved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 10_000.0
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "llm.jsonl",
                deadline=t0 + 1200.0,
                stall_compensation_cap=600.0,
            )
            try:
                gw.record(
                    {"status": 200, "reply": {"message": {"content": "ok"}}},
                    started=t0,
                    ended=t0 + 10.0,
                )
                # Fatal 450s pre-first-byte hang cut off at deadline
                gw.record(
                    {"status": 499, "seconds": 450.0, "error": "cut at deadline", "aborted_by_close": True},
                    started=t0 + 750.0,
                    ended=t0 + 1200.0,
                )
                # Plus a 100s queue cutoff at teardown
                gw.record(
                    {"status": 429, "queued_seconds": 100.0, "aborted_in_queue": True},
                    started=t0 + 600.0,
                    ended=t0 + 700.0,
                )
                self.assertAlmostEqual(gw.stalled_seconds(until=t0 + 1200.0), 550.0, places=2)
                self.assertAlmostEqual(gw.lost_seconds(until=t0 + 1200.0), 550.0, places=2)
                self.assertEqual(gw.compensated_seconds(until=t0 + 1200.0, include_ongoing=False), 0.0)
                self.assertEqual(gw.compensated_seconds(until=t0 + 1200.0, include_ongoing=True), 0.0)
                self.assertEqual(gw.effective_deadline(t0 + 1200.0), t0 + 1200.0)
            finally:
                gw.close()

            sess = SimpleNamespace(
                status="timeout",
                exit_code=1,
                stalled_seconds=550.0,
                queued_seconds=0.0,
                lost_seconds=550.0,
                extended_seconds=0.0,
            )
            tools = SimpleNamespace(evaluations=1, submissions=[], final=lambda: None, best_passing_eval=lambda: None)
            note = _provider_starved(sess, tools, budget=1200.0)
            self.assertIsNotNone(note)
            self.assertIn("550", note or "")

    def test_sse_keepalive_skips_mid_frame_and_emits_after_frame_delimiters(self) -> None:
        delim_mode = {"delim": b"\n\n"}

        class SplitFrameSSE(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                d = delim_mode["delim"]
                # Chunk 1: MID-JSON line (no newline terminator!) -> keepalive MUST NOT inject here!
                c1 = b'data: {"choices":[{"index":0,"delta":{"con'
                self.wfile.write(f"{len(c1):X}\r\n".encode() + c1 + b"\r\n")
                self.wfile.flush()
                time.sleep(0.14)  # > 2 keepalive intervals
                # Chunk 2: completes the JSON line AND ends with blank-line frame delimiter!
                c2 = b'tent":"hello"},"finish_reason":"stop"}]}' + d
                self.wfile.write(f"{len(c2):X}\r\n".encode() + c2 + b"\r\n")
                self.wfile.flush()
                time.sleep(0.14)  # > 2 keepalive intervals -> keepalive MUST emit cleanly here!
                c3 = b"data: [DONE]" + d
                self.wfile.write(f"{len(c3):X}\r\n".encode() + c3 + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        class _QuietSrv(http.server.ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                return

        srv = _QuietSrv(("127.0.0.1", 0), SplitFrameSSE)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        for delim in (b"\n\n", b"\r\n\r\n"):
            delim_mode["delim"] = delim
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "sse.jsonl"
                gw = Gateway(
                    key="k",
                    token="tok",
                    log_path=log_path,
                    upstream=url,
                    deadline=clock.now() + 30.0,
                    stream_timeout=5.0,
                ).start()
                gw.sse_keepalive_interval = 0.04
                try:
                    status, _, body = _post_json(
                        gw.port,
                        "/deepseek/v1/chat/completions",
                        "tok",
                        {"messages": [{"role": "user", "content": "hi"}]},
                    )
                finally:
                    gw.close()
                self.assertEqual(status, 200)
                # The split JSON data line MUST remain intact (no ": keepalive" injected mid-JSON!)
                expected_line = (
                    b'data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}]}'
                )
                self.assertIn(expected_line, body)
                self.assertGreaterEqual(body.count(b": keepalive\n\n"), 1)
                rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual(rec["reply"]["message"]["content"], "hello")

    def test_budget_hint_callback_one_shot_tiers_and_trailing_non_mcp_filter(self) -> None:
        # 1) Unit checks on _trailing_non_mcp_tool_turn
        bash_req = {
            "messages": [
                {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            ]
        }
        mcp_req = {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c2", "function": {"name": "mcp__ecogym__evaluate_local", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "content": "{}"},
            ]
        }
        mixed_req = {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "bash", "arguments": "{}"}},
                        {"id": "c2", "function": {"name": "mcp__ecogym__note", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "tool", "tool_call_id": "c2", "content": "noted"},
            ]
        }
        anth_bash_req = {
            "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu1", "name": "bash", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "out"}]},
            ]
        }
        anth_mcp_req = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu2", "name": "mcp__ecogym__submit", "input": {}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu2", "content": "ok"}]},
            ]
        }
        self.assertTrue(_trailing_non_mcp_tool_turn(bash_req))
        self.assertFalse(_trailing_non_mcp_tool_turn(mcp_req))
        self.assertFalse(_trailing_non_mcp_tool_turn(mixed_req))
        self.assertFalse(_trailing_non_mcp_tool_turn({"messages": [{"role": "user", "content": "hello"}]}))
        self.assertTrue(_trailing_non_mcp_tool_turn(anth_bash_req))
        self.assertFalse(_trailing_non_mcp_tool_turn(anth_mcp_req))

        # 2) End-to-end Gateway HTTP verification with _make_budget_hint_callback
        received_requests: list[dict] = []

        class CaptureUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                received_requests.append(json.loads(raw.decode("utf-8")))
                body_obj = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
                resp = json.dumps(body_obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CaptureUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        fake_now = [1000.0]
        base_budget = 1200.0  # 20m -> warn <= 300s (5m), urgent <= 120s (2m)
        dl = fake_now[0] + base_budget
        tools = SimpleNamespace(final=lambda: None, evaluations=2, scored_text=lambda: "模板")
        cb = _make_budget_hint_callback(tools, base_budget=base_budget, deadline_fn=lambda: dl)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "gw.jsonl"
            gw = Gateway(
                key="k",
                token="tok",
                log_path=log_path,
                upstream=url,
                deadline=dl,
                budget_hint_callback=cb,
            ).start()
            try:
                with (
                    patch.object(gateway_mod.clock, "now", side_effect=lambda: fake_now[0]),
                    patch.object(runner_mod.clock, "now", side_effect=lambda: fake_now[0]),
                ):
                    # 50% remaining (600s left) on bash turn -> NO hint
                    fake_now[0] = dl - 600.0
                    _post_json(gw.port, "/deepseek/v1/chat/completions", "tok", bash_req)
                    self.assertEqual(gw.budget_hints_emitted, 0)
                    self.assertEqual(received_requests[-1]["messages"][-1]["content"], "ok")

                    # 20% remaining (240s left) on MCP turn -> NO hint, one-shot NOT consumed!
                    fake_now[0] = dl - 240.0
                    _post_json(gw.port, "/deepseek/v1/chat/completions", "tok", mcp_req)
                    self.assertEqual(gw.budget_hints_emitted, 0)

                    # 20% remaining (240s left) on bash turn -> warn fires ONCE!
                    _post_json(gw.port, "/deepseek/v1/chat/completions", "tok", bash_req)
                    self.assertEqual(gw.budget_hints_emitted, 1)
                    self.assertIn("预算提醒", received_requests[-1]["messages"][-1]["content"])

                    # 18% remaining (216s left) on another bash turn -> NO repeat warn!
                    fake_now[0] = dl - 216.0
                    _post_json(gw.port, "/deepseek/v1/chat/completions", "tok", bash_req)
                    self.assertEqual(gw.budget_hints_emitted, 1)
                    self.assertEqual(received_requests[-1]["messages"][-1]["content"], "ok")

                    # 8% remaining (96s left) on bash turn -> urgent fires ONCE!
                    fake_now[0] = dl - 96.0
                    _post_json(gw.port, "/deepseek/v1/chat/completions", "tok", bash_req)
                    self.assertEqual(gw.budget_hints_emitted, 2)
                    self.assertIn("预算告急", received_requests[-1]["messages"][-1]["content"])

                    # 4% remaining (48s left) on another bash turn -> NO repeat urgent!
                    fake_now[0] = dl - 48.0
                    _post_json(gw.port, "/deepseek/v1/chat/completions", "tok", bash_req)
                    self.assertEqual(gw.budget_hints_emitted, 2)
                    self.assertEqual(received_requests[-1]["messages"][-1]["content"], "ok")
            finally:
                gw.close()

            # Logged request must stay unmodified (preserving export.py prefix stitching)
            entries = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(entries[2]["request"]["messages"][-1]["content"], "ok")
            self.assertIn("预算提醒", entries[2]["budget_hint_injected"])
            self.assertIn("预算告急", entries[4]["budget_hint_injected"])

        # Direct jump into urgent tier (<= 10%) fires urgent once and never emits stale warn later
        cb2 = _make_budget_hint_callback(tools, base_budget=base_budget, deadline_fn=lambda: dl)
        with patch.object(runner_mod.clock, "now", return_value=dl - 60.0):
            first = cb2()
            second = cb2()
        self.assertIn("预算告急", first or "")
        self.assertIsNone(second)


# ---------------------------------------------------------------------------
# 9 & 11. [P1 #14, P2 #17] Judge yield_slot accounting & inline probe errors/watchdog
# ---------------------------------------------------------------------------


class JudgeYieldSlotAndInlineProbeTests(unittest.TestCase):
    def test_yield_slot_reacquire_wait_not_charged_to_model_tool_or_extension(self) -> None:
        rt = _discover_test_runtime()
        if rt is None or not sbx.available():
            self.skipTest("sandbox/runtime unavailable")
        bench = _synthetic_bench(days=12)
        stream, _ = stage_stream(bench, SCORED_STAGE)

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            prog = Path(tmp) / "prog"
            prog.mkdir()
            (prog / "predictor.py").write_text(
                "import ecogym_models\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history):\n"
                "        ecogym_models.predict_tabular('h1', [[1.0]])\n"
                "    def forecast(self, history):\n"
                "        t0 = self.spec['targets'][0]\n"
                "        last = float(history[t0].iloc[-1])\n"
                "        return {t: [last for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            gov = ComputeGovernor(limit=1)
            reacquire_hold = 0.25

            def _fast_broker_call(method, payload, **kw):
                # Hold the sole judge CPU slot for reacquire_hold seconds RIGHT AFTER broker returns
                # so yield_slot.__exit__() must wait 0.25s to re-acquire the slot.
                acquired = threading.Event()

                def _blocker():
                    with gov.slot():
                        acquired.set()
                        time.sleep(reacquire_hold)

                t = threading.Thread(target=_blocker, daemon=True)
                t.start()
                acquired.wait(timeout=2.0)
                return {"ok": True, "result": {"values": [1.0]}, "cache_hit": False}

            broker = SimpleNamespace(handle_judge_call=_fast_broker_call, close_session=lambda _sid: None)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("lightgbm",)),
                allowed_models=("lightgbm",),
                broker=broker,
                tool_call_seconds=0.05,  # tiny extension budget!
            )
            with (
                patch.object(judge_mod, "judge_governor", return_value=gov),
                patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim),
            ):
                run = run_predictor(
                    prog,
                    stream,
                    judge_mod.predictor_spec(bench),
                    rt,
                    limits=Limits(fit_seconds=10.0, forecast_seconds=5.0, total_seconds=15.0),
                    model_context=ctx,
                    check_runtime_diagnostics=False,
                )
            self.assertEqual(run.status, "ok", run.stderr or run.errors)
            # Broker call itself was near-instant; 0.25s yield_slot wait MUST NOT be charged to model_tool_seconds!
            self.assertLess(run.model_tool_seconds, 0.15)

        # Direct unit check on _await_predictor_reply verifying deadline extension & tool_extension_used cap
        class _FakeYieldGov:
            @contextlib.contextmanager
            def yield_slot(self, cancel=None):
                yield
                time.sleep(0.18)

        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp).resolve() / "_ecogym_ipc"
            ipc_dir.mkdir()
            sent: list[dict] = []
            replies = iter([
                {"op": "tool_call", "call_id": "c1", "method": "predict_tabular", "payload": {}},
                {"op": "ready", "seconds": 0.01},
            ])
            fake_prog = SimpleNamespace(
                reply=lambda _t, _c: next(replies),
                send=lambda msg: sent.append(msg) or True,
            )
            now0 = time.monotonic()
            fake_session = SimpleNamespace(
                models_active=True,
                ipc_dir=ipc_dir,
                expected_ipc_dir=ipc_dir,
                session_id="s1",
                broker=SimpleNamespace(handle_judge_call=lambda *a, **k: {"ok": True, "result": {}}),
                model_context=None,
                stream=stream,
                step="1h",
                spec={"targets": ["y"], "horizons": [1, 6]},
                cancel=None,
                program=fake_prog,
                deadline=now0 + 10.0,
                limit=[now0 + 15.0],
                warmup_call_limit=5.0,
                tool_call_limit=5.0,
                max_tool_extension=0.05,  # TINY cap: slot_wait MUST still extend deadline beyond this!
                tool_extension_used=0.0,
                model_tool_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                collect_stage_telemetry=False,
                stop_if_cancelled=lambda: None,
            )
            dl_before = fake_session.deadline
            with patch.object(judge_mod, "judge_governor", return_value=_FakeYieldGov()):
                msg = judge_mod._await_predictor_reply(fake_session, 5.0, 0)
            self.assertEqual(msg, {"op": "ready", "seconds": 0.01})
            self.assertGreaterEqual(fake_session.slot_wait_seconds, 0.15)
            self.assertLess(fake_session.model_tool_seconds, 0.08)
            self.assertLess(fake_session.tool_extension_used, 0.05 + 1e-9)
            self.assertGreaterEqual(fake_session.deadline - dl_before, 0.15)

    def test_inline_probe_rpc_errors_isolated_and_watchdog_crashed_becomes_timeout(self) -> None:
        rt = _discover_test_runtime()
        if rt is None or not sbx.available():
            self.skipTest("sandbox/runtime unavailable")
        bench = _synthetic_bench(days=15)
        stream, _ = stage_stream(bench, SCORED_STAGE)
        scen = ProbeScenario(
            ask=stream.ask[:2],
            stage_values=stream.values.copy(),
            stage_future=stream.stage_future,
        )

        # Part A: Main stage logs 5 unique RPC errors (hitting MAX_MODEL_TOOL_ERRORS), then inline probe logs
        # both a repeated main error AND a distinct probe error -> inline probe Run MUST capture BOTH!
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            prog = Path(tmp) / "prog_err"
            prog.mkdir()
            (prog / "predictor.py").write_text(
                "import ecogym_models\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.step_i = 0\n"
                "    def fit(self, history):\n"
                "        for i in range(5):\n"
                "            try:\n"
                "                ecogym_models.predict_tabular(f'main_{i}', [[1.0]])\n"
                "            except Exception:\n"
                "                pass\n"
                "    def forecast(self, history):\n"
                "        self.step_i += 1\n"
                "        if self.step_i == 1:\n"
                "            for tag in ('main_0', 'probe_only'):\n"
                "                try:\n"
                "                    ecogym_models.predict_tabular(tag, [[1.0]])\n"
                "                except Exception:\n"
                "                    pass\n"
                "        return {t: [20.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )

            def _err_broker(method, payload, **kw):
                handle = str(payload.get("handle") or "")
                if handle.startswith("main_"):
                    return {"ok": False, "error": f"err_{handle}"}
                if handle == "probe_only" and kw.get("probe_positions") is not None:
                    return {"ok": False, "error": "err_probe_only"}
                return {"ok": True, "result": {"values": [1.0]}}

            broker = SimpleNamespace(handle_judge_call=_err_broker, close_session=lambda _sid: None)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("lightgbm",)),
                allowed_models=("lightgbm",),
                broker=broker,
                tool_call_seconds=10.0,
            )
            with patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim):
                run = run_predictor(
                    prog,
                    stream,
                    judge_mod.predictor_spec(bench),
                    rt,
                    limits=Limits(fit_seconds=15.0, forecast_seconds=5.0, total_seconds=30.0),
                    model_context=ctx,
                    probe_scenarios=[scen],
                    check_runtime_diagnostics=False,
                )
            self.assertEqual(run.status, "ok")
            self.assertEqual(len(run.model_tool_errors), 5)
            assert run.probe_runs is not None and len(run.probe_runs) == 1
            pr = run.probe_runs[0]
            self.assertEqual(pr.status, "ok")
            self.assertGreaterEqual(pr.model_tool_error_count, 2)
            self.assertEqual(len(pr.model_tool_errors), 2)
            joined = " | ".join(pr.model_tool_errors)
            self.assertIn("err_main_0", joined)
            self.assertIn("err_probe_only", joined)

        # Part B: Watchdog kills during inline user_scenarios -> main stays "ok", probe becomes "timeout" (NOT crashed)
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            prog2 = Path(tmp) / "prog_wd"
            prog2.mkdir()
            (prog2 / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history):\n"
                "        pass\n"
                "    def forecast(self, history):\n"
                "        return {t: [20.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )

            spec = judge_mod.predictor_spec(bench)

            def _simulate_watchdog_kill(session, *args, **kwargs):
                session.stopped.append("timeout")
                shape = (len(spec["targets"]), len(spec["horizons"]), int(scen.ask.size))
                return [np.full(shape, np.nan)], "crashed", []

            with patch.object(judge_mod, "_execute_scenarios_on_session", side_effect=_simulate_watchdog_kill):
                run2 = run_predictor(
                    prog2,
                    stream,
                    spec,
                    rt,
                    limits=Limits(fit_seconds=15.0, forecast_seconds=5.0, total_seconds=30.0),
                    probe_scenarios=[scen],
                    check_runtime_diagnostics=False,
                )
            self.assertEqual(run2.status, "ok")
            assert run2.probe_runs is not None and len(run2.probe_runs) == 1
            self.assertEqual(run2.probe_runs[0].status, "timeout")


# ---------------------------------------------------------------------------
# 12. [P2 #20] Episode runtime edge cases (runner, predictor_runner, workspace, export)
# ---------------------------------------------------------------------------


class EpisodeRuntimeEdgeCasesTests(unittest.TestCase):
    def test_follow_up_final_sub_uses_unique_eval_deltas_over_mixed_scores(self) -> None:
        now = clock.now()
        # Mixed 1-fold UQ (0.28) vs 2-fold WF (0.25) would look negative (-0.03) in _unique_eval_scores,
        # while stage-matched _unique_eval_deltas shows genuine +0.07 progress (-0.02 -> +0.05)!
        sub_good = {
            "n": 1,
            "local": {"score": 0.35},
            "local_selection": {"walk_forward_score": 0.25, "walk_forward_delta": 0.05},
        }
        tools = SimpleNamespace(
            evaluations=2,
            fresh_evaluations=2,
            submissions=[sub_good],
            start={"healthy": True, "local": {"score": 0.30}},
            selection_policy="walk_forward/1",
            best_local=lambda: sub_good,
            final=lambda: sub_good,
            scored_text=lambda: "提交 #1",
            _unique_eval_scores=[("d1", 0.28), ("d2", 0.25)],
            _unique_eval_deltas=[("d1", -0.02), ("d2", 0.05)],
        )
        ask = _follow_up(tools, deadline=now + 1200.0, minutes=30.0)
        self.assertIsNotNone(ask(1, "continuing"))

        # Flat deltas (+0.02 -> +0.021) MUST stop on diminishing returns even if raw scores looked noisy
        sub_flat = {
            "n": 1,
            "local": {"score": 0.32},
            "local_selection": {"walk_forward_score": 0.22, "walk_forward_delta": 0.021},
        }
        tools_flat = SimpleNamespace(
            evaluations=2,
            fresh_evaluations=2,
            submissions=[sub_flat],
            start={"healthy": True, "local": {"score": 0.30}},
            selection_policy="walk_forward/1",
            best_local=lambda: sub_flat,
            final=lambda: sub_flat,
            scored_text=lambda: "提交 #1",
            _unique_eval_scores=[("d1", 0.20), ("d2", 0.32)],
            _unique_eval_deltas=[("d1", 0.020), ("d2", 0.021)],
        )
        ask_flat = _follow_up(tools_flat, deadline=now + 1200.0, minutes=30.0)
        self.assertIsNone(ask_flat(1, "done"))

    def test_predictor_runner_probe_at_restores_python_and_numpy_rng(self) -> None:
        rt = _discover_test_runtime()
        py_exec = str(rt.python) if rt is not None else sys.executable
        runner_src = Path(judge_mod.__file__).resolve().with_name("predictor_runner.py")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            shutil.copyfile(runner_src, work / "predictor_runner.py")
            (work / "predictor.py").write_text(
                "import random\n"
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history):\n"
                "        random.seed(12345)\n"
                "        np.random.seed(54321)\n"
                "    def forecast(self, history):\n"
                "        return {'y': [random.random(), float(np.random.random())]}\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [py_exec, "-B", "predictor_runner.py"],
                cwd=work,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None

                def _rpc(msg: dict) -> dict:
                    proc.stdin.write(json.dumps(msg) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        self.fail(proc.stderr.read() if proc.stderr else "unexpected EOF")
                    return json.loads(line)

                r0 = _rpc({
                    "op": "start",
                    "spec": {"targets": ["y"], "horizons": [1, 2]},
                    "columns": ["y"],
                    "time": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
                    "rows": [[1.0], [2.0]],
                    "stream": 4,
                })
                self.assertEqual(r0["op"], "ready")

                # Issue two identical probe_at calls -> MUST return identical draws and NOT advance main RNG!
                p1 = _rpc({"op": "probe_at", "time": "2025-01-01T02:00:00Z", "values": [3.0]})
                p2 = _rpc({"op": "probe_at", "time": "2025-01-01T02:00:00Z", "values": [3.0]})
                self.assertEqual(p1["op"], "forecast")
                self.assertEqual(p2["op"], "forecast")
                self.assertEqual(p1["values"]["y"], p2["values"]["y"])

                # Next real step draw MUST match the very first draw after seeding (unaffected by probe_at!)
                s1 = _rpc({"op": "step", "time": "2025-01-01T02:00:00Z", "values": [3.0]})
                self.assertEqual(s1["op"], "forecast")
                self.assertEqual(s1["values"]["y"], p1["values"]["y"])
                proc.stdin.write(json.dumps({"op": "end"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=3)
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError):
                            pipe.close()

    def test_workspace_make_tree_writable_and_provision_start_backup_symlink_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            # 1) _make_tree_writable skips symlinks without chmodding targets
            secret = base / "readonly_secret.txt"
            secret.write_text("keep", encoding="utf-8")
            os.chmod(secret, 0o400)
            link = base / "secret_link"
            link.symlink_to(secret)
            workspace_mod._make_tree_writable(link)
            self.assertEqual(stat.S_IMODE(secret.lstat().st_mode), 0o400)

            # 2) provision_start_backup when start_backup is a file, a dir symlink, or a broken symlink
            work = base / "work"
            sub = work / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("x = 1\n", encoding="utf-8")
            notes = work / "notes"
            notes.mkdir()
            backup = notes / "start_backup"

            # (a) Regular file blocking start_backup
            backup.write_text("blocker", encoding="utf-8")
            res_a = workspace_mod.provision_start_backup(work)
            self.assertEqual(res_a, backup)
            self.assertTrue(backup.is_dir() and not backup.is_symlink())
            self.assertTrue((backup / "predictor.py").is_file())

            # Clean read-only backup for next subcase
            workspace_mod._make_tree_writable(backup)
            shutil.rmtree(backup)

            # (b) Symlink pointing to an external victim directory -> MUST unlink, NOT write into victim!
            victim_dir = base / "victim_dir"
            victim_dir.mkdir()
            (victim_dir / "keep.txt").write_text("untouched", encoding="utf-8")
            backup.symlink_to(victim_dir)
            res_b = workspace_mod.provision_start_backup(work)
            self.assertEqual(res_b, backup)
            self.assertTrue(backup.is_dir() and not backup.is_symlink())
            self.assertFalse((victim_dir / "predictor.py").exists())
            self.assertEqual((victim_dir / "keep.txt").read_text(encoding="utf-8"), "untouched")

            workspace_mod._make_tree_writable(backup)
            shutil.rmtree(backup)

            # (c) Broken symlink at start_backup
            backup.symlink_to(base / "does_not_exist")
            res_c = workspace_mod.provision_start_backup(work)
            self.assertEqual(res_c, backup)
            self.assertTrue(backup.is_dir() and not backup.is_symlink())

    def test_export_secret_redaction_nan_int_scores_and_auto_ratchet_duplicate_evals(self) -> None:
        # 1) Wider sk- secret redaction covers sk-proj- and sk-ant- keys
        sample_text = {
            "a": "sk-proj-1234567890_abcdefghijKLMNOP",
            "b": "sk-ant-api03-abcdef1234567890-XYZ_987",
            "c": "sk-1234567890abcdefghij",
        }
        cleaned = export_mod.sanitize(sample_text)
        self.assertEqual(cleaned["a"], "<redacted-key>")
        self.assertEqual(cleaned["b"], "<redacted-key>")
        self.assertEqual(cleaned["c"], "<redacted-key>")

        # 2) auto_ratchet with 2 evaluate_local calls on the same digest + int score + NaN score guard
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            digest = "d" * 64

            def _make_ep(ep_id: str, score, *, auto_ratchet: bool = False, dup_eval: bool = False) -> None:
                traj = root / ep_id
                traj.mkdir()
                user_msg = {"role": "user", "content": "Solve task"}
                eval_ok_body = json.dumps(
                    {"status": "ok", "digest": digest[:12], "local_selection": {"passed": True}}
                )
                reply_ok = {
                    "message": {"role": "assistant", "content": f"done {ep_id}"},
                    "finish_reason": "stop",
                }
                if auto_ratchet:
                    ev1 = {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": f"eval1-{ep_id}",
                                "type": "function",
                                "function": {"name": "mcp__ecogym__evaluate_local", "arguments": "{}"},
                            }
                        ],
                    }
                    ev1_res = {"role": "tool", "tool_call_id": f"eval1-{ep_id}", "content": eval_ok_body}
                    msgs = [user_msg, ev1, ev1_res]
                    if dup_eval:
                        ev2 = {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"eval2-{ep_id}",
                                    "type": "function",
                                    "function": {"name": "mcp__ecogym__evaluate_local", "arguments": "{}"},
                                }
                            ],
                        }
                        ev2_res = {"role": "tool", "tool_call_id": f"eval2-{ep_id}", "content": eval_ok_body}
                        msgs.extend([ev2, ev2_res])
                    calls = [
                        {
                            "seq": 1,
                            "path": "/v1/chat/completions",
                            "status": 200,
                            "request": {"messages": msgs},
                            "reply": reply_ok,
                        }
                    ]
                else:
                    sub = {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": f"sub-{ep_id}",
                                "type": "function",
                                "function": {"name": "mcp__ecogym__submit", "arguments": "{}"},
                            }
                        ],
                    }
                    sub_res = {
                        "role": "tool",
                        "tool_call_id": f"sub-{ep_id}",
                        "content": json.dumps({"n": 1, "digest": digest[:12], "accepted": True}),
                    }
                    calls = [
                        {
                            "seq": 1,
                            "path": "/v1/chat/completions",
                            "status": 200,
                            "request": {"messages": [user_msg, sub, sub_res]},
                            "reply": reply_ok,
                        }
                    ]
                with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                    for item in calls:
                        fh.write(json.dumps(item) + "\n")
                with Ledger(ledger_path) as ledger:
                    ledger.append(
                        ep_id,
                        "episode_started",
                        {"task_id": "t1", "harness": {"digest": "h"}, "start": {"local": {"score": 0.1}}},
                    )
                    if auto_ratchet:
                        ledger.append(
                            ep_id,
                            "episode_evaluated",
                            {"n": 2, "digest": digest, "local": {"score": 0.5}},
                        )
                        ledger.append(
                            ep_id,
                            "episode_scored",
                            {
                                "n": 2,
                                "digest": digest,
                                "auto_ratchet": True,
                                "score": score,
                                "predictions": "p.npz",
                                "references": {},
                            },
                        )
                    else:
                        ledger.append(
                            ep_id,
                            "episode_submitted",
                            {"n": 1, "digest": digest, "accepted": True, "local": {"score": 0.5}},
                        )
                        ledger.append(
                            ep_id,
                            "episode_scored",
                            {"n": 1, "digest": digest, "score": score, "predictions": "p.npz", "references": {}},
                        )
                    ledger.append(ep_id, "episode_finished", {"status": "finished", "trajectory": {"dir": str(traj)}})

            _make_ep("ep:ratchet_dup", 1, auto_ratchet=True, dup_eval=True)  # int score=1 + duplicate evaluate_local!
            _make_ep("ep:low", 0.2)
            _make_ep("ep:nan", float("nan"))

            target = root / "out"
            decision = SimpleNamespace(delta=0.8, interval=(0.5, 1.0))
            with (
                patch("ecogym.episodes.export.Bench.open"),
                patch("ecogym.episodes.export.task_spec"),
                patch("ecogym.episodes.export.load_predictions"),
                patch("ecogym.episodes.export.compare_suite", return_value=decision),
            ):
                manifest = export_mod.export(ledger_path, target, min_score=None, evolver=False)

            sft_rows = [json.loads(ln) for ln in (target / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
            by_sess = {r["meta"]["session"]: r["meta"] for r in sft_rows}
            # Duplicate auto_ratchet evaluate_local episode is NOT dropped and credits the LATEST matching call_id!
            self.assertIn("ep:ratchet_dup", by_sess)
            self.assertEqual(by_sess["ep:ratchet_dup"]["credited_tool_call_id"], "eval2-ep:ratchet_dup")
            # Preference pair cleanly pairs int score=1 vs 0.2 without NaN corrupting the sort!
            prefs = [json.loads(ln) for ln in (target / "preferences.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(prefs), 1, manifest)
            self.assertEqual(prefs[0]["id"], "ep:ratchet_dup>ep:low")


if __name__ == "__main__":
    unittest.main()
