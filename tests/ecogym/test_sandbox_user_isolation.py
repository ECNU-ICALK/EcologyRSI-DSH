"""Tests for Linux container sandbox fallback (bwrap usability probe and UserIsolationBackend)."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.episodes import sandbox as sbx


class _FakePwdEntry:
    def __init__(self, pw_name: str, pw_uid: int, pw_gid: int) -> None:
        self.pw_name = pw_name
        self.pw_uid = pw_uid
        self.pw_gid = pw_gid


class SandboxUserIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        sbx._bwrap_usable.cache_clear()

    def tearDown(self) -> None:
        sbx._bwrap_usable.cache_clear()

    def test_bubblewrap_available_checks_runtime_probe(self) -> None:
        backend = sbx.BubblewrapBackend()
        with (
            patch.object(sbx.sys, "platform", "linux"),
            patch.object(sbx.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
            patch.object(sbx.subprocess, "run", return_value=SimpleNamespace(returncode=1)),
        ):
            self.assertFalse(backend.available())

        sbx._bwrap_usable.cache_clear()
        with (
            patch.object(sbx.sys, "platform", "linux"),
            patch.object(sbx.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
            patch.object(sbx.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
        ):
            self.assertTrue(backend.available())

    def test_user_isolation_available_requires_linux_root_setpriv_and_nonroot_user(self) -> None:
        backend = sbx.UserIsolationBackend()
        fake_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, 1001, 1001))
        with (
            patch.object(sbx.sys, "platform", "linux"),
            patch.object(sbx.os, "geteuid", return_value=0),
            patch.object(sbx.shutil, "which", return_value="/usr/bin/setpriv"),
            patch.object(sbx, "pwd", fake_pwd),
            patch.dict(os.environ, {"ECOGYM_SANDBOX_USER": "ecogym-agent"}),
        ):
            self.assertTrue(backend.available())

        # Non-root host cannot drop privileges via setpriv.
        with (
            patch.object(sbx.sys, "platform", "linux"),
            patch.object(sbx.os, "geteuid", return_value=1000),
            patch.object(sbx.shutil, "which", return_value="/usr/bin/setpriv"),
            patch.object(sbx, "pwd", fake_pwd),
        ):
            self.assertFalse(backend.available())

        # Reject uid 0 as sandbox user.
        root_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, 0, 0))
        with (
            patch.object(sbx.sys, "platform", "linux"),
            patch.object(sbx.os, "geteuid", return_value=0),
            patch.object(sbx.shutil, "which", return_value="/usr/bin/setpriv"),
            patch.object(sbx, "pwd", root_pwd),
        ):
            self.assertFalse(backend.available())

    def test_active_backend_falls_back_to_user_isolation_when_bwrap_blocked(self) -> None:
        with (
            patch.dict(os.environ, {"ECOGYM_SANDBOX_BACKEND": ""}),
            patch.object(sbx._SEATBELT, "available", return_value=False),
            patch.object(sbx._BUBBLEWRAP, "available", return_value=False),
            patch.object(sbx._USER_ISOLATION, "available", return_value=True),
        ):
            backend = sbx.active_backend()
            self.assertIs(backend, sbx._USER_ISOLATION)

        with (
            patch.dict(os.environ, {"ECOGYM_SANDBOX_BACKEND": "user"}),
            patch.object(sbx._USER_ISOLATION, "available", return_value=True),
        ):
            self.assertIs(sbx.active_backend(), sbx._USER_ISOLATION)

        with (
            patch.dict(os.environ, {"ECOGYM_SANDBOX_BACKEND": "user-isolation"}),
            patch.object(sbx._USER_ISOLATION, "available", return_value=True),
        ):
            self.assertIs(sbx.active_backend(), sbx._USER_ISOLATION)

    def test_user_isolation_confines_program_and_agent_and_hardens_roots(self) -> None:
        backend = sbx.UserIsolationBackend()
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            eco_home = base / "home"
            eco_home.mkdir(mode=0o755)
            (eco_home / "ledger.sqlite3").write_text("ledger", encoding="utf-8")
            (eco_home / "trajectories").mkdir(mode=0o755)
            data_dir = base / "data"
            data_dir.mkdir(mode=0o755)
            cache_d = base / "cache"
            cache_d.mkdir(mode=0o755)
            scratch = base / "scratch"
            scratch.mkdir(mode=0o755)

            runtime_root = base / "opt_runtime"
            (runtime_root / "bin").mkdir(parents=True, mode=0o755)
            py_bin = runtime_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            node_bin = runtime_root / "bin" / "node"
            node_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(node_bin, 0o755)
            dsh_bin = runtime_root / "bin" / "dsh"
            dsh_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(dsh_bin, 0o755)
            runtime = sbx.Runtime(
                python=py_bin,
                python_roots=(runtime_root,),
                node_root=runtime_root,
                dsh=dsh_bin,
                dsh_root=runtime_root,
            )

            judge_parent = scratch / "judge-123"
            judge_parent.mkdir(mode=0o700)
            prog_dir = judge_parent / "program"
            prog_dir.mkdir(mode=0o755)
            (prog_dir / "predictor.py").write_text("x = 1\n", encoding="utf-8")
            # Symlink pointing outside must NEVER be passed to os.chown.
            secret_file = data_dir / "hidden.csv"
            secret_file.write_text("secret", encoding="utf-8")
            (prog_dir / "escape").symlink_to(secret_file)

            chowned: list[tuple[Path, int, int, bool]] = []

            def fake_chown(path: Path, uid: int, gid: int, *, follow_symlinks: bool = True) -> None:
                chowned.append((Path(path), uid, gid, follow_symlinks))

            fake_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, 1001, 1001))
            env = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_CACHE_DIR": str(cache_d),
                "ECOGYM_SCRATCH": str(scratch),
                "ECOGYM_SANDBOX_USER": "ecogym-agent",
            }
            with (
                patch.dict(os.environ, env),
                patch.object(sbx.sys, "platform", "linux"),
                patch.object(sbx.os, "geteuid", return_value=os.geteuid()),
                patch.object(sbx.shutil, "which", return_value="/usr/bin/setpriv"),
                patch.object(sbx, "pwd", fake_pwd),
                patch.object(backend, "available", return_value=True),
                patch.object(sbx.os, "chown", side_effect=fake_chown),
            ):
                cmd = backend.confine_program(
                    prog_dir, runtime, judge_parent / "program.sb", [str(py_bin), "runner.py"],
                )
                self.assertEqual(
                    cmd,
                    ["setpriv", "--reuid=1001", "--regid=1001", "--clear-groups", "--no-new-privs", "--",
                     str(py_bin), "runner.py"],
                )
                self.assertIn("setpriv --reuid=1001", (judge_parent / "program.sb").read_text(encoding="utf-8"))
                # Protected roots outside runtime are locked to 0o700; scratch & judge parent are 0o711.
                self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(data_dir.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(scratch.stat().st_mode), 0o711)
                self.assertEqual(stat.S_IMODE(judge_parent.stat().st_mode), 0o711)
                self.assertEqual(stat.S_IMODE(prog_dir.stat().st_mode), 0o700)
                chowned_paths = {p for p, _, _, _ in chowned}
                self.assertIn(prog_dir, chowned_paths)
                self.assertIn(prog_dir / "predictor.py", chowned_paths)
                self.assertNotIn(prog_dir / "escape", chowned_paths)
                self.assertNotIn(secret_file, chowned_paths)
                self.assertTrue(all(not follow for _, _, _, follow in chowned))

                # Confine agent checks python, dsh, and node binaries too.
                ep_dir = scratch / "ep-1"
                ep_dir.mkdir(mode=0o755)
                agent_cmd = backend.confine_agent(
                    ep_dir, [9001, 9002], runtime, ep_dir / "agent.sb", [str(dsh_bin), "--profile", "headless"],
                )
                self.assertEqual(agent_cmd[:6], ["setpriv", "--reuid=1001", "--regid=1001",
                                                 "--clear-groups", "--no-new-privs", "--"])

    def test_harden_protected_roots_preserves_nested_runtime_and_locks_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            eco_home = base / "ecogym_home"
            eco_home.mkdir(mode=0o755)
            rt_root = eco_home / "runtime" / "python"
            (rt_root / "bin").mkdir(parents=True, mode=0o755)
            py_bin = rt_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            ledger = eco_home / "ledger.sqlite3"
            ledger.write_text("db", encoding="utf-8")
            os.chmod(ledger, 0o644)
            harnesses = eco_home / "harnesses"
            harnesses.mkdir(mode=0o755)

            runtime = sbx.Runtime(python=py_bin, python_roots=(rt_root,), node_root=None, dsh=None)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(eco_home), "ECOGYM_DATA_ROOT": str(base / "missing")}):
                sbx._harden_protected_roots(runtime)
            self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o711)
            self.assertEqual(stat.S_IMODE(ledger.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(harnesses.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((eco_home / "runtime").stat().st_mode), 0o755)

    def test_check_runtime_accessible_rejects_untraversable_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            locked = Path(tmp).resolve() / "locked_root"
            locked.mkdir(mode=0o700)
            py_bin = locked / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            with self.assertRaises(sbx.SandboxUnavailable) as ctx:
                sbx._check_runtime_accessible([py_bin], "ecogym-agent", 65432, 65432)
            self.assertIn("cannot traverse", str(ctx.exception))

    def test_prepare_workspace_tree_delegates_only_when_backend_supports_it(self) -> None:
        target = Path("/tmp/fake-candidate")
        with (
            patch.object(sbx, "active_backend", return_value=sbx._USER_ISOLATION),
            patch.object(sbx._USER_ISOLATION, "prepare_workspace") as mock_prep,
        ):
            sbx.prepare_workspace_tree(target)
        mock_prep.assert_called_once_with(target)

        with patch.object(sbx, "active_backend", return_value=sbx._SEATBELT):
            sbx.prepare_workspace_tree(target)  # no-op, does not raise


if __name__ == "__main__":
    unittest.main()
