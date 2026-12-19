"""V19 whole-repo audit regression tests for ``src/ecogym/episodes/`` runtime fixes.

Covers all 15 confirmed real bugs from Slice 3 (board #83):
1. [P0] ``tools.run_audit_hook`` minimal allowlisted env (no host API key leak) + ``start_new_session``/``killpg``.
2. [P0] ``sandbox`` macOS Seatbelt ``/private/var/tmp`` & ``/var/tmp`` denial + default-deny ``(deny file-write*)``.
3. [P0] ``sandbox`` ``UserIsolationBackend`` ledger WAL/SHM/trajectories/harnesses hardening + ``verify_isolation``.
4. [P1] ``predictor_runner`` & ``tools._HOOK_RUNNER`` register ``sys.modules`` before ``exec_module`` (``@dataclass`` +
        ``from __future__ import annotations`` + ``deepcopy``/``pickle``).
5. [P1] ``EpisodeTools._selection`` wires ``candidate_probes`` & ``min_probe_pass_rate`` into
        ``walk_forward_selection``.
6. [P1] ``agent._stop`` & ``judge._Program.close`` unconditionally ``os.killpg`` even when leader already exited.
7. [P1] ``BubblewrapBackend`` recreates masked ``runtime.links`` & argv symlinks via ``--symlink``.
8. [P1] ``trajectory.best_attempt_program`` maps ``auto_workspace_check`` to ``timeout-workspace``;
        ``export._scored_submission`` excludes ``auto_workspace_ratchet`` and ``_episode_meta`` exposes it.
9. [P1] ``gateway.assemble`` handles OpenAI SSE with ping/usage-only/non-dict chunks while rejecting Anthropic SSE.
10. [P1] ``gateway._relay`` ``degenerate_graceful_stop`` frames ``\\n\\n`` from bytes actually written to ``wfile``.
11. [P1] ``judge._extract_reply_matrix`` rejects non-finite ``Infinity``/``-Infinity``/``NaN``/huge ints.
12. [P2] ``providers.Route.session_profile`` drops host route-level ``reasoning`` when effort is off/undeclared.
13. [P2] ``providers._dsh_tools`` expands ``~`` in ``ECOGYM_DSH_BIN``.
14. [P2] ``governor.ComputeGovernor.slot`` pops per-thread tokens by ``is`` identity, preserving nested ``yield_slot``.
15. [P2] ``search._search_europepmc`` guards null ``journal``; ``execute_hybrid_search`` sets per-search
         ``local_cancel`` for ``_search_arxiv`` on early exit.
"""

from __future__ import annotations

import contextlib
import gzip
import http.client
import http.server
import io
import json
import os
import secrets
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import agent as agent_mod
from ecogym.episodes import export as export_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import providers as providers_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes import search as search_mod
from ecogym.episodes import trajectory as traj_mod
from ecogym.episodes.gateway import Gateway, assemble
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.judge import Limits, _extract_reply_matrix, _Program
from ecogym.episodes.providers import Route, _dsh_tools
from ecogym.episodes.tools import (
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    run_audit_hook,
)
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell

from .helpers import synthetic_bench, synthetic_frame


class _FakePwdEntry:
    def __init__(self, pw_name: str, pw_uid: int, pw_gid: int) -> None:
        self.pw_name = pw_name
        self.pw_uid = pw_uid
        self.pw_gid = pw_gid


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = "calibration_uq",
    obs_per_block: int = 8,
    baseline_err: float = 1.0,
    name: str = "prog",
) -> Evaluation:
    n_blocks = len(block_errors)
    n_obs = n_blocks * obs_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), obs_per_block)
    times = np.arange(n_obs, dtype=np.int64)
    cells = (Cell("y", 1), Cell("y", 6))
    baseline = np.zeros((len(cells), n_obs), dtype=np.float64)
    observed = np.full((len(cells), n_obs), float(baseline_err), dtype=np.float64)
    predicted = np.empty_like(observed)
    for b_idx, err in enumerate(block_errors):
        sl = slice(b_idx * obs_per_block, (b_idx + 1) * obs_per_block)
        predicted[:, sl] = observed[:, sl] - float(err)
    origins = SimpleNamespace(size=n_obs, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(len(cells), dtype=np.float64),
        weights=np.ones(len(cells), dtype=np.float64),
    )
    return Evaluation(Genome(name, {}), stage, predicted, np.zeros(len(cells), dtype=np.int64))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


# ---------------------------------------------------------------------------
# 1. [P0] run_audit_hook minimal env + process-group killpg on timeout
# ---------------------------------------------------------------------------


class TestV19AuditHookSecurity(unittest.TestCase):
    def test_run_audit_hook_isolates_host_env_and_supports_future_annotations_dataclass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hook = Path(tmp) / "audit_submission.py"
            hook.write_text(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n"
                "import os\n"
                "\n"
                "@dataclass\n"
                "class Finding:\n"
                "    label: str\n"
                "\n"
                "def audit(summary, selection, files):\n"
                "    keys = ('DEEPSEEK_API_KEY', 'HF_TOKEN', 'OPENAI_API_KEY', 'V19_SECRET_KEY')\n"
                "    leaked = [k for k in keys if k in os.environ]\n"
                "    pybc = os.environ.get('PYTHONDONTWRITEBYTECODE')\n"
                "    hseed = os.environ.get('PYTHONHASHSEED')\n"
                "    f = Finding(label=f'leaked={leaked};pybc={pybc};hash={hseed}')\n"
                "    return [f.label]\n",
                encoding="utf-8",
            )
            fake_rt = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()),
                node_root=None,
                dsh=None,
            )
            secrets_env = {
                "DEEPSEEK_API_KEY": "sk-v19-deepseek-secret",
                "HF_TOKEN": "hf_v19_secret_token",
                "OPENAI_API_KEY": "sk-v19-openai-secret",
                "V19_SECRET_KEY": "top-secret-v19",
            }
            with (
                patch.dict(os.environ, secrets_env),
                patch("ecogym.episodes.tools.confine_program", side_effect=lambda _d, _rt, _p, argv: argv),
            ):
                warnings, err = run_audit_hook(hook, fake_rt, summary={"score": 0.2}, selection={"passed": True})
            self.assertIsNone(err, err)
            self.assertEqual(warnings, ["leaked=[];pybc=1;hash=0"])

            # Also test live under Seatbelt when available with discovered runtime.
            if sbx._SEATBELT.available():
                try:
                    live_rt = sbx.discover_runtime()
                except (sbx.SandboxUnavailable, OSError):
                    live_rt = None
                if live_rt is not None:
                    with patch.dict(os.environ, secrets_env):
                        live_warnings, live_err = run_audit_hook(
                            hook, live_rt, summary={"score": 0.2}, selection={"passed": True}
                        )
                    self.assertIsNone(live_err, live_err)
                    self.assertEqual(live_warnings, ["leaked=[];pybc=1;hash=0"])

    def test_run_audit_hook_kills_entire_process_group_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            hook = Path(tmp) / "audit_submission.py"
            hook.write_text(
                "import subprocess, sys, time\n"
                "def audit(summary, selection, files):\n"
                f"    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"    with open({str(pid_file)!r}, 'w', encoding='utf-8') as fh:\n"
                "        fh.write(str(p.pid))\n"
                "    time.sleep(60)\n"
                "    return []\n",
                encoding="utf-8",
            )
            fake_rt = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()),
                node_root=None,
                dsh=None,
            )
            with patch("ecogym.episodes.tools.confine_program", side_effect=lambda _d, _rt, _p, argv: argv):
                warnings, err = run_audit_hook(
                    hook, fake_rt, summary={}, selection={}, timeout=0.6
                )
            self.assertEqual(warnings, [])
            self.assertIsNotNone(err)
            assert err is not None
            self.assertIn("timed out", err)
            self.assertTrue(pid_file.is_file(), "hook did not spawn child before timeout")
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            try:
                self.assertTrue(_wait_pid_dead(child_pid, timeout=3.0), f"orphan hook child {child_pid} survived")
            finally:
                with contextlib.suppress(OSError):
                    os.kill(child_pid, signal.SIGKILL)


# ---------------------------------------------------------------------------
# 2. [P0] macOS Seatbelt /private/var/tmp denial + default-deny file-write*
# ---------------------------------------------------------------------------


class TestV19SeatbeltHardening(unittest.TestCase):
    def test_seatbelt_profile_denies_var_tmp_and_defaults_to_deny_file_write(self) -> None:
        self.assertIn("/private/var/tmp", sbx.DENIED_ROOTS)
        self.assertIn("/var/tmp", sbx.DENIED_ROOTS)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            rt_root = base / "rt"
            (rt_root / "bin").mkdir(parents=True)
            py = rt_root / "bin" / "python"
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            work = base / "work"
            work.mkdir()
            rt = sbx.Runtime(python=py, python_roots=(rt_root,), node_root=None, dsh=None)
            prof = sbx.program_profile(work, rt)
            lines = prof.splitlines()
            self.assertIn("(deny file-write*)", lines)
            deny_read_line = next(line for line in lines if line.startswith("(deny file-read* "))
            self.assertIn('(subpath "/private/var/tmp")', deny_read_line)
            self.assertIn('(subpath "/var/tmp")', deny_read_line)
            allow_write_line = next(line for line in lines if line.startswith("(allow file-write* "))
            self.assertIn(f'(subpath "{work}")', allow_write_line)
            for dev in ("/dev/null", "/dev/zero", "/dev/tty", "/dev/dtracehelper"):
                self.assertIn(f'(literal "{dev}")', allow_write_line)

    def test_live_macos_seatbelt_blocks_var_tmp_read_and_write(self) -> None:
        if not sbx._SEATBELT.available():
            self.skipTest("macOS Seatbelt unavailable")
        try:
            rt = sbx.discover_runtime()
        except (sbx.SandboxUnavailable, OSError):
            self.skipTest("agent runtime unavailable")

        tag = secrets.token_hex(8)
        staged = Path(f"/private/var/tmp/ecogym-v19-staged-{tag}.txt")
        write_var_tmp = Path(f"/private/var/tmp/ecogym-v19-write-{tag}.txt")
        write_tmp = Path(f"/private/tmp/ecogym-v19-write-{tag}.txt")
        staged.write_text("SECRET_SEALED_OBS", encoding="utf-8")
        try:
            with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
                prog_dir = Path(tmp) / "prog"
                prog_dir.mkdir()
                probe_code = (
                    "import json, pathlib, sys\n"
                    "staged, w_var, w_tmp, ok_file = [pathlib.Path(p) for p in sys.argv[1:5]]\n"
                    "res = {}\n"
                    "try:\n"
                    "    staged.read_text()\n"
                    "    res['read_var_tmp'] = 'ALLOWED'\n"
                    "except OSError as e:\n"
                    "    res['read_var_tmp'] = type(e).__name__\n"
                    "try:\n"
                    "    w_var.write_text('LEAK')\n"
                    "    res['write_var_tmp'] = 'ALLOWED'\n"
                    "except OSError as e:\n"
                    "    res['write_var_tmp'] = type(e).__name__\n"
                    "try:\n"
                    "    w_tmp.write_text('LEAK')\n"
                    "    res['write_tmp'] = 'ALLOWED'\n"
                    "except OSError as e:\n"
                    "    res['write_tmp'] = type(e).__name__\n"
                    "ok_file.write_text('OK')\n"
                    "res['write_work'] = ok_file.read_text()\n"
                    "with open('/dev/null', 'w') as dn:\n"
                    "    dn.write('discard')\n"
                    "res['write_dev_null'] = 'OK'\n"
                    "print(json.dumps(res))\n"
                )
                ok_file = prog_dir / "ok.txt"
                argv = [
                    str(rt.python),
                    "-I",
                    "-B",
                    "-c",
                    probe_code,
                    str(staged),
                    str(write_var_tmp),
                    str(write_tmp),
                    str(ok_file),
                ]
                for mode, cmd in (
                    ("program", sbx.confine_program(prog_dir, rt, Path(tmp) / "p.sb", argv)),
                    ("agent", sbx.confine_agent(prog_dir, [9001], rt, Path(tmp) / "a.sb", argv)),
                ):
                    with self.subTest(mode=mode):
                        done = subprocess.run(cmd, cwd=prog_dir, capture_output=True, text=True, timeout=30)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        out = json.loads(done.stdout.strip())
                        self.assertEqual(out["read_var_tmp"], "PermissionError")
                        self.assertEqual(out["write_var_tmp"], "PermissionError")
                        self.assertEqual(out["write_tmp"], "PermissionError")
                        self.assertEqual(out["write_work"], "OK")
                        self.assertEqual(out["write_dev_null"], "OK")
                        self.assertFalse(write_var_tmp.exists())
                        self.assertFalse(write_tmp.exists())
        finally:
            for p in (staged, write_var_tmp, write_tmp):
                with contextlib.suppress(OSError):
                    p.unlink()


# ---------------------------------------------------------------------------
# 3. [P0] UserIsolationBackend ledger WAL/SHM/trajectories/harnesses hardening
# ---------------------------------------------------------------------------


class TestV19UserIsolationLedgerHardening(unittest.TestCase):
    def test_hardens_ledger_sidecars_and_verify_isolation_detects_exposed_wal(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            eco_home = base / "eco_home"
            eco_home.mkdir(mode=0o755)
            # Put runtime inside eco_home so eco_home becomes 0o711 (traversable).
            rt_root = eco_home / "runtime" / "python"
            (rt_root / "bin").mkdir(parents=True, mode=0o755)
            py_bin = rt_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)

            ledger = eco_home / "ledger.sqlite3"
            wal = eco_home / "ledger.sqlite3-wal"
            shm = eco_home / "ledger.sqlite3-shm"
            traj = eco_home / "trajectories"
            harnesses = eco_home / "harnesses"
            for f in (ledger, wal, shm):
                f.write_text("sensitive", encoding="utf-8")
                os.chmod(f, 0o644)
            traj.mkdir(mode=0o755)
            harnesses.mkdir(mode=0o755)

            fake_repo = base / "repo"
            fake_pkg = fake_repo / "src" / "ecogym"
            fake_pkg.mkdir(parents=True, mode=0o755)
            (fake_pkg / "__init__.py").write_text("#\n", encoding="utf-8")
            (fake_repo / "pyproject.toml").write_text("[project]\n", encoding="utf-8")

            rt = sbx.Runtime(python=py_bin, python_roots=(rt_root,), node_root=None, dsh=None)
            fake_uid = os.geteuid() + 10000
            fake_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, fake_uid, fake_uid))
            env = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(base / "missing_data"),
                "ECOGYM_CACHE_DIR": str(base / "missing_cache"),
                "ECOGYM_SANDBOX_USER": "ecogym-agent",
            }
            with (
                patch.dict(os.environ, env),
                patch.object(sbx, "_ecogym_package_dir", return_value=fake_pkg),
                patch.object(sbx.sys, "prefix", str(rt_root)),
                patch.object(sbx.sys, "base_prefix", "/usr"),
                patch.object(sbx, "pwd", fake_pwd),
            ):
                # Before hardening: ledger, WAL, SHM, and trajectories are all detected as exposed.
                pre = sbx.verify_isolation(backend=sbx._USER_ISOLATION, raise_on_failure=False)
                self.assertFalse(pre["ok"])
                pre_labels = {item["label"] for item in pre["exposed"]}
                self.assertTrue({"ledger_db", "ledger_wal", "ledger_shm", "trajectories_dir"} <= pre_labels, pre_labels)

                # Hardening locks everything down while keeping nested runtime traversable.
                post = sbx.verify_isolation(rt, backend=sbx._USER_ISOLATION, raise_on_failure=True)
                self.assertTrue(post["ok"], post)
                self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o711)
                self.assertEqual(stat.S_IMODE(ledger.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(wal.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(shm.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(traj.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(harnesses.stat().st_mode), 0o700)

                # Simulate SQLite recreating world-readable -wal during an active run inside 0o711 $ECOGYM_HOME.
                wal.unlink()
                wal.write_text("fresh wal event", encoding="utf-8")
                os.chmod(wal, 0o644)
                recheck = sbx.verify_isolation(backend=sbx._USER_ISOLATION, raise_on_failure=False)
                self.assertFalse(recheck["ok"])
                self.assertIn("ledger_wal", {item["label"] for item in recheck["exposed"]})

                # Re-hardening immediately closes the sidecar leak.
                sbx._harden_protected_roots(rt)
                self.assertEqual(stat.S_IMODE(wal.stat().st_mode), 0o600)
                final = sbx.verify_isolation(backend=sbx._USER_ISOLATION, raise_on_failure=True)
                self.assertTrue(final["ok"], final)


# ---------------------------------------------------------------------------
# 4. [P1] predictor_runner registers sys.modules["predictor"] before exec_module
# ---------------------------------------------------------------------------


class TestV19PredictorSysModules(unittest.TestCase):
    def test_predictor_runner_supports_future_annotations_dataclass_and_deepcopy(self) -> None:
        try:
            py_bin = sbx.discover_runtime().python
        except (sbx.SandboxUnavailable, OSError):
            self.skipTest("agent runtime python unavailable")
        runner_path = Path(judge_mod.__file__).resolve().parent / "predictor_runner.py"
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "predictor.py").write_text(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n"
                "import pickle\n"
                "\n"
                "@dataclass\n"
                "class FittedState:\n"
                "    mean: float\n"
                "\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.state: FittedState | None = None\n"
                "\n"
                "    def fit(self, history):\n"
                "        val = float(history['y'].mean())\n"
                "        self.state = FittedState(mean=val)\n"
                "        # Verify pickle roundtrip works for local dataclass.\n"
                "        assert pickle.loads(pickle.dumps(self.state)) == self.state\n"
                "\n"
                "    def forecast(self, history):\n"
                "        assert self.state is not None\n"
                "        return {'y': [self.state.mean for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [str(py_bin), "-I", str(runner_path)],
                cwd=work,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                start_msg = {
                    "op": "start",
                    "spec": {"targets": ["y"], "horizons": [1, 2], "known_future_columns": []},
                    "columns": ["y"],
                    "time": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
                    "rows": [[1.0], [3.0]],
                    "stream": 1,
                    "keep_fit_snapshot": True,
                }
                proc.stdin.write(json.dumps(start_msg) + "\n")
                proc.stdin.flush()
                raw_ready = proc.stdout.readline()
                if not raw_ready:
                    self.fail(f"runner exited early; stderr={proc.stderr.read()}")
                ready = json.loads(raw_ready)
                self.assertEqual(ready.get("op"), "ready", ready)

                proc.stdin.write(json.dumps({"op": "forecast"}) + "\n")
                proc.stdin.flush()
                fc = json.loads(proc.stdout.readline())
                self.assertEqual(fc.get("op"), "forecast", fc)
                self.assertEqual(fc["values"]["y"], [2.0, 2.0])

                proc.stdin.write(json.dumps({"op": "end"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
                self.assertEqual(proc.returncode, 0)
            finally:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=5)
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError):
                            pipe.close()


# ---------------------------------------------------------------------------
# 5. [P1] EpisodeTools._selection wires candidate_probes & min_probe_pass_rate
# ---------------------------------------------------------------------------


class TestV19SelectionProbeWiring(unittest.TestCase):
    def _make_tools_with_probe(
        self,
        root: Path,
        *,
        start_uq: Evaluation,
        start_pre: Evaluation,
        require_probes: bool = True,
        min_probe_pass_rate: float | None = None,
    ) -> EpisodeTools:
        sub_dir = root / "work" / "submission"
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
        bench = synthetic_bench(frame=synthetic_frame(days=60))
        probe = {
            "name": "x_increases_y",
            "column": "x",
            "target": "y",
            "delta": 1.0,
            "expected_sign": 1,
            "horizons": [1, 6],
        }
        bench = Bench(replace(bench.task, probes=(probe,)), bench.frame, optimization=list(bench.frame.episode_ids))
        start_record = {
            "n": None,
            "digest": "start_digest",
            "program": str(sub_dir),
            "start": True,
            "healthy": True,
            "local": {"status": "ok", "score": start_uq.score(), "coverage": 1.0},
            "evaluation": start_uq,
            "pre_evaluation": start_pre,
            "probes": {"passed": 0, "failed": 1, "skipped": 0, "evaluated": 1, "total": 1,
                       "pass_rate": 0.0, "all_passed": False, "status": "ok", "failed_probes": []},
        }
        return EpisodeTools(
            bench=bench,
            root=root,
            runtime=None,  # type: ignore[arg-type]
            limits=Limits(),
            deadline=clock.now() + 600.0,
            usage=dict,
            event=lambda *_: None,
            start=start_record,
            budget_minutes=30.0,
            selection_policy=WALK_FORWARD_SELECTION,
            require_probes=require_probes,
            min_probe_pass_rate=min_probe_pass_rate,
        )

    def test_selection_blocks_zero_probe_candidate_from_naive_start_relaxation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Naive start (0.0 on both folds), strong candidate on UQ (+0.135), small -0.018 dip on pre-fold.
            s_uq = _make_block_eval([1.0] * 7, stage_name="calibration_uq")
            s_pre = _make_block_eval([1.0] * 7, stage_name="calibration_pre")
            c_uq = _make_block_eval([0.865] * 7, stage_name="calibration_uq")
            c_pre = _make_block_eval([1.018] * 7, stage_name="calibration_pre")

            tools = self._make_tools_with_probe(root, start_uq=s_uq, start_pre=s_pre, require_probes=True)
            prog = root / "work" / "submission"
            report = {"status": "ok", "origins": 56, "score": c_uq.score(), "coverage": 1.0}
            pre_report = {"status": "ok", "origins": 56, "score": c_pre.score(), "coverage": 1.0}
            summary = {"status": "ok", "origins": 56, "score": c_uq.score(), "coverage": 1.0}

            # Case 1: Cached 0% probes -> probes_ok_for_naive_relax MUST be False -> blocked!
            tools._local_probe_cache["cand_zero"] = {
                "passed": 0, "failed": 2, "skipped": 0, "evaluated": 2, "total": 2,
                "pass_rate": 0.0, "all_passed": False, "status": "ok", "failed_probes": [],
            }
            with patch.object(tools, "_judge_stage", return_value=(pre_report, c_pre, False)):
                accepted, sel_zero = tools._selection(
                    report, c_uq, summary, program=prog, digest="cand_zero", unique_evals=1
                )
            self.assertTrue(accepted)
            self.assertFalse(sel_zero["passed"], sel_zero)
            self.assertEqual(sel_zero["reason"], "pre_fold_regression")
            self.assertFalse(sel_zero.get("naive_start_pre_relaxed"))

            # Case 2: Cached 100% probes -> probes_ok_for_naive_relax is True -> relaxed & passes!
            tools._local_probe_cache["cand_good"] = {
                "passed": 2, "failed": 0, "skipped": 0, "evaluated": 2, "total": 2,
                "pass_rate": 1.0, "all_passed": True, "status": "ok", "failed_probes": [],
            }
            with patch.object(tools, "_judge_stage", return_value=(pre_report, c_pre, False)):
                accepted, sel_good = tools._selection(
                    report, c_uq, summary, program=prog, digest="cand_good", unique_evals=1
                )
            self.assertTrue(accepted)
            self.assertTrue(sel_good["passed"], sel_good)
            self.assertTrue(sel_good.get("naive_start_pre_relaxed"))

            # Case 3: Uncached candidate probes -> _selection invokes _run_local_probes before walk_forward_selection.
            probe_calls: list[str] = []

            def fake_run_probes(_prog, dig, _ev, _sum, **_kw):
                probe_calls.append(dig)
                return {
                    "passed": 0, "failed": 2, "skipped": 0, "evaluated": 2, "total": 2,
                    "pass_rate": 0.0, "all_passed": False, "status": "ok", "failed_probes": [],
                }

            with (
                patch.object(tools, "_judge_stage", return_value=(pre_report, c_pre, False)),
                patch.object(tools, "_run_local_probes", side_effect=fake_run_probes),
            ):
                accepted, sel_uncached = tools._selection(
                    report, c_uq, summary, program=prog, digest="cand_uncached", unique_evals=1
                )
            self.assertEqual(probe_calls, ["cand_uncached"])
            self.assertFalse(sel_uncached["passed"], sel_uncached)
            self.assertEqual(sel_uncached["reason"], "pre_fold_regression")

            # Case 4: Custom min_probe_pass_rate=0.25 forwarded into walk_forward_selection.
            tools_low_floor = self._make_tools_with_probe(
                root, start_uq=s_uq, start_pre=s_pre, require_probes=True, min_probe_pass_rate=0.25
            )
            tools_low_floor._local_probe_cache["cand_30pct"] = {
                "passed": 3, "failed": 7, "skipped": 0, "evaluated": 10, "total": 10,
                "pass_rate": 0.30, "all_passed": False, "status": "ok", "failed_probes": [],
            }
            with patch.object(tools_low_floor, "_judge_stage", return_value=(pre_report, c_pre, False)):
                _, sel_30 = tools_low_floor._selection(
                    report, c_uq, summary, program=prog, digest="cand_30pct", unique_evals=1
                )
            self.assertTrue(sel_30["passed"], sel_30)
            self.assertTrue(sel_30.get("naive_start_pre_relaxed"))


# ---------------------------------------------------------------------------
# 6. [P1] Unconditional os.killpg in agent._stop & judge._Program.close
# ---------------------------------------------------------------------------


class TestV19ProcessGroupCleanup(unittest.TestCase):
    def test_agent_stop_kills_orphan_child_even_after_leader_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid_file = root / "orphan.pid"
            # Leader spawns a child ignoring SIGTERM (and without root path in argv so _kill_stragglers won't match)
            # then leader exits cleanly with code 0.
            leader_code = (
                "import subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", leader_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            proc.wait(timeout=5)
            self.assertIsNotNone(proc.poll())
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            try:
                self.assertTrue(_pid_alive(child_pid), "orphan child should be alive before _stop")
                agent_mod._stop(proc, root / "unrelated_marker_dir")
                self.assertTrue(_wait_pid_dead(child_pid, timeout=3.0), f"orphan {child_pid} survived _stop")
            finally:
                with contextlib.suppress(OSError):
                    os.kill(child_pid, signal.SIGKILL)
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()

    def test_judge_program_close_kills_orphan_child_after_clean_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            pid_file = work / "worker.pid"
            script = work / "fake_runner.py"
            script.write_text(
                "import json, subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
                "line = sys.stdin.readline()\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            prog = _Program(
                [sys.executable, str(script)],
                cwd=work,
                env={"PATH": "/usr/bin:/bin"},
                stderr=work / "stderr.log",
            )
            deadline = time.monotonic() + 5.0
            while not pid_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(pid_file.is_file())
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            try:
                self.assertTrue(_pid_alive(child_pid))
                prog.close()
                self.assertTrue(_wait_pid_dead(child_pid, timeout=3.0), f"orphan {child_pid} survived _Program.close")
            finally:
                with contextlib.suppress(OSError):
                    os.kill(child_pid, signal.SIGKILL)


# ---------------------------------------------------------------------------
# 7. [P1] BubblewrapBackend recreates masked runtime.links via --symlink
# ---------------------------------------------------------------------------


class TestV19BubblewrapSymlinks(unittest.TestCase):
    def test_bubblewrap_recreates_masked_symlinks_and_skips_bound_or_unmasked_links(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            fake_home = base / "home_mask"
            fake_home.mkdir()
            real_eco = base / "real_eco"
            rt_root = real_eco / "runtime" / "python"
            (rt_root / "bin").mkdir(parents=True)
            py_real = rt_root / "bin" / "python3.12"
            py_real.write_text("#!/bin/sh\n", encoding="utf-8")
            # Internal symlink inside bound python_root -> must NOT get --symlink.
            py_internal_link = rt_root / "bin" / "python"
            py_internal_link.symlink_to("python3.12")

            # Masked directory symlink: $fake_home/.ecogym -> $real_eco
            eco_link = fake_home / ".ecogym"
            eco_link.symlink_to(real_eco)

            # Masked binary symlink: $fake_home/.local/bin/dsh -> $dsh_root/bin/dsh
            dsh_root = base / "nvm_dsh"
            (dsh_root / "bin").mkdir(parents=True)
            dsh_real = dsh_root / "bin" / "dsh"
            dsh_real.write_text("#!/bin/sh\n", encoding="utf-8")
            (fake_home / ".local" / "bin").mkdir(parents=True)
            dsh_link = fake_home / ".local" / "bin" / "dsh"
            dsh_link.symlink_to(dsh_real)

            # Unmasked symlink outside denied/tmpfs roots -> must NOT get --symlink.
            unmasked_link = base / "unmasked_dsh"
            unmasked_link.symlink_to(dsh_real)

            ep_dir = base / "episode"
            ep_dir.mkdir()

            rt = sbx.Runtime(
                python=eco_link / "runtime" / "python" / "bin" / "python",
                python_roots=(rt_root,),
                node_root=None,
                dsh=dsh_link,
                links=(eco_link, py_internal_link, dsh_link, unmasked_link),
                dsh_root=dsh_root,
            )

            backend = sbx.BubblewrapBackend()
            with (
                patch.object(backend, "available", return_value=True),
                patch.object(sbx, "LINUX_DENIED_ROOTS", (str(fake_home),)),
                patch.object(sbx, "_is_under_tmp", return_value=False),
                patch.dict(os.environ, {"ECOGYM_HOME": str(eco_link)}),
            ):
                cmd = backend.confine_agent(
                    ep_dir, [9001], rt, ep_dir / "agent.sb", [str(dsh_link), "--profile", "headless"]
                )
            symlink_pairs = [
                (cmd[i + 1], cmd[i + 2])
                for i in range(len(cmd) - 2)
                if cmd[i] == "--symlink"
            ]
            tmpfs_targets = [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "--tmpfs"]
            # Masked symlinks are recreated; internal bound symlink and unmasked symlink are NOT.
            self.assertIn((str(real_eco), str(eco_link)), symlink_pairs)
            self.assertIn((str(dsh_real), str(dsh_link)), symlink_pairs)
            self.assertNotIn(("python3.12", str(py_internal_link)), symlink_pairs)
            self.assertNotIn((str(dsh_real), str(unmasked_link)), symlink_pairs)
            # Real target dir is masked with --tmpfs, never the symlink itself.
            self.assertIn(str(real_eco), tmpfs_targets)
            self.assertNotIn(str(eco_link), tmpfs_targets)


# ---------------------------------------------------------------------------
# 8. [P1] trajectory.best_attempt_program & export auto_workspace_ratchet contract
# ---------------------------------------------------------------------------


class TestV19AutoWorkspaceRatchetContract(unittest.TestCase):
    def test_best_attempt_program_maps_auto_workspace_check_to_timeout_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp)
            with tarfile.open(traj / "workspace.tar.gz", "w:gz") as tf:
                payload = b"class Predictor:\n    pass\n"
                info = tarfile.TarInfo("timeout-workspace/program/predictor.py")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            record = {
                "start": {"digest": "start_dig", "local": {"status": "ok", "score": 0.0}},
                "submissions": [],
                "evaluations": [
                    {
                        "n": 3,
                        "digest": "ws_dig",
                        "auto_workspace_check": True,
                        "local": {"status": "ok", "coverage": 1.0, "score": 0.22},
                        "local_selection": {"delta": 0.22, "passed": True, "reason": "passed"},
                    }
                ],
            }
            meta, files = traj_mod.best_attempt_program(traj, record)
            self.assertIsNotNone(meta)
            assert meta is not None
            self.assertEqual(meta["kind"], "timeout-workspace")
            self.assertEqual(meta["n"], 3)
            self.assertIn("predictor.py", files)

    def test_export_rejects_auto_workspace_ratchet_from_scored_submission_and_exposes_meta(self) -> None:
        ws_record = {
            "episode": "ep:ws1",
            "task_id": "task.a",
            "model": "m",
            "status": "timeout",
            "submissions": [],
            "evaluations": [
                {"n": 2, "digest": "ws_dig", "auto_workspace_check": True, "local": {"score": 0.25}}
            ],
            "scored": {
                "n": 2,
                "digest": "ws_dig",
                "score": 0.25,
                "status": "ok",
                "start": False,
                "auto": False,
                "auto_ratchet": True,
                "auto_workspace_ratchet": True,
            },
            "finished": {"tokens": 100, "seconds": 10.0},
        }
        self.assertIsNone(export_mod._scored_submission(ws_record))
        meta = export_mod._episode_meta(ws_record)
        self.assertTrue(meta["auto_workspace_ratchet"])
        self.assertTrue(meta["auto_ratchet"])
        self.assertIsNone(meta["scored_submission"])
        self.assertIsNone(meta["scored_evaluation"])

        # Normal auto_ratchet (from evaluate_local, not workspace) stays attributable.
        eval_record = {
            **ws_record,
            "evaluations": [{"n": 2, "digest": "ev_dig", "local": {"score": 0.25}}],
            "scored": {
                **ws_record["scored"],
                "digest": "ev_dig",
                "auto_workspace_ratchet": False,
            },
        }
        sub = export_mod._scored_submission(eval_record)
        self.assertIsNotNone(sub)
        assert sub is not None
        self.assertTrue(sub["_auto_ratchet"])
        ev_meta = export_mod._episode_meta(eval_record)
        self.assertFalse(ev_meta["auto_workspace_ratchet"])
        self.assertTrue(ev_meta["auto_ratchet"])
        self.assertEqual(ev_meta["scored_evaluation"], 2)
        self.assertIsNone(ev_meta["scored_submission"])

        # End-to-end export() must NOT emit "episode without an attributable scored submission thread".
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ledger_path = base / "ledger.sqlite3"
            traj_dir = base / "trajectories" / "ep_ws1"
            traj_dir.mkdir(parents=True)
            with gzip.open(traj_dir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "seq": 1,
                    "request": {"messages": [{"role": "user", "content": "hi"}]},
                    "reply": {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"},
                }) + "\n")
            with Ledger(ledger_path) as ledger:
                ledger.append("ep:ws1", "episode_started", {
                    "task": "task.a", "model": "m", "trajectory": str(traj_dir), "workspace": str(base / "w"),
                })
                ledger.append("ep:ws1", "episode_evaluated", {
                    "n": 2, "digest": "ws_dig", "auto_workspace_check": True,
                    "local": {"status": "ok", "score": 0.25, "coverage": 1.0},
                    "local_selection": {"passed": True, "delta": 0.25},
                })
                ledger.append("ep:ws1", "episode_finished", {"status": "timeout", "tokens": 100, "seconds": 10.0})
                ledger.append("ep:ws1", "episode_scored", ws_record["scored"])
            report = export_mod.export(ledger_path, base / "out", evolver=False)
            self.assertNotIn("episode without an attributable scored submission thread", report["skipped"])


# ---------------------------------------------------------------------------
# 9 & 10. [P1] gateway.assemble (SSE pings/usage) & degenerate_graceful_stop framing
# ---------------------------------------------------------------------------


class TestV19GatewaySse(unittest.TestCase):
    def test_assemble_tolerates_sse_pings_usage_only_and_nondict_events(self) -> None:
        openai_sse = (
            'data: {"type": "ping"}\n\n'
            'data: 12345\n\n'
            'data: {"choices": [{"index": 0, "delta": {"content": "Hello "}}]}\n\n'
            'data: {"type": "ping"}\n\n'
            'data: {"choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}]}\n\n'
            'data: {"usage": {"prompt_tokens": 12, "completion_tokens": 2}}\n\n'
            "data: [DONE]\n\n"
        )
        out = assemble(openai_sse, "text/event-stream")
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(out["message"]["content"], "Hello world")
        self.assertEqual(out["finish_reason"], "stop")

        anthropic_sse = (
            'data: {"type": "message_start", "message": {"id": "m1"}}\n\n'
            'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}}\n\n'
            'data: {"type": "message_stop"}\n\n'
        )
        self.assertIsNone(assemble(anthropic_sse, "text/event-stream"))

    def test_degenerate_graceful_stop_frames_split_chunk_cleanly(self) -> None:
        call_num = [0]
        repeat_phrase = "care" * 8

        class SplitLoopUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                return

            def do_POST(self) -> None:
                self.close_connection = True
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                call_num[0] += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_chunk(data: bytes) -> None:
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                try:
                    if call_num[0] == 1:
                        # First call triggers degenerate loop (raises streak from 0 -> 1).
                        for _ in range(15):
                            evt = json.dumps({"choices": [{"index": 0, "delta": {"content": repeat_phrase}}]})
                            send_chunk(f"data: {evt}\n\n".encode())
                    else:
                        # Second call: send valid chunk, then a SPLIT half-line chunk (no trailing \n\n),
                        # then the triggering chunk that ENDS with \n\n (not forwarded downstream!).
                        first = b'data: {"choices":[{"index":0,"delta":{"content":"prefix"}}]}\n\n'
                        send_chunk(first)
                        partial_evt = f'data: {{"choices":[{{"index":0,"delta":{{"content":"{repeat_phrase * 2}'
                        send_chunk(partial_evt.encode())
                        time.sleep(0.05)
                        trigger_chunk = f'{repeat_phrase * 12}"}}}}]}}\n\n'.encode()
                        send_chunk(trigger_chunk)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SplitLoopUpstream)
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    key="host-key",
                    token="tok-v19",
                    log_path=Path(tmp) / "llm_calls.jsonl.gz",
                    upstream=f"http://127.0.0.1:{up_port}",
                ).start()
                try:
                    headers = {
                        "Authorization": "Bearer tok-v19",
                        "Content-Type": "application/json",
                    }
                    req_body = json.dumps(
                        {"model": "deepseek-v4-flash", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
                    )
                    # Call 1: aborted by degenerate loop -> sets _degenerate_streak >= 1.
                    c1 = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
                    try:
                        c1.request("POST", "/deepseek/v1/chat/completions", body=req_body, headers=headers)
                        r1 = c1.getresponse()
                        with contextlib.suppress(http.client.IncompleteRead, OSError):
                            r1.read()
                    finally:
                        c1.close()
                    self.assertEqual(gw.degenerate_aborts, 1)

                    # Call 2: consecutive loop -> degenerate_graceful_stop!
                    c2 = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
                    try:
                        c2.request("POST", "/deepseek/v1/chat/completions", body=req_body, headers=headers)
                        r2 = c2.getresponse()
                        raw_body = r2.read().decode("utf-8", "replace")
                    finally:
                        c2.close()
                finally:
                    gw.close()

                # Synthetic finish_reason:"length" event MUST be on its own SSE line (preceded by \n\n),
                # NOT concatenated onto the incomplete partial_evt data: line!
                self.assertIn(
                    '\n\ndata: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n',
                    raw_body,
                )
                assembled = assemble(raw_body, "text/event-stream")
                self.assertIsNotNone(assembled)
                assert assembled is not None
                self.assertEqual(assembled["finish_reason"], "length")
                self.assertEqual(assembled["message"]["content"], "prefix")
        finally:
            upstream.shutdown()
            upstream.server_close()


# ---------------------------------------------------------------------------
# 11. [P1] judge._extract_reply_matrix rejects Infinity / -Infinity / NaN
# ---------------------------------------------------------------------------


class TestV19JudgeNonFiniteRejection(unittest.TestCase):
    def test_extract_reply_matrix_rejects_infinity_and_score_treats_as_missing(self) -> None:
        reply = {"values": {"y": [float("inf"), float("-inf"), float("nan"), 10**400, 42.5, True]}}
        mat = _extract_reply_matrix(reply, ["y"], [1, 2, 3, 4, 5, 6])
        self.assertTrue(np.isnan(mat[0, 0]))
        self.assertTrue(np.isnan(mat[0, 1]))
        self.assertTrue(np.isnan(mat[0, 2]))
        self.assertTrue(np.isnan(mat[0, 3]))
        self.assertEqual(mat[0, 4], 42.5)
        self.assertTrue(np.isnan(mat[0, 5]))

        # Verify end-to-end with judge.score(): Infinity converted to NaN stays missing (coverage == 0.0,
        # never silently clipped to target.hi as a valid finite forecast).
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        bounded_targets = tuple(replace(t, lo=0.0, hi=100.0) for t in bench.task.targets)
        bench = Bench(
            replace(bench.task, targets=bounded_targets),
            bench.frame,
            optimization=list(bench.frame.episode_ids),
        )
        stage = bench.stage("calibration_uq")
        n_targets = len(bench.task.targets)
        n_horizons = len(bench.task.horizons)
        n_origins = stage.origins.size
        predicted = np.empty((n_targets, n_horizons, n_origins), dtype=np.float64)
        inf_reply = {"values": {t.name: [float("inf")] * n_horizons for t in bench.task.targets}}
        for pos in range(n_origins):
            predicted[:, :, pos] = _extract_reply_matrix(inf_reply, bench.task.target_names, bench.task.horizons)
        run = judge_mod.Run(
            predicted=predicted,
            status="ok",
            errors=[],
            fit_seconds=0.05,
            seconds=0.1,
            stderr="",
        )
        evaluation = judge_mod.score(bench, stage, run, "inf-test")
        rep = judge_mod.report_of(bench, evaluation, run)
        self.assertEqual(rep["coverage"], 0.0)
        self.assertEqual(rep["score"], -1.0)
        self.assertTrue(np.all(np.isnan(evaluation.predicted)))
        self.assertTrue(np.all(evaluation.clipped == 0))


# ---------------------------------------------------------------------------
# 12 & 13. [P2] providers.py SESSION_FIELDS_DROPPED & _dsh_tools expanduser
# ---------------------------------------------------------------------------


class TestV19ProvidersFixes(unittest.TestCase):
    def test_session_profile_drops_host_route_reasoning_field(self) -> None:
        self.assertIn("reasoning", providers_mod.SESSION_FIELDS_DROPPED)
        route = Route(
            provider="custom",
            name="Custom",
            api="openai-completions",
            base_url="https://example.invalid/v1",
            key_env="KEY",
            models=("m1",),
            profile={
                "reasoning": "high",
                "models": [{"id": "m1", "reasoningEfforts": {"low": {}, "medium": {}}}],
            },
        )
        p_off = route.session_profile("m1", "off", "http://127.0.0.1:9/route/custom", "RK")
        self.assertNotIn("reasoning", p_off)
        p_undeclared = route.session_profile("m1", "xhigh", "http://127.0.0.1:9/route/custom", "RK")
        self.assertNotIn("reasoning", p_undeclared)
        p_declared = route.session_profile("m1", "medium", "http://127.0.0.1:9/route/custom", "RK")
        self.assertEqual(p_declared["reasoning"], "medium")

    def test_dsh_tools_expands_tilde_in_ecogym_dsh_bin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp).resolve()
            pkg_root = fake_home / "opt" / "dsh-pkg"
            (pkg_root / "bin").mkdir(parents=True)
            (pkg_root / "package.json").write_text('{"name":"dsh"}\n', encoding="utf-8")
            real_dsh = pkg_root / "bin" / "dsh"
            real_dsh.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(real_dsh, 0o755)

            local_bin = fake_home / ".local" / "bin"
            local_bin.mkdir(parents=True)
            dsh_link = local_bin / "dsh"
            dsh_link.symlink_to(real_dsh)
            fake_node = local_bin / "node"
            fake_node.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(fake_node, 0o755)

            with patch.dict(os.environ, {"HOME": str(fake_home), "ECOGYM_DSH_BIN": "~/.local/bin/dsh"}):
                node, root = _dsh_tools()
            self.assertEqual(Path(node).resolve(), fake_node.resolve())
            self.assertEqual(root.resolve(), pkg_root.resolve())


# ---------------------------------------------------------------------------
# 14. [P2] ComputeGovernor.slot pops by identity, preserving nested yield_slot
# ---------------------------------------------------------------------------


class TestV19GovernorIdentityPop(unittest.TestCase):
    def test_nested_slot_pops_by_identity_and_preserves_outer_yield_slot(self) -> None:
        gov = ComputeGovernor(limit=2)
        tid = threading.get_ident()
        with gov.slot():
            self.assertEqual(gov.in_use, 1)
            outer_token = gov._held[tid][0]
            with gov.slot():
                self.assertEqual(gov.in_use, 2)
                self.assertEqual(len(gov._held[tid]), 2)
                self.assertIs(gov._held[tid][0], outer_token)
            # After inner slot exits: outer_token MUST remain on stack with [True]!
            self.assertEqual(gov.in_use, 1)
            self.assertEqual(len(gov._held[tid]), 1)
            self.assertIs(gov._held[tid][0], outer_token)
            self.assertTrue(outer_token[0])
            # Outer yield_slot() MUST actually release and re-acquire the outer slot.
            with gov.yield_slot():
                self.assertEqual(gov.in_use, 0)
            self.assertEqual(gov.in_use, 1)
        self.assertEqual(gov.in_use, 0)
        self.assertNotIn(tid, gov._held)


# ---------------------------------------------------------------------------
# 15. [P2] search.py EuropePMC null journal & arXiv per-search local_cancel
# ---------------------------------------------------------------------------


class TestV19SearchFixes(unittest.TestCase):
    def test_europepmc_handles_null_and_non_mapping_journal(self) -> None:
        payload = {
            "resultList": {
                "result": [
                    {
                        "title": "Preprint With Null Journal",
                        "doi": "10.1101/2025.01.01.000001",
                        "pubYear": "2025",
                        "journalInfo": {"journal": None},
                        "abstractText": "BioRxiv preprint.",
                    },
                    {
                        "title": "Item With Null JournalInfo",
                        "source": "PPR",
                        "id": "PPR123",
                        "pubYear": "2024",
                        "journalInfo": None,
                    },
                    {
                        "title": "Item With String JournalInfo",
                        "doi": "10.1000/str",
                        "journalInfo": "unexpected",
                    },
                    {
                        "title": "Normal Journal Article",
                        "doi": "10.1000/ok",
                        "pubYear": "2025",
                        "journalInfo": {"journal": {"title": "Ecology Letters"}},
                    },
                ]
            }
        }
        with patch.object(search_mod, "_fetch_json", return_value=payload):
            results = search_mod._search_europepmc("ecology", timeout=5.0)
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0].title, "Preprint With Null Journal")
        self.assertIn("Ecology Letters", results[3].snippet)

    def test_execute_hybrid_search_cancels_arxiv_pacer_on_soft_wait_return(self) -> None:
        captured_cancels: list[threading.Event | None] = []
        arxiv_done = threading.Event()
        arxiv_http_called = threading.Event()
        orig_search_arxiv = search_mod._search_arxiv

        def spy_arxiv(query: str, *, timeout: float, proxy: str | None = None, cancel: threading.Event | None = None):
            captured_cancels.append(cancel)
            try:
                return orig_search_arxiv(query, timeout=timeout, proxy=proxy, cancel=cancel)
            finally:
                arxiv_done.set()

        def fake_fast(name: str):
            return [
                search_mod.SearchResult(
                    url=f"https://example.org/{name}/{i}",
                    title=f"{name} paper {i}",
                    snippet="snippet",
                    backend=name,
                )
                for i in range(4)
            ]

        def spy_http(*_args: object, **_kwargs: object):
            arxiv_http_called.set()
            return 200, b"<feed xmlns='http://www.w3.org/2005/Atom'></feed>"

        search_mod.clear_search_state()
        session_cancel = threading.Event()
        with (
            patch.object(search_mod, "_ARXIV_LAST_CALL", time.monotonic()),
            patch.object(search_mod, "_search_arxiv", side_effect=spy_arxiv),
            patch.object(search_mod, "_http_fetch", side_effect=spy_http),
            patch.object(search_mod, "_optional_api_backends", return_value=[]),
            patch.object(search_mod, "_search_crossref", side_effect=lambda *_a, **_k: fake_fast("crossref")),
            patch.object(search_mod, "_search_openalex", side_effect=lambda *_a, **_k: fake_fast("openalex")),
            patch.object(search_mod, "_search_semanticscholar", side_effect=lambda *_a, **_k: time.sleep(0.01) or []),
            patch.object(search_mod, "_search_pubmed", return_value=[]),
            patch.object(search_mod, "_search_europepmc", return_value=[]),
            patch.object(search_mod, "_search_github", return_value=[]),
            patch.object(search_mod, "_search_duckduckgo", return_value=[]),
            patch.object(search_mod, "_search_wikipedia", return_value=[]),
        ):
            t0 = time.monotonic()
            req_body = {"model": "m", "messages": [{"role": "user", "content": "ecological forecasting"}]}
            outcome = search_mod.execute_hybrid_search(
                request_body=req_body,
                request_bytes=json.dumps(req_body).encode("utf-8"),
                mode="free",
                max_results=6,
                timeout=10.0,
                soft_wait=0.05,
                cancel=session_cancel,
            )
            elapsed = time.monotonic() - t0
            # Must return well before arXiv's 3s pacing sleep AND cancel the arXiv worker cleanly!
            self.assertLess(elapsed, 1.5, f"hybrid search stalled for {elapsed:.2f}s")
            self.assertEqual(outcome.status, 200)
            self.assertFalse(session_cancel.is_set(), "must use per-search local_cancel, not mutate session cancel")
            self.assertEqual(len(captured_cancels), 1)
            local_cancel = captured_cancels[0]
            self.assertIsNotNone(local_cancel)
            assert local_cancel is not None
            self.assertIsNot(local_cancel, session_cancel)
            self.assertTrue(local_cancel.is_set())
            self.assertTrue(arxiv_done.wait(timeout=1.5), "arXiv thread did not abort promptly on local_cancel")
            self.assertFalse(arxiv_http_called.is_set(), "cancelled arXiv thread must not issue HTTP request")


if __name__ == "__main__":
    unittest.main()
