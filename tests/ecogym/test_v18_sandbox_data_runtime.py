"""V18 Root-Cause Fix Tests: Sandbox Escape Closure, Microcosm Well Interleaving,
Turn-1 MCP Preflight / Loop-Breaker Polish, and Binary Action Perturbation.
"""

from __future__ import annotations

import csv
import http.client
import http.server
import json
import os
import shlex
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

import ecogym
from ecogym.data.catalog import load_frame
from ecogym.domains import load_domains
from ecogym.domains.microcosm import control_loader as cl
from ecogym.episodes import agent as agent_mod
from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.agent import AgentSpec, run_agent
from ecogym.episodes.gateway import Gateway, _ToolLoopBreaker
from ecogym.episodes.judge import (
    PRE_LOCAL_STAGE,
    Stream,
    build_joint_future_probe_scenario,
    calibration_fit_prefix_data,
    calibration_pre_stage,
    stage_stream,
)
from ecogym.episodes.mcp import Tool
from ecogym.evaluation.harness import Bench
from ecogym.evolution.loop import _should_retry_degenerate_episode
from ecogym.kernel import clock
from ecogym.task.spec import task_spec
from ecogym.task.suite import suite_spec

load_domains()


class _FakePwdEntry:
    def __init__(self, pw_name: str, pw_uid: int, pw_gid: int) -> None:
        self.pw_name = pw_name
        self.pw_uid = pw_uid
        self.pw_gid = pw_gid


def _post_json(port: int, path: str, body: dict[str, Any], token: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        return resp.status, json.loads(raw) if raw else {}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. [P0-SECURITY] Sandbox Escape Closure & Verification
# ---------------------------------------------------------------------------


class TestV18SandboxSecurity(unittest.TestCase):
    def test_protected_roots_includes_ecogym_pkg_repo_host_venv_and_serve_log(self) -> None:
        pkg_dir = Path(ecogym.__file__).resolve().parent
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            fake_venv = base / "opt_ecogym" / "venv"
            fake_venv.mkdir(parents=True)
            (fake_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
            fake_model_py = base / "opt_ecogym" / "runtime" / "model-python" / "bin" / "python"
            fake_model_py.parent.mkdir(parents=True)
            fake_model_py.write_text("#!/bin/sh\n", encoding="utf-8")
            serve_log = base / "custom_serve.log"
            serve_log.write_text("serve started\n", encoding="utf-8")

            with (
                patch.object(sbx.sys, "prefix", str(fake_venv)),
                patch.object(sbx.sys, "base_prefix", "/usr"),
                patch.object(sbx, "_resolve_model_python", return_value=fake_model_py),
                patch.dict(os.environ, {"ECOGYM_SERVE_LOG": str(serve_log)}),
            ):
                roots = sbx.protected_roots()
                resolved = {p.resolve() for p in roots if p.exists()}
                self.assertIn(pkg_dir, resolved)
                self.assertIn(repo_root, resolved)
                self.assertIn(fake_venv, resolved)
                self.assertIn(serve_log, resolved)
                # Never protect top-level/system roots or model-python runtime.
                for forbidden in (Path("/"), Path("/usr"), Path("/opt"), Path("/content"), fake_model_py.parent.parent):
                    self.assertNotIn(forbidden, resolved)

            # When host sys.prefix IS model-python, host_venv must NOT be protected.
            model_venv = fake_model_py.parent.parent
            (model_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
            with (
                patch.object(sbx.sys, "prefix", str(model_venv)),
                patch.object(sbx.sys, "base_prefix", "/usr"),
                patch.object(sbx, "_resolve_model_python", return_value=fake_model_py),
            ):
                roots_same = {p.resolve() for p in sbx.protected_roots() if p.exists()}
                self.assertNotIn(model_venv, roots_same)

    def test_seatbelt_and_bubblewrap_deny_ecogym_pkg_repo_venv_and_serve_log(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            opt_eco = base / "opt_ecogym"
            fake_repo = opt_eco / "repo"
            fake_pkg = fake_repo / "src" / "ecogym"
            fake_venv = opt_eco / "venv"
            fake_rt = opt_eco / "runtime" / "python"
            fake_model_rt = opt_eco / "runtime" / "model-python"
            ep_dir = base / "episode"
            for d in (fake_pkg, fake_venv, fake_rt / "bin", fake_model_rt / "bin", ep_dir):
                d.mkdir(parents=True)
            (fake_repo / "pyproject.toml").write_text("[project]\nname='ecogym'\n", encoding="utf-8")
            (fake_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
            py_bin = fake_rt / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            mpy_bin = fake_model_rt / "bin" / "python"
            mpy_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            # Put custom serve log under a non-/tmp path to verify bwrap /dev/null bind too (and Seatbelt literal).
            serve_log = base / "ecogym_serve.log"
            serve_log.write_text("secret log\n", encoding="utf-8")

            rt = sbx.Runtime(
                python=py_bin,
                python_roots=(fake_rt,),
                node_root=None,
                dsh=None,
                model_python=mpy_bin,
                model_python_roots=(fake_model_rt,),
            )
            with (
                patch.object(sbx, "_ecogym_package_dir", return_value=fake_pkg),
                patch.object(sbx.sys, "prefix", str(fake_venv)),
                patch.object(sbx.sys, "base_prefix", "/usr"),
                patch.object(sbx, "_resolve_model_python", return_value=mpy_bin),
                patch.dict(os.environ, {"ECOGYM_SERVE_LOG": str(serve_log)}),
            ):
                prof = sbx.agent_profile(ep_dir, [9001], rt)
                self.assertIn(f'(subpath "{fake_pkg}")', prof)
                self.assertIn(f'(subpath "{fake_repo}")', prof)
                self.assertIn(f'(subpath "{fake_venv}")', prof)
                self.assertIn(f'(literal "{serve_log}")', prof)

                # Bubblewrap masks dirs with --tmpfs and never applies --tmpfs to regular files.
                with patch.object(sbx, "_is_under_tmp", return_value=False):
                    bwrap_args = sbx.BubblewrapBackend._base_args(
                        list(rt.read_roots), [ep_dir], unshare_net=False
                    )
                tmpfs_targets = [bwrap_args[i + 1] for i in range(len(bwrap_args) - 1) if bwrap_args[i] == "--tmpfs"]
                self.assertIn(str(fake_repo), tmpfs_targets)
                self.assertIn(str(fake_venv), tmpfs_targets)
                self.assertNotIn(str(serve_log), tmpfs_targets)
                ro_pairs = [
                    (bwrap_args[i + 1], bwrap_args[i + 2])
                    for i in range(len(bwrap_args) - 2)
                    if bwrap_args[i] == "--ro-bind"
                ]
                self.assertIn(("/dev/null", str(serve_log)), ro_pairs)

    def test_user_isolation_hardens_source_repo_venv_and_serve_log_preserving_model_python(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            opt_eco = base / "opt_ecogym"
            opt_eco.mkdir(mode=0o755)
            fake_repo = opt_eco / "repo"
            fake_pkg = fake_repo / "src" / "ecogym"
            fake_toml = fake_pkg / "domains" / "microcosm" / "tasks" / "block1_control_v2.toml"
            fake_toml.parent.mkdir(parents=True, mode=0o755)
            (fake_pkg / "__init__.py").write_text("# pkg\n", encoding="utf-8")
            fake_toml.write_text("id = 'test'\n", encoding="utf-8")
            (fake_repo / "pyproject.toml").write_text("[project]\nname='ecogym'\n", encoding="utf-8")
            fake_venv = opt_eco / "venv"
            fake_venv.mkdir(mode=0o755)
            (fake_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
            fake_rt = opt_eco / "runtime" / "python"
            (fake_rt / "bin").mkdir(parents=True, mode=0o755)
            py_bin = fake_rt / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            fake_model_rt = opt_eco / "runtime" / "model-python"
            (fake_model_rt / "bin").mkdir(parents=True, mode=0o755)
            mpy_bin = fake_model_rt / "bin" / "python"
            mpy_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(mpy_bin, 0o755)
            eco_home = base / "eco_home"
            eco_home.mkdir(mode=0o755)
            data_dir = base / "data"
            data_dir.mkdir(mode=0o755)
            serve_log = base / "ecogym_serve.log"
            serve_log.write_text("host serve log\n", encoding="utf-8")
            os.chmod(serve_log, 0o644)

            rt = sbx.Runtime(
                python=py_bin,
                python_roots=(fake_rt,),
                node_root=None,
                dsh=None,
                model_python=mpy_bin,
                model_python_roots=(fake_model_rt,),
            )
            fake_uid = os.geteuid() + 10000
            fake_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, fake_uid, fake_uid))
            env = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_CACHE_DIR": str(base / "cache"),
                "ECOGYM_SERVE_LOG": str(serve_log),
                "ECOGYM_SANDBOX_USER": "ecogym-agent",
            }
            with (
                patch.dict(os.environ, env),
                patch.object(sbx, "_ecogym_package_dir", return_value=fake_pkg),
                patch.object(sbx.sys, "prefix", str(fake_venv)),
                patch.object(sbx.sys, "base_prefix", "/usr"),
                patch.object(sbx, "pwd", fake_pwd),
            ):
                # Before hardening, verify_isolation detects exposed ecogym.__file__, benchmark TOML, repo & serve log.
                pre = sbx.verify_isolation(backend=sbx._USER_ISOLATION, raise_on_failure=False)
                self.assertFalse(pre["ok"])
                exposed_labels = {item["label"] for item in pre["exposed"]}
                self.assertIn("ecogym_init", exposed_labels)
                self.assertIn("benchmark_toml", exposed_labels)
                self.assertIn("repo_root", exposed_labels)
                self.assertIn("host_venv", exposed_labels)
                self.assertIn("serve_log_0", exposed_labels)
                with self.assertRaises(sbx.SandboxUnavailable):
                    sbx.verify_isolation(backend=sbx._USER_ISOLATION, raise_on_failure=True)

                # Passing runtime hardens sensitive roots and verify_isolation passes cleanly!
                post = sbx.verify_isolation(rt, backend=sbx._USER_ISOLATION, raise_on_failure=True)
                self.assertTrue(post["ok"], post)
                self.assertEqual(post["exposed"], [])
                self.assertEqual(stat.S_IMODE(fake_repo.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(fake_pkg.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(fake_venv.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(serve_log.stat().st_mode), 0o600)
                # Parent /opt/ecogym and agent/model runtimes stay traversable & executable by sandbox user!
                self.assertEqual(stat.S_IMODE(opt_eco.stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(fake_rt.stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(fake_model_rt.stat().st_mode), 0o755)
                sbx._check_runtime_accessible([py_bin, mpy_bin], "ecogym-agent", fake_uid, fake_uid)

                # If host sys.prefix happens to equal model_python_roots[0], model-python must NOT be chmodded!
                (fake_model_rt / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
                with patch.object(sbx.sys, "prefix", str(fake_model_rt)):
                    sbx._harden_protected_roots(rt)
                self.assertEqual(stat.S_IMODE(fake_model_rt.stat().st_mode), 0o755)
                sbx._check_runtime_accessible([mpy_bin], "ecogym-agent", fake_uid, fake_uid)

    def test_live_seatbelt_verify_isolation_blocks_ecogym_source_and_tomls(self) -> None:
        if not sbx._SEATBELT.available():
            self.skipTest("Seatbelt sandbox-exec unavailable")
        try:
            rt = sbx.discover_runtime()
        except (sbx.SandboxUnavailable, OSError):
            self.skipTest("agent runtime unavailable")
        res = sbx.verify_isolation(rt, backend=sbx._SEATBELT, run_subprocess=True, raise_on_failure=True)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["exposed"], [])


# ---------------------------------------------------------------------------
# 2. [P0-DATA] Microcosm Round-Robin (env, community) Well Ordering
# ---------------------------------------------------------------------------


def _community_species_map() -> dict[int, set[int]]:
    csv_path = Path(ecogym.__file__).resolve().parent / "domains" / "microcosm" / "data" / "initial_community.csv"
    out: dict[int, set[int]] = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            comm = int(row["community"])
            if comm not in out:
                out[comm] = {s for s in (1, 2, 3, 4, 5) if float(row[f"S{s}_volume_uL"]) > 0.0}
    return out


class TestV18MicrocosmWellInterleaving(unittest.TestCase):
    def test_v1_and_v2_microcosm_prefix_suffix_and_tail_species_and_disjointness(self) -> None:
        comm_sp = _community_species_map()

        # 1) microcosm@1 (CONTROL_BLOCK_CONFIG): all 6 episodes (including B2_POOLED) cover all species in
        #    PRE_FIT_SHARE=0.55 prefix, pre_test suffix, VAL_FRAC=0.16 tail, and rolling 3-window backtest slices!
        for tbl, counts in (("block1_data.csv", (48, 32, 32, 32, 24)), ("block2_data.csv", (96, 64, 48, 64, 48))):
            cfg = cl.CONTROL_BLOCK_CONFIG[tbl]
            active_sp = set(cfg["species"])
            n_fit, n_uq = counts[0], counts[1]
            for ep_name, pairs in cfg["episodes"]:
                with self.subTest(version="v1", ep=ep_name):
                    fit = pairs[:n_fit]
                    uq = pairs[n_fit : n_fit + n_uq]
                    self.assertEqual(len(pairs), sum(counts))
                    self.assertEqual(len(set(pairs)), sum(counts))
                    pre_k = int(n_fit * 0.55 + 0.5)
                    tail_k = max(1, round(n_fit * 0.16))
                    self.assertEqual({s for _, c in fit[:pre_k] for s in comm_sp[c] if s in active_sp}, active_sp)
                    self.assertEqual({s for _, c in fit[pre_k:] for s in comm_sp[c] if s in active_sp}, active_sp)
                    self.assertEqual({s for _, c in fit[-tail_k:] for s in comm_sp[c] if s in active_sp}, active_sp)
                    # All fit environments appear in both prefix and suffix
                    fit_envs = {e for e, _ in fit}
                    self.assertEqual({e for e, _ in fit[:pre_k]}, fit_envs)
                    self.assertEqual({e for e, _ in fit[pre_k:]}, fit_envs)
                    # Fit+UQ tail (VAL_FRAC=0.16 during hidden model_selection fit) covers all active species
                    fu = fit + uq
                    fu_tail = max(1, round(len(fu) * 0.16))
                    self.assertEqual({s for _, c in fu[-fu_tail:] for s in comm_sp[c] if s in active_sp}, active_sp)
                    if ep_name == "B2_POOLED":
                        # Previously trapped monoculture Community 5 alone (1/6 comms, 1/4 species) at exact tail!
                        self.assertEqual(len({c for _, c in fit[-tail_k:]}), 6)
                        # 3 rolling backtest windows across calibration_fit all cover all 4 species
                        win = n_fit // 3
                        for w_idx in range(3):
                            w_slice = fit[w_idx * win : (w_idx + 1) * win]
                            self.assertEqual(
                                {s for _, c in w_slice for s in comm_sp[c] if s in active_sp},
                                active_sp,
                            )

        # 2) microcosm@2 (CONTROL_BLOCK_CONFIG_V2): all 6 episodes (train + holdout) cover ALL active species in
        #    both pre_fit (55%) and pre_test (45%) AND in fit+uq VAL_FRAC=0.16 tail, while preserving exact
        #    physical well disjointness!
        for tbl in ("block1_data.csv", "block2_data.csv"):
            cfg = cl.CONTROL_BLOCK_CONFIG_V2[tbl]
            active_sp = set(cfg["species"])
            n_fit, n_uq = cfg["stage_well_counts"][0], cfg["stage_well_counts"][1]
            for ep_name, pairs in cfg["episodes"]:
                with self.subTest(version="v2", ep=ep_name):
                    fit = pairs[:n_fit]
                    uq = pairs[n_fit : n_fit + n_uq]
                    pre_k = int(n_fit * 0.55 + 0.5)
                    self.assertEqual({s for _, c in fit[:pre_k] for s in comm_sp[c] if s in active_sp}, active_sp)
                    self.assertEqual({s for _, c in fit[pre_k:] for s in comm_sp[c] if s in active_sp}, active_sp)
                    # Every community in fit appears in both pre_fit and pre_test
                    fit_comms = {c for _, c in fit}
                    self.assertEqual({c for _, c in fit[:pre_k]}, fit_comms)
                    self.assertEqual({c for _, c in fit[pre_k:]}, fit_comms)
                    # Fit+UQ 16% tail covers all active species & all uq communities
                    fu = fit + uq
                    fu_tail = max(1, round(len(fu) * 0.16))
                    self.assertEqual({s for _, c in fu[-fu_tail:] for s in comm_sp[c] if s in active_sp}, active_sp)
                    # B2 fit 16% tail (4 wells) covers all 4 species & all 3 fit communities
                    if tbl == "block2_data.csv":
                        tail_k = max(1, round(n_fit * 0.16))
                        self.assertEqual({s for _, c in fit[-tail_k:] for s in comm_sp[c] if s in active_sp}, active_sp)
                        self.assertEqual({c for _, c in fit[-tail_k:]}, fit_comms)

        # 3) Real-frame verification on fresh cache: grouped panel-CV calibration_pre_stage fit_prefix & pre
        #    see ALL species and match calibration_fit_prefix_data cleanly!
        with tempfile.TemporaryDirectory() as tmp_cache, patch.dict(os.environ, {"ECOGYM_CACHE_DIR": tmp_cache}):
            for task_ref in (
                "microcosm.b2.control@1",
                "microcosm.b1.control@2",
                "microcosm.b1.control@2:B1_OOD_A",
                "microcosm.b2.control@2",
                "microcosm.b2.control@2:B2_OOD_A",
            ):
                with self.subTest(real_task=task_ref):
                    card = task_spec(task_ref)
                    frame = load_frame(card.dataset, cache=False)
                    bench = Bench(card, frame, optimization=list(card.episodes))
                    pre = calibration_pre_stage(bench)
                    self.assertIsNotNone(pre)
                    assert pre is not None
                    pre_stream, _pre_data = stage_stream(bench, PRE_LOCAL_STAGE)
                    pf_data = calibration_fit_prefix_data(bench)
                    np.testing.assert_array_equal(pf_data["segment_id"], pre_stream.fit_segment_id)
                    self.assertTrue(
                        bool(np.all(np.diff(np.concatenate([pre_stream.fit_time, pre_stream.time])) > 0)),
                        f"{task_ref}: concatenated PRE_LOCAL_STAGE stream times not strictly monotonic",
                    )
                    fit_mask = bench.partitions.mask(frame, "calibration_fit") & frame.present
                    prefix_mask = fit_mask & np.isin(frame.time, pf_data["time"])
                    pre_mask = fit_mask & np.isin(frame.time, pre_stream.time)
                    self.assertFalse(bool(np.any(prefix_mask & pre_mask)))
                    inoc_cols = [c for c in frame.columns if c.startswith("inoc_")]
                    for icol in inoc_cols:
                        self.assertGreater(
                            int(np.count_nonzero(frame.columns[icol][prefix_mask] > 0.0)),
                            0,
                            f"{task_ref}: pre_fit prefix has 0 inoculated rows for {icol}",
                        )
                        self.assertGreater(
                            int(np.count_nonzero(frame.columns[icol][pre_mask] > 0.0)),
                            0,
                            f"{task_ref}: pre_test fold has 0 inoculated rows for {icol}",
                        )

        # 4) Strict train/holdout/sealed physical well disjointness remains 100% intact.
        for sid in ("microcosm.control.world_model@2", "ecology.control.cross_domain@2"):
            suite = suite_spec(sid)
            self.assertEqual(cl.check_microcosm_suite_physical_isolation(suite.train, suite.holdout, suite_id=sid), [])


# ---------------------------------------------------------------------------
# 3. [P1-RUNTIME] Turn-1 MCP Preflight, 2nd No-Op Hint & termination_reason
# ---------------------------------------------------------------------------


class _ScriptedUpstream:
    """Minimal loopback LLM upstream recording requests and serving scripted chat replies."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self.hits = 0
        upstream = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                upstream.hits += 1
                upstream.requests.append(body)
                reply = upstream.replies.pop(0) if upstream.replies else {
                    "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
                payload = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _chat_tool_reply(name: str, args: dict[str, Any], cid: str = "tc1") -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class TestV18RuntimeMcpPreflightAndLoopBreaker(unittest.TestCase):
    def test_gateway_turn1_mcp_preflight_blocks_missing_mcp_tools_without_hitting_upstream(self) -> None:
        upstream = _ScriptedUpstream([])
        self.addCleanup(upstream.stop)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "llm.jsonl"
            gw = Gateway(
                key="k",
                token="tok",
                log_path=log_path,
                upstream=upstream.url,
                require_mcp_tools=True,
            ).start()
            self.addCleanup(gw.stop)

            status, body = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "start"}],
                    "tools": [{"type": "function", "function": {"name": "bash"}}],
                },
                "tok",
            )
            self.assertEqual(status, 429)
            self.assertIn("session quota exhausted", body["error"]["message"])
            self.assertIn("mcp__ecogym__", body["error"]["message"])
            self.assertTrue(gw.mcp_tools_missing)
            self.assertEqual(upstream.hits, 0)
            self.assertEqual(gw.answered, 0)
            self.assertFalse(gw.failing)
            self.assertEqual(gw.stalled_seconds(), 0.0)
            self.assertIsNotNone(gw.refusal())

            # Subsequent call is also refused immediately without hitting upstream.
            status2, _ = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "retry"}]},
                "tok",
            )
            self.assertEqual(status2, 429)
            self.assertEqual(upstream.hits, 0)

            # Positive control: when mcp__ecogym__* tool is present (OpenAI or Anthropic format), preflight passes!
            gw_ok = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "llm_ok.jsonl",
                upstream=upstream.url,
                require_mcp_tools=True,
            ).start()
            self.addCleanup(gw_ok.stop)
            st_ok, _ = _post_json(
                gw_ok.port,
                "/deepseek/chat/completions",
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "start"}],
                    "tools": [
                        {"type": "function", "function": {"name": "bash"}},
                        {"type": "function", "function": {"name": "mcp__ecogym__evaluate_local"}},
                    ],
                },
                "tok",
            )
            self.assertEqual(st_ok, 200)
            self.assertFalse(gw_ok.mcp_tools_missing)
            self.assertEqual(upstream.hits, 1)

            # Default Gateway() (opt-in off) never falsely rejects mock non-MCP requests.
            gw_default = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "llm_default.jsonl",
                upstream=upstream.url,
            ).start()
            self.addCleanup(gw_default.stop)
            st_def, _ = _post_json(
                gw_default.port,
                "/deepseek/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "hello"}]},
                "tok",
            )
            self.assertEqual(st_def, 200)
            self.assertFalse(gw_default.mcp_tools_missing)

    def test_noop_bash_emits_one_corrective_hint_on_2nd_turn_and_recovers_or_aborts_on_3rd(self) -> None:
        # Case A: Recovery after corrective hint injected on turn 3
        upstream = _ScriptedUpstream([
            _chat_tool_reply("bash", {"command": "echo ok"}, "c1"),
            _chat_tool_reply("bash", {"command": "true"}, "c2"),
            _chat_tool_reply("mcp__ecogym__evaluate_local", {}, "c3"),
        ])
        self.addCleanup(upstream.stop)
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "llm_recover.jsonl", upstream=upstream.url).start()
            self.addCleanup(gw.stop)
            st1, _ = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "go"}]},
                "tok",
            )
            self.assertEqual(st1, 200)
            self.assertEqual(gw.noop_hints_emitted, 0)

            st2, _ = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "go"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "c1", "function": {"name": "bash", "arguments": '{"command":"echo ok"}'}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    ],
                },
                "tok",
            )
            self.assertEqual(st2, 200)
            self.assertFalse(gw.tool_loop_aborted)

            st3, _ = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "go"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "c2", "function": {"name": "bash", "arguments": '{"command":"true"}'}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c2", "content": ""},
                    ],
                },
                "tok",
            )
            self.assertEqual(st3, 200)
            self.assertEqual(gw.noop_hints_emitted, 1)
            self.assertFalse(gw.tool_loop_aborted)
            # Verify the corrective hint was delivered to upstream on turn 3's trailing tool message!
            sent_turn3_last = upstream.requests[2]["messages"][-1]
            self.assertEqual(sent_turn3_last["role"], "tool")
            self.assertIn("[ecogym notice]", sent_turn3_last["content"])
            self.assertIn("mcp__ecogym__", sent_turn3_last["content"])

        # Case B: Still emits 3rd no-op after hint -> aborts cleanly on turn 3!
        upstream_abort = _ScriptedUpstream([
            _chat_tool_reply("bash", {"command": "echo step1"}, "c1"),
            _chat_tool_reply("bash", {"command": "true"}, "c2"),
            _chat_tool_reply("bash", {"command": ":"}, "c3"),
        ])
        self.addCleanup(upstream_abort.stop)
        with tempfile.TemporaryDirectory() as tmp:
            gw2 = Gateway(
                key="k", token="tok", log_path=Path(tmp) / "llm_abort.jsonl", upstream=upstream_abort.url
            ).start()
            self.addCleanup(gw2.stop)
            for idx in range(3):
                st, _ = _post_json(
                    gw2.port,
                    "/deepseek/chat/completions",
                    {
                        "model": "m",
                        "messages": [
                            {"role": "user", "content": "go"},
                            {"role": "tool", "tool_call_id": f"c{idx}", "content": ""},
                        ],
                    },
                    "tok",
                )
                self.assertEqual(st, 200)
            self.assertEqual(gw2.noop_hints_emitted, 1)
            self.assertTrue(gw2.tool_loop_aborted)
            # 4th call refused by loop breaker
            st4, body4 = _post_json(
                gw2.port,
                "/deepseek/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "again"}]},
                "tok",
            )
            self.assertEqual(st4, 429)
            self.assertIn("no-op", body4["error"]["message"].lower())

        # Anthropic tool_result injection helper works cleanly without mutating original request.
        anth_req = {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "ok"}],
                }
            ]
        }
        patched = gateway_mod._inject_tool_hint(anth_req, "[ecogym notice] fix it")
        self.assertIsNotNone(patched)
        assert patched is not None
        self.assertIn("[ecogym notice]", patched["messages"][-1]["content"][0]["content"])
        self.assertEqual(anth_req["messages"][-1]["content"][0]["content"], "ok")

        # Direct _ToolLoopBreaker schedules hint only once per streak at noop_streak == 2.
        breaker = _ToolLoopBreaker(noop_threshold=3)
        tc_echo = {"message": {"tool_calls": [{"function": {"name": "bash", "arguments": '{"command":"echo 1"}'}}]}}
        tc_true = {"message": {"tool_calls": [{"function": {"name": "bash", "arguments": '{"command":"true"}'}}]}}
        self.assertIsNone(breaker.observe(tc_echo))
        self.assertIsNone(breaker.pending_hint)
        self.assertIsNone(breaker.observe(tc_true))
        self.assertIsNotNone(breaker.pending_hint)
        self.assertIsNotNone(breaker.consume_hint())
        self.assertIsNone(breaker.pending_hint)

    def test_run_agent_mcp_preflight_and_termination_reason_and_loop_retry_contract(self) -> None:
        upstream = _ScriptedUpstream([])
        self.addCleanup(upstream.stop)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "ep"
            traj = base / "traj"
            script = base / "fake_dsh.py"
            script.write_text(
                "import json, os, urllib.error, urllib.request\n"
                "body = json.dumps({'model': 'deepseek-v4-flash', 'messages': [{'role': 'user', 'content': 'hi'}], "
                "'tools': [{'type': 'function', 'function': {'name': 'bash'}}]}).encode()\n"
                "hdrs = {'Authorization': 'Bearer ' + os.environ['DEEPSEEK_API_KEY'], "
                "'Content-Type': 'application/json'}\n"
                "req = urllib.request.Request(os.environ['DEEPSEEK_BASE_URL'] + '/chat/completions', "
                "data=body, headers=hdrs)\n"
                "try:\n"
                "    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=10).read()\n"
                "except urllib.error.HTTPError:\n"
                "    pass\n",
                encoding="utf-8",
            )
            wrapper = base / "dsh"
            wrapper.write_text(
                f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))}\n",
                encoding="utf-8",
            )
            wrapper.chmod(0o755)
            fake_node = base / "node"
            (fake_node / "bin").mkdir(parents=True)
            rt = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=fake_node,
                dsh=wrapper,
            )
            now = clock.now()
            gw = Gateway(
                key="k",
                token="tok",
                log_path=traj / "llm_calls.jsonl",
                upstream=upstream.url,
                deadline=now + 120.0,
            )
            dummy_tool = Tool("task_info", "info", {"type": "object", "properties": {}}, lambda _a: {"ok": True})
            with (
                patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                patch.object(agent_mod, "agent_profile", return_value=""),
                patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
            ):
                started = time.monotonic()
                sess = run_agent(
                    root=root,
                    prompt="hi",
                    agent=AgentSpec(model="deepseek-v4-flash", web_search=False),
                    tools=[dummy_tool],
                    gateway=gw,
                    deadline=now + 120.0,
                    trajectory=traj,
                    runtime=rt,
                )
                elapsed = time.monotonic() - started
            self.assertLess(elapsed, 10.0)
            self.assertEqual(sess.status, "infra_failed")
            self.assertTrue(sess.mcp_tools_missing)
            self.assertEqual(sess.termination_reason, "mcp_tools_missing")
            self.assertEqual(sess.stalled_seconds, 0.0)
            self.assertEqual(upstream.hits, 0)

        # Verify termination_reason classification across tool_loop_aborted, wall_timeout, token_budget_exhausted
        for label, gw_flags, exp_status, exp_reason in (
            ("tool_loop", {"tool_loop_aborted": True}, "tool_loop_aborted", "tool_loop_aborted"),
            ("wall", {"deadline_refused": True}, "timeout", "wall_timeout"),
            ("budget", {"token_budget_refused": True}, "timeout", "token_budget_exhausted"),
            ("clean", {}, "finished", "finished"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                root, traj = base / "ep", base / "traj"
                traj.mkdir(parents=True)
                noop_dsh = base / "dsh"
                noop_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                noop_dsh.chmod(0o755)
                fake_node = base / "node"
                (fake_node / "bin").mkdir(parents=True)
                rt = sbx.Runtime(
                    python=Path(sys.executable),
                    python_roots=(Path(sys.prefix),),
                    node_root=fake_node,
                    dsh=noop_dsh,
                )
                now = clock.now()
                gw = Gateway(key="k", token="tok", log_path=traj / "llm_calls.jsonl", deadline=now + 120.0)
                gw.record({"status": 200, "reply": {"message": {"content": "ok"}}}, started=now - 5.0, ended=now - 4.0)
                gw._calls_started = 1
                for k, v in gw_flags.items():
                    setattr(gw, k, v)
                with (
                    patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                    patch.object(agent_mod, "agent_profile", return_value=""),
                    patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
                ):
                    sess = run_agent(
                        root=root,
                        prompt="hi",
                        agent=AgentSpec(model="deepseek-v4-flash", web_search=False),
                        tools=[],
                        gateway=gw,
                        deadline=now + 120.0,
                        trajectory=traj,
                        runtime=rt,
                    )
                self.assertEqual(sess.status, exp_status)
                self.assertEqual(sess.termination_reason, exp_reason)
                if label == "tool_loop":
                    # Preserve loop.py's early_tool_loop_no_sub retry contract!
                    finished_dict = {
                        **sess.to_dict(),
                        "seconds": 46.3,
                        "submissions": 0,
                        "local_evaluations": 1,
                    }
                    self.assertTrue(
                        _should_retry_degenerate_episode(
                            finished_dict, {}, budget_seconds=1800.0, score=0.25
                        )
                    )


# ---------------------------------------------------------------------------
# 4. [P2-JUDGE] Binary {0,1} Future Action Perturbation
# ---------------------------------------------------------------------------


class TestV18JudgeBinaryFuturePerturbation(unittest.TestCase):
    def test_build_joint_future_probe_flips_binary_01_columns_and_uses_std_for_continuous(self) -> None:
        # 24 steps x 3 horizons x 2 future columns: sparse binary dilution_event (std ~0.276 < 0.5) & continuous temp
        t_len = 24
        max_h = 3
        dil = np.zeros((t_len, max_h), dtype=np.float64)
        dil[5, 0] = 1.0  # Day 6 -> h=1 is Day 7 dilution
        dil[4, 1] = 1.0
        dil[17, 0] = 1.0
        dil[11, :] = np.nan  # inter-well barrier NaN must remain NaN
        temp = np.full((t_len, max_h), 25.0, dtype=np.float64)
        temp[12:, :] = 35.0
        temp[11, :] = np.nan

        stage_future = np.stack([dil, temp], axis=-1)
        fit_future = stage_future.copy()
        stream = Stream(
            stage="model_selection",
            columns=("log_synwsp", "dilution_event", "temperature_c"),
            fit_time=np.arange(t_len, dtype=np.int64),
            fit_values=np.zeros((t_len, 3), dtype=np.float64),
            time=np.arange(t_len, 2 * t_len, dtype=np.int64),
            values=np.zeros((t_len, 3), dtype=np.float64),
            ask=np.array([0, 5, 10, 17], dtype=np.int64),
            future_columns=("dilution_event", "temperature_c"),
            fit_future=fit_future,
            stage_future=stage_future,
        )
        # Confirm std of sparse binary dilution_event is < 0.5 (the exact bug trigger!)
        fin_dil = dil[np.isfinite(dil)]
        self.assertLess(float(np.std(fin_dil)), 0.5)

        scenario = build_joint_future_probe_scenario(stream, max_origins=4)
        self.assertIsNotNone(scenario)
        assert scenario is not None and scenario.stage_future is not None

        for pos in scenario.ask.tolist():
            orig_dil = stage_future[pos, :, 0]
            pert_dil = scenario.stage_future[pos, :, 0]
            # Every finite 0.0 flipped to 1.0 and every finite 1.0 flipped to 0.0!
            np.testing.assert_allclose(pert_dil[orig_dil == 0.0], 1.0)
            np.testing.assert_allclose(pert_dil[orig_dil == 1.0], 0.0)
            # Continuous temperature_c still shifted by +std (~5.0).
            orig_temp = stage_future[pos, :, 1]
            pert_temp = scenario.stage_future[pos, :, 1]
            fin_temp = temp[np.isfinite(temp)]
            np.testing.assert_allclose(pert_temp - orig_temp, float(np.std(fin_temp)), rtol=1e-6)

        # NaN barrier stays NaN.
        self.assertTrue(np.all(np.isnan(scenario.stage_future[11, :, :])))

        # A threshold predictor (dilution > 0.5, e.g. GBDT split at 0.5) now shows non-zero sensitivity!
        def _threshold_predict(fut_slice: np.ndarray) -> np.ndarray:
            return -0.8 * (fut_slice[:, :, 0] > 0.5).astype(np.float64)

        base_pred = _threshold_predict(stage_future[scenario.ask])
        pert_pred = _threshold_predict(scenario.stage_future[scenario.ask])
        self.assertGreater(float(np.max(np.abs(pert_pred - base_pred))), 0.5)

    def test_real_microcosm_b2_joint_future_probe_flips_dilution_event_across_05(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_cache, patch.dict(os.environ, {"ECOGYM_CACHE_DIR": tmp_cache}):
            card = task_spec("microcosm.b2.control@1")
            frame = load_frame(card.dataset, cache=False)
            bench = Bench(card, frame, optimization=list(card.episodes))
            stream, _ = stage_stream(bench, "model_selection")
        dil_idx = stream.future_columns.index("dilution_event")
        scenario = build_joint_future_probe_scenario(stream)
        self.assertIsNotNone(scenario)
        assert scenario is not None and scenario.stage_future is not None and stream.stage_future is not None
        orig = stream.stage_future[scenario.ask, :, dil_idx]
        pert = scenario.stage_future[scenario.ask, :, dil_idx]
        fin = np.isfinite(orig)
        self.assertTrue(np.any(fin))
        # Every finite binary dilution entry flipped cleanly between 0.0 and 1.0 (never +0.276!)
        np.testing.assert_allclose(np.abs(pert[fin] - orig[fin]), 1.0)
        self.assertTrue(np.all((pert[fin] == 0.0) | (pert[fin] == 1.0)))


if __name__ == "__main__":
    unittest.main()
