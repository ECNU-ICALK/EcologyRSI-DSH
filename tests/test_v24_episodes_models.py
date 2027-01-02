"""V24 unit tests for episodes & models fixes.

Covers:
1. Task 1 [P1] Slow-streaming HTTP-200 provider starvation detection & gateway telemetry:
   - `gateway.py`: per-LLM-call HTTP wait tracking (`slow_call_count`, `excess_slow_wait_seconds`,
     `llm_wait_seconds`), exclusion of local queue wait & web search, and `Gateway.to_dict()`
     exporting `budget_hints_emitted`, `noop_hints_emitted`, `slow_call_count`,
     `excess_slow_wait_seconds`.
   - `runner.py`: Run #2 Gen 5 `ep:6db8602fa083` zero-progress slow-stream timeout -> `infra_failed`
     + `provider_starved=True`, partial-progress slow-stream timeout -> `timeout` + `provider_starved=True`,
     compute-heavy Python tool timeout -> `provider_starved=False`, and exact top-level + `stats`
     cross-branch contract.
2. Task 2 [P1] `EpisodeTools.final()` probe-compliant submission preference:
   - Run #3 Gen 0 `ep:e668be22741f` (`B2_OOD_A`): `sub#7` (`wf=0.1619`, `probe=100%`) beats
     probe-failing `sub#3` (`wf=0.1640`, `probe=57.1%`) under both `min_probe_pass_rate=0.70` and
     seed `min_probe_pass_rate=0.50` / `None` via `CALIBRATED_PROBE_FLOOR` + `PROBE_REPAIR_SKILL_TOL`.
   - Respects `PROBE_REPAIR_SKILL_TOL=0.015` ceiling, rejects probe errors, preserves deterministic
     tie-breaking, preserves `require_probes=False` and `keep_start` when no submission passes,
     and aligns `best_passing_eval()` auto-ratchet.
3. Task 3 [P2] Mode B `acquired_models_root()` HF weight discovery & companion-framework warning:
   - `catalog.py`: Run #4 `google/timesfm-2.5-200m-pytorch` in `acquired_models_root()` detected as
     `weights_cached=True, status="ready"` even when `HF_HUB_CACHE` is empty; rejects empty/meta-only dirs.
   - `worker_main.py`: `_resolve_acquired_hf_source`, `_load_timesfm`, `_load_chronos`, `_load_tirex2`
     resolve local `acquired_models_root()` snapshots before HF Hub fallback and reject symlink escapes.
   - `acquire.py`: `download_model_weights` emits a clear non-blocking `"warning"` when a known repo's
     companion framework package (e.g. `ibm-granite/granite-timeseries-ttm*` -> `tsfm_public`) is not
     importable in `model_python`, while keeping protected core ABI constraints intact.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import (
    SEARCH_PATH,
    SLOW_CALL_BASELINE_SECONDS,
    SLOW_CALL_THRESHOLD_SECONDS,
    SLOW_TTFB_THRESHOLD_SECONDS,
    Gateway,
)
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import worker_main as worker_main_mod
from ecogym.episodes.runner import (
    EpisodeConfig,
    _gateway_telemetry,
    _is_slow_stream_provider_starved,
    _provider_starved,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    BEST_LOCAL_SELECTION,
    PROBE_COMPLIANCE_PREFERENCE_FLOOR,
    PROBE_REPAIR_SKILL_TOL,
    SINGLE_WINDOW_SELECTION,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
)
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench


def _valid_reply_entry(
    *,
    seconds: float,
    upstream_seconds: float | None = None,
    queued_seconds: float = 0.0,
    first_byte_seconds: float | None = None,
    path: str = "/chat/completions",
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "at": time.time(),
        "path": path,
        "method": "POST",
        "status": 200,
        "seconds": seconds,
        "queued_seconds": queued_seconds,
        "reply": {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"},
    }
    if upstream_seconds is not None:
        entry["upstream_seconds"] = upstream_seconds
    if first_byte_seconds is not None:
        entry["first_byte_seconds"] = first_byte_seconds
    return entry


def _make_tools(
    root: Path,
    *,
    selection_policy: str = WALK_FORWARD_SELECTION,
    require_probes: bool = False,
    min_probe_pass_rate: float | None = None,
    start: dict[str, Any] | None = None,
) -> EpisodeTools:
    bench = synthetic_bench()
    (root / "work" / "submission").mkdir(parents=True, exist_ok=True)
    return EpisodeTools(
        bench=bench,
        root=root,
        runtime=None,
        limits=EpisodeConfig(task="synthetic").limits,
        deadline=time.monotonic() + 3600.0,
        usage=lambda: {},
        event=lambda _k, _b: None,
        start=start,
        programs=root / "programs",
        selection_policy=selection_policy,
        require_probes=require_probes,
        min_probe_pass_rate=min_probe_pass_rate,
    )


def _make_sub(
    n: int,
    wf_score: float,
    cand_score: float,
    *,
    sel_pr: float | None = None,
    probes_pr: float | None = None,
    passed: bool = True,
    probe_error: str | None = None,
    probe_status: str | None = None,
    all_passed: bool | None = None,
) -> dict[str, Any]:
    sel: dict[str, Any] = {
        "policy": WALK_FORWARD_SELECTION,
        "passed": passed,
        "reason": "passed" if passed else "below_margin",
        "walk_forward_score": wf_score,
        "candidate_score": cand_score,
    }
    if sel_pr is not None:
        sel["probe_pass_rate"] = sel_pr
    if probe_error is not None:
        sel["probe_error"] = probe_error
    if probe_status is not None:
        sel["probe_status"] = probe_status
    rec: dict[str, Any] = {
        "n": n,
        "digest": f"dig_{n}",
        "program": f"/tmp/sub_{n}",
        "accepted": True,
        "local": {"score": cand_score},
        "local_selection": sel,
    }
    if probes_pr is not None or probe_error is not None or probe_status is not None:
        p_dict: dict[str, Any] = {}
        if probe_status is not None:
            p_dict["status"] = probe_status
        elif probe_error is not None:
            p_dict["status"] = "error"
            p_dict["error"] = probe_error
        elif probes_pr is not None:
            p_dict["status"] = "passed" if probes_pr >= 1.0 - 1e-9 else "failed"
        if probes_pr is not None:
            p_dict["evaluated"] = 7
            p_dict["passed"] = round(probes_pr * 7)
            p_dict["pass_rate"] = probes_pr
            p_dict["all_passed"] = (probes_pr >= 1.0 - 1e-9) if all_passed is None else all_passed
        elif all_passed is not None:
            p_dict["all_passed"] = all_passed
        rec["probes"] = p_dict
    return rec


class TestV24Task1SlowStreamStarvationAndGatewayTelemetry(unittest.TestCase):
    """Task 1 [P1]: Slow-streaming HTTP-200 provider starvation & gateway telemetry export."""

    def test_gateway_tracks_slow_llm_calls_and_exports_to_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="sk-test", token="tok", log_path=Path(tmp) / "llm_calls.jsonl")
            try:
                # 1) Normal fast calls stay below threshold -> 0 slow calls
                gw.record(_valid_reply_entry(seconds=20.0, upstream_seconds=20.0, first_byte_seconds=4.0))
                gw.record(_valid_reply_entry(seconds=85.0, upstream_seconds=85.0, first_byte_seconds=25.0))
                # 2) Queued call whose upstream HTTP wait is only 50s (total 120s incl. 70s local queue) -> NOT slow
                gw.record(_valid_reply_entry(seconds=120.0, upstream_seconds=50.0, queued_seconds=70.0))
                # 3) Slow web search call -> NEVER counted as LLM starvation
                gw.record(
                    _valid_reply_entry(
                        seconds=150.0,
                        upstream_seconds=150.0,
                        path=f"{SEARCH_PATH}search",
                    )
                )
                snap0 = gw.to_dict()
                self.assertEqual(snap0["slow_call_count"], 0)
                self.assertEqual(snap0["excess_slow_wait_seconds"], 0.0)
                self.assertAlmostEqual(snap0["llm_wait_seconds"], 155.0, places=1)
                self.assertEqual(snap0["budget_hints_emitted"], 0)
                self.assertEqual(snap0["noop_hints_emitted"], 0)

                # 4) Slow HTTP-200 trickle calls (Run #2 Gen 5 pattern: 108s, 150s, 193s) + slow TTFB (65s / 70s)
                gw.record(_valid_reply_entry(seconds=108.0, upstream_seconds=108.0, first_byte_seconds=12.0))
                gw.record(_valid_reply_entry(seconds=150.0, upstream_seconds=150.0, first_byte_seconds=20.0))
                gw.record(_valid_reply_entry(seconds=193.0, upstream_seconds=193.0, first_byte_seconds=18.0))
                gw.record(_valid_reply_entry(seconds=70.0, upstream_seconds=70.0, first_byte_seconds=65.0))
                gw.budget_hints_emitted = 2
                gw.noop_hints_emitted = 1

                snap = gw.to_dict()
                self.assertEqual(snap["slow_call_count"], 4)
                # Excess = (108-60) + (150-60) + (193-60) + (70-60) = 48 + 90 + 133 + 10 = 281.0
                expected_excess = (
                    (108.0 - SLOW_CALL_BASELINE_SECONDS)
                    + (150.0 - SLOW_CALL_BASELINE_SECONDS)
                    + (193.0 - SLOW_CALL_BASELINE_SECONDS)
                    + (70.0 - SLOW_CALL_BASELINE_SECONDS)
                )
                self.assertAlmostEqual(snap["excess_slow_wait_seconds"], round(expected_excess, 1), places=1)
                self.assertEqual(snap["budget_hints_emitted"], 2)
                self.assertEqual(snap["noop_hints_emitted"], 1)
                self.assertEqual(snap["answered_calls"], 7)
                self.assertEqual(snap["failed_calls"], 0)
            finally:
                gw.close()

    def test_gateway_e2e_relay_records_upstream_seconds_slow_call_and_budget_hints(self) -> None:
        class _SlowHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length) if length > 0 else b""
                time.sleep(0.08)
                payload = json.dumps({
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "done"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
        t_up = threading.Thread(target=upstream.serve_forever, daemon=True)
        t_up.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "llm_calls.jsonl"
                hints_left = ["[ecogym 预算提醒] 剩 5 分钟"]

                def _budget_cb() -> str | None:
                    return hints_left.pop(0) if hints_left else None

                gw = Gateway(
                    key="sk-real",
                    token="session-tok",
                    log_path=log_path,
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                    budget_hint_callback=_budget_cb,
                ).start()
                try:
                    with (
                        mock.patch.object(gateway_mod, "SLOW_CALL_THRESHOLD_SECONDS", 0.05),
                        mock.patch.object(gateway_mod, "SLOW_TTFB_THRESHOLD_SECONDS", 0.05),
                        mock.patch.object(gateway_mod, "SLOW_CALL_BASELINE_SECONDS", 0.02),
                    ):
                        req_body = json.dumps({
                            "model": "deepseek-reasoner",
                            "messages": [
                                {"role": "user", "content": "start"},
                                {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "t1",
                                            "type": "function",
                                            "function": {"name": "bash", "arguments": "{}"},
                                        }
                                    ],
                                },
                                {"role": "tool", "tool_call_id": "t1", "content": "ok"},
                            ],
                        }).encode("utf-8")
                        conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
                        conn.request(
                            "POST",
                            "/deepseek/chat/completions",
                            body=req_body,
                            headers={"Authorization": "Bearer session-tok", "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        _ = resp.read()
                        conn.close()
                        self.assertEqual(resp.status, 200)
                finally:
                    gw.close()

                telem = gw.to_dict()
                self.assertEqual(telem["budget_hints_emitted"], 1)
                self.assertEqual(telem["noop_hints_emitted"], 0)
                self.assertEqual(telem["slow_call_count"], 1)
                self.assertGreaterEqual(telem["excess_slow_wait_seconds"], 0.0)
                self.assertGreater(telem["llm_wait_seconds"], 0.0)

                logged = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
                self.assertIn("upstream_seconds", logged)
                self.assertTrue(logged.get("slow_call"))
                self.assertIn("budget_hint_injected", logged)
        finally:
            upstream.shutdown()
            upstream.server_close()

    def test_provider_starved_run2_gen5_zero_progress_vs_partial_progress_vs_compute_heavy(self) -> None:
        empty_tools = types.SimpleNamespace(
            evaluations=0,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        # 1) Exact Run #2 Gen 5 ep:6db8602fa083: 10 slow HTTP-200 calls in 1929s, 0 failed, 0 evals, 0 subs, 0 edits
        starved_session = types.SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            slow_call_count=10,
            excess_slow_wait_seconds=1200.0,
            llm_wait_seconds=1800.0,
        )
        is_starved, telem = _is_slow_stream_provider_starved(starved_session, empty_tools, 1800.0)
        self.assertTrue(is_starved)
        self.assertEqual(telem["slow_call_count"], 10)
        self.assertEqual(telem["excess_slow_wait_seconds"], 1200.0)

        diag_zero = _provider_starved(starved_session, empty_tools, 1800.0, workspace_edited=False)
        self.assertIsNotNone(diag_zero)
        self.assertIn("slow-stream starvation", diag_zero or "")

        # 2) Same slow-stream timeout WITH workspace edits or local evals -> NOT converted to unscored infra_failed,
        #    while _is_slow_stream_provider_starved STILL flags provider_starved=True for loop.py retry ceiling!
        self.assertIsNone(_provider_starved(starved_session, empty_tools, 1800.0, workspace_edited=True))
        progressed_tools = types.SimpleNamespace(
            evaluations=1,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        self.assertTrue(_is_slow_stream_provider_starved(starved_session, progressed_tools, 1800.0)[0])
        self.assertIsNone(_provider_starved(starved_session, progressed_tools, 1800.0, workspace_edited=False))

        # 3) Compute-heavy Python tool timeout (1600s Python compute + fast 15s LLM calls) -> NEVER provider_starved!
        compute_session = types.SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            slow_call_count=0,
            excess_slow_wait_seconds=0.0,
            llm_wait_seconds=180.0,
        )
        self.assertFalse(_is_slow_stream_provider_starved(compute_session, empty_tools, 1800.0)[0])
        self.assertIsNone(_provider_starved(compute_session, empty_tools, 1800.0, workspace_edited=False))

        # Even 2 mildly slow calls (100s each -> excess 80s) during compute-heavy timeout is NOT starved
        mild_session = types.SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            slow_call_count=2,
            excess_slow_wait_seconds=80.0,
            llm_wait_seconds=380.0,
        )
        self.assertFalse(_is_slow_stream_provider_starved(mild_session, empty_tools, 1800.0)[0])
        self.assertIsNone(_provider_starved(mild_session, empty_tools, 1800.0, workspace_edited=False))

        # 4) Cleanly finished episode is NEVER marked provider_starved even if calls were slow
        finished_slow = types.SimpleNamespace(
            status="finished",
            exit_code=0,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            slow_call_count=8,
            excess_slow_wait_seconds=800.0,
        )
        self.assertFalse(_is_slow_stream_provider_starved(finished_slow, empty_tools, 1800.0)[0])
        self.assertIsNone(_provider_starved(finished_slow, empty_tools, 1800.0, workspace_edited=False))

        # 5) Low-progress absolute clause: >= 300s excess with >= 4 slow calls and low progress on 45-min budget
        low_prog_session = types.SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            slow_call_count=4,
            excess_slow_wait_seconds=320.0,
        )
        self.assertTrue(_is_slow_stream_provider_starved(low_prog_session, progressed_tools, 2700.0)[0])
        passing_tools = types.SimpleNamespace(
            evaluations=1,
            submissions=[{"n": 1}],
            kept_start=None,
            final=lambda: {"n": 1},
            best_passing_eval=lambda: None,
        )
        # With a passing sub on 2700s budget, 320s < 0.25*2700=675s -> not starved
        self.assertFalse(_is_slow_stream_provider_starved(low_prog_session, passing_tools, 2700.0)[0])

    def test_run_episode_exports_provider_starved_and_gateway_telemetry_contract(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")

            def _run_with_scenario(
                *,
                slow_calls: int,
                excess_wait: float,
                edit_workspace: bool,
                session_status: str = "timeout",
                ttfb_excess: float = 0.0,
                stream_pause: float = 0.0,
                output_tokens: int = 0,
            ) -> dict[str, Any]:
                fake_gw = Gateway(key="sk-test", token="tok", log_path=tmp_path / "gw.jsonl")
                fake_gw.budget_hints_emitted = 2
                fake_gw.noop_hints_emitted = 1
                fake_gw.slow_call_count = slow_calls
                fake_gw.excess_slow_wait_seconds = excess_wait
                fake_gw.ttfb_excess_seconds = ttfb_excess
                fake_gw.stream_pause_seconds = stream_pause
                fake_gw.output_tokens = output_tokens
                fake_gw.llm_wait_seconds = excess_wait + slow_calls * 60.0

                def _fake_run_agent(*, root: Path, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                    on_start({"dsh": "0.0.1", "profile": "test"})
                    if edit_workspace:
                        (root / "work" / "submission" / "predictor.py").write_text(
                            "# edited workspace\nclass Predictor:\n    def fit(self, history, spec, future=None):\n"
                            "        pass\n    def forecast(self, history, spec, future=None):\n        return {}\n",
                            encoding="utf-8",
                        )
                    on_close()
                    return Session(
                        status=session_status,
                        exit_code=-9 if session_status == "timeout" else 0,
                        killed=session_status == "timeout",
                        seconds=1800.0,
                        tokens=50000,
                        metered_tokens=10000,
                        llm_calls=10,
                        answered_calls=10,
                        failed_calls=0,
                        refused_calls=0,
                        final_text="",
                        trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                        activity={},
                    )

                def _fake_starting_program(
                    _bench: Any, root: Path, _runtime: Any, _limits: Any, *, programs: Path, **_kw: Any
                ) -> dict[str, Any]:
                    start_dir = programs / "start"
                    start_dir.mkdir(parents=True, exist_ok=True)
                    start_dig = tools_mod.snapshot(root / "work" / "submission", start_dir)
                    return {
                        "digest": start_dig,
                        "healthy": True,
                        "program": str(start_dir),
                        "local": {"score": 0.0, "status": "ok"},
                        "report": {"stage": "calibration_uq", "score": 0.0, "status": "ok"},
                        "start": True,
                    }

                fake_scored_report = {
                    "stage": "test",
                    "judge_protocol": "causal_stream/2",
                    "status": "ok",
                    "origins": 10,
                    "score": 0.0,
                    "interval": [0.0, 0.0],
                    "coverage": 1.0,
                    "cells": {},
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                }

                with (
                    mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                    mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                    mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                    mock.patch.object(runner_mod, "starting_program", side_effect=_fake_starting_program),
                    mock.patch.object(
                        runner_mod, "export_visible", return_value={"rows": 100, "boundaries": {}}
                    ),
                    mock.patch.object(runner_mod, "task_brief", return_value="# TASK"),
                    mock.patch.object(runner_mod, "provision_start_backup", return_value=None),
                    mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                    mock.patch.object(runner_mod, "judge_steady", return_value=(dict(fake_scored_report), object())),
                    mock.patch.object(runner_mod, "reference_scores", return_value={}),
                    mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                    mock.patch.object(runner_mod, "file_digest", return_value="pred-digest"),
                    mock.patch.object(tools_mod.EpisodeTools, "evaluate_ratchet_snapshot", return_value=None),
                ):
                    (tmp_path / "scored.npz").write_bytes(b"npz")
                    return run_episode(EpisodeConfig(task="synthetic", minutes=30.0), ledger_path, bench=bench)

            # Case A: Zero-progress true provider-stall timeout -> infra_failed + provider_starved=True
            res_zero = _run_with_scenario(
                slow_calls=10, excess_wait=1200.0, ttfb_excess=600.0, stream_pause=300.0, edit_workspace=False
            )
            self.assertEqual(res_zero["status"], "infra_failed")
            self.assertTrue(res_zero["provider_starved"])
            self.assertTrue(res_zero["stats"]["provider_starved"])
            self.assertEqual(res_zero["slow_call_count"], 10)
            self.assertEqual(res_zero["stats"]["slow_call_count"], 10)
            self.assertEqual(res_zero["excess_slow_wait_seconds"], 1200.0)
            self.assertEqual(res_zero["stats"]["excess_slow_wait_seconds"], 1200.0)
            self.assertEqual(res_zero["budget_hints_emitted"], 2)
            self.assertEqual(res_zero["noop_hints_emitted"], 1)
            self.assertIn("slow-stream starvation", res_zero.get("stalled", ""))

            # Case B: Provider-stalled timeout WITH workspace edits -> preserves timeout + provider_starved=True
            res_edited = _run_with_scenario(
                slow_calls=8, excess_wait=720.0, ttfb_excess=300.0, stream_pause=200.0, edit_workspace=True
            )
            self.assertEqual(res_edited["status"], "timeout")
            self.assertTrue(res_edited["provider_starved"])
            self.assertTrue(res_edited["stats"]["provider_starved"])
            self.assertEqual(res_edited["slow_call_count"], 8)
            self.assertEqual(res_edited["stats"]["excess_slow_wait_seconds"], 720.0)
            self.assertEqual(res_edited["budget_hints_emitted"], 2)

            # Case B2 (V28): Healthy long thinking stream (high excess_slow_wait, 0 stall, >=12 tok/s) -> NOT starved!
            res_thinking = _run_with_scenario(
                slow_calls=8, excess_wait=720.0, ttfb_excess=0.0, stream_pause=0.0,
                output_tokens=45_000, edit_workspace=False,
            )
            self.assertEqual(res_thinking["status"], "timeout")
            self.assertFalse(res_thinking["provider_starved"])
            self.assertFalse(res_thinking["stats"]["provider_starved"])

            # Case C: Compute-heavy timeout with 0 slow calls -> timeout + provider_starved=False
            res_compute = _run_with_scenario(slow_calls=0, excess_wait=0.0, edit_workspace=True)
            self.assertEqual(res_compute["status"], "timeout")
            self.assertFalse(res_compute["provider_starved"])
            self.assertFalse(res_compute["stats"]["provider_starved"])
            self.assertEqual(res_compute["slow_call_count"], 0)
            self.assertEqual(res_compute["stats"]["excess_slow_wait_seconds"], 0.0)

            # Verify episode_finished ledger events carry the exact same contract
            with Ledger(ledger_path) as ledger:
                fin_zero = next(
                    e.body for e in ledger.events(res_zero["episode"]) if e.kind == "episode_finished"
                )
                self.assertTrue(fin_zero["provider_starved"])
                self.assertTrue(fin_zero["stats"]["provider_starved"])
                self.assertEqual(fin_zero["budget_hints_emitted"], 2)
                self.assertEqual(fin_zero["noop_hints_emitted"], 1)
                fin_edited = next(
                    e.body for e in ledger.events(res_edited["episode"]) if e.kind == "episode_finished"
                )
                self.assertEqual(fin_edited["status"], "timeout")
                self.assertTrue(fin_edited["provider_starved"])
                self.assertTrue(fin_edited["stats"]["provider_starved"])

    def test_gateway_telemetry_helper_accepts_gateway_or_session_fallback(self) -> None:
        sess = types.SimpleNamespace(
            budget_hints_emitted=3,
            noop_hints_emitted=2,
            slow_call_count=5,
            excess_slow_wait_seconds=410.26,
            llm_wait_seconds=710.26,
        )
        t = _gateway_telemetry(sess, None)
        self.assertEqual(t["budget_hints_emitted"], 3)
        self.assertEqual(t["noop_hints_emitted"], 2)
        self.assertEqual(t["slow_call_count"], 5)
        self.assertEqual(t["excess_slow_wait_seconds"], 410.3)
        self.assertEqual(t["llm_wait_seconds"], 710.3)
        self.assertGreaterEqual(SLOW_CALL_THRESHOLD_SECONDS, SLOW_TTFB_THRESHOLD_SECONDS)


class TestV24Task2EpisodeToolsFinalProbePreference(unittest.TestCase):
    """Task 2 [P1]: `EpisodeTools.final()` must prefer probe-compliant submissions."""

    def test_run3_gen0_ep_e668be22741f_prefers_probe_repaired_sub7(self) -> None:
        """Exact Run #3 Gen 0 B2_OOD_A replay: sub#7 (wf=0.1619, 100%) beats sub#3 (wf=0.1640, 57.1%)."""
        s3 = _make_sub(3, 0.1640, 0.1640, sel_pr=0.5714, probes_pr=0.5714)
        s7 = _make_sub(7, 0.1619, 0.1619, sel_pr=1.0000, probes_pr=1.0000)

        for min_pr in (0.70, 0.50, None):
            with self.subTest(min_probe_pass_rate=min_pr), tempfile.TemporaryDirectory() as tmp:
                tools = _make_tools(
                    Path(tmp),
                    selection_policy=WALK_FORWARD_SELECTION,
                    require_probes=True,
                    min_probe_pass_rate=min_pr,
                )
                tools.submissions.extend([s3, s7])
                winner = tools.final()
                self.assertIs(winner, s7, f"expected sub#7 to beat sub#3 for min_probe_pass_rate={min_pr}")

    def test_probe_repair_skill_tol_ceiling_when_min_floor_below_calibrated(self) -> None:
        """Under seed 0.50 floor, calibrated probe repair wins within PROBE_REPAIR_SKILL_TOL (0.015) only."""
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(
                Path(tmp),
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.50,
            )
            s_uncal = _make_sub(3, 0.1640, 0.1640, sel_pr=0.5714, probes_pr=0.5714)
            # 0.1640 - 0.1500 = 0.0140 <= 0.015 -> calibrated (>= 0.70) wins
            s_within = _make_sub(
                6,
                0.1500,
                0.1500,
                sel_pr=PROBE_COMPLIANCE_PREFERENCE_FLOOR,
                probes_pr=PROBE_COMPLIANCE_PREFERENCE_FLOOR,
            )
            tools.submissions[:] = [s_uncal, s_within]
            self.assertIs(tools.final(), s_within)

            # 0.1640 - 0.1450 = 0.0190 > 0.015 -> do not sacrifice beyond PROBE_REPAIR_SKILL_TOL
            s_too_low = _make_sub(
                7,
                0.1640 - PROBE_REPAIR_SKILL_TOL - 0.004,
                0.1640 - PROBE_REPAIR_SKILL_TOL - 0.004,
                sel_pr=1.0,
                probes_pr=1.0,
            )
            tools.submissions[:] = [s_uncal, s_too_low]
            self.assertIs(tools.final(), s_uncal)

    def test_min_probe_pass_rate_partition_excludes_errors_and_keeps_compliant_tiebreak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(
                Path(tmp),
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            s_err = _make_sub(1, 0.2500, 0.2500, probe_error="probe timeout")
            s_low = _make_sub(2, 0.2400, 0.2400, sel_pr=0.5714, probes_pr=0.5714)
            s_ok1 = _make_sub(3, 0.1900, 0.1900, sel_pr=0.8571, probes_pr=0.8571)
            s_ok2 = _make_sub(4, 0.1900, 0.1900, sel_pr=1.0000, probes_pr=1.0000)
            s_ok3 = _make_sub(5, 0.1900, 0.1900, sel_pr=1.0000, probes_pr=1.0000)
            tools.submissions.extend([s_err, s_low, s_ok1, s_ok2, s_ok3])
            # Prefers compliant over error/non-compliant, breaks tie by probe_pass_rate (1.0 > 0.8571),
            # then deterministically by earliest -n (sub#4 before sub#5).
            self.assertIs(tools.final(), s_ok2)

            # When both are already compliant (>= 0.70), genuine higher score wins cleanly.
            s_better = _make_sub(6, 0.1950, 0.1950, sel_pr=0.7143, probes_pr=0.7143)
            tools.submissions.append(s_better)
            self.assertIs(tools.final(), s_better)

    def test_require_probes_false_single_window_and_keep_start_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s3 = _make_sub(3, 0.1640, 0.1640, sel_pr=0.5714, probes_pr=0.5714)
            s7 = _make_sub(7, 0.1619, 0.1619, sel_pr=1.0000, probes_pr=1.0000)

            # require_probes=False retains pure score ranking
            tools_off = _make_tools(root, selection_policy=WALK_FORWARD_SELECTION, require_probes=False)
            tools_off.submissions.extend([s3, s7])
            self.assertIs(tools_off.final(), s3)

            # BEST_LOCAL_SELECTION with require_probes=True prefers calibrated probe repair within tolerance
            tools_best = _make_tools(
                root,
                selection_policy=BEST_LOCAL_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.50,
            )
            tools_best.submissions.extend([s3, s7])
            self.assertIs(tools_best.final(), s7)

            # SINGLE_WINDOW_SELECTION preserves latest-passing semantics
            tools_sw = _make_tools(root, selection_policy=SINGLE_WINDOW_SELECTION, require_probes=True)
            tools_sw.submissions.extend([s7, s3])
            self.assertIs(tools_sw.final(), s3)

            # No passing submissions -> final() is None and keep_start works cleanly
            tools_keep = _make_tools(
                root,
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
                start={"healthy": True, "local": {"score": 0.25}},
            )
            tools_keep.submissions.append(_make_sub(1, 0.20, 0.20, sel_pr=1.0, passed=False))
            self.assertIsNone(tools_keep.final())
            keep_res = tools_keep.keep_start("validated strong start cannot be beaten locally")
            self.assertTrue(keep_res["kept_start"])

    def test_submit_verdict_and_best_passing_eval_reflect_probe_repair_win(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(
                root,
                start={"healthy": True, "local": {"score": 0.0}},
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.50,
            )
            fake_sum_3 = {
                "status": "ok", "score": 0.1640, "interval": [0.1, 0.2], "coverage": 1.0,
                "cells": {}, "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr_tail": "",
            }
            fake_sum_7 = {**fake_sum_3, "score": 0.1619}
            sel_3 = {
                "policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed",
                "walk_forward_score": 0.1640, "candidate_score": 0.1640, "probe_pass_rate": 0.5714,
            }
            sel_7 = {
                "policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed",
                "walk_forward_score": 0.1619, "candidate_score": 0.1619, "probe_pass_rate": 1.0,
            }
            with (
                mock.patch.object(
                    tools,
                    "_run_local",
                    side_effect=[
                        (3, "dig3", root / "work" / "submission", fake_sum_3, True, dict(sel_3)),
                        (7, "dig7", root / "work" / "submission", fake_sum_7, True, dict(sel_7)),
                    ],
                ),
                mock.patch.object(tools, "_run_local_probes", return_value=None),
                mock.patch.object(tools, "_audit_submission", return_value=([], None)),
            ):
                r3 = tools.submit("sub#3 4/7 probes")
                r7 = tools.submit("sub#7 7/7 probes fixed")
            self.assertTrue(r3["replaces_start"])
            self.assertTrue(r7["replaces_start"])
            self.assertEqual(tools.final()["n"], 7)  # type: ignore[index]
            self.assertIn("现在评分用这次提交", r7["verdict"])

            # Auto-ratchet evaluate_local also upgrades from probe-failing eval#3 to probe-passing eval#7
            tools_eval = _make_tools(
                root,
                start={"healthy": True, "local": {"score": 0.0}},
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.50,
            )
            with (
                mock.patch.object(
                    tools_eval,
                    "_run_local_with_eval",
                    side_effect=[
                        (3, "dig3", root / "work" / "submission", fake_sum_3, True, dict(sel_3), None),
                        (7, "dig7", root / "work" / "submission", fake_sum_7, True, dict(sel_7), None),
                    ],
                ),
                mock.patch.object(
                    tools_eval,
                    "_run_local_probes",
                    side_effect=[
                        {"status": "failed", "evaluated": 7, "passed": 4, "pass_rate": 0.5714, "all_passed": False},
                        {"status": "passed", "evaluated": 7, "passed": 7, "pass_rate": 1.0, "all_passed": True},
                    ],
                ),
                mock.patch.object(tools_eval, "_apply_local_probe_guard", side_effect=lambda s, _p, **_k: (s, None)),
                mock.patch.object(tools_eval, "_audit_submission", return_value=([], None)),
            ):
                tools_eval.evaluate_local()
                tools_eval.evaluate_local()
            best_ev = tools_eval.best_passing_eval()
            self.assertIsNotNone(best_ev)
            self.assertEqual(best_ev["n"], 7)  # type: ignore[index]


class TestV24Task3ModeBAcquiredModelsDiscoveryAndCompanionWarning(unittest.TestCase):
    """Task 3 [P2]: `acquired_models_root()` discovery in catalog/worker_main & companion warning in acquire."""

    def test_catalog_discovers_acquired_models_root_for_timesfm25_and_ignores_empty_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            hf_hub = root / "empty_hf_hub"
            hf_hub.mkdir(parents=True)

            # 1) Empty or metadata-only dir must NOT count as cached weights
            tf_dir = acq_root / "google__timesfm-2.5-200m-pytorch"
            tf_dir.mkdir(parents=True)
            (tf_dir / ".ecogym_download_meta.json").write_text(
                '{"repo_id": "google/timesfm-2.5-200m-pytorch"}', encoding="utf-8"
            )
            (tf_dir / "README.md").write_text("docs only", encoding="utf-8")
            self.assertFalse(catalog_mod._has_acquired_model_weights(acq_root, "google/timesfm-2.5-200m-pytorch"))

            # Execute real _PROBE_SNIPPET via sys.executable to test subprocess probe path directly!
            repos = ["google/timesfm-2.5-200m-pytorch", "amazon/chronos-2"]
            env = {
                **os.environ,
                "HF_HUB_CACHE": str(hf_hub),
                "HF_HOME": str(root / "hf_home"),
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root),
            }
            p_empty = subprocess.run(
                [sys.executable, "-c", catalog_mod._PROBE_SNIPPET, json.dumps(repos), str(acq_root)],
                capture_output=True,
                text=True,
                env=env,
                timeout=20,
                check=True,
            )
            parsed_empty = json.loads(p_empty.stdout.strip().splitlines()[-1])
            self.assertFalse(parsed_empty["cached_repos"]["google/timesfm-2.5-200m-pytorch"])
            self.assertFalse(parsed_empty["cached_repos"]["amazon/chronos-2"])

            # 2) Write real weight + config files (Run #4 scenario: 882MB downloaded to acquired_models/)
            (tf_dir / "config.json").write_text('{"model_type": "timesfm"}', encoding="utf-8")
            (tf_dir / "model.safetensors").write_bytes(b"fake-safetensors-payload")
            # Also test revision-tagged snapshot discovery for chronos-2
            ch_rev_dir = acq_root / "amazon__chronos-2@v2"
            ch_rev_dir.mkdir(parents=True)
            (ch_rev_dir / "model.safetensors").write_bytes(b"fake-chronos-weights")

            p_ready = subprocess.run(
                [sys.executable, "-c", catalog_mod._PROBE_SNIPPET, json.dumps(repos), str(acq_root)],
                capture_output=True,
                text=True,
                env=env,
                timeout=20,
                check=True,
            )
            parsed_ready = json.loads(p_ready.stdout.strip().splitlines()[-1])
            self.assertTrue(parsed_ready["cached_repos"]["google/timesfm-2.5-200m-pytorch"])
            self.assertTrue(parsed_ready["cached_repos"]["amazon/chronos-2"])

            # 3) Full probe_capabilities() reports timesfm25 status="ready", weights_cached=True!
            fake_py = root / "model_python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(0o755)
            probe_out = json.dumps({
                "present": {"numpy": True, "torch": True, "timesfm": True, "chronos": True},
                "hardware": {
                    "cuda_available": True, "cuda_device_name": "NVIDIA L4", "vram_gb": 24.0,
                    "cuda_sm_major": 8, "cuda_sm_minor": 9,
                    "mps_available": False, "cpu_count": 4, "torch_version": "2.6.0",
                    "chronos_version": "2.2.2",
                },
                "cached_repos": {"google/timesfm-2.5-200m-pytorch": False, "amazon/chronos-2": False},
                "has_hf_token": False,
            })
            fake_proc = mock.MagicMock(returncode=0, stdout=probe_out, stderr="")
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                mock.patch.object(catalog_mod.subprocess, "run", return_value=fake_proc),
            ):
                catalog_mod.invalidate_capability_cache()
                caps = catalog_mod.probe_capabilities(device="auto", refresh=True)
            self.assertEqual(caps["models"]["timesfm25"]["status"], "ready")
            self.assertTrue(caps["models"]["timesfm25"]["weights_cached"])
            self.assertIn("timesfm25", caps["ready_models"])
            self.assertEqual(caps["models"]["chronos2_univar"]["status"], "ready")
            self.assertTrue(caps["models"]["chronos2_univar"]["weights_cached"])

    def test_worker_main_resolves_acquired_models_root_first_for_timesfm_chronos_tirex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            tf_dir = acq_root / "google__timesfm-2.5-200m-pytorch"
            tf_dir.mkdir(parents=True)
            (tf_dir / "model.safetensors").write_bytes(b"weights")
            ch_dir = acq_root / "amazon__chronos-2"
            ch_dir.mkdir(parents=True)
            (ch_dir / "config.json").write_text("{}", encoding="utf-8")
            (ch_dir / "model.safetensors").write_bytes(b"chronos-weights")
            tx_dir = acq_root / "NX-AI__TiRex-2"
            tx_dir.mkdir(parents=True)
            (tx_dir / "model.ckpt").write_bytes(b"ckpt")

            # Escaping symlink must be rejected and fall back to repo_id
            outside = root / "outside_model"
            outside.mkdir()
            (outside / "model.safetensors").write_bytes(b"evil")
            (acq_root / "ibm-granite__granite-timeseries-ttm-r2").symlink_to(outside)

            with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}, clear=False):
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("google/timesfm-2.5-200m-pytorch"),
                    str(tf_dir.resolve()),
                )
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("amazon/chronos-2"),
                    str(ch_dir.resolve()),
                )
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("NX-AI/TiRex-2"),
                    str(tx_dir.resolve()),
                )
                # Symlink escape falls back to repo_id
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("ibm-granite/granite-timeseries-ttm-r2"),
                    "ibm-granite/granite-timeseries-ttm-r2",
                )
                # Absent repo falls back to repo_id
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("amazon/chronos-3-small"),
                    "amazon/chronos-3-small",
                )

                # Verify _load_timesfm, _load_chronos, and _load_tirex2 pass resolved local snapshot paths
                seen_tf: list[str] = []
                seen_ch: list[str] = []
                seen_tx: list[str] = []

                class _FakeTimesFM:
                    @classmethod
                    def from_pretrained(cls, src: str, **_kw: Any) -> _FakeTimesFM:
                        seen_tf.append(src)
                        return cls()

                    def compile(self, _cfg: Any) -> None:
                        return None

                class _FakeForecastConfig:
                    def __init__(self, **_kw: Any) -> None:
                        pass

                class _FakeChronosPipe:
                    @classmethod
                    def from_pretrained(cls, src: str, **_kw: Any) -> _FakeChronosPipe:
                        seen_ch.append(src)
                        return cls()

                fake_torch = types.SimpleNamespace(
                    bfloat16="bf16",
                    float32="f32",
                    cuda=types.SimpleNamespace(is_bf16_supported=lambda: False, is_available=lambda: False),
                    set_float32_matmul_precision=lambda _m: None,
                )
                fake_timesfm = types.SimpleNamespace(
                    TimesFM_2p5_200M_torch=_FakeTimesFM,
                    ForecastConfig=_FakeForecastConfig,
                )
                fake_chronos = types.SimpleNamespace(BaseChronosPipeline=_FakeChronosPipe)
                fake_tirex2 = types.SimpleNamespace(
                    TimeseriesType=object(),
                    load_model=lambda src, device="cpu": seen_tx.append(src) or ("model", device),
                )

                old_cache = dict(worker_main_mod._MODEL_CACHE)
                old_fb = dict(worker_main_mod._MODEL_HF_FALLBACK_INFO)
                worker_main_mod._MODEL_CACHE.clear()
                worker_main_mod._MODEL_HF_FALLBACK_INFO.clear()
                try:
                    with mock.patch.dict(
                        sys.modules,
                        {
                            "torch": fake_torch,
                            "timesfm": fake_timesfm,
                            "chronos": fake_chronos,
                            "tirex2": fake_tirex2,
                        },
                    ):
                        worker_main_mod._load_timesfm("cpu")
                        worker_main_mod._load_chronos("amazon/chronos-2", "cpu")
                        worker_main_mod._load_chronos("amazon/chronos-3-small", "cpu")
                        worker_main_mod._load_tirex2("cpu")
                finally:
                    worker_main_mod._MODEL_CACHE.clear()
                    worker_main_mod._MODEL_CACHE.update(old_cache)
                    worker_main_mod._MODEL_HF_FALLBACK_INFO.clear()
                    worker_main_mod._MODEL_HF_FALLBACK_INFO.update(old_fb)

                self.assertEqual(seen_tf, [str(tf_dir.resolve())])
                self.assertEqual(seen_ch, [str(ch_dir.resolve()), "amazon/chronos-3-small"])
                self.assertEqual(seen_tx, [str(tx_dir.resolve())])

    def test_acquire_download_model_weights_emits_nonblocking_companion_warning(self) -> None:
        # Protected core packages must remain intact (ABI safety invariant)
        self.assertIn("scikit-learn", acquire_mod._CORE_PROTECTED_PACKAGES)
        self.assertIn("torch", acquire_mod._CORE_PROTECTED_PACKAGES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"

            def _fake_info(_repo: str, **_kw: Any) -> dict[str, Any]:
                return {"sha": "abc12345", "estimated_bytes": 1024, "files_count": 2}

            def _fake_snapshot(_repo: str, *, local_dir: Path, **_kw: Any) -> tuple[bool, str]:
                (local_dir / "config.json").write_text('{"model": "ttm"}', encoding="utf-8")
                (local_dir / "model.safetensors").write_bytes(b"weights-bytes")
                return True, ""

            with (
                mock.patch.object(acquire_mod, "_fetch_hf_model_info", side_effect=_fake_info),
                mock.patch.object(acquire_mod, "_download_hf_snapshot", side_effect=_fake_snapshot),
            ):
                # 1) Missing companion package (tsfm_public for granite-timeseries-ttm) -> ok=True + clear warning!
                res_ttm = acquire_mod.download_model_weights(
                    "ibm-granite/granite-timeseries-ttm-r2",
                    model_python=sys.executable,
                    root=acq_root,
                    reason="test ttm",
                )
                self.assertTrue(res_ttm["ok"], res_ttm)
                self.assertFalse(res_ttm["cached"])
                self.assertIn("warning", res_ttm)
                self.assertIn("tsfm_public", res_ttm["warning"])
                self.assertIn("granite-tsfm", res_ttm["warning"])

                # Cached re-download still surfaces the non-blocking warning while companion remains absent
                res_ttm_cached = acquire_mod.download_model_weights(
                    "ibm-granite/granite-timeseries-ttm-r2",
                    model_python=sys.executable,
                    root=acq_root,
                    reason="test ttm cached",
                )
                self.assertTrue(res_ttm_cached["ok"])
                self.assertTrue(res_ttm_cached["cached"])
                self.assertIn("warning", res_ttm_cached)
                self.assertIn("tsfm_public", res_ttm_cached["warning"])

                # 2) Unknown repo prefix -> no spurious warning
                res_unknown = acquire_mod.download_model_weights(
                    "acme/custom-open-weights",
                    model_python=sys.executable,
                    root=acq_root,
                )
                self.assertTrue(res_unknown["ok"])
                self.assertNotIn("warning", res_unknown)

                # 3) When companion framework IS importable -> no warning
                fake_ok_proc = subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=json.dumps({"importable": True}) + "\n",
                    stderr="",
                )
                with mock.patch.object(
                    acquire_mod, "_run_subprocess_bounded", return_value=(fake_ok_proc, False, False)
                ):
                    res_tf_ok = acquire_mod.download_model_weights(
                        "google/timesfm-2.5-200m-pytorch",
                        model_python=sys.executable,
                        root=acq_root,
                    )
                self.assertTrue(res_tf_ok["ok"])
                self.assertNotIn("warning", res_tf_ok)


if __name__ == "__main__":
    unittest.main()
