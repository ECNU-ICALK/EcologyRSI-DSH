"""V39 regression tests for P0-1, P0-2, P0-3, P0-4, and P1-3 root-cause fixes."""

from __future__ import annotations

import http.server
import json
import tempfile
import textwrap
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.domains import load_domains
from ecogym.episodes import gateway as gw_mod
from ecogym.episodes import module_runner as mr_mod
from ecogym.episodes import outcome as outcome_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.agent import SESSION_TELEMETRY_KEYS, Session, session_telemetry_dict
from ecogym.episodes.gateway import (
    CALL_TIMEOUT,
    LOCAL_QUEUE_MAX_WAIT,
    STREAM_TIMEOUT,
    UPSTREAM_AIMD_LOW_FLOOR_CLEAN_WINDOW,
    UPSTREAM_AIMD_MIN_CONCURRENCY,
    UPSTREAM_RATE_LIMIT_MIN_INFLIGHT,
    AimdConcurrencyController,
    Gateway,
    _effective_queue_wait_timeout,
    _limiter_for,
    _UpstreamLimiter,
    effective_dispatch_concurrency,
)
from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits
from ecogym.episodes.module_runner import run_schema_renaming_invariance_probe
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.probes import summarize_probe_compliance_margins
from ecogym.evolution.antipatch import analyze_patch_smells
from ecogym.evolution.evolver import (
    EvolverTools,
    _aggregate_probe_summaries,
    _evaluate_calibration_pre_collapse,
    _format_borderline_probe_warning,
    brief,
)
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_WIN,
    VERDICT_TRADE_OFF_SPECIALIST,
    _extract_template_attribution_tradeoff_context,
    build_attribution_records,
)
from ecogym.evolution.loop import (
    REUSE_TASK_MAX_SPREAD,
    Evolution,
    EvolveConfig,
    Snapshot,
    _extract_draft_score_provenance,
    _is_fast_track_eligible_candidate,
    _task_entries_unstable_for_reuse,
)
from ecogym.harness import Harness, seed
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import check_task, task_specs
from ecogym.task.suite import SuiteGates, SuiteSpec

from .helpers import synthetic_bench, synthetic_task

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None
requires_sandbox = unittest.skipUnless(HAVE_SANDBOX, "agent runtime or sandbox backend not available")


def _make_stage_eval(stage, score_val: float, *, seed_num: int = 0, name: str = "m") -> Evaluation:
    rng = np.random.default_rng(seed_num)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    raw_target = max(0.05, 1.0 - float(score_val))
    jitter = rng.normal(0.0, 0.002, size=stage.size)
    mult = np.clip(raw_target + jitter, 0.05, 2.0)
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - score_val) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome(name, {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


def _make_harness(path: Path, *, name: str = "h", code: str = "V = 1\n") -> Harness:
    tpl = path / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    (path / "memory").mkdir(parents=True, exist_ok=True)
    (tpl / "predictor.py").write_text(
        f"# {name}\n{code}\nclass Predictor:\n"
        "    def __init__(self, spec): self.spec = spec\n"
        "    def fit(self, history, future=None): pass\n"
        "    def forecast(self, history, future=None): return {}\n",
        encoding="utf-8",
    )
    (path / "instructions.md").write_text("Follow protocol.\n", encoding="utf-8")
    (path / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
    (path / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name} summary"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(path)


class TestV39P01PreCollapseAndDraftProvenance(unittest.TestCase):
    def test_eight_task_single_volatile_pre_task_emits_advisory_not_hard_block(self) -> None:
        """Live V38 GH2 replay: 7/8 tasks improved on pre (pre_mean=+0.083, uq=+0.187),
        only 1 volatile task had pre=-0.064, uq=+0.223 -> must NOT hard-block."""

        inc_pre = {f"t{i}": {"status": "ok", "score": 0.0, "origins": 24} for i in range(8)}
        inc_uq = {f"t{i}": {"status": "ok", "score": 0.0, "origins": 24} for i in range(8)}
        cand_pre = {
            "t0": {"status": "ok", "score": -0.064, "origins": 24},
            **{f"t{i}": {"status": "ok", "score": 0.104, "origins": 24} for i in range(1, 8)},
        }
        cand_uq = {
            "t0": {"status": "ok", "score": 0.223, "origins": 24},
            **{f"t{i}": {"status": "ok", "score": 0.182, "origins": 24} for i in range(1, 8)},
        }
        res = _evaluate_calibration_pre_collapse(cand_pre, inc_pre, cand_uq, inc_uq)
        self.assertTrue(res["checked"])
        self.assertFalse(res["collapsed"])
        self.assertIsNone(res["problem"])
        self.assertIsNotNone(res["advisory_warning"])
        self.assertEqual(len(res["divergent_tasks"]), 1)
        self.assertEqual(res["divergent_tasks"][0]["task"], "t0")
        self.assertGreater(res["pre_mean"], 0.08)

    def test_suite_wide_and_majority_severe_pre_collapse_hard_blocks(self) -> None:
        inc_pre = {f"t{i}": {"status": "ok", "score": 0.0, "origins": 24} for i in range(8)}
        inc_uq = {f"t{i}": {"status": "ok", "score": 0.0, "origins": 24} for i in range(8)}
        # 1) 4/8 severe collapse (< -0.08) even if the other 4 are strongly positive -> majority hard-block!
        cand_pre_maj = {
            **{f"t{i}": {"status": "ok", "score": -0.10, "origins": 24} for i in range(4)},
            **{f"t{i}": {"status": "ok", "score": 0.20, "origins": 24} for i in range(4, 8)},
        }
        cand_uq_maj = {f"t{i}": {"status": "ok", "score": 0.20, "origins": 24} for i in range(8)}
        res_maj = _evaluate_calibration_pre_collapse(cand_pre_maj, inc_pre, cand_uq_maj, inc_uq)
        self.assertTrue(res_maj["collapsed"])
        self.assertTrue(res_maj["majority_severe_collapsed"])
        self.assertIsNotNone(res_maj["problem"])

        # 2) Single-task suite-wide collapse (-0.0893) still hard-blocks
        res_1 = _evaluate_calibration_pre_collapse(
            {"t0": {"status": "ok", "score": -0.0893, "origins": 24}},
            {"t0": {"status": "ok", "score": 0.0, "origins": 24}},
            {"t0": {"status": "ok", "score": 0.215, "origins": 24}},
            {"t0": {"status": "ok", "score": 0.0, "origins": 24}},
        )
        self.assertTrue(res_1["collapsed"])
        self.assertTrue(res_1["overall_collapsed"])

    def test_bootstrap_draft_without_outer_score_does_not_leak_local_uq_as_outer(self) -> None:
        prov = _extract_draft_score_provenance(
            {
                "source": "bootstrap",
                "smoke": {"score": 0.245},
                "det_score": None,
                "local_score": 0.245,
            }
        )
        self.assertIsNone(prov["outer_score"])
        self.assertAlmostEqual(prov["local_smoke_score"], 0.245, places=4)
        self.assertEqual(prov["score_source"], "calibration_uq")

        # Outer-only bootstrap record MUST NOT contaminate local_smoke_score from legacy local_score
        prov_outer = _extract_draft_score_provenance(
            {
                "source": "bootstrap",
                "det_score": 0.191,
                "local_score": 0.191,
            }
        )
        self.assertAlmostEqual(prov_outer["outer_score"], 0.191, places=4)
        self.assertIsNone(prov_outer["local_smoke_score"])
        self.assertEqual(prov_outer["score_source"], "model_selection")


class TestV39P02GatewayAimdAndCleanExitKeepStart(unittest.TestCase):
    def test_timeout_ordering_aimd_floor_and_age_preserving_queue(self) -> None:
        self.assertEqual(UPSTREAM_RATE_LIMIT_MIN_INFLIGHT, 1)
        self.assertGreaterEqual(UPSTREAM_AIMD_MIN_CONCURRENCY, 2)
        self.assertLess(STREAM_TIMEOUT, LOCAL_QUEUE_MAX_WAIT)
        self.assertLess(LOCAL_QUEUE_MAX_WAIT, CALL_TIMEOUT)

        # Runtime queue wait timeout helper honors LOCAL_QUEUE_MAX_WAIT (210s) > STREAM_TIMEOUT (180s)
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "gw.jsonl")
            try:
                eff_q = _effective_queue_wait_timeout(gw)
                self.assertEqual(eff_q, LOCAL_QUEUE_MAX_WAIT)
                self.assertGreater(eff_q, gw.stream_timeout)
                self.assertLess(eff_q, gw.call_timeout)
            finally:
                gw.close()

        # Process limiter uses AIMD floor >= 2 with zero dual-stacked 429 halving (clean up global table)
        test_key = ("https", "v39-aimd-test.invalid", 443, "")
        try:
            lim = _limiter_for(test_key)
            self.assertGreaterEqual(lim.aimd_controller.min_concurrency, 2)
            self.assertEqual(lim.aimd_controller.low_floor_clean_window, UPSTREAM_AIMD_LOW_FLOOR_CLEAN_WINDOW)
        finally:
            with gw_mod._LIMITERS_LOCK:
                gw_mod._UPSTREAM_LIMITERS.pop(test_key, None)

        # Simulate sustained 429 burst on isolated limiter with floor=2 (always advance fake clock & bound max_wait)
        now = [100.0]
        ul = _UpstreamLimiter(
            max_inflight=8,
            min_inflight=4,
            rate_limit_min_inflight=2,
            backoff_cooldown=0.0,
            recover_cooldown=0.0,
            rate_limit_cooldown=0.0,
            clock_fn=lambda: now[0],
        )
        for _ in range(12):
            now[0] = max(now[0] + 1.0, ul.next_dispatch_at + 0.01)
            self.assertTrue(ul.acquire(lambda: False, max_wait=1.0))
            now[0] += 1.0
            ul.release(ok=False, status_code=429, rate_limited=True, now=now[0])
        self.assertEqual(ul.effective_limit, ul.aimd_controller.effective_concurrency)
        self.assertGreaterEqual(ul.effective_limit, 2)
        # While still before next_dispatch_at, bounded max_wait=0.0 returns "timeout" cleanly without hanging
        self.assertEqual(ul.acquire_status(lambda: False, max_wait=0.0), "timeout")

        # Fast low-floor recovery (<4 -> only 3 clean 2xx needed instead of 10)
        self.assertEqual(ul.effective_limit, 2)
        for _ in range(UPSTREAM_AIMD_LOW_FLOOR_CLEAN_WINDOW):
            now[0] += 15.0
            ul.aimd_controller.record_outcome(status_code=200, ok=True, now=now[0])
        self.assertEqual(ul.effective_limit, 3)

        # Direct AimdConcurrencyController without low_floor_clean_window keeps legacy behavior
        ctrl_legacy = AimdConcurrencyController(
            max_concurrency=8,
            min_concurrency=1,
            clean_window_for_increase=10,
            increase_cooldown=0.0,
            decrease_cooldown=0.0,
        )
        for _ in range(10):
            ctrl_legacy.record_outcome(status_code=429, rate_limited=True, now=1.0)
        self.assertEqual(ctrl_legacy.effective_concurrency, 1)
        for _ in range(3):
            ctrl_legacy.record_outcome(status_code=200, ok=True, now=2.0)
        self.assertEqual(ctrl_legacy.effective_concurrency, 1)

        # Age-preserving queue ordering: older priority_ts jumps ahead of newer waiter
        ul2 = _UpstreamLimiter(max_inflight=2, min_inflight=2, clock_fn=lambda: 500.0)
        t_new = gw_mod._WaitTicket(500.0)
        t_old = gw_mod._WaitTicket(410.0)
        t_mid = gw_mod._WaitTicket(450.0)
        with ul2._lock:
            ul2._enqueue_ticket_locked(t_new)
            ul2._enqueue_ticket_locked(t_old)
            ul2._enqueue_ticket_locked(t_mid)
            order = [t.priority_ts for t in ul2._waiters]
        self.assertEqual(order, [410.0, 450.0, 500.0])

        # Dispatch concurrency throttles when effective_limit < max_inflight (even if rate_429 <= 0.10)
        self.assertGreaterEqual(effective_dispatch_concurrency(12), 2)
        burst_key = ("https", "v39-dispatch-test.invalid", 443, "")
        try:
            blim = _UpstreamLimiter(max_inflight=16, min_inflight=4, rate_limit_min_inflight=2)
            blim.aimd_controller._current = 3
            with gw_mod._LIMITERS_LOCK:
                gw_mod._UPSTREAM_LIMITERS[burst_key] = blim
            self.assertEqual(effective_dispatch_concurrency(12), 4)
        finally:
            with gw_mod._LIMITERS_LOCK:
                gw_mod._UPSTREAM_LIMITERS.pop(burst_key, None)

        # _effective_queue_wait_timeout scales gracefully on tiny upstream_timeout
        with tempfile.TemporaryDirectory() as tmp:
            gw_small = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "gw_small.jsonl",
                upstream_timeout=2.0,
                stream_timeout=2.0,
            )
            try:
                self.assertAlmostEqual(_effective_queue_wait_timeout(gw_small), 2.4, places=3)
            finally:
                gw_small.close()

    def test_live_gateway_http_concurrent_retry_priority_jumps_ahead_of_newer_waiter(self) -> None:
        """Multi-threaded live HTTP test: older request hits queue_wait_timeout (recording _retry_queue_since),
        retries while a newer waiter is queued, and acquires the single upstream slot BEFORE the newer waiter."""

        holder_entered = threading.Event()
        release_holder = threading.Event()
        served_order: list[str] = []
        order_lock = threading.Lock()

        class _FakeUpstreamHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                tag = str(payload.get("tag") or "")
                with order_lock:
                    served_order.append(tag)
                if tag == "holder":
                    holder_entered.set()
                    release_holder.wait(timeout=5.0)
                body = json.dumps({
                    "id": f"resp-{tag}",
                    "choices": [{"message": {"role": "assistant", "content": tag}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstreamHandler)
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()

        single_slot = _UpstreamLimiter(max_inflight=1, min_inflight=1, rate_limit_min_inflight=1)
        with tempfile.TemporaryDirectory() as tmp:
            gw_old = Gateway(
                key="k",
                token="tok-old",
                log_path=Path(tmp) / "old.jsonl",
                upstream=f"http://127.0.0.1:{up_port}",
            )
            gw_new = Gateway(
                key="k",
                token="tok-new",
                log_path=Path(tmp) / "new.jsonl",
                upstream=f"http://127.0.0.1:{up_port}",
            )
            gw_old.queue_wait_timeout = 0.25
            gw_new.queue_wait_timeout = 5.0
            gw_old.start()
            gw_new.start()
            try:
                with patch.object(gw_mod, "_limiter_for", return_value=single_slot):
                    def _post(gw: Gateway, tag: str) -> tuple[int, str]:
                        req = urllib.request.Request(
                            f"{gw.base_url}/v1/chat/completions",
                            data=json.dumps({
                                "model": "demo",
                                "tag": tag,
                                "messages": [{"role": "user", "content": tag}],
                            }).encode("utf-8"),
                            headers={
                                "Authorization": f"Bearer {gw.token}",
                                "Content-Type": "application/json",
                            },
                            method="POST",
                        )
                        try:
                            with urllib.request.urlopen(req, timeout=8.0) as resp:
                                return resp.status, resp.read().decode("utf-8")
                        except urllib.error.HTTPError as err:
                            return err.code, err.read().decode("utf-8", errors="replace")

                    # 1. Occupy the single upstream slot with 'holder'
                    t_hold = threading.Thread(target=lambda: _post(gw_new, "holder"), daemon=True)
                    t_hold.start()
                    self.assertTrue(holder_entered.wait(timeout=3.0))

                    # 2. Older gateway queues and hits queue_wait_timeout -> 429 & records _retry_queue_since
                    st_429, body_429 = _post(gw_old, "old_req")
                    self.assertEqual(st_429, 429, body_429)
                    self.assertIsNotNone(gw_old._retry_queue_since)

                    # 3. Newer gateway queues first behind the occupied slot
                    new_res: list[tuple[int, str]] = []
                    t_new = threading.Thread(target=lambda: new_res.append(_post(gw_new, "new_req")), daemon=True)
                    t_new.start()
                    deadline_q = clock.now() + 2.0
                    while clock.now() < deadline_q:
                        with single_slot._lock:
                            if len(single_slot._waiters) >= 1:
                                break
                        threading.Event().wait(0.01)

                    # 4. Older gateway retries with longer queue wait -> must jump ahead of new_req!
                    gw_old.queue_wait_timeout = 5.0
                    old_res: list[tuple[int, str]] = []
                    t_old = threading.Thread(target=lambda: old_res.append(_post(gw_old, "old_retry")), daemon=True)
                    t_old.start()
                    deadline_q2 = clock.now() + 2.0
                    while clock.now() < deadline_q2:
                        with single_slot._lock:
                            if len(single_slot._waiters) >= 2:
                                break
                        threading.Event().wait(0.01)

                    # 5. Release holder -> old_retry MUST be served strictly before new_req!
                    release_holder.set()
                    t_hold.join(timeout=5.0)
                    t_old.join(timeout=5.0)
                    t_new.join(timeout=5.0)
                    self.assertEqual(old_res[0][0], 200, old_res)
                    self.assertEqual(new_res[0][0], 200, new_res)
                    self.assertEqual(served_order, ["holder", "old_retry", "new_req"])
                    self.assertIsNone(gw_old._retry_queue_since)
            finally:
                release_holder.set()
                gw_old.close()
                gw_new.close()
                upstream.shutdown()
                upstream.server_close()

    def test_clean_exit_kept_start_not_starved_and_noop_hard_errors_field(self) -> None:
        session = Session(
            status="finished",
            exit_code=0,
            killed=False,
            seconds=600.0,
            tokens=120_000,
            metered_tokens=120_000,
            llm_calls=8,
            answered_calls=8,
            failed_calls=7,
            refused_calls=0,
            final_text="Kept strong start template after inspection.",
            trajectory={},
            activity={},
            stalled_seconds=200.0,
            queued_seconds=250.0,
            lost_seconds=450.0,
            extended_seconds=320.0,
            hard_stall_compensated_seconds=320.0,
            noop_hard_errors_emitted=2,
        )
        self.assertEqual(session.noop_hard_errors_emitted, 2)
        self.assertIn("noop_hard_errors_emitted", SESSION_TELEMETRY_KEYS)
        self.assertEqual(session_telemetry_dict(session)["noop_hard_errors_emitted"], 2)

        # runner._provider_starved MUST NOT destroy clean exit=0 keep_start OR substantive >=1-eval finish
        # when a valid start template exists (tools.start is not None)
        fake_tools_kept = SimpleNamespace(
            evaluations=1,
            submissions=[],
            start={"start": True, "score": 0.25},
            kept_start={"reason": "verified strong start"},
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        self.assertIsNone(runner_mod._provider_starved(session, fake_tools_kept, 600.0))
        fake_tools_substantive = SimpleNamespace(
            evaluations=2,
            submissions=[],
            start={"start": True, "score": 0.25},
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        self.assertIsNone(runner_mod._provider_starved(session, fake_tools_substantive, 600.0))
        # Direct _provider_starved fallback MUST require tools.start is not None (matching _run_episode L2221):
        # when start=None under severe outage burst with no passing submission, starvation MUST be detected!
        fake_tools_no_start = SimpleNamespace(
            evaluations=2,
            submissions=[],
            start=None,
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        self.assertIsNotNone(runner_mod._provider_starved(session, fake_tools_no_start, 600.0))

        # Clean finished + kept_start with compensated stalls classifies infra_valid=True
        stats_clean = {
            "status": "finished",
            "exit_code": 0,
            "kept_start": True,
            "local_evaluations": 1,
            "submissions": 0,
            "ttfb_excess_seconds": 350.0,
            "stream_pause_seconds": 250.0,
            "slow_call_count": 6,
            "llm_calls": 8,
            "answered_calls": 8,
            "stalled_seconds": 200.0,
            "queued_seconds": 250.0,
            "lost_seconds": 450.0,
            "extended_seconds": 320.0,
            "hard_stall_compensated_seconds": 320.0,
        }
        self.assertFalse(outcome_mod.is_provider_starved(stats_clean, budget_seconds=600.0))
        out_clean = outcome_mod.classify_episode_outcome(stats_clean, budget_seconds=600.0)
        self.assertTrue(out_clean.infra_valid)
        self.assertFalse(out_clean.provider_starved)

        # Non-clean timeout episode under heavy stall with zero progress STILL classifies infra_valid=False!
        stats_bad = {
            "status": "timeout",
            "exit_code": 1,
            "kept_start": False,
            "local_evaluations": 0,
            "submissions": 0,
            "ttfb_excess_seconds": 400.0,
            "stream_pause_seconds": 200.0,
            "slow_call_count": 4,
            "llm_calls": 4,
            "answered_calls": 1,
            "stalled_seconds": 300.0,
            "queued_seconds": 200.0,
            "lost_seconds": 500.0,
        }
        self.assertTrue(outcome_mod.is_provider_starved(stats_bad, budget_seconds=600.0))
        out_bad = outcome_mod.classify_episode_outcome(stats_bad, budget_seconds=600.0)
        self.assertFalse(out_bad.infra_valid)
        self.assertTrue(out_bad.provider_starved)


class TestV39P03NonDegradingAdoptionExperienceAndReuseGuard(unittest.TestCase):
    def test_trivial_doc_edit_eligible_and_nondegrading_superiority_adopts_gh2_g3a_profile(self) -> None:
        self.assertTrue(_is_fast_track_eligible_candidate({"template_only": True}))
        self.assertTrue(_is_fast_track_eligible_candidate({"trivial_doc_edit": True}))
        self.assertFalse(_is_fast_track_eligible_candidate({"template_only": False, "trivial_doc_edit": False}))

        tasks = [synthetic_task(id=f"syn:t{i}", dataset=("g1" if i < 6 else "g2")) for i in range(8)]
        benches = {t.id: synthetic_bench(t) for t in tasks}
        suite = SimpleNamespace(
            id="syn_gh2_g3a",
            title="syn_gh2_g3a",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_g3a",
            gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03),
            tasks=lambda kind="train": list(tasks) if kind == "train" else [],
        )
        # Live V38 GH2 g3a profile: 8/8 det wins, 7/8 stoch wins,
        # cand_keep=37.5% > inc_keep=18.8%, trivial_doc_edit=True
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="syn_gh2_g3a"), root / "ledger.sqlite3")
            evo.tasks = list(tasks)
            evo.benches = benches

            inc = _make_harness(root / "inc", name="inc", code="V = 1\n")
            cand_h = _make_harness(root / "cand", name="cand", code="V = 2\n")
            snap = Snapshot(0, {t.id: None for t in tasks})

            evals_by_ep: dict[str, Evaluation] = {}
            entries: list[dict[str, object]] = []
            stoch_task_rows: list[dict[str, object]] = []
            for i, t in enumerate(tasks):
                st = benches[t.id].stage("model_selection")
                inc_tpl = 0.145 + 0.002 * i
                cand_tpl = 0.195 + 0.002 * i
                # Incumbent: 3/16 = 18.75% keep_start (i < 3); lucky stochastic spike on i == 0 (0.240)
                inc_sc0 = inc_tpl if i < 3 else (0.165 + 0.002 * i)
                inc_sc1 = 0.255 if i == 0 else (0.165 + 0.002 * i)
                # Candidate: 6/16 = 37.5% keep_start (i < 6); wins 8/8 det template & 7/8 stoch (loses only i == 0)
                cand_sc0 = cand_tpl
                cand_sc1 = cand_tpl + 0.006
                ev_c0 = _make_stage_eval(st, cand_sc0, seed_num=100 + i)
                ev_c1 = _make_stage_eval(st, cand_sc1, seed_num=200 + i)
                ev_i0 = _make_stage_eval(st, inc_sc0, seed_num=300 + i)
                ev_i1 = _make_stage_eval(st, inc_sc1, seed_num=400 + i)
                evals_by_ep[f"ep:c:{i}:0"] = ev_c0
                evals_by_ep[f"ep:c:{i}:1"] = ev_c1
                evals_by_ep[f"ep:i:{i}:0"] = ev_i0
                evals_by_ep[f"ep:i:{i}:1"] = ev_i1
                # Incumbent: 3/16 = 18.75% keep_start; Candidate: 6/16 = 37.5% keep_start
                base_meta = {
                    "status": "finished",
                    "score_status": "ok",
                    "score_stage": "model_selection",
                    "score_limits_match": True,
                    "judge_protocol": JUDGE_PROTOCOL,
                    "exit_code": 0,
                    "submissions": 1,
                }
                entries.append({
                    **base_meta,
                    "episode": f"ep:i:{i}:0",
                    "predictions": f"/tmp/ep_i_{i}_0.npz",
                    "predictions_digest": f"pd:i:{i}:0",
                    "role": "incumbent",
                    "harness": inc.digest,
                    "task": t.id,
                    "score": float(ev_i0.score()),
                    "scored_start": i < 3,
                })
                entries.append({
                    **base_meta,
                    "episode": f"ep:i:{i}:1",
                    "predictions": f"/tmp/ep_i_{i}_1.npz",
                    "predictions_digest": f"pd:i:{i}:1",
                    "role": "incumbent",
                    "harness": inc.digest,
                    "task": t.id,
                    "score": float(ev_i1.score()),
                    "scored_start": False,
                })
                entries.append({
                    **base_meta,
                    "episode": f"ep:c:{i}:0",
                    "predictions": f"/tmp/ep_c_{i}_0.npz",
                    "predictions_digest": f"pd:c:{i}:0",
                    "role": "candidate",
                    "candidate": "a",
                    "harness": cand_h.digest,
                    "task": t.id,
                    "score": float(ev_c0.score()),
                    "scored_start": i < 6,
                })
                entries.append({
                    **base_meta,
                    "episode": f"ep:c:{i}:1",
                    "predictions": f"/tmp/ep_c_{i}_1.npz",
                    "predictions_digest": f"pd:c:{i}:1",
                    "role": "candidate",
                    "candidate": "a",
                    "harness": cand_h.digest,
                    "task": t.id,
                    "score": float(ev_c1.score()),
                    "scored_start": False,
                })
                stoch_task_rows.append({
                    "task": t.id,
                    "candidate": float(0.5 * (ev_c0.score() + ev_c1.score())),
                    "incumbent": float(0.5 * (ev_i0.score() + ev_i1.score())),
                    "passed": True,
                })

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, tasks=None, **_kw):
                out = []
                for t in tasks or ():
                    idx = int(t.id.split("t")[-1])
                    st = benches[t.id].stage("model_selection")
                    for h_obj, role, cname in jobs:
                        sc = (0.195 if role == "candidate" else 0.145) + 0.002 * idx
                        ev = _make_stage_eval(st, sc, seed_num=(500 if role == "candidate" else 600) + idx)
                        ep_id = f"ft:{role}:{t.id}"
                        evals_by_ep[ep_id] = ev
                        out.append({
                            "episode": ep_id,
                            "predictions": f"/tmp/{ep_id}.npz",
                            "predictions_digest": f"pd:{ep_id}",
                            "role": role,
                            "candidate": cname,
                            "harness": h_obj.digest,
                            "task": t.id,
                            "status": "finished",
                            "score_status": "ok",
                            "score_stage": "model_selection",
                            "score_limits_match": True,
                            "judge_protocol": JUDGE_PROTOCOL,
                            "exit_code": 0,
                            "submissions": 1,
                            "fast_track": True,
                            "scored_start": True,
                            "score": float(ev.score()),
                        })
                return out

            stoch_dec = {
                "adopted": False,
                "reason": "interval_crosses_zero",
                "delta": 0.038,
                "interval": [-0.005, 0.060],
                "tasks": stoch_task_rows,
                "probe_failures": {},
                "diagnostic_violations": {},
                "diagnostic_errors": {},
            }
            cand_rec = {
                "name": "a",
                "digest": cand_h.digest,
                "harness": cand_h,
                "trivial_doc_edit": True,
                "template_only": False,
            }
            with (
                patch.object(evo, "_evaluation", side_effect=lambda e: evals_by_ep[e["episode"]]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
            ):
                verdict = evo._check_deterministic_template_nondegrading_superiority(
                    "evo:test",
                    3,
                    inc,
                    cand_rec,
                    entries,
                    stoch_dec,
                    snap,
                    "plan_1",
                    confidence=0.90,
                )
            self.assertIsNotNone(verdict, "GH2 g3a profile with trivial_doc_edit & keep_rate=37.5% > 18.8% MUST adopt")
            assert verdict is not None
            self.assertTrue(verdict["passed"])
            self.assertEqual(verdict["reason"], "improved")
            self.assertAlmostEqual(verdict["candidate_keep_rate"], 6.0 / 16.0, places=4)

    def test_low_n_reuse_spread_guard_and_experience_lucky_spike(self) -> None:
        self.assertAlmostEqual(REUSE_TASK_MAX_SPREAD, 0.10, places=4)
        # Live V38 GH2 g3a N=2 spread 0.1658 MUST trigger instability guard
        self.assertTrue(_task_entries_unstable_for_reuse([{"score": 0.3300}, {"score": 0.1642}]))
        # Tight N=2 spread 0.02 is stable
        self.assertFalse(_task_entries_unstable_for_reuse([{"score": 0.21}, {"score": 0.19}]))

        # Targeted reuse plan refreshes ONLY the 1 unstable N=2 task with 2 fresh reps (fixing dup-concat bug)
        t0, t1 = synthetic_task(id="syn:stable"), synthetic_task(id="syn:unstable")
        suite_t = SimpleNamespace(
            id="syn_t_reuse",
            title="syn_t_reuse",
            train=[t0.id, t1.id],
            holdout=[],
            digest="sd_tr",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": [t0, t1] if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite_t):
                evo_t = Evolution(
                    EvolveConfig(suite="syn_t_reuse", repeats=2, concurrency=4, reuse_incumbent=True),
                    root / "ledger.sqlite3",
                )
            evo_t.tasks = [t0, t1]
            inc_t = _make_harness(root / "inc_t", name="inc_t")
            snap_t = Snapshot(0, {t0.id: None, t1.id: None})
            base_ep = {
                "role": "incumbent",
                "harness": inc_t.digest,
                "status": "finished",
                "score_status": "ok",
                "score_stage": "model_selection",
                "score_limits_match": True,
                "judge_protocol": JUDGE_PROTOCOL,
                "exit_code": 0,
                "submissions": 1,
                "scored_start": False,
                "snapshot": 0,
                "bench_digest": None,
                "measurement": "m0",
                "predictions": "/tmp/p.npz",
                "predictions_digest": "pd0",
            }
            view_t = {
                "incumbent": inc_t.digest,
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": inc_t.digest,
                        "incumbent_after": inc_t.digest,
                        "measurement": "m0",
                        "plan": {"measurement": "m0", "snapshot": 0, "incumbent": inc_t.digest},
                        "episodes": [
                            {**base_ep, "episode": "ep:s0", "task": t0.id, "score": 0.21},
                            {**base_ep, "episode": "ep:s1", "task": t0.id, "score": 0.20},
                            {**base_ep, "episode": "ep:u0", "task": t1.id, "score": 0.2457},
                            {**base_ep, "episode": "ep:u1", "task": t1.id, "score": 0.0799},
                        ],
                    }
                ],
            }
            with patch.object(evo_t, "_evaluation", return_value=SimpleNamespace()):
                # Full blind reuse MUST refuse to freeze the unstable N=2 task (spread 0.1658 > 0.105)
                self.assertIsNone(evo_t._reusable_incumbent_episodes(view_t, inc_t, snap_t, "m0", generation=2))
                plan_res = evo_t._targeted_incumbent_reuse_plan(view_t, inc_t, snap_t, "m0", generation=2)
            self.assertIsNotNone(plan_res)
            assert plan_res is not None
            reused_eps, refresh_map = plan_res
            self.assertEqual([e["task"] for e in reused_eps], [t0.id, t0.id])
            self.assertEqual(refresh_map, {t1.id: 1})

        # Experience bank detects lucky positive throwaway spike (i_eot >= 0.05 and i_tpl < 0.05) + trivial_doc_edit
        # so a candidate whose deterministic template wins across ALL 4 tasks is NOT downgraded to TRADE_OFF_SPECIALIST
        # due to a single noisy incumbent episode spike!
        cand_obj = {
            "name": "a",
            "digest": "d_cand",
            "trivial_doc_edit": True,
            "template_only": False,
            "adopted": True,
            "decision": {
                "adopted": True,
                "reason": "improved",
                "delta": 0.06,
                "tasks": [
                    {"task": "t0", "candidate": 0.15, "incumbent": 0.20, "delta": -0.05},
                    {"task": "t1", "candidate": 0.20, "incumbent": 0.10, "delta": 0.10},
                    {"task": "t2", "candidate": 0.20, "incumbent": 0.10, "delta": 0.10},
                    {"task": "t3", "candidate": 0.20, "incumbent": 0.11, "delta": 0.09},
                ],
            },
            "smoke": {"suite_score": 0.20, "gain": 0.08},
        }
        round_data = {
            "generation": 1,
            "finished": True,
            "incumbent": "d_inc",
            "candidates": [cand_obj],
            "template_attribution": {
                "arms": {
                    "incumbent": {
                        "harness": "d_inc",
                        "tasks": {
                            "t0": {"template": {"status": "ok", "score": 0.02}, "episode_mean": 0.20},
                            "t1": {"template": {"status": "ok", "score": 0.02}, "episode_mean": 0.10},
                            "t2": {"template": {"status": "ok", "score": 0.02}, "episode_mean": 0.10},
                            "t3": {"template": {"status": "ok", "score": 0.02}, "episode_mean": 0.11},
                        },
                    },
                    "a": {
                        "harness": "d_cand",
                        "tasks": {
                            "t0": {"template": {"status": "ok", "score": 0.15}, "episode_mean": 0.15},
                            "t1": {"template": {"status": "ok", "score": 0.20}, "episode_mean": 0.20},
                            "t2": {"template": {"status": "ok", "score": 0.20}, "episode_mean": 0.20},
                            "t3": {"template": {"status": "ok", "score": 0.20}, "episode_mean": 0.20},
                        },
                    },
                }
            },
            "episodes": [],
        }
        ctx = _extract_template_attribution_tradeoff_context(round_data, cand_obj, name="a", digest_id="d_cand")
        self.assertTrue(ctx["incumbent_stochastic_crash"])
        recs = build_attribution_records({"rounds": [round_data], "incumbent": "d_inc"})
        self.assertEqual(len(recs), 1)
        self.assertNotEqual(recs[0]["verdict"], VERDICT_TRADE_OFF_SPECIALIST)
        self.assertIn(recs[0]["verdict"], (VERDICT_CONFIRMED_WIN, VERDICT_CONFIRMED_MICRO_STEP))


class TestV39P04InvarianceAntipatchAndP13Probes(unittest.TestCase):
    def test_microcosm_cards_have_target_covariate_pairings_and_identity_unchanged(self) -> None:
        load_domains()
        mc_tasks = [t for t in task_specs() if t.id.startswith("microcosm.")]
        self.assertGreaterEqual(len(mc_tasks), 6)
        b1_count = 0
        b2_count = 0
        for task in mc_tasks:
            check_task(task, dataset_spec(task.dataset))
            if ".b1." in task.id:
                self.assertEqual(len(task.target_covariate_pairings), 5, task.id)
                b1_count += 1
            elif ".b2." in task.id:
                self.assertEqual(len(task.target_covariate_pairings), 4, task.id)
                b2_count += 1
        self.assertEqual(b1_count, 3)
        self.assertEqual(b2_count, 3)

        # TaskSpec.identity() stays backward-compatible when target_covariate_pairings changes
        t_base = synthetic_task(id="synth.id@1")
        t_paired = replace(t_base, target_covariate_pairings={"y": "x"})
        self.assertEqual(t_base.identity(), t_paired.identity())

    @requires_sandbox
    def test_invariance_probe_fit_len_320_pairings_world_a_keys_and_brief_banner(self) -> None:
        assert RUNTIME is not None
        ref_schema = {
            "task": "synth.paired@1",
            "targets": ["log_sp_a", "log_sp_b"],
            "actions": ["act_x"],
            "exogenous": ["frac_a", "frac_b", "flag_z", "day_idx"],
            "columns": [
                {"name": "log_sp_a", "role": "target", "unit": "log10", "label": "a", "target": True},
                {"name": "log_sp_b", "role": "target", "unit": "log10", "label": "b", "target": True},
                {"name": "act_x", "role": "action", "unit": "u", "label": "x", "target": False},
                {"name": "frac_a", "role": "environment", "unit": "fraction", "label": "fa", "target": False},
                {"name": "frac_b", "role": "environment", "unit": "fraction", "label": "fb", "target": False},
                {"name": "flag_z", "role": "environment", "unit": "flag", "label": "fz", "target": False},
                {"name": "day_idx", "role": "environment", "unit": "days", "label": "d", "target": False},
            ],
            "known_future_columns": ["act_x"],
            "known_future_specs": [{"name": "act_x", "role": "action", "unit": "u", "label": "x", "vintage": False}],
            "future_pairings": {"act_x": "act_x"},
            "target_covariate_pairings": {"log_sp_a": "frac_a", "log_sp_b": "frac_b"},
            "horizons": [1, 2],
            "bounds": {"log_sp_a": [0.0, None], "log_sp_b": [0.0, None]},
            "season_steps": 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Hardcoded predictor with MIN_ROWS=250 guard MUST be caught now that fit_len >= 320!
            tpl_bad = Path(tmp) / "bad"
            tpl_bad.mkdir()
            (tpl_bad / "predictor.py").write_text(
                textwrap.dedent(
                    """\
                    import numpy as np

                    class Predictor:
                        def __init__(self, spec):
                            self.targets = list(spec["targets"])
                            self.horizons = list(spec["horizons"])
                            self.active = False

                        def fit(self, history, future=None):
                            self.active = len(history) >= 250

                        def forecast(self, history, future=None):
                            out = {}
                            for t in self.targets:
                                col = np.asarray(history[t], dtype=float)
                                last = float(col[np.isfinite(col)][-1])
                                if self.active and "frac_a" in history.columns:
                                    bias = 0.5 * float(np.nanmean(history["frac_a"]))
                                else:
                                    bias = 0.0
                                out[t] = [last + bias for _ in self.horizons]
                            return out
                    """
                ),
                encoding="utf-8",
            )
            res_bad = run_schema_renaming_invariance_probe(tpl_bad, RUNTIME, reference_schema=ref_schema)
            self.assertTrue(res_bad["checked"])
            self.assertFalse(res_bad["passed"])
            self.assertGreaterEqual(int(res_bad.get("fit_len") or 0), 320)
            self.assertIn("frac_a", res_bad.get("world_a_only_keys") or [])
            self.assertTrue(res_bad.get("top_divergences"))

            # 2) Role/pairing-driven predictor using spec['target_covariate_pairings'] PASSES!
            tpl_good = Path(tmp) / "good"
            tpl_good.mkdir()
            (tpl_good / "predictor.py").write_text(
                textwrap.dedent(
                    """\
                    import numpy as np

                    class Predictor:
                        def __init__(self, spec):
                            self.targets = list(spec["targets"])
                            self.horizons = list(spec["horizons"])
                            self.tcp = dict(spec.get("target_covariate_pairings") or {})

                        def fit(self, history, future=None):
                            return None

                        def forecast(self, history, future=None):
                            out = {}
                            for t in self.targets:
                                col = np.asarray(history[t], dtype=float)
                                last = float(col[np.isfinite(col)][-1])
                                cov_name = self.tcp.get(t)
                                if cov_name and cov_name in history.columns:
                                    c_val = float(history[cov_name].iloc[-1])
                                    if np.isfinite(c_val) and c_val <= 1e-9:
                                        out[t] = [0.0 for _ in self.horizons]
                                        continue
                                    out[t] = [last + 0.1 * c_val for _ in self.horizons]
                                else:
                                    out[t] = [last for _ in self.horizons]
                            return out
                    """
                ),
                encoding="utf-8",
            )
            res_good = run_schema_renaming_invariance_probe(tpl_good, RUNTIME, reference_schema=ref_schema)
            self.assertTrue(res_good["checked"])
            self.assertTrue(res_good["passed"], res_good)
            self.assertFalse(res_good.get("world_a_matches_naive"))

            # 3) brief() surfaces top-priority banner when incumbent fails invariance preflight
            b1 = synthetic_bench()
            suite = SuiteSpec(id="synth.s@1", title="S", train=(b1.task.id,), holdout=(), gates=SuiteGates())
            b_txt = brief(
                generation=2,
                suite=suite,
                tasks=[b1.task],
                benches={b1.task.id: b1},
                names=("a",),
                repeats=1,
                episode_minutes=5.0,
                episode_tokens=100_000,
                model="deepseek-chat",
                incumbent=seed(),
                limits=SimpleNamespace(fit_seconds=60.0, forecast_seconds=10.0, total_seconds=120.0),
                forbidden=(),
                minutes=15.0,
                tokens=200_000,
                deadline=clock.now() + 900.0,
                incumbent_invariance=res_bad,
            )
            self.assertIn("未通过黑盒列名置换不变性预检", b_txt)
            self.assertIn("frac_a", b_txt)
            self.assertIn("target_covariate_pairings", b_txt)

    def test_antipatch_catches_3char_suite_tokens_if_norm_schema_and_prefix_stems(self) -> None:
        src = textwrap.dedent(
            """\
            def f(name):
                if "qzx" in name:
                    return 1.0
                if name in {"qzx", "plm", "trv"}:
                    return 2.0
                return 0.0
            """
        )
        smells = analyze_patch_smells(
            src,
            path="template/predictor.py",
            schema_tokens=["qzx", "plm", "trv"],
        )
        self.assertTrue(smells, "3-char suite-derived tokens inside If/Set must be caught")
        self.assertTrue(any(s.kind == "schema_token_hardcoding" for s in smells), smells)

    def test_p13_probes_ceiling_exemption_and_active_control_priority(self) -> None:
        # 1) 100%-ceiling invariance probe (comp=1.0, min_comp=1.0) -> NO borderline warning!
        inv_only = {
            "t1": {
                "passed": True,
                "pass_rate": 1.0,
                "probes": [
                    {
                        "name": "zero_neutral_inv",
                        "expected_sign": 0,
                        "compliance_rate": 1.0,
                        "min_compliance": 1.0,
                        "passed": True,
                    }
                ],
            }
        }
        ms = summarize_probe_compliance_margins(inv_only)
        self.assertEqual(ms["borderline_probes"], [])
        self.assertIsNone(ms["min_margin"])
        agg = _aggregate_probe_summaries(inv_only)
        self.assertIsNone(_format_borderline_probe_warning(agg))

        # 2) Active-control borderline probe sorts ahead of non-active-control borderline probe
        mixed = {
            "t1": {
                "passed": True,
                "pass_rate": 1.0,
                "probes": [
                    {
                        "name": "neutral_border",
                        "expected_sign": 0,
                        "compliance_rate": 0.91,
                        "min_compliance": 0.90,
                        "passed": True,
                    },
                    {
                        "name": "active_ctrl_border",
                        "expected_sign": 1,
                        "compliance_rate": 0.83,
                        "min_compliance": 0.80,
                        "passed": True,
                    },
                ],
            }
        }
        agg_m = _aggregate_probe_summaries(mixed)
        bl = agg_m.get("borderline_probes") or []
        self.assertEqual(len(bl), 2)
        self.assertTrue(bl[0]["is_active_control"])
        self.assertEqual(bl[0]["name"], "active_ctrl_border")
        warn_txt = _format_borderline_probe_warning(agg_m)
        self.assertIsNotNone(warn_txt)
        assert warn_txt is not None
        self.assertIn("active_ctrl_border", warn_txt)
        self.assertLess(warn_txt.index("active_ctrl_border"), warn_txt.index("neutral_border"))

    @requires_sandbox
    def test_modeb_stub_sequence_custom_tabular_batch_and_flat_variant_modules_invariance(self) -> None:
        assert RUNTIME is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) Mode B fit_sequence / predict_sequence (matching real client_shim.py signature)
            d_seq = root / "seq_pred"
            d_seq.mkdir()
            (d_seq / "predictor.py").write_text(
                textwrap.dedent(
                    """\
                    import ecogym_models

                    class Predictor:
                        def __init__(self, spec):
                            self.spec = spec
                            self.h = None

                        def fit(self, history, future=None):
                            self.h = ecogym_models.fit_sequence(
                                "timexer_revin", history, self.spec, future=future, control_blind=True
                            )

                        def forecast(self, history, future=None):
                            return ecogym_models.predict_sequence(self.h, history, future=future, spec=self.spec)
                    """
                ),
                encoding="utf-8",
            )
            r_seq = run_schema_renaming_invariance_probe(d_seq, RUNTIME)
            self.assertTrue(r_seq["checked"], r_seq)
            self.assertTrue(r_seq["passed"], r_seq)
            self.assertTrue(r_seq.get("mode_b_stub_used"))

            # 2) Mode B fit_custom_model / predict_custom_model & predict_tabular_batch with dict items
            d_cust = root / "cust_pred"
            d_cust.mkdir()
            (d_cust / "predictor.py").write_text(
                textwrap.dedent(
                    """\
                    import numpy as np
                    import ecogym_models

                    class Predictor:
                        def __init__(self, spec):
                            self.spec = spec

                        def fit(self, history, future=None):
                            self.hc = ecogym_models.fit_custom_model("pass", history, self.spec, future=future)
                            X = np.arange(20, dtype=float).reshape(10, 2)
                            y = np.arange(10, dtype=float)
                            self.ht = ecogym_models.fit_tabular("ridge", X, y)

                        def forecast(self, history, future=None):
                            base = ecogym_models.predict_custom_model(self.hc, history, self.spec, future=future)
                            adj = float(
                                ecogym_models.predict_tabular_batch([{"handle": self.ht, "X_test": [[1.0, 2.0]]}])[0][0]
                            )
                            return {t: [float(v) + 0.01 * adj for v in vals] for t, vals in base.items()}
                    """
                ),
                encoding="utf-8",
            )
            r_cust = run_schema_renaming_invariance_probe(d_cust, RUNTIME)
            self.assertTrue(r_cust["checked"], r_cust)
            self.assertTrue(r_cust["passed"], r_cust)
            self.assertTrue(r_cust.get("mode_b_stub_used"))

            # 3) Flat variants/v1/ containing modules/ imports harness_modules.<id> cleanly in invariance probe!
            v1 = root / "variants" / "v1"
            (v1 / "modules" / "my_clip").mkdir(parents=True)
            (v1 / "modules" / "my_clip" / "module.toml").write_text(
                textwrap.dedent(
                    """\
                    schema = "ecogym.module/1"
                    id = "my_clip"
                    version = 1
                    kind = "calibrator"
                    scope = "predictor"
                    summary = "Simple finite passthrough"
                    entrypoint = "impl:run"

                    [contract]
                    inputs = "x: float"
                    outputs = "y: float"
                    deterministic = true

                    [attribution]
                    root_cause_class = "variance_overfit"
                    mechanism = "Domain-agnostic finite passthrough"
                    generalization_scope = "Any numeric target series"
                    why_not_patch = "Zero schema or task literals"
                    """
                ),
                encoding="utf-8",
            )
            (v1 / "modules" / "my_clip" / "impl.py").write_text(
                "def run(x):\n    return float(x)\n", encoding="utf-8"
            )
            (v1 / "predictor.py").write_text(
                textwrap.dedent(
                    """\
                    from harness_modules.my_clip import run

                    class Predictor:
                        def __init__(self, spec):
                            self.spec = spec

                        def fit(self, history, future=None):
                            pass

                        def forecast(self, history, future=None):
                            return {
                                t: [run(float(history[t].iloc[-1])) for _ in self.spec["horizons"]]
                                for t in self.spec["targets"]
                            }
                    """
                ),
                encoding="utf-8",
            )
            r_var = run_schema_renaming_invariance_probe(v1, RUNTIME)
            self.assertTrue(r_var["checked"], r_var)
            self.assertTrue(r_var["passed"], r_var)

            # Also verify explicit modules_dir= (inherited incumbent/modules for variant without local modules/)
            v2 = root / "variants" / "v2"
            v2.mkdir(parents=True)
            (v2 / "predictor.py").write_text((v1 / "predictor.py").read_text(encoding="utf-8"), encoding="utf-8")
            r_var2 = run_schema_renaming_invariance_probe(v2, RUNTIME, modules_dir=v1 / "modules")
            self.assertTrue(r_var2["checked"], r_var2)
            self.assertTrue(r_var2["passed"], r_var2)

            # 4) _normalize_reference_schema never truncates target_covariate_pairings beyond _INVARIANCE_MAX_EXOG
            many_exog = [f"exog_{i}" for i in range(25)] + ["paired_cov_z"]
            norm = mr_mod._normalize_reference_schema({
                "task": "synth.many@1",
                "targets": ["y0"],
                "exogenous": many_exog,
                "target_covariate_pairings": {"y0": "paired_cov_z"},
                "horizons": [1],
            })
            assert norm is not None
            self.assertEqual(norm["target_covariate_pairings"], {"y0": "paired_cov_z"})
            self.assertIn("paired_cov_z", [c["name"] for c in norm["history_columns"]])

    @requires_sandbox
    def test_modeb_adapt_artifact_canonical_keys_invariance_and_screen_templates_error_reporting(self) -> None:
        """Defect 1 regression: adapt_artifact_on_history stub exposes canonical client_shim keys
        and screen_templates preserves error/trace on non-divergence invariance failures."""

        assert RUNTIME is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d_cal = root / "modeb_cal"
            d_cal.mkdir()
            (d_cal / "predictor.py").write_text(
                textwrap.dedent(
                    """\
                    import numpy as np
                    import ecogym_models

                    class Predictor:
                        def __init__(self, spec):
                            self.spec = spec
                            self.cal = None

                        def fit(self, history, future=None):
                            cal = ecogym_models.adapt_artifact_on_history(
                                "art_demo_1", history, self.spec, future=future, ridge_alpha=12.0
                            )
                            # Strictly index all canonical client_shim.py keys!
                            assert cal["calibrated"] is True
                            assert int(cal["n_origins"]) >= 12
                            assert float(cal["ridge_alpha"]) == 12.0
                            assert cal["oof_skill_raw"] is not None
                            assert cal["oof_skill_calibrated"] is not None
                            assert float(cal["recommended_weight"]) > 0.0
                            for t in self.spec["targets"]:
                                cell_list = cal["params"][t]
                                assert len(cell_list) == len(self.spec["horizons"])
                                for cell in cell_list:
                                    assert int(cell["n"]) >= 12
                                    assert cell["raw_skill"] is not None
                                    assert cell["calibrated_skill"] is not None
                                    assert float(cell["recommended_weight"]) >= 0.0
                            # 2D ndarray history + 3D (T, H, F) future array + future_columns (canonical batch shape)
                            fcols = list(self.spec.get("known_future_columns") or ())
                            f3d = (
                                np.stack([np.asarray(future[c], dtype=np.float64) for c in fcols], axis=-1)
                                if (future and fcols)
                                else None
                            )
                            cal_nd = ecogym_models.adapt_artifact_on_history(
                                "art_demo_1",
                                history.to_numpy(dtype=np.float64),
                                self.spec,
                                future=f3d,
                                history_columns=list(history.columns),
                                future_columns=fcols,
                            )
                            assert cal_nd["calibrated"] is True
                            # Empty targets=[] returns uncalibrated empty params cleanly
                            cal_empty = ecogym_models.adapt_artifact_on_history(
                                "art_demo_1", history, {**self.spec, "targets": []}, future=f3d, future_columns=fcols
                            )
                            assert cal_empty["calibrated"] is False and cal_empty["params"] == {}
                            # predict_artifact_batch(origins=...) accepts fit's dict future cleanly
                            batch_oof = ecogym_models.predict_artifact_batch(
                                "art_demo_1", history, origins=[10, 20], future=future, spec=self.spec
                            )
                            assert len(batch_oof) == 2
                            # Verify insufficient origins mirrors client_shim uncalibrated contract
                            cal_short = ecogym_models.adapt_artifact_on_history(
                                "art_demo_1", history, self.spec, future=future, min_origins=999
                            )
                            assert cal_short["calibrated"] is False
                            assert cal_short["oof_skill_raw"] is None
                            assert cal_short["oof_skill_calibrated"] is None
                            assert float(cal_short["recommended_weight"]) == 0.0
                            self.cal = cal

                        def forecast(self, history, future=None):
                            raw = ecogym_models.predict_artifact(
                                "art_demo_1", history, future=future, spec=self.spec
                            )
                            cal_dict = ecogym_models.apply_artifact_calibration(raw, self.cal)
                            # Exercise 1D NaN array, 2D numpy array, and None dict value calibration paths cleanly
                            t0 = self.spec["targets"][0]
                            cal_1d_spec = {"targets": [t0], "params": {t0: tuple(self.cal["params"][t0])}}
                            arr_1d = np.array([float(raw[t0][0]), float("nan")], dtype=np.float64)
                            out_1d = ecogym_models.apply_artifact_calibration(arr_1d, cal_1d_spec)
                            assert np.isfinite(out_1d[0]) and np.isnan(out_1d[1])
                            out_none = ecogym_models.apply_artifact_calibration(
                                {t0: [None] + list(raw[t0][1:])}, self.cal
                            )
                            assert np.isnan(out_none[t0][0])
                            mat = np.asarray([raw[t] for t in self.spec["targets"]], dtype=np.float64)
                            cal_mat = ecogym_models.apply_artifact_calibration(mat, self.cal)
                            assert cal_mat.shape == mat.shape
                            w = float(self.cal["recommended_weight"])
                            oof_sk = float(self.cal["oof_skill_calibrated"])
                            scale = w * (1.0 + oof_sk)
                            return {
                                t: [
                                    (1.0 - scale) * float(raw[t][i]) + scale * float(cal_dict[t][i])
                                    for i in range(len(self.spec["horizons"]))
                                ]
                                for t in self.spec["targets"]
                            }
                    """
                ),
                encoding="utf-8",
            )
            res_cal = run_schema_renaming_invariance_probe(d_cal, RUNTIME)
            self.assertTrue(res_cal["checked"], res_cal)
            self.assertTrue(res_cal["passed"], res_cal)
            self.assertTrue(res_cal.get("mode_b_stub_used"))

            # Verify screen_templates preserves error + trace on non-divergence failures instead of
            # misreporting execution errors as column-renaming divergence (and still reports divergence
            # details for schema_renaming_divergence)
            b1 = synthetic_bench()
            r_dir = root / "scr_root"
            work = r_dir / "work"
            (work / "candidates" / "a").mkdir(parents=True)
            (work / "variants" / "v_err").mkdir(parents=True)
            (work / "variants" / "v_err" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [float(history[t].iloc[-1]) for _ in self.spec['horizons']]\n"
                "                for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            (work / "variants" / "v_div").mkdir(parents=True)
            (work / "variants" / "v_div" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [float(history[t].iloc[-1]) + 0.01 for _ in self.spec['horizons']]\n"
                "                for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            tools = EvolverTools(
                root=r_dir,
                incumbent=seed(),
                names=("a",),
                tag="g1",
                smoke=b1,
                runtime=RUNTIME,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
            )
            fake_exec_fail = {
                "checked": True,
                "passed": False,
                "reason": "synthetic_execution_error",
                "error": "KeyError: 'calibrated'",
                "trace": "Traceback (most recent call last):\n  File 'predictor.py', line 9\nKeyError: 'calibrated'",
            }
            fake_div_fail = {
                "checked": True,
                "passed": False,
                "reason": "schema_renaming_divergence",
                "max_abs_diff": 0.42,
                "world_a_only_keys": ["secret_col"],
                "top_divergences": [{"target": "y", "horizon": 1, "abs_diff": 0.42}],
            }

            def _fake_inv_probe(vdir, _rt, **_kw):
                src = (Path(vdir) / "predictor.py").read_text(encoding="utf-8")
                return fake_div_fail if "+ 0.01" in src else fake_exec_fail

            with patch(
                "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                side_effect=_fake_inv_probe,
            ):
                scr = tools.screen_templates(["v_err", "v_div"])
            by_name = {v["name"]: v for v in scr["variants"]}
            row_err = by_name["v_err"]
            self.assertFalse(row_err["invariance_passed"])
            blk_err = str(row_err.get("invariance_blocker") or "")
            self.assertIn("synthetic_execution_error", blk_err)
            self.assertIn("KeyError: 'calibrated'", blk_err)
            self.assertIn("trace:", blk_err)
            self.assertNotIn("移除按列名/词干", blk_err)
            self.assertIn("KeyError: 'calibrated'", str(row_err.get("invariance_error") or ""))
            self.assertIn("Traceback", str(row_err.get("invariance_trace") or ""))

            row_div = by_name["v_div"]
            self.assertFalse(row_div["invariance_passed"])
            blk_div = str(row_div.get("invariance_blocker") or "")
            self.assertIn("schema_renaming_divergence", blk_div)
            self.assertIn("secret_col", blk_div)
            self.assertIn("最大偏移", blk_div)
            self.assertIn("移除按列名/词干", blk_div)


if __name__ == "__main__":
    unittest.main()
