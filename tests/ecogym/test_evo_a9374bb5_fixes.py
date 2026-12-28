"""Regression tests for the 10 system & protocol fixes uncovered by auditing evo:a9374bb5bd98."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import providers
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.judge import Limits, Run, report_of
from ecogym.episodes.runner import _provider_starved
from ecogym.episodes.tools import WALK_FORWARD_SELECTION, instruction_warnings
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution.evolver import EvolverTools, copy_tree
from ecogym.evolution.fold import fold, summary
from ecogym.evolution.lifecycle import result_of, run_durations
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.evolution.relay import rank_stage_candidates
from ecogym.evolution.verify import latest_programs
from ecogym.harness import Harness, behavior_digest
from ecogym.kernel import clock
from ecogym.kernel.ledger import Event, Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _write_harness(
    root: Path,
    *,
    name: str = "h",
    summary_text: str = "baseline summary",
    model: str = "deepseek-v4-flash",
    instructions: str = "Follow walk_forward/1 rules and validate across multiple folds.\n",
    lessons: str = "- Shrink residuals smoothly across folds.\n",
    predictor: str = "SCALE = 0.0\nclass Predictor:\n    pass\n",
    backtest: str | None = "def windows(df, spec):\n    end = spec.get('local_fit_end')\n    return []\n",
) -> Harness:
    (root / "template" / "ecotk").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{summary_text}"\n\n[agent]\nmodel = "{model}"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    if backtest is not None:
        (root / "template" / "ecotk" / "backtest.py").write_text(backtest, encoding="utf-8")
    return Harness.load(root)


class EvoA9374bb5FixesTests(unittest.TestCase):
    def test_issue1_and_10_gateway_active_sse_stream_and_dns_retry(self):
        """Active SSE streams with healthy throughput survive past call_timeout; non-SSE slow calls abort;
        transient socket.gaierror retries once transparently in both gateway and providers."""

        mode = {"kind": "sse"}

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if mode["kind"] == "sse":
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for idx in range(5):
                        time.sleep(0.11)
                        evt = (
                            f'data: {{"choices":[{{"index":0,"delta":{{"content":"part-{idx} "}}}}]}}\n\n'
                        ).encode()
                        self.wfile.write(evt)
                        self.wfile.flush()
                    done_evt = (
                        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
                        b'"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self.wfile.write(done_evt)
                    self.wfile.flush()
                else:
                    self.close_connection = True
                    payload = json.dumps({
                        "choices": [{"message": {"role": "assistant", "content": "slow"}, "finish_reason": "stop"}],
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload[:12])
                    self.wfile.flush()
                    time.sleep(0.35)
                    with contextlib.suppress(OSError):
                        self.wfile.write(payload[12:])
                        self.wfile.flush()

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        url = f"http://127.0.0.1:{upstream.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "calls.jsonl"
            gw = Gateway(
                key="k", token="tok", log_path=log_path, upstream=url,
                call_timeout=0.25, stream_call_timeout=5.0,
            ).start()
            self.addCleanup(gw.close)
            req_body = json.dumps({"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}]})

            # 1) Active SSE stream runs ~0.55s (> call_timeout 0.25s) and completes cleanly without abort
            conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
            try:
                conn.request("POST", "/deepseek/v1/chat/completions", body=req_body,
                             headers={"Authorization": "Bearer tok", "Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", "replace")
            finally:
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertIn("data: [DONE]", raw)
            self.assertEqual(gw.answered, 1)
            self.assertEqual(gw.failed, 0)

            # 2) Non-SSE response exceeding call_timeout=0.25s is still aborted promptly
            mode["kind"] = "json_slow"
            conn2 = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
            try:
                conn2.request("POST", "/deepseek/v1/chat/completions", body=req_body,
                              headers={"Authorization": "Bearer tok", "Content-Type": "application/json"})
                resp2 = conn2.getresponse()
                with contextlib.suppress(http.client.IncompleteRead):
                    resp2.read()
            finally:
                conn2.close()
            self.assertEqual(gw.failed, 1)

            # 3) Transient socket.gaierror on first connect retries once and succeeds
            mode["kind"] = "sse"
            gw._pool.close_all()
            gw._pool = type(gw._pool)()
            real_connection = gw.connection
            calls = {"n": 0}

            def flaky_connection(up):
                real_conn = real_connection(up)
                orig_connect = real_conn.connect

                def connect_once():
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise socket.gaierror(8, "nodename nor servname provided")
                    return orig_connect()

                real_conn.connect = connect_once
                return real_conn

            with patch.object(gw, "connection", side_effect=flaky_connection), patch("time.sleep"):
                conn3 = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
                try:
                    conn3.request("POST", "/deepseek/v1/chat/completions", body=req_body,
                                  headers={"Authorization": "Bearer tok", "Content-Type": "application/json"})
                    resp3 = conn3.getresponse()
                    resp3.read()
                finally:
                    conn3.close()
            entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
            self.assertTrue(entries[-1].get("dns_retried"))
            self.assertNotIn("error", entries[-1])

        # 4) providers.probe / providers.answers retry once on URLError(socket.gaierror)
        route = providers.Route("demo", "demo", "openai-completions", "https://api.example/v1", "K", ("m1",))

        class FlakyOpener:
            def __init__(self) -> None:
                self.calls = 0

            def open(self, request, timeout):
                self.calls += 1
                if self.calls == 1:
                    raise urllib.error.URLError(socket.gaierror(8, "transient dns blip"))
                return io.BytesIO(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

        opener = FlakyOpener()
        with (
            patch.object(providers, "resolve", return_value=(route, "m1")),
            patch.object(providers, "_test_request", return_value=(object(), opener)),
            patch("time.sleep"),
        ):
            self.assertEqual(providers.answers("demo/m1")[0], "ok")
            self.assertEqual(opener.calls, 2)

    def test_issue2_reset_candidate_template_scope_and_hygiene_warnings(self):
        """reset_candidate(..., scope='template') transplants template code while preserving incumbent instructions,
        lessons, [agent], and causal local_fit_end backtest.py, without adding extra MCP tool names."""

        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _write_harness(
                root / "inc",
                name="inc",
                model="deepseek-v4-pro",
                instructions="使用 walk_forward/1 双折前滚与有效替换门槛。\n",
                lessons="- 使用跨折稳健正则收缩。\n",
                predictor="SCALE = 0.2\nclass Predictor:\n    pass\n",
                backtest="def windows(df, spec):\n    fit_end = spec.get('local_fit_end')\n    return []\n",
            )
            legacy = _write_harness(
                root / "legacy",
                name="legacy",
                model="deepseek-v4-flash",
                instructions="只有本地总分比起始模板高 >= 0.02 才会被评分。\n",
                lessons="- 若任一窗口明显转负，对该格修正乘 0.5 或置零。\n",
                predictor="SCALE = 0.8\nclass Predictor:\n    pass\n",
                backtest="def windows(df, spec):\n    return []\n",
            )
            warns = instruction_warnings(root / "legacy", local_selection=WALK_FORWARD_SELECTION)
            self.assertTrue(any("+0.02" in w for w in warns))
            self.assertTrue(any("逐格置零" in w for w in warns))
            self.assertTrue(any("local_fit_end" in w for w in warns))

            ws = root / "evo"
            (ws / "work" / "candidates").mkdir(parents=True)
            copy_tree(inc.root, ws / "work" / "candidates" / "a")
            tools = EvolverTools(
                root=ws, incumbent=inc, names=["a"], tag="run1", smoke=bench, runtime=None,
                limits=Limits(), forbidden=(), deadline=clock.now() + 600, usage=dict,
                event=lambda *_: None, generation=2, archived={"old-g1b": legacy},
                local_selection=WALK_FORWARD_SELECTION,
            )
            self.assertEqual(
                {t.name for t in tools.catalog()},
                {
                    "task_info",
                    "check_candidate",
                    "screen_templates",
                    "reset_candidate",
                    "scaffold_module",
                    "note",
                    "ask_expert",
                },
            )
            full_res = tools.reset_candidate("a", "old-g1b")
            self.assertTrue(full_res.get("warnings"))

            tpl_res = tools.reset_candidate("a", "old-g1b", scope="template")
            self.assertEqual(tpl_res["scope"], "template")
            self.assertTrue(tpl_res.get("upgraded_backtest"))
            cand_a = ws / "work" / "candidates" / "a"
            self.assertIn("SCALE = 0.8", (cand_a / "template" / "predictor.py").read_text(encoding="utf-8"))
            self.assertIn("walk_forward/1", (cand_a / "instructions.md").read_text(encoding="utf-8"))
            self.assertIn("local_fit_end", (cand_a / "template" / "ecotk" / "backtest.py").read_text(encoding="utf-8"))
            loaded = Harness.load(cand_a)
            self.assertEqual(loaded.agent.model, "deepseek-v4-pro")

    def test_issue3_6_9_evolver_stage_prefix_summary_sync_prediction_gate_and_snapshot_ratchet(self):
        """Covers relay stage_prefix naming, stale summary auto-synthesis before store(), prediction-space
        functional equivalence deduplication, and validated-snapshot rollback when broken before timeout."""

        bench1 = synthetic_bench(frame=synthetic_frame(days=30))
        bench2 = synthetic_bench(frame=synthetic_frame(days=35))
        stage1 = bench1.stage("calibration_uq")
        stage2 = bench2.stage("calibration_uq")

        def eval_for(bench_obj, stg, scale: float) -> tuple[dict, Evaluation]:
            pred = stg.baseline + scale * (stg.observed - stg.baseline)
            ev = Evaluation(Genome(f"s{scale}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
            return report_of(bench_obj, ev, Run(np.empty(0), "ok", [], 0.02, 0.05, "")), ev

        def fake_judge(b, program_dir, stage_name, runtime, **kwargs):
            src = (Path(program_dir) / "predictor.py").read_text(encoding="utf-8")
            stg = stage1 if b is bench1 else stage2
            if "SYNTAX_ERR" in src:
                ev = Evaluation(Genome("err"), stg, stg.baseline.copy(), np.zeros(len(stg.cells), dtype=int))
                return {**report_of(b, ev, Run(np.empty(0), "error", ["SyntaxError"], 0.01, 0.01, "")),
                        "status": "error", "coverage": 0.0}, ev
            if "SCALE = 0.5" in src or "HALF = 0.25" in src:
                return eval_for(b, stg, 0.5)
            if "SCALE = 0.3" in src:
                return eval_for(b, stg, 0.3)
            return eval_for(b, stg, 0.1)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = _write_harness(
                root / "inc", name="seed", summary_text="initial incumbent summary",
                predictor="SCALE = 0.1\nclass Predictor:\n    pass\n",
            )
            seen_arch = _write_harness(
                root / "seen_arch", name="seen", summary_text="seen archive",
                predictor="SCALE = 0.3\nclass Predictor:\n    pass\n",
            )
            unseen_arch = _write_harness(
                root / "unseen_arch", name="unseen", summary_text="unseen archive",
                predictor="SCALE = 0.5\nclass Predictor:\n    pass\n",
            )
            ws = root / "ws"
            for cname in ("a", "b"):
                copy_tree(inc.root, ws / "work" / "candidates" / cname)
            (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            tools = EvolverTools(
                root=ws, incumbent=inc, names=["a", "b"], tag="a9374bb5", smoke=bench1,
                others=[bench2], runtime=object(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 600, usage=dict, event=lambda *_: None, generation=1,
                archived={"seen-g1b": seen_arch, "fewer-g1a": unseen_arch},
                known={behavior_digest(inc): "在任版本", behavior_digest(seen_arch): "已测存档 seen-g1b"},
                stage_prefix="r1",
            )

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                # 1) Silent fallback / dead branch matching incumbent predictions -> rejected as duplicate
                noop_src = (
                    "SCALE = 0.1\ntry:\n    _ = undefined_var\nexcept Exception:\n    pass\n"
                    "class Predictor:\n    pass\n"
                )
                (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    noop_src, encoding="utf-8",
                )
                chk_noop = tools.check_candidate("a")
                self.assertFalse(chk_noop["ok"])
                self.assertEqual(chk_noop["status"], "duplicate")

                # 2) Dead edit on already-known archive -> rejected; unchanged fewer-task archive -> allowed!
                tools.reset_candidate("a", "seen-g1b")
                (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "SCALE = 0.3\nDEAD_FLAG = False\nclass Predictor:\n    pass\n", encoding="utf-8",
                )
                chk_seen = tools.check_candidate("a")
                self.assertFalse(chk_seen["ok"])
                self.assertEqual(chk_seen["status"], "duplicate")

                tools.reset_candidate("b", "fewer-g1a")
                (ws / "work" / "proposals" / "b.md").write_text(
                    "# 候选 b\n\n## 起点\nfewer-g1a\n\n## 改了什么\n"
                    "直接验证少任务存档在全量训练任务上的泛化表现。\n" + "依据充分。" * 10,
                    encoding="utf-8",
                )
                chk_unseen = tools.check_candidate("b")
                self.assertTrue(chk_unseen["ok"])

                # 3) Candidate a gets distinct AST structure but identical predictions to b (scale 0.5) -> twin blocked
                tools.reset_candidate("a", "incumbent")
                (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "HALF = 0.25\ndef g(x):\n    return x * (HALF + HALF)\nclass Predictor:\n    pass\n",
                    encoding="utf-8",
                )
                chk_twin = tools.check_candidate("a")
                self.assertFalse(chk_twin["ok"])
                self.assertEqual(chk_twin["status"], "duplicate")

                # 4) Make a genuinely different (scale 0.3 + structural change), pass check_candidate, leave summary
                # stale, then break a before collect() -> auto-ratchet restores snapshot & synthesizes summary!
                (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "SCALE = 0.3\ndef boost(x):\n    return x * SCALE\nclass Predictor:\n    pass\n",
                    encoding="utf-8",
                )
                (ws / "work" / "proposals" / "a.md").write_text(
                    "# 候选 a\n\n## 改了什么\n引入跨时距自适应残差收缩结构并校准长步长权重。\n\n## 依据\n"
                    + "跨任务稳定增益。" * 10,
                    encoding="utf-8",
                )
                chk_good = tools.check_candidate("a")
                self.assertTrue(chk_good["ok"])
                # Break candidate a right before session timeout
                (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "SYNTAX_ERR = 1\nclass Predictor:\n    pass\n", encoding="utf-8",
                )
                collected = {item["name"]: item for item in tools.collect()}

            self.assertTrue(collected["a"]["ok"])
            self.assertTrue(collected["a"].get("restored_snapshot"))
            self.assertTrue(collected["a"].get("auto_summary"))
            self.assertIn("引入跨时距自适应残差收缩结构", collected["a"]["summary"])
            stored_a = collected["a"]["harness"]
            self.assertEqual(stored_a.name, "a9374bb5-g1r1a")
            self.assertEqual(stored_a.digest, Harness.load(stored_a.root).digest)

    def test_issue3_loop_rebinds_promoted_relay_finalist_proposal_and_warnings(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            inc = _write_harness(root / "inc", name="inc")
            cand = _write_harness(
                root / "cand", name="a9374bb5-g1r1b", predictor="SCALE = 0.4\nclass Predictor:\n    pass\n",
            )
            from ecogym.harness import store

            inc_s, cand_s = store(inc), store(cand)
            suite = SimpleNamespace(
                id="s", title="s", train=["t0"], holdout=[], digest="sd",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="t"),
                tasks=lambda _: [SimpleNamespace(id="t0", dataset="ds")],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s", candidates=1), ledger_path)
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:r", "evolve_started", {
                    "seed": {"digest": inc_s.digest}, "suite": {"digest": "sd"}, "config": evo.config.to_dict(),
                })
                ledger.append("evo:r", "round_started", {"generation": 1, "incumbent": inc_s.digest})
            stages = [{
                "stage": 1,
                "candidates": [{
                    "name": "r1b", "local_name": "b", "label": "g1r1b",
                    "digest": cand_s.digest, "behavior": behavior_digest(cand_s),
                    "summary": "relay cand", "template_only": True,
                    "proposal": "# 候选 b\n\n## 改了什么\n改进长时距特征。\n",
                    "warnings": ["候选 b 新增或改动的行有 60% 和 old-g1a 相同。"],
                }],
                "ranking": [{
                    "name": "r1b", "label": "g1r1b", "digest": cand_s.digest,
                    "beats_incumbent": True, "paired": 1, "better": 1, "total_tasks": 1,
                    "mean_delta": 0.05, "robust_delta": 0.05, "win_rate": 1.0,
                    "task_deltas": [{"task": "t0", "incumbent": 0.1, "candidate": 0.15, "delta": 0.05}],
                }],
            }]
            promoted = evo._promote_relay_finalists("evo:r", 1, inc_s, stages)
            self.assertEqual(len(promoted), 1)
            self.assertEqual(promoted[0]["name"], "a")
            view = evo.view("evo:r")
            prop_rec = view["rounds"][-1]["candidates"][0]
            self.assertTrue(prop_rec["proposal"].startswith("# 候选 a（接力晋级自 g1r1b）"))
            self.assertIn("候选 a（g1r1b）", prop_rec["warnings"][0])

    def test_issue4_cumulative_durations_and_fast_track_episode_split(self):
        events = [
            Event(1, "evo:t", "evolve_started", "2026-12-01T00:00:00+00:00", {
                "seed": {"digest": "s0"}, "suite": {"id": "s", "train": ["t0"]}, "config": {"generations": 2},
            }, "h1"),
            Event(2, "evo:t", "round_started", "2026-12-01T00:00:10+00:00", {"generation": 0, "incumbent": "s0"}, "h2"),
            Event(3, "evo:t", "episodes_finished", "2026-12-01T00:05:00+00:00", {
                "generation": 0,
                "episodes": [{"episode": "ep:1", "task": "t0", "harness": "s0", "role": "incumbent",
                              "status": "finished", "score": 0.2, "tokens": 1000}],
            }, "h3"),
            Event(4, "evo:t", "round_finished", "2026-12-01T00:10:00+00:00", {
                "generation": 0, "incumbent": "s0", "outcome": "baseline",
            }, "h4"),
            Event(5, "evo:t", "evolve_failed", "2026-12-01T00:10:00+00:00", {
                "error": "ServiceDown", "stopped": False, "reason": "service_down",
            }, "h5"),
            # Offline for 2 hours before resuming
            Event(6, "evo:t", "evolve_resumed", "2026-12-01T02:10:00+00:00", {"by": "cli"}, "h6"),
            Event(7, "evo:t", "round_started", "2026-12-01T02:10:05+00:00", {"generation": 1, "incumbent": "s0"}, "h7"),
            Event(8, "evo:t", "episodes_finished", "2026-12-01T02:14:00+00:00", {
                "generation": 1, "fast_track": True,
                "episodes": [
                    {"episode": "fast:inc", "task": "t0", "harness": "s0", "role": "incumbent",
                     "fast_track": True, "status": "finished", "score": 0.2, "tokens": 0},
                    {"episode": "fast:a", "task": "t0", "harness": "s1", "role": "candidate", "candidate": "a",
                     "fast_track": True, "status": "finished", "score": 0.19, "tokens": 0},
                ],
            }, "h8"),
            Event(9, "evo:t", "round_finished", "2026-12-01T02:15:00+00:00", {
                "generation": 1, "incumbent": "s0", "outcome": "kept",
            }, "h9"),
        ]
        view = fold(events)
        dur = run_durations(view, events, current_seconds=300.0)
        self.assertAlmostEqual(dur["seconds"], 900.0, delta=1.0)
        self.assertGreaterEqual(dur["wall_seconds"], 7500.0)
        res = result_of(view)
        self.assertEqual(res["episodes"], 1)
        self.assertEqual(res["fast_evaluations"], 2)
        sum_row = summary(view)
        self.assertEqual(sum_row["episodes"], 1)
        self.assertEqual(sum_row["fast_evaluations"], 2)

    def test_issue5_final_generation_plateau_prescreen_and_sealed_verification_safety(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            benches = [
                synthetic_bench(task=synthetic_task(id=f"synthetic.{i}@1"), frame=synthetic_frame(days=35 + i))
                for i in range(4)
            ]
            tasks = [b.task for b in benches]
            suite = SimpleNamespace(
                id="s", title="s", train=[t.id for t in tasks], holdout=[], digest="sd",
                gates=SuiteGates(min_delta=0.01, confidence=0.95, test="t"),
                tasks=lambda _: tasks,
            )
            inc = _write_harness(root / "inc", name="inc", predictor="V = 0.5\nclass Predictor: pass\n")
            worse = _write_harness(root / "worse", name="worse", predictor="V = 0.1\nclass Predictor: pass\n")
            better = _write_harness(root / "better", name="better", predictor="V = 1.0\nclass Predictor: pass\n")
            harnesses = {h.digest: h for h in (inc, worse, better)}

            config = EvolveConfig(suite="s", generations=2, repeats=2, concurrency=2, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(config, ledger_path)
            for b in benches:
                evo.benches[b.task.id] = b

            def seed_ledger(run_id: str) -> None:
                r1_eps = []
                for idx, t in enumerate(tasks):
                    for rep in range(2):
                        ep_id = f"ep:{run_id}:{idx}:{rep}"
                        with Ledger(ledger_path) as ledger:
                            ctx = {"evolution": run_id, "generation": 1, "role": "incumbent", "replicate": rep}
                            ledger.append(ep_id, "episode_started", {
                                "task_id": t.id, "harness": {"digest": inc.digest}, "model": "m",
                                "context": ctx,
                            })
                            ledger.append(ep_id, "episode_scored", {
                                "stage": "model_selection", "status": "ok", "score": 0.5, "start": True,
                                "digest": "p0", "predictions": "scored.npz", "predictions_digest": "pd",
                            })
                            ledger.append(ep_id, "episode_finished", {
                                "status": "finished", "score": 0.5, "trajectory": {"dir": str(root)},
                            })
                        r1_eps.append({
                            "episode": ep_id, "task": t.id, "harness": inc.digest, "role": "incumbent",
                            "replicate": rep, "status": "finished", "score": 0.5, "scored_start": True,
                            "score_status": "ok", "predictions": "scored.npz",
                        })
                with Ledger(ledger_path) as ledger:
                    ledger.append(run_id, "evolve_started", {
                        "seed": {"digest": inc.digest}, "suite": {"digest": "sd"}, "config": config.to_dict(),
                    })
                    ledger.append(run_id, "round_started", {"generation": 1, "incumbent": inc.digest})
                    ledger.append(run_id, "episodes_finished", {"generation": 1, "episodes": r1_eps})
                    ledger.append(run_id, "round_finished", {
                        "generation": 1, "incumbent": inc.digest, "outcome": "adopted",
                    })

            def fake_judge(b, program_dir, stage_name, runtime, **kwargs):
                stg = b.stage("model_selection")
                txt = (Path(program_dir) / "predictor.py").read_text(encoding="utf-8")
                frac = 1.0 if "V = 1.0" in txt else (0.1 if "V = 0.1" in txt else 0.5)
                pred = stg.baseline + frac * (stg.observed - stg.baseline)
                ev = Evaluation(Genome(f"f{frac}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
                return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev

            # Case A: Dominated template candidate in final generation -> fast-tracked without calling _episodes,
            # while preserving complete agent episodes on incumbent for verify_sealed!
            seed_ledger("evo:plateau")
            prop_worse = [{"name": "a", "digest": worse.digest, "harness": worse, "template_only": True}]
            err_unexpected = AssertionError("dominated final template should fast-track")
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.judge_program", side_effect=fake_judge),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", return_value=prop_worse),
                patch.object(evo, "_episodes", side_effect=err_unexpected),
            ):
                v_a = evo.view("evo:plateau")
                evo._round("evo:plateau", v_a, evo.state(v_a))
            done_a = evo.view("evo:plateau")
            self.assertTrue(done_a["rounds"][-1]["plan"]["fast_track"])
            self.assertEqual(done_a["incumbent"], inc.digest)
            progs = latest_programs(done_a, inc.digest)
            self.assertTrue(all(len(progs[t.id]) == 2 for t in tasks))

            # Case B: Passing template candidate in final generation -> runs full agent _episodes!
            seed_ledger("evo:win")
            prop_better = [{"name": "a", "digest": better.digest, "harness": better, "template_only": True}]
            ran_agents = []

            def fake_episodes(run_id, generation, jobs, snapshot, plan_id):
                ran_agents.append(True)
                out = []
                for b in benches:
                    stg = b.stage("model_selection")
                    for h_obj, role, cname in jobs:
                        frac = 1.0 if role == "candidate" else 0.5
                        pred = stg.baseline + frac * (stg.observed - stg.baseline)
                        ev = Evaluation(Genome(role), stg, pred, np.zeros(len(stg.cells), dtype=int))
                        for rep in range(2):
                            ep_id = f"ep:win:{role}:{b.task.id}:{rep}"
                            evo._evaluations[ep_id] = ev
                            out.append({
                                "episode": ep_id, "task": b.task.id, "harness": h_obj.digest, "role": role,
                                "candidate": cname, "replicate": rep, "status": "finished",
                                "score": ev.score(), "score_status": "ok", "predictions": "scored.npz",
                            })
                return out

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.judge_program", side_effect=fake_judge),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", return_value=prop_better),
                patch.object(evo, "_episodes", side_effect=fake_episodes),
                patch.object(evo, "_record_template_attribution"),
            ):
                v_b = evo.view("evo:win")
                evo._round("evo:win", v_b, evo.state(v_b))
            done_b = evo.view("evo:win")
            self.assertTrue(ran_agents)
            self.assertFalse(done_b["rounds"][-1]["plan"]["fast_track"])
            self.assertEqual(done_b["incumbent"], better.digest)

    def test_issue7_zero_progress_stalled_timeout_triggers_infra_failed(self):
        session_starved = SimpleNamespace(status="timeout", stalled_seconds=201.0)
        empty_tools = SimpleNamespace(evaluations=0, submissions=[])
        progressed_tools = SimpleNamespace(evaluations=1, submissions=[])
        session_light = SimpleNamespace(status="timeout", stalled_seconds=60.0)

        note = _provider_starved(session_starved, empty_tools, 1200.0)
        self.assertIsNotNone(note)
        self.assertIn("starved the episode", note)
        self.assertIsNone(_provider_starved(session_starved, progressed_tools, 1200.0))
        self.assertIsNone(_provider_starved(session_light, empty_tools, 1200.0))

    def test_issue8_and_9_client_schema_and_relay_hodges_lehmann_tail_ranking(self):
        client_js = (
            Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        ).read_text(encoding="utf-8")
        self.assertIn("const SAVED_SCHEMA = 6;", client_js)
        self.assertIn("beam_width", client_js)
        self.assertIn("reuse_incumbent", client_js)
        self.assertIn("use_prior_runs", client_js)
        self.assertIn("恢复推荐默认", client_js)
        self.assertIn("次模板直评", client_js)

        tasks = [SimpleNamespace(id=f"t{i}", dataset="ds") for i in range(4)]
        candidates = [
            {"name": "r2a", "label": "g2r2a", "digest": "da"},
            {"name": "r2b", "label": "g2r2b", "digest": "db"},
        ]
        baseline = {"t0": 0.20, "t1": 0.20, "t2": 0.20, "t3": 0.20}
        # r2b has higher raw mean (+0.010275) due to one +0.044 outlier, but crashes -0.0282 on t3;
        # r2a (+0.021, +0.006, +0.002, 0.0 -> mean +0.00725) is strictly non-negative everywhere.
        entries = [
            {"role": "candidate", "candidate": "r2a", "task": "t0", "status": "finished",
             "score_status": "ok", "score": 0.221},
            {"role": "candidate", "candidate": "r2a", "task": "t1", "status": "finished",
             "score_status": "ok", "score": 0.206},
            {"role": "candidate", "candidate": "r2a", "task": "t2", "status": "finished",
             "score_status": "ok", "score": 0.202},
            {"role": "candidate", "candidate": "r2a", "task": "t3", "status": "finished",
             "score_status": "ok", "score": 0.200},
            {"role": "candidate", "candidate": "r2b", "task": "t0", "status": "finished",
             "score_status": "ok", "score": 0.244},
            {"role": "candidate", "candidate": "r2b", "task": "t1", "status": "finished",
             "score_status": "ok", "score": 0.225},
            {"role": "candidate", "candidate": "r2b", "task": "t2", "status": "finished",
             "score_status": "ok", "score": 0.2003},
            {"role": "candidate", "candidate": "r2b", "task": "t3", "status": "finished",
             "score_status": "ok", "score": 0.1718},
        ]
        ranked = rank_stage_candidates(candidates, entries, tasks, incumbent_baseline=baseline)
        self.assertEqual(ranked[0]["name"], "r2a")
        self.assertGreater(ranked[0]["robust_delta"], ranked[1]["robust_delta"])

    def test_issue10_high_plateau_deterministic_pareto_adoption_gate(self):
        benches = [
            synthetic_bench(task=synthetic_task(id=f"synthetic.{idx}@1"), frame=synthetic_frame(days=40 + idx))
            for idx in range(8)
        ]
        gates = SuiteGates(min_delta=0.005, confidence=0.95, test="signed_rank")

        def make_pairs(gains: list[float]) -> list[TaskPair]:
            pairs = []
            for bench_obj, gain in zip(benches, gains, strict=True):
                stg = bench_obj.stage("model_selection")
                obs = stg.baseline + 1.0
                stg = type(stg)(
                    stg.name, stg.origins, stg.cells, obs, stg.baseline, stg.blocks,
                    np.ones(len(stg.cells), dtype=float), stg.weights,
                )
                inc_ev = Evaluation(Genome("inc"), stg, obs - np.ones(stg.size), np.zeros(len(stg.cells), dtype=int))
                err = 1.0 - gain if gain >= 0 else 1.0 / (1.0 + gain)
                cand_ev = Evaluation(
                    Genome("cand"), stg, obs - np.full_like(obs, err), np.zeros(len(stg.cells), dtype=int)
                )
                pairs.append(TaskPair(bench_obj.task.id, (cand_ev,), (inc_ev,), group=bench_obj.task.dataset))
            return pairs

        # 1) Uniform +0.0034 across all 8 tasks (0.001 < 0.0034 < 0.005, interval[0] > 0, no task worse): adopted!
        plateau_pairs = make_pairs([0.0034 + 0.0001 * (i % 3) for i in range(8)])
        dec_det = compare_suite(plateau_pairs, gates, "s1", deterministic=True)
        self.assertTrue(dec_det.adopted)
        self.assertEqual(dec_det.reason, "pareto_improvement")

        # 1b) 7/8 tasks improve (+0.0028) and 1 noisy compartment dips slightly (-0.0012 >= -0.002): adopted!
        near_pareto = make_pairs([0.0028] * 7 + [-0.0012])
        dec_near = compare_suite(near_pareto, gates, "s1b", deterministic=True)
        self.assertTrue(dec_near.adopted)
        self.assertEqual(dec_near.reason, "pareto_improvement")

        # 2) Stochastic (deterministic=False) still enforces min_delta=0.005 strictly
        dec_stoch = compare_suite(plateau_pairs, gates, "s1", deterministic=False)
        self.assertFalse(dec_stoch.adopted)
        self.assertEqual(dec_stoch.reason, "below_practical_delta")

        # 3) Trivial micro-noise (+0.0004 <= 0.001) is still rejected even when deterministic
        tiny_pairs = make_pairs([0.0004] * 8)
        dec_tiny = compare_suite(tiny_pairs, gates, "s2", deterministic=True)
        self.assertFalse(dec_tiny.adopted)
        self.assertEqual(dec_tiny.reason, "below_practical_delta")

        # 4) Any task losing more than PLATEAU_TASK_TOLERANCE (-0.003 < -0.002) blocks below-min_delta adoption
        mixed_pairs = make_pairs([0.0045] * 7 + [-0.003])
        dec_mixed = compare_suite(mixed_pairs, gates, "s3", deterministic=True)
        self.assertFalse(dec_mixed.adopted)
        self.assertEqual(dec_mixed.reason, "below_practical_delta")


if __name__ == "__main__":
    unittest.main()
