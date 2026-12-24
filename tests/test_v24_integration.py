"""V24 cross-branch integration tests covering cross-module seams & glue.

Verifies:
1. ``agent.Session`` & ``Session.to_dict()`` mirror gateway telemetry
   (``budget_hints_emitted``, ``noop_hints_emitted``, ``slow_call_count``,
   ``excess_slow_wait_seconds``, ``llm_wait_seconds``), ``discovery.include_discovery``
   merges them cleanly, and ``runner._gateway_telemetry`` falls back to ``Session``.
2. End-to-end ``gateway.Gateway`` -> ``runner._is_slow_stream_provider_starved`` ->
   ``loop._is_provider_starved`` / ``_episode_health_fields`` / ``_should_retry_degenerate_episode``.
3. ``evolver.run_evolver`` forwards BOTH ``ancestor_digests`` AND ``tried_pairs``
   (including bootstrap frontier ``b*`` labels and round ``g*`` labels) into
   ``ensemble.version_diversity(...)`` so ``diversity["pairwise"]`` and
   ``render_crossover_brief(...)`` remain 100% aligned.
4. ``cli.build_parser`` handles leading-``-`` bearer tokens cleanly via ``--token=<value>``
   (V24-13 argparse fix).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.cli import build_parser
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.judge import Limits
from ecogym.episodes.runner import _gateway_telemetry, _is_slow_stream_provider_starved
from ecogym.evolution import evolver
from ecogym.evolution.discovery import include_discovery
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evolver import EvolverSettings, EvolverTools, run_evolver
from ecogym.evolution.loop import (
    _episode_health_fields,
    _is_provider_starved,
    _should_retry_degenerate_episode,
)
from ecogym.harness import Harness, normalize, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(folder: Path, *, tag: str) -> Harness:
    folder.mkdir(parents=True, exist_ok=True)
    seed_h = seed()
    for p in seed_h.root.rglob("*"):
        rel = p.relative_to(seed_h.root)
        dst = folder / rel
        if p.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.read_bytes())
    pred = folder / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + f"\n# variant {tag}\n", encoding="utf-8")
    normalize(folder, name=tag, parent="", author="test")
    h = Harness.load(folder)
    store(h)
    return h


class TestV24SessionAndStarvationPipeline(unittest.TestCase):
    def test_session_to_dict_and_discovery_merge_gateway_telemetry(self) -> None:
        builder = Session(
            status="timeout",
            exit_code=0,
            killed=True,
            seconds=1200.0,
            tokens=50_000,
            metered_tokens=40_000,
            llm_calls=12,
            answered_calls=12,
            failed_calls=0,
            refused_calls=1,
            final_text="",
            trajectory={},
            activity={"sessions": 1, "subagents": 0, "tool_calls": {}, "usage": {}, "web_queries": []},
            budget_hints_emitted=2,
            noop_hints_emitted=1,
            slow_call_count=4,
            excess_slow_wait_seconds=412.3,
            llm_wait_seconds=690.4,
        )
        disc = Session(
            status="finished",
            exit_code=0,
            killed=False,
            seconds=120.0,
            tokens=5_000,
            metered_tokens=4_000,
            llm_calls=3,
            answered_calls=3,
            failed_calls=0,
            refused_calls=0,
            final_text="",
            trajectory={"dir": "/tmp/disc"},
            activity={"sessions": 1, "subagents": 0, "tool_calls": {}, "usage": {}, "web_queries": []},
            budget_hints_emitted=1,
            noop_hints_emitted=2,
            slow_call_count=1,
            excess_slow_wait_seconds=45.6,
            llm_wait_seconds=105.5,
        )
        d_before = builder.to_dict()
        self.assertEqual(d_before["budget_hints_emitted"], 2)
        self.assertEqual(d_before["noop_hints_emitted"], 1)
        self.assertEqual(d_before["slow_call_count"], 4)
        self.assertAlmostEqual(d_before["excess_slow_wait_seconds"], 412.3)
        self.assertAlmostEqual(d_before["llm_wait_seconds"], 690.4)

        # runner._gateway_telemetry falls back cleanly to Session when gateway=None
        telem = _gateway_telemetry(builder, gateway=None)
        self.assertEqual(telem["budget_hints_emitted"], 2)
        self.assertEqual(telem["noop_hints_emitted"], 1)
        self.assertEqual(telem["slow_call_count"], 4)
        self.assertAlmostEqual(telem["excess_slow_wait_seconds"], 412.3)
        self.assertAlmostEqual(telem["llm_wait_seconds"], 690.4)

        include_discovery(builder, disc)
        d_after = builder.to_dict()
        self.assertEqual(d_after["budget_hints_emitted"], 3)
        self.assertEqual(d_after["noop_hints_emitted"], 3)
        self.assertEqual(d_after["slow_call_count"], 5)
        self.assertAlmostEqual(d_after["excess_slow_wait_seconds"], 457.9)
        self.assertAlmostEqual(d_after["llm_wait_seconds"], 795.9)

    def test_gateway_to_runner_to_loop_provider_starved_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="sk-test-dummy",
                token="tok-test",
                log_path=Path(tmp) / "llm_calls.jsonl",
                token_budget=100_000,
                deadline=clock.now() + 1800.0,
            )
            try:
                gw.slow_call_count = 6
                gw.excess_slow_wait_seconds = 660.0
                gw.ttfb_excess_seconds = 420.0
                gw.stream_pause_seconds = 240.0
                gw.llm_wait_seconds = 1020.0
                gw.budget_hints_emitted = 2
                gw.noop_hints_emitted = 1
                gw_dict = gw.to_dict()
                self.assertEqual(gw_dict["slow_call_count"], 6)
                self.assertAlmostEqual(gw_dict["excess_slow_wait_seconds"], 660.0)
                self.assertEqual(gw_dict["budget_hints_emitted"], 2)
                self.assertEqual(gw_dict["noop_hints_emitted"], 1)

                sess = Session(
                    status="timeout",
                    exit_code=0,
                    killed=True,
                    seconds=1800.0,
                    tokens=25_000,
                    metered_tokens=20_000,
                    llm_calls=10,
                    answered_calls=10,
                    failed_calls=0,
                    refused_calls=1,
                    final_text="",
                    trajectory={},
                    activity={},
                )
                tools = SimpleNamespace(
                    submissions=[],
                    evaluations=[],
                    kept_start=None,
                    final=lambda: None,
                )
                starved, telem = _is_slow_stream_provider_starved(sess, tools, budget=1800.0, gateway=gw)
                self.assertTrue(starved)
                self.assertEqual(telem["slow_call_count"], 6)
                self.assertAlmostEqual(telem["excess_slow_wait_seconds"], 660.0)

                finished_payload = {
                    "status": "timeout",
                    "seconds": 1800.0,
                    "submissions": 0,
                    "local_evaluations": 0,
                    "provider_starved": starved,
                    "slow_call_count": telem["slow_call_count"],
                    "excess_slow_wait_seconds": telem["excess_slow_wait_seconds"],
                    "ttfb_excess_seconds": telem["ttfb_excess_seconds"],
                    "stream_pause_seconds": telem["stream_pause_seconds"],
                    "stats": {
                        "provider_starved": starved,
                        "slow_call_count": telem["slow_call_count"],
                        "excess_slow_wait_seconds": telem["excess_slow_wait_seconds"],
                        "ttfb_excess_seconds": telem["ttfb_excess_seconds"],
                        "stream_pause_seconds": telem["stream_pause_seconds"],
                    },
                }
                self.assertTrue(_is_provider_starved(finished_payload))
                health = _episode_health_fields(finished_payload, budget_seconds=1800.0)
                self.assertTrue(health["provider_starved"])
                self.assertAlmostEqual(health["excess_slow_wait_seconds"], 660.0)
                # Even with a positive template fallback score, provider-starved zero-progress timeout retries!
                self.assertTrue(
                    _should_retry_degenerate_episode(
                        finished_payload, {}, budget_seconds=1800.0, score=0.22
                    )
                )

                # V28 healthy thinking-stream contract: high excess_slow_wait with 0 stall and healthy tok/s
                # MUST NOT be flagged provider_starved in runner OR loop!
                gw.ttfb_excess_seconds = 0.0
                gw.stream_pause_seconds = 0.0
                gw.output_tokens = 40_000
                think_starved, think_telem = _is_slow_stream_provider_starved(
                    sess, tools, budget=1800.0, gateway=gw
                )
                self.assertFalse(think_starved)
                think_payload = {
                    "status": "timeout",
                    "seconds": 1800.0,
                    "submissions": 0,
                    "local_evaluations": 0,
                    "provider_starved": think_starved,
                    **think_telem,
                    "stats": {"provider_starved": think_starved, **think_telem},
                }
                self.assertFalse(_is_provider_starved(think_payload))
                think_health = _episode_health_fields(think_payload, budget_seconds=1800.0)
                self.assertFalse(think_health.get("provider_starved"))
                self.assertFalse(_is_provider_starved(think_health))
            finally:
                gw.close()


class TestV24EvolverEnsembleWiring(unittest.TestCase):
    def test_run_evolver_forwards_ancestor_digests_and_tried_pairs_to_version_diversity(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v24.glue@1", dataset="g1"),
            frame=synthetic_frame(days=20, seed=24),
        )
        suite = SuiteSpec(
            id="v24.glue", title="v24", train=(bench.task.id,), holdout=(), gates=SuiteGates()
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                store(h_seed)
                h_b1 = _make_harness(root / "b1", tag="b1")
                h_g1a = _make_harness(root / "g1a", tag="g1a")
                h_g2a = _make_harness(root / "g2a", tag="g2a")
                h_g2b = _make_harness(root / "g2b", tag="g2b")
                h_g3a = _make_harness(root / "g3a", tag="g3a")

                with Ledger(ledger_path) as db:
                    db.append("evo:v24glue", "evolve_started", {
                        "suite": {"id": "v24.glue", "train": [bench.task.id], "holdout_tasks": 0},
                        "config": {},
                        "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                    })

                def _task_dec(cand_sc: float, inc_sc: float, delta: float) -> list[dict]:
                    return [{"task": bench.task.id, "candidate": cand_sc, "incumbent": inc_sc, "delta": delta}]

                view = {
                    "run_id": "evo:v24glue",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_g3a.digest,
                    "bootstrap_graduated_candidate": {"label": "b1", "digest": h_b1.digest},
                    "bootstrap_frontier": [
                        {"label": "b1", "digest": h_b1.digest, "det_score": 0.25},
                    ],
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "incumbent": h_b1.digest,
                            "incumbent_after": h_g1a.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_g1a.digest,
                                    "parent": h_b1.digest,
                                    "decision": {
                                        "adopted": True,
                                        "delta": 0.02,
                                        "tasks": _task_dec(0.27, 0.25, 0.02),
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 2,
                            "finished": True,
                            "incumbent": h_g1a.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_g2a.digest,
                                    "parent": h_g1a.digest,
                                    "decision": {
                                        "adopted": False,
                                        "delta": 0.004,
                                        "tasks": _task_dec(0.274, 0.27, 0.004),
                                    },
                                },
                                {
                                    "name": "b",
                                    "digest": h_g2b.digest,
                                    "parent": h_g1a.digest,
                                    "base": {"label": "b1", "digest": h_b1.digest},
                                    "summary": "尝试交叉合并 b1×g2a 残差融合",
                                    "decision": {
                                        "adopted": False,
                                        "delta": -0.001,
                                        "tasks": _task_dec(0.269, 0.27, -0.001),
                                    },
                                },
                            ],
                        },
                        {
                            "generation": 3,
                            "finished": True,
                            "incumbent": h_g1a.digest,
                            "incumbent_after": h_g3a.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_g3a.digest,
                                    "parent": h_g1a.digest,
                                    "decision": {
                                        "adopted": True,
                                        "delta": 0.01,
                                        "tasks": _task_dec(0.28, 0.27, 0.01),
                                    },
                                }
                            ],
                        },
                    ],
                }

                captured_calls: list[dict] = []

                def spy_version_diversity(*args, **kwargs):
                    captured_calls.append({
                        "ancestor_digests": set(kwargs.get("ancestor_digests") or ()),
                        "tried_pairs": set(kwargs.get("tried_pairs") or ()),
                    })
                    return version_diversity(*args, **kwargs)

                fake_gw = SimpleNamespace(
                    deadline=clock.now() + 600.0,
                    token_budget=100_000,
                    has_search=False,
                    has_free_search=False,
                    has_deepseek=False,
                    search_enabled=False,
                    usage=lambda: {},
                    effective_deadline=None,
                    on_call=None,
                    close=lambda: None,
                )
                fake_rt = SimpleNamespace(
                    python=Path(sys.executable),
                    python_roots=(),
                    home=root / "home",
                    sandbox=None,
                    dsh=Path("/bin/true"),
                    node_root=root / "node",
                )
                fake_sess = SimpleNamespace(
                    status="finished",
                    activity={"tool_calls": {}},
                    to_dict=lambda: {"status": "finished", "seconds": 1.0, "activity": {}, "final_text": ""},
                )

                with (
                    patch.object(evolver, "discover_runtime", return_value=fake_rt),
                    patch.object(evolver, "make_gateway", return_value=fake_gw),
                    patch.object(evolver, "run_agent", return_value=fake_sess),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, False)),
                    patch.object(evolver, "version_diversity", side_effect=spy_version_diversity),
                    patch.object(
                        evolver,
                        "write_evidence",
                        side_effect=lambda d, **_k: (d.mkdir(parents=True, exist_ok=True) or {}),
                    ),
                    patch.object(evolver, "ensemble_scores", return_value={}),
                    patch.object(EvolverTools, "collect", return_value=[]),
                ):
                    run_evolver(
                        run_id="evo:v24glue",
                        generation=4,
                        incumbent=h_g3a,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=5.0, candidates=2),
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model=None,
                        limits=Limits(),
                        allow_discovery=False,
                        method_research="internal",
                        use_prior_runs=False,
                    )

                self.assertEqual(len(captured_calls), 1)
                anc = captured_calls[0]["ancestor_digests"]
                self.assertIn(h_seed.digest, anc)
                self.assertIn(h_b1.digest, anc)
                self.assertIn(h_g1a.digest, anc)
                self.assertNotIn(h_g3a.digest, anc)

                expected_pair = (min(h_b1.digest, h_g2a.digest), max(h_b1.digest, h_g2a.digest))
                self.assertIn(expected_pair, captured_calls[0]["tried_pairs"])


class TestV24CliLeadingDashToken(unittest.TestCase):
    def test_dsh_remote_equals_token_accepts_leading_dash(self) -> None:
        parser = build_parser()
        tok = "-AbCdEf_1234567890-xyz"
        args = parser.parse_args(
            ["dsh", "remote", "http://127.0.0.1:8850", f"--token={tok}", "--proxy", "none"]
        )
        self.assertEqual(args.token, tok)
        self.assertEqual(args.url, "http://127.0.0.1:8850")
        self.assertEqual(args.proxy, "none")


if __name__ == "__main__":
    unittest.main()
