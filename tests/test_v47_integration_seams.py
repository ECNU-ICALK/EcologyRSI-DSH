"""V47 Wave-2 cross-workstream integration seam tests (Seams A, B, C, D & test isolation).

Verifies all 4 cross-workstream contracts end-to-end across WS-A..WS-E:
- Seam A (WS-A broker.py/judge.py <-> WS-C tools.py/runner.py + loop.py):
  - Timed-out GPU slot wait in ``ModelBroker.handle_judge_call()`` attaches separated
    ``warmup_wait_seconds`` (with ``gpu_compute_seconds == 0.0``) on the error path ->
    ``judge._await_predictor_reply()`` separates it into ``session.warmup_wait_seconds`` without
    inflating ``session.model_tool_seconds`` -> ``report_of()`` surfaces it -> ``EpisodeTools``
    credits it via ``gpu_tool_extension_cb`` onto ``tools.deadline`` and ``gateway.deadline``
    without touching ``gateway.compensated_seconds()`` -> ``runner.py`` & ``loop.py`` surface
    full decoupled GPU/warmup extension telemetry.
  - Standalone counterfactual probes (``run_local_counterfactual_probes`` -> ``EpisodeTools``)
    propagate CUDA/MPS compute device metadata so GPU probe compute extends the episode deadline
    even under ``model_device="auto"``, while pure-CPU probes never extend.
- Seam B (WS-B discovery.py/gateway.py <-> WS-E evolver.py + runner.py/loop.py):
  - ``run_evolver()`` attaches builder Mode B telemetry BEFORE ``include_discovery()`` across
    normal, ``Cancelled``, and ``AgentCrashed`` paths so merged Discovery + Builder throttle
    (decoupled 600/900/1200 envelope) and GPU extension telemetry (capped at 900s) match
    ``evolver.py`` / ``loop.py`` readers without clobbering discovery GPU/throttle counters.
  - ``Gateway`` concurrency-tiered TPS tracking isolates ``c=1`` solo evolvers (``low`` tier)
    from ``c=16`` episode waves (``high`` tier), protects session dominant tier from trailing
    solo wrap-up calls, and propagates ``throughput_concurrency_tier`` through ``Gateway.telemetry()``
    -> ``runner.py`` -> ``loop._episode_health_fields()``.
- Seam C (WS-A worker_main.py/broker.py <-> WS-E evolver.py):
  - Real grouped/packed masked multi-target TSFM batching (``worker_main._run_tsfm_batch``)
    delivers reduced forward passes with strict ``0.0`` future-channel leakage, and broker/judge
    ``warmup_wait_seconds`` separation flows into ``evolver._project_hidden_runtime()`` and
    ``EvolverTools._validate_template_runtime_and_quadratic_blockers()`` without triggering a
    false ``634s > 315s`` hard block, while true Python loops and uncached active GPU overflows
    remain strictly hard-blocked.
- Seam D (WS-C runner.py <-> WS-D loop.py/relay.py):
  - ``runner.py`` skipping hidden ``judge_steady`` on all ``_INFRA_INVALID_STATUSES``
    (``crashed``, ``error``, ``infra_failed``, ``interrupted``) works seamlessly with
    ``loop._run_one()`` retries (including BOTH ``crashed`` and ``error`` returns),
    ``_episode_attribution()`` pure-ZVP attribution (``V47-RC-12``), and split-lane relay parity
    (``_merge_split_lane_rankings`` + ``select_finalists``, ``V47-RC-3``).
- Cross-test order independence & core purity:
  - Pre-populating ``broker._GLOBAL_BROKER`` never breaks ``test_v44_wsb``'s
    ``test_builtin_sequence_ood_warning`` isolation; ``validate_core_purity(REPO_ROOT) == []``.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import governor as gov_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import Cancelled, Session, session_telemetry_dict
from ecogym.episodes.gateway import (
    COMBINED_COMPENSATION_MAX_SECONDS,
    THROUGHPUT_TIER_HIGH,
    THROUGHPUT_TIER_LOW,
    Gateway,
    _throughput_tracker_for,
)
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits, Run, report_of
from ecogym.episodes.models import ArtifactStore, ModelCache, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import worker_main as wm_mod
from ecogym.episodes.models.broker import ModelBroker
from ecogym.episodes.outcome import is_provider_starved
from ecogym.episodes.runner import (
    EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE,
    EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS,
    EpisodeConfig,
    _episode_model_tool_telemetry,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import EpisodeTools, run_local_counterfactual_probes
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import loop as loop_mod
from ecogym.evolution.discovery import GPU_TOOL_EXTENSION_MAX_SECONDS
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _mode_b_judge_active_budget,
    _project_hidden_runtime,
    run_evolver,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    _episode_health_fields,
    _extract_episode_model_tool_seconds,
    _merge_split_lane_rankings,
)
from ecogym.evolution.records import build_zvp_compute_skip_entry
from ecogym.evolution.relay import select_finalists
from ecogym.harness import resolve
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def _dummy_runtime(root: Path) -> Runtime:
    fake_node = root / "node"
    (fake_node / "bin").mkdir(parents=True, exist_ok=True)
    fake_dsh = root / "dsh"
    if not fake_dsh.exists():
        fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_dsh.chmod(0o755)
    return Runtime(
        python=Path(sys.executable),
        python_roots=(Path(sys.prefix),),
        node_root=fake_node,
        dsh=fake_dsh,
    )


def _make_stage_eval(stage: Any, score: float) -> Evaluation:
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    raw_target = max(0.05, 1.0 - float(score))
    pred = obs + err_base * raw_target
    ev = Evaluation(Genome("m", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - score) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred = obs + (pred - obs) * scale
        ev = Evaluation(Genome("m", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    return ev


def _make_quad_target_bench(task_id: str = "seam_quad@1", *, n: int = 360) -> Bench:
    t = np.arange(10_000, 10_000 + n, dtype=np.int64)
    rng = np.random.default_rng(2027047)
    a0 = rng.normal(0.0, 1.0, size=n)
    a1 = rng.normal(0.0, 1.0, size=n)
    a2 = rng.normal(0.0, 1.0, size=n)
    a3 = rng.normal(0.0, 1.0, size=n)
    y0 = np.cumsum(rng.normal(0.0, 0.05, size=n)) + 0.3 * a0
    y1 = np.cumsum(rng.normal(0.0, 0.05, size=n)) + 0.3 * a0
    y2 = np.cumsum(rng.normal(0.0, 0.05, size=n)) + 0.3 * a2
    y3 = np.cumsum(rng.normal(0.0, 0.05, size=n)) + 0.3 * a3
    specs = {
        "y0": ColumnSpec("y0", "target", "u"),
        "y1": ColumnSpec("y1", "target", "u"),
        "y2": ColumnSpec("y2", "target", "u"),
        "y3": ColumnSpec("y3", "target", "u"),
        "a0": ColumnSpec("a0", "action", "u"),
        "a1": ColumnSpec("a1", "action", "u"),
        "a2": ColumnSpec("a2", "action", "u"),
        "a3": ColumnSpec("a3", "action", "u"),
    }
    frame = Frame.build(
        "seam_quad",
        "1h",
        [("A", t, {"y0": y0, "y1": y1, "y2": y2, "y3": y3, "a0": a0, "a1": a1, "a2": a2, "a3": a3})],
        specs,
    )
    task = TaskSpec(
        id=task_id,
        title="synthetic quad-target masked task",
        dataset="seam_quad",
        episodes=("A",),
        targets=(
            Target("y0", 1.0, lo=None, hi=None),
            Target("y1", 1.0, lo=None, hi=None),
            Target("y2", 1.0, lo=None, hi=None),
            Target("y3", 1.0, lo=None, hi=None),
        ),
        horizons=(1, 2),
        history_steps=24,
        history_scope="partition",
        exogenous_roles=("action",),
        known_future_roles=("action",),
        fill_age={"action": 6},
        min_coverage=0.2,
        block_steps=12,
        season_steps=24,
        periods=(24,),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            embargo=4,
            min_fit_origins=8,
            min_fit_blocks=3,
            min_uq_rows=8,
            min_uq_blocks=2,
        ),
        gates=GateSpec(resamples=100),
        probes=(
            {
                "name": "a0_step_up",
                "kind": "step",
                "column": "a0",
                "delta": 1.0,
                "target": "y0",
                "horizon": 1,
                "direction": "positive",
            },
        ),
    )
    return Bench(task, frame, optimization=["A"])


def _make_session(
    *,
    status: str = "finished",
    exit_code: int = 0,
    seconds: float = 120.0,
    tokens: int = 2000,
    answered_calls: int = 4,
    extended_seconds: float = 0.0,
    hard_stall_compensated_seconds: float = 0.0,
    slow_wait_compensated_seconds: float = 0.0,
    throttle_compensated_seconds: float = 0.0,
    throttle_excess_seconds: float = 0.0,
    active_stream_seconds: float = 0.0,
    qualifying_output_tokens: int = 0,
    baseline_stream_tps: float | None = None,
    throttle_cap_saturated: bool = False,
    activity: dict[str, Any] | None = None,
    stderr_tail: str = "",
) -> Session:
    return Session(
        status=status,
        exit_code=exit_code,
        killed=False,
        seconds=seconds,
        tokens=tokens,
        metered_tokens=tokens,
        llm_calls=max(answered_calls, 1),
        answered_calls=answered_calls,
        failed_calls=0,
        refused_calls=0,
        final_text="done",
        trajectory={"dir": "/tmp/t", "files": {"workspace.tar.gz": "ok"}},
        activity=dict(activity or {}),
        extended_seconds=extended_seconds,
        hard_stall_compensated_seconds=hard_stall_compensated_seconds,
        slow_wait_compensated_seconds=slow_wait_compensated_seconds,
        throttle_compensated_seconds=throttle_compensated_seconds,
        throttle_excess_seconds=throttle_excess_seconds,
        active_stream_seconds=active_stream_seconds,
        qualifying_output_tokens=qualifying_output_tokens,
        baseline_stream_tps=baseline_stream_tps,
        throttle_cap_saturated=throttle_cap_saturated,
        termination_reason=status,
        stderr_tail=stderr_tail,
    )


class TestV47SeamABrokerErrorWarmupToJudgeToolsRunner(unittest.TestCase):
    """Seam A (WS-A <-> WS-C): broker error-path warmup_wait -> judge separation -> tools/runner GPU cap."""

    def test_broker_slot_wait_timeout_flows_through_judge_tools_runner_without_billing_model_or_gateway(
        self,
    ) -> None:
        gov1 = ComputeGovernor(limit=1)
        bench = synthetic_bench()
        spec = {"targets": list(bench.task.target_names), "horizons": list(bench.task.horizons)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir(parents=True)
            hist = np.linspace(1.0, 5.0, 12)[:, None]
            np.savez(ipc_dir / "req_seam_a.npz", history=hist)

            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            hold_started = threading.Event()
            release_hold = threading.Event()

            def _hold_gpu_slot() -> None:
                with broker._fair_gpu_slot("seam_a_blocker", priority="bulk"):
                    hold_started.set()
                    release_hold.wait(timeout=5.0)

            class _FakeProg:
                def __init__(self) -> None:
                    self._calls = 0
                    self.sent: list[dict[str, Any]] = []

                def reply(self, timeout: float, cancel: Any = None) -> dict[str, Any]:
                    del timeout, cancel
                    self._calls += 1
                    if self._calls == 1:
                        return {
                            "op": "tool_call",
                            "call_id": "seam_a_timeout_call",
                            "method": "forecast_tsfm",
                            "payload": {
                                "model_id": "chronos3_univar",
                                "context_length": 8,
                                "spec": spec,
                                "ipc_file": "req_seam_a.npz",
                            },
                        }
                    return {"op": "forecast", "values": {t: [1.0 for _ in spec["horizons"]] for t in spec["targets"]}}

                def send(self, msg: dict[str, Any]) -> bool:
                    self.sent.append(msg)
                    return True

            stream_stub = SimpleNamespace(
                stage=LOCAL_STAGE,
                columns=tuple(spec["targets"]),
                fit_time=np.arange(0, 8, dtype=np.int64),
                fit_values=np.ones((8, len(spec["targets"]))),
                time=np.arange(8, 12, dtype=np.int64),
                values=np.ones((4, len(spec["targets"]))),
                stage_time=np.arange(8, 16, dtype=np.int64),
                stage_values=np.ones((8, len(spec["targets"]))),
                stage_future=None,
                fit_future=None,
                future_columns=(),
                future_to_past_col_map=None,
                fit_segment_id=None,
                stage_segment_id=None,
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_device="cpu",
                ),
                broker=broker,
                cache=broker.cache,
                artifacts=broker.artifacts,
            )
            prog = _FakeProg()
            session = SimpleNamespace(
                program=prog,
                broker=broker,
                model_context=None,
                models_active=True,
                session_id="seam_a_sess",
                ipc_dir=ipc_dir,
                stream=stream_stub,
                step="1h",
                spec=spec,
                cancel=None,
                wall_deadline=None,
                started=time.monotonic(),
                deadline=time.monotonic() + 30.0,
                limit=[time.monotonic() + 35.0],
                tool_call_limit=0.25,
                warmup_call_limit=0.25,
                rpc_wall_seconds=0.0,
                model_tool_seconds=0.0,
                warmup_wait_seconds=0.0,
                slot_wait_seconds=0.0,
                max_tool_extension=300.0,
                tool_extension_used=0.0,
                stage_warmup_reserve=300.0,
                stage_warmup_reserve_used=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error="",
                model_tool_call_count=0,
                model_tool_infra_error_count=0,
                model_tool_devices_used=set(),
                collect_stage_telemetry=False,
                active_stage_values=None,
                active_probe_positions=None,
                wall_deadline_exceeded=False,
                status="ok",
                stop_if_cancelled=lambda: None,
            )

            holder = threading.Thread(target=_hold_gpu_slot, daemon=True)
            try:
                with patch.object(gov_mod, "gpu_governor", return_value=gov1):
                    holder.start()
                    self.assertTrue(hold_started.wait(timeout=3.0))
                    reply = judge_mod._await_predictor_reply(session, 10.0, 0)
            finally:
                release_hold.set()
                holder.join(timeout=3.0)
                broker.close()

            # 1) Broker error-path -> judge._await_predictor_reply separation verified!
            #    (Internal timing stays host-side on session; predictor only receives ok=False without timing leak.)
            self.assertEqual(reply["op"], "forecast")
            self.assertEqual(len(prog.sent), 1)
            self.assertFalse(prog.sent[0]["ok"])
            self.assertGreaterEqual(session.warmup_wait_seconds, 0.14)
            self.assertLess(session.model_tool_seconds, 0.08)
            self.assertAlmostEqual(
                session.warmup_wait_seconds + session.model_tool_seconds,
                session.rpc_wall_seconds,
                places=4,
            )

            # 2) judge.report_of() preserves separated warmup_wait_seconds vs model_tool_seconds
            local_stage = bench.stage(LOCAL_STAGE)
            ev = _make_stage_eval(local_stage, 0.25)
            fake_run = Run(
                predicted=np.zeros(
                    (len(bench.task.target_names), len(bench.task.horizons), local_stage.size),
                    dtype=np.float64,
                ),
                status="ok",
                errors=[],
                fit_seconds=0.05,
                seconds=round(0.10 + session.warmup_wait_seconds + session.model_tool_seconds, 4),
                stderr="",
                protocol=JUDGE_PROTOCOL,
                model_tool_seconds=session.model_tool_seconds,
                warmup_wait_seconds=session.warmup_wait_seconds,
                python_seconds=0.10,
                model_tool_device_used=None,
                model_tool_devices_used=[],
            )
            rep = report_of(bench, ev, fake_run)
            self.assertGreaterEqual(rep["warmup_wait_seconds"], 0.14)
            self.assertLess(rep["model_tool_seconds"], 0.08)
            self.assertAlmostEqual(rep["python_seconds"], 0.10, places=3)

            # 3) EpisodeTools + runner _extend_gateway_deadline_for_gpu + Gateway decoupling
            base_budget = 600.0
            dl0 = clock.now() + base_budget
            gw = Gateway(key=None, token="tok", log_path=root / "gw.jsonl", deadline=dl0)
            dl_box = [dl0]

            def _ext_cb(delta: float) -> None:
                dl_box[0] += delta
                gw.deadline = float(gw.deadline) + delta

            work_root = root / "ep"
            (work_root / "work").mkdir(parents=True)
            tools = EpisodeTools(
                bench=bench,
                root=work_root,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                deadline=dl0,
                usage=gw.usage,
                event=lambda *_: None,
                budget_minutes=base_budget / 60.0,
                model_context=ctx,
                gpu_tool_extension_cb=_ext_cb,
            )
            # Notice device tags are absent on timeout response, yet warmup_wait_seconds STILL extends deadline!
            ext_ww = tools._record_warmup_wait_seconds(rep["warmup_wait_seconds"])
            ext_mt = tools._record_model_tool_seconds(rep["model_tool_seconds"], report=rep)
            self.assertAlmostEqual(ext_ww, rep["warmup_wait_seconds"], places=3)
            self.assertEqual(ext_mt, 0.0)  # CPU/untagged active compute does not extend
            self.assertAlmostEqual(tools.deadline - dl0, rep["warmup_wait_seconds"], places=3)
            self.assertAlmostEqual(float(gw.deadline) - dl0, rep["warmup_wait_seconds"], places=3)
            self.assertAlmostEqual(gw.effective_deadline() - dl0, rep["warmup_wait_seconds"], places=3)
            self.assertEqual(gw.compensated_seconds(include_ongoing=False), 0.0)

            # 4) runner._episode_model_tool_telemetry & loop._extract_episode_model_tool_seconds parity
            ep_tel = _episode_model_tool_telemetry(tools=tools, report=None)
            self.assertAlmostEqual(ep_tel["warmup_wait_seconds"], rep["warmup_wait_seconds"], places=3)
            self.assertAlmostEqual(ep_tel["gpu_tool_extended_seconds"], rep["warmup_wait_seconds"], places=3)
            self.assertAlmostEqual(ep_tel["warmup_wait_extended_seconds"], rep["warmup_wait_seconds"], places=3)
            self.assertEqual(
                ep_tel["gpu_tool_extension_cap_seconds"],
                min(EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS, EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE * base_budget),
            )
            loop_mt = _extract_episode_model_tool_seconds({"stats": ep_tel})
            self.assertEqual(loop_mt["warmup_wait_seconds"], ep_tel["warmup_wait_seconds"])
            self.assertEqual(loop_mt["gpu_tool_extended_seconds"], ep_tel["gpu_tool_extended_seconds"])
            self.assertEqual(loop_mt["warmup_wait_extended_seconds"], ep_tel["warmup_wait_extended_seconds"])

    def test_standalone_gpu_probe_device_propagation_extends_episode_deadline(self) -> None:
        bench = _make_quad_target_bench("seam_probe_gpu@1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prog_dir = root / "prog"
            prog_dir.mkdir(parents=True)
            (prog_dir / "predictor.py").write_text("# stub\n", encoding="utf-8")

            def _fake_scen_runs(
                _pdir: Path,
                _stream: Any,
                scenarios: list[Any],
                *_a: Any,
                device: str = "cuda",
                **_kw: Any,
            ) -> list[Run]:
                return [
                    Run(
                        predicted=np.zeros(
                            (len(bench.task.target_names), len(bench.task.horizons), int(sc.ask.size)),
                            dtype=np.float64,
                        ),
                        status="ok",
                        errors=[],
                        fit_seconds=0.1,
                        seconds=18.0,
                        stderr="",
                        protocol=JUDGE_PROTOCOL,
                        model_tool_seconds=12.5,
                        warmup_wait_seconds=4.5,
                        model_tool_device_used=device,
                        model_tool_devices_used=[device],
                    )
                    for sc in scenarios
                ]

            with patch.object(
                tools_mod, "run_predictor_scenarios", side_effect=lambda *a, **kw: _fake_scen_runs(*a, device="cuda")
            ):
                probe_res_gpu = run_local_counterfactual_probes(
                    bench,
                    prog_dir,
                    _dummy_runtime(root),
                    limits=Limits(),
                    sample_size=2,
                )
            self.assertIsNotNone(probe_res_gpu)
            assert probe_res_gpu is not None
            self.assertEqual(probe_res_gpu.get("model_tool_device_used"), "cuda")
            self.assertEqual(probe_res_gpu.get("model_tool_devices_used"), ["cuda"])
            self.assertGreater(float(probe_res_gpu.get("model_tool_seconds", 0.0)), 0.0)
            self.assertGreater(float(probe_res_gpu.get("warmup_wait_seconds", 0.0)), 0.0)

            # Even with model_device="auto" and unset broker.effective_device, EpisodeTools recognizes GPU probe!
            auto_ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_device="auto"),
                broker=SimpleNamespace(effective_device=""),
            )
            dl0 = clock.now() + 600.0
            extended_calls: list[float] = []
            ep_dir = root / "ep_auto"
            (ep_dir / "work").mkdir(parents=True)
            tools = EpisodeTools(
                bench=bench,
                root=ep_dir,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                deadline=dl0,
                usage=dict,
                event=lambda *_: None,
                budget_minutes=10.0,
                model_context=auto_ctx,
                gpu_tool_extension_cb=extended_calls.append,
            )
            tools._record_report_devices(probe_res_gpu)
            tools._record_warmup_wait_seconds(probe_res_gpu.get("warmup_wait_seconds"))
            tools._record_model_tool_seconds(probe_res_gpu.get("model_tool_seconds"), report=probe_res_gpu)
            expected_total = float(probe_res_gpu["warmup_wait_seconds"]) + float(probe_res_gpu["model_tool_seconds"])
            self.assertAlmostEqual(sum(extended_calls), expected_total, places=3)
            self.assertAlmostEqual(tools.gpu_tool_extended_seconds, expected_total, places=3)

            # Pure-CPU probe compute does NOT extend deadline (only warmup_wait does)
            cpu_res = {**probe_res_gpu, "model_tool_device_used": "cpu", "model_tool_devices_used": ["cpu"]}
            cpu_calls: list[float] = []
            tools_cpu = EpisodeTools(
                bench=bench,
                root=ep_dir,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                deadline=dl0,
                usage=dict,
                event=lambda *_: None,
                budget_minutes=10.0,
                model_context=auto_ctx,
                gpu_tool_extension_cb=cpu_calls.append,
            )
            tools_cpu._record_report_devices(cpu_res)
            tools_cpu._record_model_tool_seconds(cpu_res.get("model_tool_seconds"), report=cpu_res)
            self.assertEqual(cpu_calls, [])
            self.assertEqual(tools_cpu.gpu_tool_extended_seconds, 0.0)


class TestV47SeamBDiscoveryMergeGatewayTieredTpsAndEvolverReaders(unittest.TestCase):
    """Seam B (WS-B <-> WS-E): include_discovery merge <-> evolver readers & tiered TPS isolation."""

    def test_run_evolver_merges_discovery_throttle_and_gpu_telemetry_without_clobber_into_loop(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "home").mkdir(parents=True, exist_ok=True)
            (root / "scratch").mkdir(parents=True, exist_ok=True)
            ledger_path = root / "ledger.sqlite"
            Ledger(ledger_path).close()
            inc = resolve("seed")
            suite = SuiteSpec(
                id="seam-b-suite",
                title="seam b suite",
                train=(bench.task.id,),
                holdout=(),
                gates=SuiteGates(),
            )
            mode_b_ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                    model_acquire_enabled=False,
                    model_device="cuda",
                ),
                artifacts=ArtifactStore(root / "arts"),
            )
            settings = EvolverSettings(model="test/m", minutes=10.0, tokens=100_000)
            view = {"seed": {"digest": inc.digest}, "incumbent": inc.digest, "rounds": [], "model_artifacts": []}

            disc_sess = _make_session(
                seconds=180.0,
                tokens=4000,
                answered_calls=3,
                extended_seconds=154.0,
                slow_wait_compensated_seconds=1.2,
                throttle_compensated_seconds=152.8,
                throttle_excess_seconds=180.0,
                active_stream_seconds=210.0,
                qualifying_output_tokens=1800,
                baseline_stream_tps=19.5,
                activity={
                    "sessions": 1,
                    "tool_calls": {"web_search": 2},
                    "model_tool_seconds": 30.0,
                    "gpu_tool_seconds": 25.0,
                    "gpu_tool_extended_seconds": 25.0,
                    "warmup_wait_seconds": 12.0,
                    "warmup_wait_extended_seconds": 12.0,
                },
            )
            disc_handoff = {
                "status": "complete",
                "records": [],
                "search_leads": [],
                "distinct_queries": 2,
                "sources_returned": 3,
                "session": disc_sess.to_dict(),
            }

            def _fake_run_agent(**kwargs: Any) -> Session:
                ev_tools = kwargs["tools"][0].handler.__self__
                ev_tools._record_model_telemetry(seconds=120.0, device="cuda")
                return _make_session(
                    seconds=420.0,
                    tokens=9000,
                    answered_calls=8,
                    extended_seconds=475.0,
                    throttle_compensated_seconds=475.0,
                    throttle_excess_seconds=510.0,
                    active_stream_seconds=420.0,
                    qualifying_output_tokens=3600,
                    baseline_stream_tps=None,
                    activity={"sessions": 1, "tool_calls": {}},
                )

            with (
                patch.object(evolver_mod, "discover_methods", return_value=(disc_handoff, disc_sess)),
                patch.object(evolver_mod, "run_agent", side_effect=_fake_run_agent),
                patch.object(evolver_mod, "make_gateway") as mk_gw,
                patch.object(ModelToolsContext, "ensure_broker", return_value=None),
            ):
                mk_gw.return_value = SimpleNamespace(
                    start=lambda: mk_gw.return_value,
                    close=lambda: None,
                    usage=lambda: {},
                    deadline=clock.now() + 600.0,
                    token_budget=100_000,
                    budget_hint_callback=None,
                    has_deepseek=True,
                    has_search=True,
                    has_free_search=True,
                )
                outcome = run_evolver(
                    run_id="evo-seam-b",
                    generation=1,
                    incumbent=inc,
                    suite=suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    view=view,
                    ledger_path=ledger_path,
                    settings=settings,
                    repeats=1,
                    episode_minutes=5.0,
                    episode_tokens=10_000,
                    model="test/m",
                    limits=Limits(),
                    method_research="autonomous",
                    model_context=mode_b_ctx,
                )

            sess = outcome["session"]
            # Decoupled 600/900/1200 LLM compensation merged cleanly (never clobbered by builder)
            self.assertAlmostEqual(sess["slow_wait_compensated_seconds"], 1.2, places=1)
            self.assertAlmostEqual(sess["throttle_compensated_seconds"], 627.8, places=1)
            self.assertAlmostEqual(sess["extended_seconds"], 629.0, places=1)
            self.assertLessEqual(sess["extended_seconds"], COMBINED_COMPENSATION_MAX_SECONDS)
            self.assertAlmostEqual(sess["throttle_excess_seconds"], 690.0, places=1)
            self.assertAlmostEqual(sess["active_stream_seconds"], 630.0, places=1)
            self.assertEqual(sess["qualifying_output_tokens"], 5400)
            self.assertAlmostEqual(sess["baseline_stream_tps"], 19.5, places=2)

            # GPU/model-tool telemetry from BOTH discovery & builder preserved across activity/session/outcome!
            self.assertAlmostEqual(outcome["model_tool_seconds"], 150.0, places=2)
            self.assertAlmostEqual(outcome["gpu_tool_seconds"], 145.0, places=2)
            self.assertAlmostEqual(outcome["gpu_tool_extended_seconds"], 145.0, places=2)
            self.assertAlmostEqual(outcome["warmup_wait_seconds"], 12.0, places=2)
            self.assertAlmostEqual(sess["gpu_tool_extended_seconds"], 145.0, places=2)
            self.assertAlmostEqual(sess["activity"]["gpu_tool_extended_seconds"], 145.0, places=2)

            # Loop reader + session_telemetry_dict parity
            ev_tel = Evolution._evolver_extra_telemetry(outcome, sess)
            self.assertAlmostEqual(ev_tel["model_tool_seconds"], 150.0, places=2)
            self.assertAlmostEqual(ev_tel["gpu_tool_seconds"], 145.0, places=2)
            self.assertAlmostEqual(ev_tel["gpu_tool_extended_seconds"], 145.0, places=2)
            exported = session_telemetry_dict(sess)
            self.assertAlmostEqual(exported["throttle_compensated_seconds"], 627.8, places=1)
            self.assertAlmostEqual(exported["extended_seconds"], 629.0, places=1)
            self.assertAlmostEqual(exported["baseline_stream_tps"], 19.5, places=2)

            # Cancelled path merges builder + discovery GPU extensions capped at GPU_TOOL_EXTENSION_MAX_SECONDS (900s)
            disc_big = _make_session(
                seconds=100.0,
                extended_seconds=300.0,
                throttle_compensated_seconds=300.0,
                activity={"model_tool_seconds": 500.0, "gpu_tool_seconds": 500.0, "gpu_tool_extended_seconds": 500.0},
            )

            def _fake_run_agent_cancelled(**kwargs: Any) -> Session:
                ev_tools = kwargs["tools"][0].handler.__self__
                ev_tools._gpu_tool_extension_cap = 900.0
                ev_tools._record_model_telemetry(seconds=600.0, device="cuda")
                err = Cancelled("cancelled mid-build")
                err.session = _make_session(
                    status="interrupted",
                    extended_seconds=400.0,
                    throttle_compensated_seconds=400.0,
                )
                raise err

            with (
                patch.object(evolver_mod, "discover_methods", return_value=(disc_handoff, disc_big)),
                patch.object(evolver_mod, "run_agent", side_effect=_fake_run_agent_cancelled),
                patch.object(evolver_mod, "make_gateway") as mk_gw,
                patch.object(ModelToolsContext, "ensure_broker", return_value=None),
            ):
                mk_gw.return_value = SimpleNamespace(
                    start=lambda: mk_gw.return_value,
                    close=lambda: None,
                    usage=lambda: {},
                    deadline=clock.now() + 600.0,
                    token_budget=100_000,
                    budget_hint_callback=None,
                    has_deepseek=True,
                    has_search=True,
                    has_free_search=True,
                )
                with self.assertRaises(Cancelled) as cancel_ctx:
                    run_evolver(
                        run_id="evo-seam-b-cancel",
                        generation=1,
                        incumbent=inc,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=settings,
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model="test/m",
                        limits=Limits(),
                        method_research="autonomous",
                        model_context=mode_b_ctx,
                    )
            csess = cancel_ctx.exception.session
            assert csess is not None
            self.assertAlmostEqual(csess.throttle_compensated_seconds, 700.0, places=1)
            self.assertAlmostEqual(csess.extended_seconds, 700.0, places=1)
            self.assertAlmostEqual(
                csess.activity["gpu_tool_extended_seconds"], GPU_TOOL_EXTENSION_MAX_SECONDS, places=2
            )

    def test_gateway_tiered_tps_isolates_c1_evolver_from_c16_episode_wave_through_runner_and_loop(self) -> None:
        pool = ("https", f"seam-b-tier-{id(self)}.local", 443, "")
        model = "seam-b-glm"
        # Calibrate c=1 (low tier) at 48 tok/s (solo evolver) and c=16 (high tier) at 18 tok/s (episode wave)
        tr_low = _throughput_tracker_for(pool, model, concurrency=1)
        tr_high = _throughput_tracker_for(pool, model, concurrency=16)
        for _ in range(15):
            tr_low.observe(48.0)
            tr_high.observe(18.0)
        self.assertGreater(float(tr_low.reference_tps() or 0.0), 40.0)
        self.assertAlmostEqual(float(tr_high.reference_tps() or 0.0), 18.0, places=1)

        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 400.0
            gw_ep = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "ep_wave.jsonl",
                deadline=t0 + 1200.0,
                stall_compensation_cap=900.0,
                model_ref=model,
            )
            try:
                # 6 episode wave calls at c=16 streaming at 16 tok/s (~160s total active stream)
                for idx in range(6):
                    s = t0 + idx * 35.0
                    gw_ep.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": "wave"}},
                            "seconds": 26.0,
                            "first_byte_seconds": 1.0,
                            "upstream_seconds": 26.0,
                            "usage": {"prompt_tokens": 500, "completion_tokens": 400, "total_tokens": 900},
                        },
                        started=s,
                        ended=s + 26.0,
                        pool_key=pool,
                        active_concurrency=16,
                    )
                # Trailing solo wrap-up call at c=1 (only 5s active stream) must NOT hijack dominant tier!
                gw_ep.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "solo"}},
                        "seconds": 5.5,
                        "first_byte_seconds": 0.5,
                        "upstream_seconds": 5.5,
                        "usage": {"prompt_tokens": 300, "completion_tokens": 240, "total_tokens": 540},
                    },
                    started=t0 + 250.0,
                    ended=t0 + 255.5,
                    pool_key=pool,
                    active_concurrency=1,
                )
                self.assertEqual(gw_ep.throughput_concurrency_tier, THROUGHPUT_TIER_HIGH)
                self.assertLess(float(gw_ep.baseline_stream_tps or 99.0), 22.0)
                self.assertEqual(gw_ep.throttle_compensated_seconds(include_ongoing=False), 0.0)
                gdict = gw_ep.to_dict()
                self.assertEqual(gdict["throughput_concurrency_tier"], THROUGHPUT_TIER_HIGH)
                self.assertFalse(
                    is_provider_starved({**gdict, "status": "timeout", "local_evaluations": 2}, budget_seconds=1200.0)
                )

                # Verify runner._gateway_telemetry() -> loop._episode_health_fields() preserves tier & baseline_tps
                gw_telem = runner_mod._gateway_telemetry(None, gw_ep)
                self.assertEqual(gw_telem["throughput_concurrency_tier"], THROUGHPUT_TIER_HIGH)
                health = _episode_health_fields(
                    {**gw_telem, "status": "finished", "exit_code": 0, "local_evaluations": 2, "submissions": 1},
                    budget_seconds=1200.0,
                )
                self.assertEqual(health["throughput_concurrency_tier"], THROUGHPUT_TIER_HIGH)
                self.assertAlmostEqual(health["baseline_stream_tps"], float(gw_telem["baseline_stream_tps"]), places=2)
                self.assertEqual(THROUGHPUT_TIER_LOW, "low")
            finally:
                gw_ep.close()


class TestV47SeamCBatchedMaskedTsfmWarmupToEvolverProjection(unittest.TestCase):
    """Seam C (WS-A <-> WS-E): grouped masked TSFM batching + warmup_wait -> evolver runtime projection."""

    def test_batched_masked_tsfm_and_warmup_wait_pass_evolver_projection_while_real_overflows_block(self) -> None:
        # 1) Verify real worker_main._run_tsfm_batch groups same-mask targets (y0, y1) + packs distinct-mask (y2, y3)
        #    with strict 0.0 leakage on masked future covariates
        n_items, seq_len, n_targets, max_h = 6, 16, 4, 2
        rng = np.random.default_rng(4703)
        windows = rng.normal(10.0, 1.0, size=(n_items, seq_len, n_targets + 4)).astype(np.float64)
        fut_base = rng.normal(1.0, 0.5, size=(n_items, max_h, 4)).astype(np.float64)
        # Target masks: y0 & y1 share {"a1"} -> G=2 multivar; y2 masks {"a0"} & y3 masks {"a2"} -> packed 2x6=12 univar!
        mask_param = {"y0": ["a1"], "y1": ["a1"], "y2": ["a0"], "y3": ["a2"]}
        tsfm_spec = {"targets": ["y0", "y1", "y2", "y3"], "horizons": [1, 2]}
        tsfm_params = {
            "batch_size": 32,
            "history_columns": ["y0", "y1", "y2", "y3", "a0", "a1", "a2", "a3"],
            "future_columns": ["a0", "a1", "a2", "a3"],
            "masked_future_columns": mask_param,
        }
        f2p_map = np.array([4, 5, 6, 7], dtype=np.int64)

        class _CountingChronosPipe:
            def __init__(self) -> None:
                self.calls: list[int] = []

            def predict_quantiles(self, inputs: list[dict[str, Any]], prediction_length: int, **_kw: Any) -> Any:
                self.calls.append(len(inputs))
                out_list: list[np.ndarray] = []
                for entry in inputs:
                    tgt = np.asarray(entry["target"], dtype=np.float64)
                    fc = entry.get("future_covariates") or {}
                    fut_sum = sum(float(np.mean(v)) for v in fc.values()) if fc else 0.0
                    if tgt.ndim == 2:
                        base_val = tgt[:, -1:] + 0.25 * fut_sum
                        arr = np.repeat(base_val[:, :, None], prediction_length, axis=1)
                        arr = np.repeat(arr, 3, axis=2)  # (G, H, Q)
                        out_list.append(arr)
                    else:
                        val = float(tgt[-1]) + 0.25 * fut_sum
                        arr = np.full((1, prediction_length, 3), val, dtype=np.float64)
                        out_list.append(arr)
                return out_list, None

        pipe_base = _CountingChronosPipe()
        with patch.object(wm_mod, "_load_chronos", return_value=pipe_base):
            fc_base, guard_base = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                tsfm_spec,
                device="cpu",
                future_covariates=fut_base,
                future_to_past_col_map=f2p_map,
                params=tsfm_params,
            )
        # 4 targets with 3 distinct masks ran in 2 main forward passes (G=2 multivar + packed 2*6=12 univar),
        # instead of 4 separate serialized passes!
        main_calls = [n for n in pipe_base.calls if n >= n_items]
        self.assertEqual(len(main_calls), 2, f"expected 2 main passes, got {pipe_base.calls}")
        self.assertEqual(guard_base.get("chronos_mode"), "grouped_multivar")
        self.assertEqual(fc_base.shape, (n_items, n_targets, max_h))

        # Perturb masked future channel a1 (index 1) by +500.0 -> y0 & y1 MUST have EXACT 0.0 change (y2, y3 change!)
        fut_pert = fut_base.copy()
        fut_pert[:, :, 1] += 500.0
        pipe_pert = _CountingChronosPipe()
        with patch.object(wm_mod, "_load_chronos", return_value=pipe_pert):
            fc_pert, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                tsfm_spec,
                device="cpu",
                future_covariates=fut_pert,
                future_to_past_col_map=f2p_map,
                params=tsfm_params,
            )
        self.assertEqual(float(np.max(np.abs(fc_pert[:, 0, :] - fc_base[:, 0, :]))), 0.0)
        self.assertEqual(float(np.max(np.abs(fc_pert[:, 1, :] - fc_base[:, 1, :]))), 0.0)
        self.assertGreater(float(np.max(np.abs(fc_pert[:, 2, :] - fc_base[:, 2, :]))), 50.0)
        self.assertGreater(float(np.max(np.abs(fc_pert[:, 3, :] - fc_base[:, 3, :]))), 50.0)

        # Perturb masked future channel a0 (index 0) by +500.0 -> y2 MUST have EXACT 0.0 change!
        fut_pert_a0 = fut_base.copy()
        fut_pert_a0[:, :, 0] += 500.0
        with patch.object(wm_mod, "_load_chronos", return_value=_CountingChronosPipe()):
            fc_pert_a0, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                tsfm_spec,
                device="cpu",
                future_covariates=fut_pert_a0,
                future_to_past_col_map=f2p_map,
                params=tsfm_params,
            )
        self.assertEqual(float(np.max(np.abs(fc_pert_a0[:, 2, :] - fc_base[:, 2, :]))), 0.0)
        self.assertGreater(float(np.max(np.abs(fc_pert_a0[:, 3, :] - fc_base[:, 3, :]))), 50.0)

        # 2) Broker/judge warmup_wait_seconds report flows into evolver._project_hidden_runtime & validator cleanly!
        bench = _make_quad_target_bench()
        limits = Limits(total_seconds=300.0)
        n_local = bench.stage(LOCAL_STAGE).size
        n_hidden = bench.stage(SCORED_STAGE).size
        self.assertGreater(n_local, 0)
        self.assertGreater(n_hidden, 0)

        # Live gh1_mode_b contention shape: 165s warmup_wait + 62s batched GPU compute + 3.8s python = 230.8s wall
        ev_ok = _make_stage_eval(bench.stage(LOCAL_STAGE), 0.35)
        run_ok = Run(
            predicted=np.zeros((4, 2, n_local), dtype=np.float64),
            status="ok",
            errors=[],
            fit_seconds=2.0,
            seconds=230.8,
            stderr="",
            protocol=JUDGE_PROTOCOL,
            model_tool_seconds=62.0,
            warmup_wait_seconds=165.0,
            python_seconds=3.8,
            model_cache_hits=max(0, n_local - 1),
            model_cache_misses=1,
            median_ms_per_origin=28.0,
            model_tool_device_used="cuda",
            model_tool_devices_used=["cuda"],
        )
        rep_ok = report_of(bench, ev_ok, run_ok)
        # Ensure hidden >> local ratio (4x) mirrors gh1_mode_b 48 -> 192 projection
        with patch.object(
            bench,
            "stage",
            side_effect=lambda name: SimpleNamespace(size=48 if name == LOCAL_STAGE else 192),
        ):
            proj = _project_hidden_runtime({bench.task.id: rep_ok}, [bench], limits=limits, mode_b=True)
        self.assertEqual(proj["blockers"], [])
        active_budget, _, _ = _mode_b_judge_active_budget(limits)
        self.assertEqual(active_budget, 900.0)
        self.assertLess(float(proj["worst_projected_hidden_seconds"]), 20.0)
        self.assertLess(float(proj["worst_projected_hidden_active_seconds"]), 100.0)

        # Validator also subtracts warmup_wait_seconds before slow_no_warmup_cap & python fallback checks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            tools = EvolverTools(
                root=root,
                incumbent=inc,
                names=("a",),
                tag="seam-c",
                smoke=bench,
                runtime=_dummy_runtime(root),
                limits=limits,
                forbidden=(),
                deadline=clock.now() + 3600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                episode_minutes=10.0,
                model_context=ModelToolsContext(
                    config=ModelToolsConfig(model_tools_enabled=True, model_device="cuda")
                ),
            )
            rep_no_py = {k: v for k, v in rep_ok.items() if k != "python_seconds"}
            rep_no_py["model_cache_hits"] = 0  # exercise slow_no_warmup_cap branch with warmup_wait_seconds=165s!
            v_blockers, _v_warns = tools._validate_template_runtime_and_quadratic_blockers(
                {bench.task.id: rep_no_py},
            )
            self.assertEqual(v_blockers, [])

        # Contrast: true uncached Mode B GPU compute exceeding 945s active budget STILL hard-blocks!
        rep_slow_gpu = {
            **rep_ok,
            "seconds": 280.0,
            "warmup_wait_seconds": 10.0,
            "model_tool_seconds": 265.0,
            "python_seconds": 5.0,
            "median_ms_per_origin": 5200.0,
            "model_cache_hits": 0,
            "model_cache_misses": 48,
        }
        with patch.object(
            bench,
            "stage",
            side_effect=lambda name: SimpleNamespace(size=48 if name == LOCAL_STAGE else 192),
        ):
            proj_bad_gpu = _project_hidden_runtime({bench.task.id: rep_slow_gpu}, [bench], limits=limits, mode_b=True)
        self.assertTrue(any("Mode B 活跃计算" in b for b in proj_bad_gpu["blockers"]), proj_bad_gpu)

        # Contrast: true pathological Python loop exceeding 315s STILL hard-blocks!
        rep_slow_py = {
            **rep_ok,
            "seconds": 120.0,
            "warmup_wait_seconds": 10.0,
            "model_tool_seconds": 5.0,
            "python_seconds": 105.0,
            "median_ms_per_origin": 2100.0,
        }
        with patch.object(
            bench,
            "stage",
            side_effect=lambda name: SimpleNamespace(size=48 if name == LOCAL_STAGE else 192),
        ):
            proj_bad_py = _project_hidden_runtime({bench.task.id: rep_slow_py}, [bench], limits=limits, mode_b=True)
        self.assertTrue(any("纯 Python" in b for b in proj_bad_py["blockers"]), proj_bad_py)


class TestV47SeamDRunnerSkipJudgeToLoopRetriesZvpAndRelay(unittest.TestCase):
    """Seam D (WS-C <-> WS-D): runner skips hidden judge on infra-invalid <-> loop retries, ZVP & relay parity."""

    def test_runner_skips_judge_steady_on_crashed_and_error_and_loop_retries_cleanly(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "home").mkdir(parents=True, exist_ok=True)
            (root / "scratch").mkdir(parents=True, exist_ok=True)
            ledger_path = root / "ledger.sqlite"
            Ledger(ledger_path).close()
            inc = resolve("seed")
            suite = SimpleNamespace(
                id="seam-d",
                title="seam d",
                train=[bench.task.id],
                holdout=[],
                digest="sd_seam_d",
                gates=SuiteGates(),
                tasks=lambda _: [bench.task],
            )
            cfg = EvolveConfig(
                suite="seam-d",
                generations=1,
                candidates=1,
                repeats=1,
                minutes=5.0,
                tokens=10_000,
                retries=2,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, ledger_path)
            evo.benches = {bench.task.id: bench}

            attempt_idx = [0]
            judge_calls: list[str] = []

            def _fake_run_agent(**kwargs: Any) -> Session:
                attempt_idx[0] += 1
                idx = attempt_idx[0]
                if idx == 1:
                    on_close = kwargs.get("on_close")
                    if callable(on_close):
                        on_close()
                    return _make_session(status="crashed", exit_code=1, stderr_tail="dsh segfault")
                if idx == 2:
                    on_close = kwargs.get("on_close")
                    if callable(on_close):
                        on_close()
                    return _make_session(status="error", exit_code=1, answered_calls=0, stderr_tail="spawn error")
                # Attempt 3 succeeds with a valid submitted predictor
                ep_tools = kwargs["tools"][0].handler.__self__
                work_pred = ep_tools.root / "work" / "predictor.py"
                work_pred.write_text(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): pass\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                    encoding="utf-8",
                )
                sub_dir = ep_tools.root / "submissions" / "1"
                sub_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(work_pred, sub_dir / "predictor.py")
                ep_tools.submissions.append(
                    {
                        "n": 1,
                        "program": str(sub_dir),
                        "digest": "sub_ok_dig",
                        "local": {"score": 0.42, "status": "ok", "coverage": 1.0},
                        "local_selection": {"passed": True, "candidate_score": 0.42},
                    }
                )
                on_close = kwargs.get("on_close")
                if callable(on_close):
                    on_close()
                return _make_session(status="finished", exit_code=0, answered_calls=3)

            def _fake_judge_steady(
                b: Bench,
                _prog: Path,
                stage: str,
                *_a: Any,
                **_kw: Any,
            ) -> tuple[dict[str, Any], Evaluation]:
                judge_calls.append(stage)
                ev = _make_stage_eval(b.stage(stage), 0.42)
                rep = report_of(b, ev, None, protocol=JUDGE_PROTOCOL)
                rep["status"] = "ok"
                return rep, ev

            def _make_patched_run_episode(agent_side_effect: Any) -> Any:
                def _wrapped(ep_cfg: EpisodeConfig, lp: Path, **kw: Any) -> dict[str, Any]:
                    gw_real = Gateway(
                        key=None,
                        token="tok",
                        log_path=root / f"gw_{attempt_idx[0]}.jsonl",
                        deadline=clock.now() + 300.0,
                    )
                    try:
                        with (
                            patch.object(runner_mod, "discover_runtime", return_value=_dummy_runtime(root)),
                            patch.object(runner_mod, "ecogym_home", return_value=root / "home"),
                            patch.object(runner_mod, "scratch_root", return_value=root / "scratch"),
                            patch.object(runner_mod, "resolve", return_value=inc),
                            patch.object(runner_mod, "starting_program", return_value=None),
                            patch.object(runner_mod, "make_gateway", return_value=gw_real),
                            patch.object(runner_mod, "run_agent", side_effect=agent_side_effect),
                            patch.object(runner_mod, "judge_steady", side_effect=_fake_judge_steady),
                        ):
                            return run_episode(ep_cfg, lp, **kw)
                    finally:
                        gw_real.close()

                return _wrapped

            snap = SimpleNamespace(until=0.0, guidance={bench.task.id: "g0"})
            with patch.object(loop_mod, "run_episode", side_effect=_make_patched_run_episode(_fake_run_agent)):
                entry = evo._episode(
                    "run-seam-d",
                    1,
                    inc,
                    "candidate",
                    "cand_a",
                    bench.task,
                    0,
                    snap,
                    "plan-1",
                    1,
                )

            # Attempt 1 (crashed) & Attempt 2 (error) skipped judge_steady; Attempt 3 (finished) judged ONCE!
            self.assertEqual(attempt_idx[0], 3, entry)
            self.assertEqual(judge_calls, [SCORED_STAGE])
            self.assertEqual(entry["status"], "finished")
            self.assertAlmostEqual(float(entry["score"]), 0.42, places=3)
            self.assertTrue(entry.get("predictions_digest"))

            # Verify persistent crash exhausts retries with 0 judge_steady calls and score=None
            judge_calls.clear()
            attempt_idx[0] = 0

            def _always_crash(**_kw: Any) -> Session:
                attempt_idx[0] += 1
                return _make_session(status="crashed", exit_code=1, stderr_tail="boom")

            with patch.object(loop_mod, "run_episode", side_effect=_make_patched_run_episode(_always_crash)):
                crashed_entry = evo._episode(
                    "run-seam-d-crash",
                    1,
                    inc,
                    "candidate",
                    "cand_crash",
                    bench.task,
                    0,
                    snap,
                    "plan-2",
                    1,
                )
            self.assertEqual(attempt_idx[0], 3)  # 1 initial + 2 retries
            self.assertEqual(judge_calls, [])  # 0 wasted hidden judge_steady calls!
            self.assertEqual(crashed_entry["status"], "crashed")
            self.assertIsNone(crashed_entry["score"])
            self.assertIsNone(crashed_entry["predictions_digest"])

    def test_crashed_skipped_episodes_coexist_with_zvp_attribution_and_split_lane_relay_parity(self) -> None:
        # 1) ZVP attribution coexists cleanly with crashed (score=None) entries
        frame = synthetic_frame()
        t_a = synthetic_task()
        t_b = replace(t_a, id="seam_b@1")
        b_a = Bench(t_a, frame, optimization=["A"])
        b_b = Bench(t_b, frame, optimization=["A"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "home").mkdir(parents=True, exist_ok=True)
            (root / "scratch").mkdir(parents=True, exist_ok=True)
            ledger_path = root / "ledger.sqlite"
            Ledger(ledger_path).close()
            suite = SimpleNamespace(
                id="zvp-seam",
                title="zvp seam",
                train=[t_a.id, t_b.id],
                holdout=[],
                digest="sd_zvp_seam",
                gates=SuiteGates(),
                tasks=lambda _: [t_a, t_b],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(
                    EvolveConfig(suite="zvp-seam", generations=1, candidates=1, repeats=1),
                    ledger_path,
                )
            evo.benches = {t_a.id: b_a, t_b.id: b_b}
            ev_a = _make_stage_eval(b_a.stage(SCORED_STAGE), 0.36)
            ev_b = _make_stage_eval(b_b.stage(SCORED_STAGE), 0.28)
            eval_map = {"ep_real_a": ev_a, "ep_inc_b": ev_b}

            crashed_skip_entry = {
                "episode": "ep_crashed_a",
                "status": "crashed",
                "score": None,
                "predictions": None,
                "predictions_digest": None,
                "score_stage": SCORED_STAGE,
                "judge_protocol": JUDGE_PROTOCOL,
                "replicate": 0,
            }
            real_a_entry = {
                "episode": "ep_real_a",
                "status": "finished",
                "score": 0.36,
                "predictions": "pred_a.npz",
                "predictions_digest": "dig_a",
                "score_stage": SCORED_STAGE,
                "score_status": "ok",
                "judge_protocol": JUDGE_PROTOCOL,
                "replicate": 0,
            }
            inc_b_entry = {
                "episode": "ep_inc_b",
                "task": t_b.id,
                "role": "incumbent",
                "harness": "inc_dig",
                "status": "finished",
                "score": 0.28,
                "predictions": "pred_b.npz",
                "predictions_digest": "dig_b",
                "score_stage": SCORED_STAGE,
                "score_status": "ok",
                "judge_protocol": JUDGE_PROTOCOL,
                "replicate": 0,
            }
            zvp_b_entry = build_zvp_compute_skip_entry(
                cand_name="cand_zvp",
                cand_digest="cand_dig",
                task_id=t_b.id,
                rep_idx=0,
                incumbent_entry=inc_b_entry,
                provenance={"candidate_program_digest": "prog_c"},
                guidance="g0",
                default_score_stage=SCORED_STAGE,
                default_judge_protocol=JUDGE_PROTOCOL,
            )

            with patch.object(
                evo,
                "_evaluation",
                side_effect=lambda ent: eval_map[
                    str(ent.get("paired_incumbent_episode") or ent.get("episode") or "")
                ],
            ):
                attr_a, _ = evo._episode_attribution([crashed_skip_entry, real_a_entry], "prog_c", expected_repeats=1)
                attr_b, starts_b = evo._episode_attribution(
                    [crashed_skip_entry, zvp_b_entry], "prog_c", expected_repeats=1
                )

            self.assertEqual(attr_a["episode_count"], 1)
            self.assertAlmostEqual(float(attr_a["episode_mean"]), 0.36, places=4)
            self.assertFalse(attr_a.get("zvp_attributed", False))
            self.assertEqual(attr_b["episode_count"], 1)
            self.assertAlmostEqual(float(attr_b["episode_mean"]), 0.28, places=4)
            self.assertTrue(attr_b["zvp_attributed"])
            self.assertEqual(starts_b, [])

        # 2) Split-lane relay ranking + select_finalists handles crashed (score=None) episode cleanly
        #    while preserving V47-RC-3 full 1.0*VOI alignment & eff_feas_dom neutralization!
        ft_row = {
            "name": "r1a_ft",
            "candidate": "r1a_ft",
            "label": "g1r1a",
            "digest": "dig_ft",
            "behavior": "beh_ft",
            "eval_lane": "fast_track",
            "feasible": True,
            "probe_feasible": True,
            "diag_feasible": True,
            "incumbent_feasible": False,
            "feasibility_dominates_incumbent": True,
            "beats_incumbent": True,
            "paired": 2,
            "total_tasks": 2,
            "better": 2,
            "win_rate": 1.0,
            "mean_score": 0.24,
            "incumbent_mean": 0.0,
            "mean_delta": 0.24,
            "hl_delta": 0.24,
            "robust_delta": 0.24,
            "min_delta": 0.20,
            "probe_deficit": 0.0,
            "probe_pass_rate": 0.90,
            "task_deltas": [
                {"task": t_a.id, "incumbent": 0.0, "candidate": 0.24, "delta": 0.24},
                {"task": t_b.id, "incumbent": 0.0, "candidate": 0.24, "delta": 0.24},
            ],
        }
        ag_row = {
            "name": "r2b_modeb",
            "candidate": "r2b_modeb",
            "label": "g1r2b",
            "digest": "dig_ag",
            "behavior": "beh_ag",
            "eval_lane": "agent",
            "feasible": True,
            "probe_feasible": True,
            "diag_feasible": True,
            "incumbent_feasible": True,
            "feasibility_dominates_incumbent": False,
            "beats_incumbent": True,
            "paired": 2,
            "total_tasks": 2,
            "better": 2,
            "win_rate": 1.0,
            "mean_score": 0.33,
            "incumbent_mean": 0.28,
            "mean_delta": 0.05,
            "hl_delta": 0.05,
            "robust_delta": 0.05,
            "min_delta": 0.02,
            "probe_deficit": 0.0,
            "probe_pass_rate": 1.0,
            "task_deltas": [
                {"task": t_a.id, "incumbent": 0.28, "candidate": 0.33, "delta": 0.05},
                {"task": t_b.id, "incumbent": 0.28, "candidate": 0.33, "delta": 0.05},
            ],
        }
        merged = _merge_split_lane_rankings(
            [ft_row],
            [ag_row],
            constraints_active=True,
            task_cap=0.03,
            incumbent_voi_offset=0.28,
        )
        self.assertEqual(merged[0]["name"], "r2b_modeb")

        stage_rec = {
            "stage": 1,
            "tasks": [t_a.id, t_b.id],
            "fast_track": False,
            "split_lane": True,
            "incumbent_voi_offset": 0.28,
            "candidates": [
                {
                    "name": "r1a_ft",
                    "label": "g1r1a",
                    "digest": "dig_ft",
                    "behavior": "beh_ft",
                    "status": "ok",
                    "ok": True,
                    "eval_lane": "fast_track",
                    "diff_class": "code_changed",
                },
                {
                    "name": "r2b_modeb",
                    "label": "g1r2b",
                    "digest": "dig_ag",
                    "behavior": "beh_ag",
                    "status": "ok",
                    "ok": True,
                    "eval_lane": "agent",
                    "diff_class": "code_changed",
                },
            ],
            "ranking": merged,
            "episodes": [
                {
                    "role": "candidate",
                    "candidate": "r2b_modeb",
                    "harness": "dig_ag",
                    "task": t_a.id,
                    "status": "crashed",
                    "score": None,
                    "scored": {},
                    "predictions": None,
                },
                {
                    "role": "incumbent",
                    "task": t_a.id,
                    "status": "finished",
                    "score": 0.0,
                    "score_status": "ok",
                    "fast_track": True,
                },
                {
                    "role": "incumbent",
                    "task": t_a.id,
                    "status": "finished",
                    "score": 0.28,
                    "score_status": "ok",
                    "fast_track": False,
                },
            ],
        }
        finalists = select_finalists(
            [stage_rec],
            limit=1,
            incumbent_is_naive_template=True,
            incumbent_voi_offset=0.28,
            include_protected_fast_track=True,
        )
        self.assertEqual(finalists[0]["name"], "r2b_modeb")
        self.assertAlmostEqual(float(finalists[0]["relay_origin"]["incumbent_voi_offset"]), 0.28, places=4)
        self.assertTrue(
            any(
                f.get("name") == "r1a_ft" and f.get("fast_track_only_gate")
                for f in finalists
            ),
            finalists,
        )


class TestV47OrderIndependenceAndCorePurity(unittest.TestCase):
    """Verify _GLOBAL_BROKER isolation & strict core purity across all V47 workstreams."""

    def test_v44_builtin_sequence_ood_warning_isolated_when_global_broker_prepopulated(self) -> None:
        from tests.ecogym.test_v44_wsb_evolver_capabilities_lessons_hooks import (
            TestV44WSBPF22ShortPanelHiddenSteeringOnlineAdaptAndNR7a,
        )

        class _PoisonGlobalBroker:
            _closed = False

            def train_standalone(self, **_kw: Any) -> dict[str, Any]:
                raise AssertionError("Leak! Test bypassed ctx.ensure_broker mock and hit _GLOBAL_BROKER!")

        prev = broker_mod._GLOBAL_BROKER
        broker_mod._GLOBAL_BROKER = _PoisonGlobalBroker()  # type: ignore[assignment]
        try:
            case = TestV44WSBPF22ShortPanelHiddenSteeringOnlineAdaptAndNR7a(
                "test_builtin_sequence_ood_warning_runs_online_adaptation_and_custom_catastrophic_uq_warns"
            )
            case.test_builtin_sequence_ood_warning_runs_online_adaptation_and_custom_catastrophic_uq_warns()
        finally:
            broker_mod._GLOBAL_BROKER = prev

    def test_validate_core_purity_clean(self) -> None:
        from scripts.build_colab_release import validate_core_purity

        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
