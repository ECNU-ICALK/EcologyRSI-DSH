"""V46 Wave-2 cross-workstream integration seam tests (Seams A, B, C, and D).

Covers:
- Seam A (WS-3 evolver.py <-> WS-4 loop.py + harness/modules.py):
  - Exact telemetry flow (`budget_seconds`, `model_tool_seconds`, `gpu_tool_seconds`,
    `gpu_tool_extended_seconds`, `screen_seconds`) from `run_evolver()` (normal, Cancelled,
    and AgentCrashed paths) into `loop.py` `evolver_finished` events.
  - Shared `modules_tree_digest` parity (`evolver.py` `check()` -> `loop.py` `_candidate_record()`
    & `_candidate_fp_keys()`) and `module_load_errors` propagation.
- Seam B (WS-2 broker.py <-> judge.py / tools.py / WS-1 runner.py / WS-4 loop.py):
  - `warmup_wait_seconds` vs `gpu_compute_seconds` separation prevents 3x lock-wait inflation
    of `model_tool_seconds` on `report_of()`, `EpisodeTools`, `episode_finished`, and
    `round_finished`, while preserving full RPC wall-time exclusion from `python_seconds` and
    surfacing `warmup_wait_seconds` cleanly alongside `model_tool_seconds`.
  - Shared RPC responses in `broker._handle_judge_call_in_scope` include timing separation.
- Seam C (WS-2 client_shim.py per-target `mask_future_columns` <-> WS-3 evolver.py Mode B
  guidance & `module_runner.py` schema-renaming invariance probe):
  - Mode B evolver `brief()` (<= 10,000 chars), `probe_pretrained_model` tool schema,
    `evidence/model_artifacts.md`, `workspace.py` task brief, and `client_shim.py` docstrings
    all document per-target `mask_future_columns={target_col: [col, ...]}` with zero core-purity
    violations.
  - Real `run_schema_renaming_invariance_probe()` passes on templates passing per-target
    `mask_future_columns` dicts to `forecast_tsfm` and `forecast_tsfm_batch`, with true
    per-target masking semantics in the Mode B stub.
- Seam D (WS-1 runner.py/agent.py `stderr_tail` <-> WS-4 loop.py / verify.py / fold.py):
  - `stderr_tail` on `episode_finished` (top-level & `stats`) and `evolver_finished` never
    breaks `Ledger`, `fold()`, `spending()`, `summary()`, `classify_episode_outcome()`, or
    `verify._holdout_episode_infra_valid()`.
"""

from __future__ import annotations

import ast
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import judge as judge_mod
from ecogym.episodes.agent import AgentCrashed, Cancelled, Session
from ecogym.episodes.judge import Limits, Run, report_of
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext, client_shim
from ecogym.episodes.models.broker import ModelBroker
from ecogym.episodes.module_runner import run_schema_renaming_invariance_probe
from ecogym.episodes.runner import (
    _episode_model_tool_telemetry,
    classify_episode_outcome,
)
from ecogym.episodes.sandbox import Runtime, discover_runtime
from ecogym.episodes.tools import DEFAULT_LOCAL_SELECTION, EpisodeTools
from ecogym.episodes.workspace import SCORED_STAGE, predictor_spec, task_brief
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _aggregate_smoke_model_telemetry,
    _build_runtime_speedup_meta,
    _estimate_prefix_action_policy,
    _render_mode_b_contract_and_blueprint_section,
    _verified_runtime_speedup,
    brief,
    calibration_fit_prefix_data,
    run_evolver,
)
from ecogym.evolution.fold import fold, spending, summary
from ecogym.evolution.loop import (
    Evolution,
    _aggregate_entries_model_tool_seconds,
    _candidate_fp_keys,
    _extract_episode_model_tool_seconds,
    _extract_fast_track_model_telemetry,
    _fast_track_worker_limit,
    _runtime_speedup_meta_verified,
    _safe_modules_digest,
)
from ecogym.evolution.verify import _holdout_episode_infra_valid
from ecogym.harness import Harness
from ecogym.harness.modules import modules_tree_digest
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates, SuiteSpec


def _current_runtime() -> Runtime:
    return discover_runtime()


def _make_dual_target_bench(task_id: str = "seam_ctrl@1") -> Bench:
    n = 240
    t = np.arange(10_000, 10_000 + n, dtype=np.int64)
    rng = np.random.default_rng(42)
    a0 = rng.normal(0.0, 1.0, size=n)
    a1 = rng.normal(0.0, 1.0, size=n)
    y0 = np.cumsum(rng.normal(0.0, 0.05, size=n)) + 0.3 * a0
    y1 = np.cumsum(rng.normal(0.0, 0.05, size=n)) + 0.3 * a1
    specs = {
        "y0": ColumnSpec("y0", "target", "u"),
        "y1": ColumnSpec("y1", "target", "u"),
        "a0": ColumnSpec("a0", "action", "u"),
        "a1": ColumnSpec("a1", "action", "u"),
    }
    frame = Frame.build(
        "seam_ctrl",
        "1h",
        [("A", t, {"y0": y0, "y1": y1, "a0": a0, "a1": a1})],
        specs,
    )
    task = TaskSpec(
        id=task_id,
        title="synthetic dual-target control",
        dataset="seam_ctrl",
        episodes=("A",),
        targets=(Target("y0", 1.0, lo=None, hi=None), Target("y1", 1.0, lo=None, hi=None)),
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
    )
    return Bench(task, frame, optimization=["A"])


def _make_harness_with_modules(base: Path, name: str, impl_body: str | None) -> Harness:
    hdir = base / name
    (hdir / "template").mkdir(parents=True, exist_ok=True)
    (hdir / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "test harness {name}"\n\n[agent]\nmodel = "test/m"\n',
        encoding="utf-8",
    )
    (hdir / "instructions.md").write_text("Follow protocol.\n", encoding="utf-8")
    (hdir / "template" / "predictor.py").write_text(
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history, future=None):\n"
        "        return None\n"
        "    def forecast(self, history, future=None):\n"
        "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
        encoding="utf-8",
    )
    if impl_body is not None:
        mdir = hdir / "modules" / "m_helper"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "module.toml").write_text(
            'schema = "ecogym.module/1"\n'
            'id = "m_helper"\n'
            'scope = "predictor"\n'
            'kind = "feature_transform"\n'
            'entrypoint = "impl:helper"\n'
            'summary = "helper"\n'
            'timeout_ms = 2000\n\n'
            "[contract]\n"
            'inputs = "x"\n'
            'outputs = "y"\n'
            'invariants = ["finite"]\n\n'
            "[attribution]\n"
            'root_cause_class = "feature_representation"\n'
            'evidence_ref = "g1"\n',
            encoding="utf-8",
        )
        (mdir / "impl.py").write_text(impl_body, encoding="utf-8")
        (mdir / "contract_test.py").write_text(
            "def run_contract_test():\n    return True\n",
            encoding="utf-8",
        )
    return Harness.load(hdir)


def _fake_mode_b_context(
    *,
    pretrained: bool = True,
    training: bool = True,
    acquire: bool = True,
    device: str = "cuda",
) -> ModelToolsContext:
    cfg = ModelToolsConfig(
        model_tools_enabled=True,
        model_pretrained_enabled=pretrained,
        model_training_enabled=training,
        model_acquire_enabled=acquire,
        model_device=device,
        enabled_models=("chronos2_cov", "tabm", "dlinear_revin"),
        model_train_seconds=180.0,
        model_max_trains_per_gen=3,
    )
    return ModelToolsContext(
        config=cfg,
        allowed_models=("chronos2_cov", "tabm", "dlinear_revin"),
        broker=None,
        cache=None,
        artifacts=None,
        run_id="seam-test",
        generation=1,
    )


class TestV46SeamAEvolverToLoopTelemetryAndModules(unittest.TestCase):
    """Seam A: evolver.py <-> loop.py telemetry keys, modules_digest, and module_load_errors."""

    def test_evolver_gpu_budget_telemetry_flows_to_loop_normal_cancelled_and_crashed(self) -> None:
        bench = _make_dual_target_bench()
        suite = SuiteSpec(
            id="seam_suite", title="seam", train=(bench.task.id,), holdout=(), gates=SuiteGates()
        )
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            inc = _make_harness_with_modules(tpath, "inc", None)
            ledger_path = tpath / "ledger.sqlite"
            with Ledger(ledger_path) as led:
                led.append(
                    "evo-seam-a",
                    "evolve_started",
                    {
                        "suite": {"id": "seam_suite", "train": [bench.task.id], "holdout": []},
                        "seed": {"name": inc.name, "digest": inc.digest},
                        "config": {"generations": 1},
                    },
                )
                view_a = fold(led.events("evo-seam-a"))
            mode_b_ctx = _fake_mode_b_context(device="cuda")
            settings = EvolverSettings(model="test/m", minutes=10.0, tokens=100_000, candidates=1)

            def _make_fake_session(*, status: str, stderr_tail: str = "") -> Session:
                return Session(
                    status=status,
                    exit_code=0 if status == "finished" else 1,
                    killed=False,
                    seconds=42.0,
                    tokens=1200,
                    metered_tokens=1000,
                    llm_calls=2,
                    answered_calls=2 if status != "error" else 0,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="done",
                    trajectory={},
                    activity={},
                    stderr_tail=stderr_tail,
                )

            # 1) Normal run_evolver exit: simulate Mode B GPU tool usage inside run_agent
            def _fake_run_agent_normal(**kwargs):
                tools_list = kwargs["tools"]
                ev_tools = tools_list[0].handler.__self__
                gw = kwargs["gateway"]
                dl_before = gw.deadline
                ev_tools._record_model_telemetry(seconds=120.0, device="cuda")
                self.assertAlmostEqual(gw.deadline - dl_before, 120.0, places=3)
                return _make_fake_session(status="finished")

            with (
                patch.object(evolver_mod, "run_agent", side_effect=_fake_run_agent_normal),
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
                    has_deepseek=False,
                    has_search=False,
                )
                outcome = run_evolver(
                    run_id="evo-seam-a",
                    generation=1,
                    incumbent=inc,
                    suite=suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    view=view_a,
                    ledger_path=ledger_path,
                    settings=settings,
                    repeats=1,
                    episode_minutes=5.0,
                    episode_tokens=10_000,
                    model="test/m",
                    limits=Limits(),
                    method_research="internal",
                    model_context=mode_b_ctx,
                )

            self.assertEqual(outcome["budget_seconds"], 600.0)
            self.assertEqual(outcome["model_tool_seconds"], 120.0)
            self.assertEqual(outcome["gpu_tool_seconds"], 120.0)
            self.assertEqual(outcome["gpu_tool_extended_seconds"], 120.0)
            self.assertEqual(outcome["session"]["budget_seconds"], 600.0)

            ev_tel = Evolution._evolver_extra_telemetry(outcome, outcome["session"])
            self.assertEqual(ev_tel["budget_seconds"], 600.0)
            self.assertEqual(ev_tel["model_tool_seconds"], 120.0)
            self.assertEqual(ev_tel["gpu_tool_seconds"], 120.0)
            self.assertEqual(ev_tel["gpu_tool_extended_seconds"], 120.0)
            self.assertEqual(ev_tel["device_used"], "cuda")

            # 2) Cancelled exit: GPU telemetry must survive onto error.session -> _evolver_extra_telemetry!
            def _fake_run_agent_cancelled(**kwargs):
                ev_tools = kwargs["tools"][0].handler.__self__
                ev_tools._record_model_telemetry(seconds=95.0, device="cuda")
                err = Cancelled("stopped")
                err.session = _make_fake_session(status="interrupted")
                raise err

            with (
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
                    has_deepseek=False,
                    has_search=False,
                )
                with self.assertRaises(Cancelled) as c_ctx:
                    run_evolver(
                        run_id="evo-seam-a",
                        generation=1,
                        incumbent=inc,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view_a,
                        ledger_path=ledger_path,
                        settings=settings,
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model="test/m",
                        limits=Limits(),
                        method_research="internal",
                        model_context=mode_b_ctx,
                    )
            cancel_tel = Evolution._evolver_extra_telemetry(
                {}, c_ctx.exception.session.to_dict(), budget_seconds=600.0
            )
            self.assertEqual(cancel_tel["budget_seconds"], 600.0)
            self.assertEqual(cancel_tel["model_tool_seconds"], 95.0)
            self.assertEqual(cancel_tel["gpu_tool_seconds"], 95.0)
            self.assertEqual(cancel_tel["gpu_tool_extended_seconds"], 95.0)

            # 3) AgentCrashed exit: GPU telemetry AND scrubbed stderr_tail survive to evolver_finished!
            def _fake_run_agent_crashed(**kwargs):
                ev_tools = kwargs["tools"][0].handler.__self__
                ev_tools._record_model_telemetry(seconds=55.0, device="cuda")
                sess_c = _make_fake_session(status="error", stderr_tail="FATAL: dsh OOM at startup")
                raise AgentCrashed("crashed", sess_c)

            with (
                patch.object(evolver_mod, "run_agent", side_effect=_fake_run_agent_crashed),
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
                    has_deepseek=False,
                    has_search=False,
                )
                with self.assertRaises(AgentCrashed) as a_ctx:
                    run_evolver(
                        run_id="evo-seam-a",
                        generation=1,
                        incumbent=inc,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view_a,
                        ledger_path=ledger_path,
                        settings=settings,
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model="test/m",
                        limits=Limits(),
                        method_research="internal",
                        model_context=mode_b_ctx,
                    )
            crash_tel = Evolution._evolver_extra_telemetry(
                {}, a_ctx.exception.session.to_dict(), budget_seconds=600.0
            )
            self.assertEqual(crash_tel["gpu_tool_seconds"], 55.0)
            self.assertEqual(crash_tel["gpu_tool_extended_seconds"], 55.0)
            self.assertEqual(crash_tel["stderr_tail"], "FATAL: dsh OOM at startup")

    def test_modules_digest_parity_and_module_load_errors_flow_to_loop_candidate_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            h_none = _make_harness_with_modules(tpath, "h_none", None)
            h_v1 = _make_harness_with_modules(tpath, "h_v1", "def helper(x):\n    return x + 1\n")
            h_v2 = _make_harness_with_modules(tpath, "h_v2", "def helper(x):\n    return x + 2\n")

            self.assertIsNone(modules_tree_digest(h_none.root))
            self.assertIsNone(_safe_modules_digest(h_none))

            d1 = modules_tree_digest(h_v1.root)
            d2 = modules_tree_digest(h_v2.root)
            self.assertIsNotNone(d1)
            self.assertIsNotNone(d2)
            self.assertNotEqual(d1, d2)
            self.assertEqual(_safe_modules_digest(h_v1), d1)
            self.assertEqual(_safe_modules_digest(h_v2), d2)

            # Distinct modules_digest emitted by evolver keeps fast-track fp keys disjoint even on dict-only candidates
            shared_sig = ["t1:abcdef0123456789"]
            fp_v1 = _candidate_fp_keys(
                {"template_only": True, "template_sig": shared_sig, "modules_digest": d1},
                fast_track_mode=True,
            )
            fp_v2 = _candidate_fp_keys(
                {"template_only": True, "template_sig": shared_sig, "modules_digest": d2},
                fast_track_mode=True,
            )
            self.assertTrue(fp_v1)
            self.assertTrue(fp_v2)
            self.assertTrue(fp_v1.isdisjoint(fp_v2))

            # _candidate_record preserves modules_digest, modules_changed, and module_load_errors
            ev_stub = object.__new__(Evolution)
            ev_stub.config = SimpleNamespace(local_selection="default")
            ev_stub.tasks = ()
            cand = {
                "name": "a",
                "status": "proposed",
                "ok": True,
                "digest": h_v1.digest,
                "harness": h_v1,
                "summary": "mod refactor",
                "proposal": "extract helper",
                "changes": [{"path": "modules/m_helper/impl.py", "patch": "+x"}],
                "problems": [],
                "warnings": [],
                "modules_changed": True,
                "modules_digest": d1,
                "module_load_errors": ["modules/m_helper: missing symbol foo"],
                "template_sig": shared_sig,
            }
            body, _tpl_only = ev_stub._candidate_record(
                generation=1,
                incumbent=h_none,
                candidate=cand,
                seen=set(),
                seen_fps=set(),
                fast_track_mode=True,
            )
            self.assertEqual(body["modules_digest"], d1)
            self.assertTrue(body["modules_changed"])
            self.assertEqual(body["module_load_errors"], ["modules/m_helper: missing symbol foo"])

    def test_evolver_check_emits_modules_digest_and_surfaces_module_load_errors(self) -> None:
        bench = _make_dual_target_bench()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            inc = _make_harness_with_modules(tpath, "inc", None)
            work = tpath / "ev_work"
            ev_tools = EvolverTools(
                root=work,
                incumbent=inc,
                names=["a"],
                tag="g1",
                smoke=bench,
                others=[],
                runtime=_current_runtime(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda k, b: None,
                generation=1,
            )
            try:
                cand_dir = work / "work" / "candidates" / "a"
                # Copy incumbent into candidate slot and add a valid module
                from ecogym.evolution.evolver import copy_tree

                copy_tree(inc.root, cand_dir)
                mdir = cand_dir / "modules" / "m_helper"
                mdir.mkdir(parents=True, exist_ok=True)
                (mdir / "module.toml").write_text(
                    'schema = "ecogym.module/1"\n'
                    'id = "m_helper"\n'
                    'scope = "predictor"\n'
                    'kind = "feature_transform"\n'
                    'entrypoint = "impl:helper"\n'
                    'summary = "helper"\n'
                    'timeout_ms = 2000\n\n'
                    "[contract]\n"
                    'inputs = "x"\n'
                    'outputs = "y"\n'
                    'invariants = ["finite"]\n\n'
                    "[attribution]\n"
                    'root_cause_class = "feature_representation"\n'
                    'evidence_ref = "g1"\n',
                    encoding="utf-8",
                )
                (mdir / "impl.py").write_text("def helper(x):\n    return float(x) * 2.0\n", encoding="utf-8")
                (mdir / "contract_test.py").write_text(
                    "from impl import helper\nassert helper(3.0) == 6.0\n", encoding="utf-8"
                )
                (cand_dir / "template" / "predictor.py").write_text(
                    "from harness_modules.m_helper.impl import helper\n\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec):\n"
                    "        self.spec = spec\n"
                    "    def fit(self, history, future=None):\n"
                    "        return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return {t: [helper(0.0) for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                    encoding="utf-8",
                )
                expected_mod_dig = modules_tree_digest(cand_dir)
                self.assertIsNotNone(expected_mod_dig)
                fake_rep = {
                    bench.task.id: {
                        "status": "ok",
                        "score": 0.15,
                        "coverage": 1.0,
                        "fit_seconds": 0.05,
                        "seconds": 0.2,
                        "errors": [],
                        "stderr": "",
                        "cells": [{"cell": "y0@1", "skill": 0.15}, {"cell": "y1@1", "skill": 0.15}],
                        "module_load_errors": ["modules/m_helper: synthetic load warning"],
                    }
                }
                inc_rep = {
                    bench.task.id: {
                        "status": "ok",
                        "score": 0.10,
                        "coverage": 1.0,
                        "fit_seconds": 0.05,
                        "seconds": 0.2,
                        "errors": [],
                        "stderr": "",
                        "cells": [{"cell": "y0@1", "skill": 0.10}, {"cell": "y1@1", "skill": 0.10}],
                    }
                }
                with (
                    patch.object(ev_tools, "_judge_template", return_value=fake_rep),
                    patch.object(ev_tools, "incumbent_smoke", return_value=inc_rep),
                    patch.object(
                        evolver_mod,
                        "run_schema_renaming_invariance_probe",
                        return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                    ),
                ):
                    chk = ev_tools.check_candidate("a")
                self.assertEqual(chk.get("modules_digest"), expected_mod_dig)
                self.assertTrue(chk.get("modules_changed"))
                self.assertEqual(chk.get("module_load_errors"), ["modules/m_helper: synthetic load warning"])
                self.assertEqual(
                    (chk.get("smoke") or {}).get("module_load_errors"),
                    ["modules/m_helper: synthetic load warning"],
                )
            finally:
                ev_tools.close()


class TestV46SeamBWarmupWaitSeparationNoInflation(unittest.TestCase):
    """Seam B: broker warmup_wait_seconds vs active model_tool_seconds across judge/tools/runner/loop."""

    def test_judge_tools_runner_loop_separate_warmup_wait_without_3x_inflation(self) -> None:
        bench = _make_dual_target_bench()
        stage = bench.stage(SCORED_STAGE)
        dummy_pred = np.zeros((len(stage.cells), stage.size), dtype=np.float64)
        ev = Evaluation(None, stage, dummy_pred, np.zeros(len(stage.cells), dtype=np.int64))

        # 1) Direct unit verification of _await_predictor_reply timing separation:
        #    simulate 1 leader (0.0s wait, 0.20s compute) and 2 waiters (0.19s wait, 0.01s active)
        def _run_simulated_rpc(wait_s: float, total_rpc_s: float) -> tuple[float, float, float]:
            class _FakeProg:
                def __init__(self) -> None:
                    self._calls = 0

                def reply(self, timeout: float, cancel=None):
                    self._calls += 1
                    if self._calls == 1:
                        return {"op": "tool_call", "call_id": "c1", "method": "forecast_tsfm", "payload": {}}
                    return {"op": "forecast", "values": {}}

                def send(self, msg: dict) -> bool:
                    return True

            sess = SimpleNamespace(
                program=_FakeProg(),
                cancel=None,
                wall_deadline=None,
                deadline=time.monotonic() + 60.0,
                limit=[time.monotonic() + 65.0],
                started=time.monotonic(),
                status="ok",
                models_active=True,
                broker=object(),
                model_context=None,
                session_id="s1",
                ipc_dir=Path(tempfile.gettempdir()),
                stream=SimpleNamespace(),
                step="1h",
                spec={},
                tool_call_limit=30.0,
                warmup_call_limit=30.0,
                max_tool_extension=60.0,
                tool_extension_used=0.0,
                stage_warmup_reserve=30.0,
                stage_warmup_reserve_used=0.0,
                model_tool_seconds=0.0,
                warmup_wait_seconds=0.0,
                rpc_wall_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                model_tool_devices_used=set(),
                collect_stage_telemetry=False,
                wall_deadline_exceeded=False,
                stop_if_cancelled=lambda: None,
            )

            def _fake_exec(**kwargs):
                time.sleep(total_rpc_s)
                return {
                    "ok": True,
                    "result": {"forecasts": {}},
                    "error": None,
                    "cache_hit": wait_s > 0.0,
                    "warmup_wait_seconds": wait_s,
                    "gpu_compute_seconds": max(0.0, total_rpc_s - wait_s),
                }

            with patch.object(judge_mod, "_execute_judge_tool_call", side_effect=_fake_exec):
                rep = judge_mod._await_predictor_reply(sess, 10.0, 0)
            self.assertEqual(rep["op"], "forecast")
            return sess.model_tool_seconds, sess.warmup_wait_seconds, sess.rpc_wall_seconds

        lead_mt, lead_ww, lead_rpc = _run_simulated_rpc(wait_s=0.0, total_rpc_s=0.12)
        wait1_mt, wait1_ww, wait1_rpc = _run_simulated_rpc(wait_s=0.11, total_rpc_s=0.12)
        wait2_mt, wait2_ww, wait2_rpc = _run_simulated_rpc(wait_s=0.11, total_rpc_s=0.12)

        self.assertGreaterEqual(lead_mt, 0.10)
        self.assertEqual(lead_ww, 0.0)
        self.assertAlmostEqual(lead_mt, lead_rpc, places=4)
        self.assertLess(wait1_mt, 0.04)
        self.assertAlmostEqual(wait1_ww, 0.11, delta=0.015)
        self.assertAlmostEqual(wait1_mt + wait1_ww, wait1_rpc, places=4)
        self.assertAlmostEqual(wait2_mt + wait2_ww, wait2_rpc, places=4)

        # 2) End-to-end Run -> report_of -> EpisodeTools -> runner._episode_model_tool_telemetry -> loop aggregation
        #    3 concurrent episodes: 1 leader (100s compute, 0s wait) + 2 waiters (0.2s active, 99.8s lock-wait)
        runs = [
            Run(dummy_pred, "ok", [], 1.0, 102.0, "", model_tool_seconds=100.0, warmup_wait_seconds=0.0),
            Run(dummy_pred, "ok", [], 1.0, 102.0, "", model_tool_seconds=0.2, warmup_wait_seconds=99.8),
            Run(dummy_pred, "ok", [], 1.0, 102.0, "", model_tool_seconds=0.2, warmup_wait_seconds=99.8),
        ]
        # Verify python_seconds NEVER charges warmup_wait_seconds to Python compute!
        for r in runs:
            self.assertAlmostEqual(r.python_seconds, 2.0, places=3)

        reports = [report_of(bench, ev, r) for r in runs]
        self.assertNotIn("warmup_wait_seconds", reports[0])  # zero wait stays omitted
        self.assertAlmostEqual(reports[1]["warmup_wait_seconds"], 99.8, places=3)
        self.assertAlmostEqual(reports[1]["python_seconds"], 2.0, places=3)

        # Verify evolver smoke aggregation & loop fast-track telemetry carry warmup_wait_seconds
        smoke_tel = _aggregate_smoke_model_telemetry({"t0": reports[0], "t1": reports[1]})
        self.assertAlmostEqual(smoke_tel["model_tool_seconds"], 100.2, places=3)
        self.assertAlmostEqual(smoke_tel["warmup_wait_seconds"], 99.8, places=3)
        ft_tel = _extract_fast_track_model_telemetry(reports[1], model_context_active=True)
        self.assertAlmostEqual(ft_tel["model_tool_seconds"], 0.2, places=3)
        self.assertAlmostEqual(ft_tel["warmup_wait_seconds"], 99.8, places=3)

        # Verify EpisodeTools -> runner -> loop round_finished aggregation does NOT 3x inflate model_tool_seconds!
        entries: list[dict] = []
        for idx, rep in enumerate(reports):
            ep_tools = object.__new__(EpisodeTools)
            ep_tools._lock = threading.Lock()
            ep_tools.model_tool_seconds = 0.0
            ep_tools.warmup_wait_seconds = 0.0
            ep_tools._record_model_tool_seconds(rep.get("model_tool_seconds"))
            ep_tools._record_warmup_wait_seconds(rep.get("warmup_wait_seconds"))
            ep_tel = _episode_model_tool_telemetry(tools=ep_tools, report=None)
            extracted = _extract_episode_model_tool_seconds(ep_tel, rep)
            entries.append({"episode": f"ep-{idx}", "status": "finished", **extracted})

        round_agg = _aggregate_entries_model_tool_seconds(entries)
        # Active model_tool_seconds is 100.4s (NOT 300.0s 3x inflated!), and warmup_wait_seconds is 199.6s!
        self.assertAlmostEqual(round_agg["model_tool_seconds"], 100.4, places=3)
        self.assertAlmostEqual(round_agg["warmup_wait_seconds"], 199.6, places=3)

    def test_broker_shared_judge_rpc_surfaces_warmup_wait_and_gpu_compute_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broker = ModelBroker(
                device="cpu",
                python_executable=sys.executable,
            )
            try:
                # Seed stale thread-local wait state outside _session_scope (simulating prior
                # non-scoped broker call on a reused thread) to verify outer _session_scope resets it.
                broker._record_gpu_timing(slot_wait=2.5, lock_wait=1.2, compute=0.8)

                def _fake_shared(*args, **kwargs):
                    broker._record_gpu_timing(slot_wait=0.45, lock_wait=0.15, compute=0.25)
                    return ("json", {"ok_payload": 1}, False)

                with patch.object(broker, "_dispatch_shared_rpc_method", side_effect=_fake_shared):
                    resp = broker.handle_judge_call(
                        "fit_tabular",
                        {},
                        session_id="seam-b-rpc",
                        ipc_dir=Path(tmp),
                        stage="calibration_uq",
                        columns=("y0",),
                        fit_time=np.arange(4, dtype=np.int64),
                        fit_values=np.ones((4, 1), dtype=np.float64),
                        stage_time=np.arange(4, 6, dtype=np.int64),
                        stage_values=np.ones((2, 1), dtype=np.float64),
                        step="1h",
                        spec={"targets": ["y0"], "horizons": [1]},
                        position=None,
                        context=None,
                    )
                self.assertTrue(resp["ok"], f"unexpected resp: {resp}")
                self.assertAlmostEqual(resp["warmup_wait_seconds"], 0.6, places=4)
                self.assertAlmostEqual(resp["gpu_compute_seconds"], 0.25, places=4)
                self.assertAlmostEqual(resp["gpu_slot_wait_seconds"], 0.45, places=4)
                self.assertAlmostEqual(resp["warmup_lock_wait_seconds"], 0.15, places=4)
            finally:
                broker.close()


class TestV46SeamCPerTargetMaskFutureGuidanceAndInvariance(unittest.TestCase):
    """Seam C: Per-target mask_future_columns documented in Mode B guidance & working in invariance probe."""

    def test_mode_b_guidance_surfaces_per_target_mask_future_columns_within_10k_cap(self) -> None:
        bench = _make_dual_target_bench()
        suite = SuiteSpec(
            id="seam_c", title="seam c", train=(bench.task.id,), holdout=(), gates=SuiteGates()
        )
        with tempfile.TemporaryDirectory() as tmp:
            inc = _make_harness_with_modules(Path(tmp), "inc", None)
            ctx = _fake_mode_b_context(pretrained=True, training=True, acquire=True)

            # 1) brief() stays <= 10,000 chars and documents per-target mask_future_columns
            md = brief(
                generation=2,
                suite=suite,
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=["a", "b"],
                repeats=1,
                episode_minutes=15.0,
                episode_tokens=100_000,
                model="test/m",
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=30.0,
                tokens=200_000,
                deadline=clock.now() + 1800.0,
                archived={},
                local_selection=DEFAULT_LOCAL_SELECTION,
                model_context=ctx,
                model_acquire_enabled=True,
                has_model_artifacts=True,
                has_model_trainers=True,
                has_acquired_resources=True,
            )
            self.assertLessEqual(len(md), 10_000, f"Mode B brief exceeded 10k chars: {len(md)}")
            self.assertIn("mask_future_columns", md)
            self.assertIn("{target:[col]}", md)

            # 2) probe_pretrained_model tool schema documents per-target mask_future_columns
            ev_tools = EvolverTools(
                root=Path(tmp) / "work",
                incumbent=inc,
                names=["a"],
                tag="g2",
                smoke=bench,
                others=[],
                runtime=_current_runtime(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda k, b: None,
                generation=2,
                model_context=ctx,
                model_acquire_enabled=True,
            )
            try:
                probe_tool = next(t for t in ev_tools.catalog() if t.name == "probe_pretrained_model")
                params_desc = probe_tool.schema["properties"]["params"]["description"]
                self.assertIn("mask_future_columns", params_desc)
                self.assertIn("target_col", params_desc)
            finally:
                ev_tools.close()

            # 3) evidence/model_artifacts.md Mode B contract section documents per-target mask_future_columns
            art_md, _ = _render_mode_b_contract_and_blueprint_section(
                {"rounds": []}, generation=2, mode_b=True, training_enabled=True
            )
            self.assertIn("mask_future_columns", art_md)
            self.assertIn("target_col", art_md)

            # 4) Inner episode workspace task_brief() documents per-target mask_future_columns
            tb = task_brief(
                bench,
                {"scored_days": 5},
                minutes=10.0,
                tokens=50_000,
                deadline=clock.now() + 600.0,
                limits=Limits(),
                model_context=ctx,
            )
            self.assertIn("mask_future_columns", tb)
            self.assertIn("target_col", tb)

            # 5) client_shim generated source docstrings document per-target mask_future_columns
            shim_src = client_shim.generate_client_shim_source()
            self.assertIn("per-target mapping", shim_src)
            self.assertIn("mask_future_columns: Sequence[str] | Mapping[str, Sequence[str]]", shim_src)

    def test_schema_renaming_invariance_probe_supports_per_target_mask_future_columns(self) -> None:
        bench = _make_dual_target_bench()
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir(parents=True, exist_ok=True)
            # Predictor dynamically derives a per-target mask_future_columns dict from spec roles (no hardcoded names!)
            # and calls BOTH forecast_tsfm_batch (in fit) and forecast_tsfm (in forecast).
            (tpl / "predictor.py").write_text(
                "import ecogym_models\n\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.mask_map = {}\n"
                "        targets = list(spec.get('targets') or ())\n"
                "        act_cols = [\n"
                "            str(fs['name'])\n"
                "            for fs in (spec.get('known_future_specs') or ())\n"
                "            if isinstance(fs, dict) and str(fs.get('role') or '') == 'action'\n"
                "        ]\n"
                "        if len(targets) >= 2 and len(act_cols) >= 2:\n"
                "            self.mask_map = {targets[0]: [act_cols[1]], targets[1]: [act_cols[0]]}\n"
                "        elif targets and act_cols:\n"
                "            self.mask_map = {targets[0]: [act_cols[0]]}\n\n"
                "    def fit(self, history, future=None):\n"
                "        n = len(history)\n"
                "        if n >= 12:\n"
                "            _ = ecogym_models.forecast_tsfm_batch(\n"
                "                'chronos2_cov',\n"
                "                history,\n"
                "                self.spec,\n"
                "                [n - 3, n - 1],\n"
                "                future=future,\n"
                "                mask_future_columns=self.mask_map,\n"
                "            )\n"
                "        return None\n\n"
                "    def forecast(self, history, future=None):\n"
                "        return ecogym_models.forecast_tsfm(\n"
                "            'chronos2_cov',\n"
                "            history,\n"
                "            self.spec,\n"
                "            future=future,\n"
                "            mask_future_columns=self.mask_map,\n"
                "        )\n",
                encoding="utf-8",
            )
            ref_schema = predictor_spec(bench)
            res = run_schema_renaming_invariance_probe(
                tpl,
                _current_runtime(),
                reference_schema=ref_schema,
                limits=Limits(),
                timeout_seconds=30.0,
            )
            self.assertTrue(res.get("checked"), f"probe not checked: {res}")
            self.assertTrue(res.get("passed"), f"per-target mask_future_columns failed invariance probe: {res}")
            self.assertLessEqual(float(res.get("max_abs_diff") or 0.0), 1e-8)

            # Directly verify the module_runner Mode B stub applies per-target masks accurately
            # (perturbing a1 changes y1 but NOT y0 when y0 masks a1; perturbing a0 changes y0 but NOT y1).
            from ecogym.episodes.module_runner import _INVARIANCE_PROBE_RUNNER

            # Extract just _install_mode_b_stub via clean AST extraction without touching stdio
            runner_tree = ast.parse(_INVARIANCE_PROBE_RUNNER)
            fn_node = next(
                n
                for n in runner_tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_install_mode_b_stub"
            )
            stub_mod = ast.Module(body=[fn_node], type_ignores=[])
            env_ns: dict = {
                "os": os,
                "sys": sys,
                "types": __import__("types"),
                "np": np,
                "_MODE_B_STUB_STATE": {"used": False, "accessed_keys": set()},
            }
            # Temporarily run _install_mode_b_stub into a fresh sys.modules slot
            prev_mod = sys.modules.pop("ecogym_models", None)
            prev_env = os.environ.pop("ECOGYM_MODEL_BROKER", None)
            try:
                exec(compile(stub_mod, "<mode_b_stub>", "exec"), env_ns)
                installed = env_ns["_install_mode_b_stub"]()
                self.assertTrue(installed)
                stub_em = env_ns["sys"].modules["ecogym_models"]
                hist = np.column_stack([
                    np.linspace(1.0, 2.0, 10),
                    np.linspace(3.0, 4.0, 10),
                    np.zeros(10),
                    np.zeros(10),
                ])
                f_base = {"a0": [1.0, 1.0], "a1": [1.0, 1.0]}
                f_pert_a1 = {"a0": [1.0, 1.0], "a1": [50.0, 50.0]}
                f_pert_a0 = {"a0": [50.0, 50.0], "a1": [1.0, 1.0]}
                mask_map = {"y0": ["a1"], "y1": ["a0"]}
                out_base = stub_em.forecast_tsfm(
                    "chronos2_cov", hist, ref_schema, future=f_base, mask_future_columns=mask_map
                )
                out_a1 = stub_em.forecast_tsfm(
                    "chronos2_cov", hist, ref_schema, future=f_pert_a1, mask_future_columns=mask_map
                )
                out_a0 = stub_em.forecast_tsfm(
                    "chronos2_cov", hist, ref_schema, future=f_pert_a0, mask_future_columns=mask_map
                )
                # y0 masks a1 -> invariant to a1, sensitive to a0
                self.assertEqual(out_base["y0"], out_a1["y0"])
                self.assertNotEqual(out_base["y0"], out_a0["y0"])
                # y1 masks a0 -> invariant to a0, sensitive to a1
                self.assertEqual(out_base["y1"], out_a0["y1"])
                self.assertNotEqual(out_base["y1"], out_a1["y1"])
            finally:
                env_ns["sys"].modules.pop("ecogym_models", None)
                if prev_mod is not None:
                    env_ns["sys"].modules["ecogym_models"] = prev_mod
                if prev_env is not None:
                    os.environ["ECOGYM_MODEL_BROKER"] = prev_env


class TestV46SeamDStderrTailLedgerFoldAndVerify(unittest.TestCase):
    """Seam D: stderr_tail never breaks ledger, fold, spending, summary, or holdout verify."""

    def test_stderr_tail_compatibility_across_ledger_fold_loop_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "seam_d.sqlite"
            run_id = "evo-seam-d"
            ep_ok_id = "ep-seam-d-ok"
            ep_crash_id = "ep-seam-d-crash"
            with Ledger(ledger_path) as led:
                led.append(run_id, "evolve_started", {
                    "suite": "seam_suite",
                    "seed": {"name": "seed", "digest": "d0" * 16},
                    "config": {"generations": 1, "minutes": 10.0, "tokens": 50_000},
                })
                led.append(run_id, "round_started", {"generation": 1, "incumbent": "d0" * 16})
                led.append(run_id, "evolver_finished", {
                    "generation": 1,
                    "status": "error",
                    "seconds": 12.0,
                    "tokens": 0,
                    "metered_tokens": 0,
                    "budget_seconds": 600.0,
                    "stderr_tail": "FATAL: agent startup error (redacted)",
                    "candidates": [],
                })
                # Episode 1: clean finish with empty stderr_tail
                led.append(ep_ok_id, "episode_started", {
                    "context": {"evolution": run_id, "role": "holdout", "task": "t1"},
                    "harness": {"digest": "d0" * 16},
                })
                led.append(ep_ok_id, "episode_finished", {
                    "status": "finished",
                    "seconds": 45.0,
                    "tokens": 5000,
                    "metered_tokens": 4000,
                    "llm_calls": 4,
                    "answered_calls": 4,
                    "failed_calls": 0,
                    "stderr_tail": "",
                    "stats": {"provider_starved": False},
                })
                # Episode 2: mid-session crash with populated scrubbed stderr_tail
                led.append(ep_crash_id, "episode_started", {
                    "context": {"evolution": run_id, "role": "candidate", "task": "t1"},
                    "harness": {"digest": "d1" * 16},
                })
                led.append(ep_crash_id, "episode_finished", {
                    "status": "crashed",
                    "seconds": 30.0,
                    "tokens": 2000,
                    "metered_tokens": 1800,
                    "llm_calls": 2,
                    "answered_calls": 1,
                    "failed_calls": 0,
                    "stderr_tail": "FATAL: unhandled rejection in <episode>/work/bad.py",
                    "stats": {
                        "provider_starved": False,
                        "stderr_tail": "FATAL: unhandled rejection in <episode>/work/bad.py",
                    },
                })
                led.append(run_id, "round_finished", {
                    "generation": 1,
                    "incumbent": "d0" * 16,
                    "adopted": None,
                    "outcome": "kept",
                    "wall_seconds": 90.0,
                })

                view = fold(led.events(run_id))
                sp = spending(led, {run_id: view})
                sm = summary(view, sp[run_id])

            self.assertEqual(view["rounds"][0]["evolver"]["stderr_tail"], "FATAL: agent startup error (redacted)")
            self.assertEqual(sp[run_id]["episodes"]["statuses"].get("crashed"), 1)
            self.assertEqual(sp[run_id]["verification"]["statuses"].get("finished"), 1)
            self.assertIsInstance(sm, dict)

            # Verify runner.classify_episode_outcome and verify._holdout_episode_infra_valid handle stderr_tail cleanly
            ok_record = {
                "episode": ep_ok_id,
                "status": "finished",
                "minutes": 10.0,
                "finished": {
                    "status": "finished",
                    "seconds": 45.0,
                    "llm_calls": 4,
                    "answered_calls": 4,
                    "failed_calls": 0,
                    "stderr_tail": "",
                    "stats": {"provider_starved": False},
                },
                "scored": {"status": "ok", "score": 0.25, "coverage": 1.0},
            }
            crash_record = {
                "episode": ep_crash_id,
                "status": "crashed",
                "minutes": 10.0,
                "finished": {
                    "status": "crashed",
                    "seconds": 30.0,
                    "llm_calls": 2,
                    "answered_calls": 1,
                    "failed_calls": 0,
                    "stderr_tail": "FATAL: unhandled rejection in <episode>/work/bad.py",
                    "stats": {
                        "provider_starved": False,
                        "stderr_tail": "FATAL: unhandled rejection in <episode>/work/bad.py",
                    },
                },
                "scored": {"status": "ok", "score": 0.10, "coverage": 1.0},
            }
            self.assertTrue(_holdout_episode_infra_valid(ok_record))
            oc_crash = classify_episode_outcome(
                crash_record["finished"],
                scored=crash_record["scored"],
                budget_seconds=600.0,
            )
            self.assertEqual(oc_crash.status, "crashed")
            self.assertFalse(_holdout_episode_infra_valid(crash_record))


class TestV46Wave3CrossWorkstreamSeams(unittest.TestCase):
    """Wave-3 seams: WS-5 worker_main <-> WS-6 evolver/gates <-> WS-7 loop/verify."""

    def test_ws5_worker_main_strips_ws6_env_auto_action_monotonicity_for_kwargs_lgbm(self) -> None:
        from ecogym.episodes.models import worker_main as wm

        # Build synthetic environment-only known-future task (y increases strongly with env_temp)
        n = 180
        rng = np.random.default_rng(77)
        t = np.arange(10_000, 10_000 + n, dtype=np.int64)
        env_temp = rng.normal(0.0, 1.0, size=n)
        y = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            y[i] = 0.5 * y[i - 1] + 2.2 * env_temp[i] + rng.normal(0.0, 0.15)
        specs = {
            "y": ColumnSpec("y", "target", "u"),
            "env_temp": ColumnSpec("env_temp", "environment", "u"),
        }
        frame = Frame.build("syn_env", "1h", [("A", t, {"y": y, "env_temp": env_temp})], specs)
        task = TaskSpec(
            id="syn.env_seam@1",
            title="env seam",
            dataset="syn_env",
            episodes=("A",),
            targets=(Target("y", 1.0, lo=None, hi=None),),
            horizons=(1,),
            history_steps=16,
            history_scope="partition",
            exogenous_roles=("environment",),
            known_future_roles=("environment",),
            fill_age={"environment": 6},
            min_coverage=0.2,
            block_steps=12,
            season_steps=24,
            periods=(24,),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(embargo=4, min_fit_origins=8, min_fit_blocks=3, min_uq_rows=8, min_uq_blocks=2),
            gates=GateSpec(resamples=100),
        )
        bench = Bench(task, frame, optimization=["A"])
        train_data = [calibration_fit_prefix_data(bench)]
        inferred_pol = _estimate_prefix_action_policy(train_data)
        self.assertEqual((inferred_pol.get("y") or {}).get("env_temp"), "positive")

        # Simulate a **kwargs-accepting LGBMRegressor that explodes on ANY leaked EcoGym metadata key
        seen_init_kwargs: list[dict] = []

        class _StrictVarKwLGBM:
            def __init__(self, n_estimators=50, learning_rate=0.05, monotone_constraints=None, **kwargs):
                for bad_k, bad_v in kwargs.items():
                    if bad_k in wm._ECOGYM_TABULAR_META_KEYS or isinstance(bad_v, dict):
                        raise TypeError(f"Unknown type of parameter:{bad_k}, got:{type(bad_v).__name__}")
                seen_init_kwargs.append(
                    {
                        "n_estimators": n_estimators,
                        "learning_rate": learning_rate,
                        "monotone_constraints": monotone_constraints,
                        **kwargs,
                    }
                )

            def fit(self, X, y, **kw):
                self._mean = float(np.nanmean(y))
                return self

            def predict(self, X):
                return np.full((X.shape[0],), self._mean, dtype=np.float64)

        raw_cfg = {
            "n_estimators": 24,
            "learning_rate": 0.08,
            "action_policy": inferred_pol,
            "auto_action_monotonicity": True,
            "control_blind": False,
            "blend_failed_probes": {"env_probe": 0.9375},
            "monotone_constraints": [0, 1, 0],
        }
        stripped = wm._strip_ecogym_estimator_kwargs(raw_cfg)
        filtered = wm._filter_init_kwargs(_StrictVarKwLGBM, stripped)
        est = _StrictVarKwLGBM(**filtered)
        self.assertIsNotNone(est)
        self.assertEqual(len(seen_init_kwargs), 1)
        self.assertEqual(seen_init_kwargs[0]["n_estimators"], 24)
        self.assertEqual(seen_init_kwargs[0]["monotone_constraints"], [0, 1, 0])
        for forbidden_k in ("action_policy", "auto_action_monotonicity", "control_blind", "blend_failed_probes"):
            self.assertNotIn(forbidden_k, seen_init_kwargs[0])

    def test_ws6_evolver_speedup_matches_ws7_loop_warmup_wait_and_cache_miss_guards(self) -> None:
        # 1) Cold incumbent (cache_misses=1) vs warm candidate (cache_misses=0): MUST NOT verify as speedup!
        ref_cold = {"t1": {"status": "ok", "seconds": 120.0, "model_cache_misses": 1}}
        cand_warm = {"t1": {"status": "ok", "seconds": 10.0, "model_cache_misses": 0}}
        ok_asym, *_ = _verified_runtime_speedup(cand_warm, ref_cold, ["t1"])
        self.assertFalse(ok_asym)

        # 2) Lock-wait inflated reference (120s total, 110s warmup_wait -> 10s eff) vs 8s cand: NOT >=2x!
        ref_wait = {"t1": {"status": "ok", "seconds": 120.0, "warmup_wait_seconds": 110.0, "model_cache_misses": 0}}
        cand_nowait = {"t1": {"status": "ok", "seconds": 8.0, "warmup_wait_seconds": 0.0, "model_cache_misses": 0}}
        ok_wait, *_ = _verified_runtime_speedup(cand_nowait, ref_wait, ["t1"])
        self.assertFalse(ok_wait)

        # 3) Genuine speedup after subtracting warmup_wait (140-20=120s -> 30-5=25s, 4.8x) with
        #    symmetric cache_misses passes both evolver and loop speedup verification!
        ref_gen = {"t1": {"status": "ok", "seconds": 140.0, "warmup_wait_seconds": 20.0, "model_cache_misses": 0}}
        cand_gen = {"t1": {"status": "ok", "seconds": 30.0, "warmup_wait_seconds": 5.0, "model_cache_misses": 0}}
        ok_gen, ratio, rt, ct, rm, cm = _verified_runtime_speedup(cand_gen, ref_gen, ["t1"])
        self.assertTrue(ok_gen)
        self.assertAlmostEqual(ratio, 120.0 / 25.0, places=3)
        meta = _build_runtime_speedup_meta(
            cand_gen, ref_gen, ["t1"],
            ratio=ratio, ref_total=rt, cand_total=ct, ref_max=rm, cand_max=cm, vs="incumbent",
        )
        self.assertEqual(meta["ref_warmup_wait_seconds"], 20.0)
        self.assertEqual(meta["cand_warmup_wait_seconds"], 5.0)
        self.assertEqual(meta["ref_cache_misses"], 0)
        self.assertEqual(meta["cand_cache_misses"], 0)
        # loop._runtime_speedup_meta_verified subtracts warmup_wait once from raw total -> 120 / 25 = 4.8 >= 2.0!
        self.assertTrue(_runtime_speedup_meta_verified(meta))

    def test_ws6_collect_timeout_and_ws7_fast_track_limit_share_broker_gpu_pool_capacity(self) -> None:
        bench = _make_dual_target_bench()
        with tempfile.TemporaryDirectory() as tmp:
            inc = _make_harness_with_modules(Path(tmp), "inc", None)
            fake_broker = SimpleNamespace(
                effective_device="cuda",
                _gpu_pool=SimpleNamespace(max_workers=2),
            )
            ctx = _fake_mode_b_context(pretrained=True, training=True, acquire=False, device="cuda")
            ctx.broker = fake_broker

            with patch.dict(os.environ, {"ECOGYM_MAX_GPU_JOBS": ""}, clear=False):
                ft_lim = _fast_track_worker_limit(8, 8, model_context=ctx, model_device="cuda")
                self.assertEqual(ft_lim, 2)

                ev_tools = EvolverTools(
                    root=Path(tmp) / "work_gpu_cap",
                    incumbent=inc,
                    names=["a"],
                    tag="g2",
                    smoke=bench,
                    others=[bench] * 7,
                    runtime=_current_runtime(),
                    limits=Limits(),
                    forbidden=(),
                    deadline=clock.now() + 1800.0,
                    usage=lambda: {},
                    event=lambda k, b: None,
                    generation=2,
                    model_context=ctx,
                )
                try:
                    # 8 tasks on gpu_capacity=2 -> 4 cold waves -> scales cleanly past Mode A 360s cap!
                    cap_s = ev_tools._collect_inspect_timeout_seconds()
                    self.assertGreater(cap_s, 360.0)
                finally:
                    ev_tools.close()


if __name__ == "__main__":
    unittest.main()
