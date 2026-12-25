"""Comprehensive unit tests for V24 evolver fixes (Tasks 1-5).

Reproduces every live finding from Runs #1, #3, and #4:
1. [Task 1] `gateway.budget_hint_callback` wired in `run_evolver()` via `_make_evolver_budget_hint_callback`
   (Run #1 `g1r2` 44 non-MCP turns with 0 time warnings -> `<NO_RESULT>` timeout).
2. [Task 2] Pre-flight per-task >=25% zero-skill-cell & static checks (modularity, hardcoding, extraneous
   scratch scripts) inside `screen_templates` (Run #1 `boot2` blindsided at final `check_candidate`),
   honest probe rejection wording distinguishing gate floor vs actual incumbent rates, and explicit
   scratch-script hygiene (`template/_smoke.py`) without mislabeling as target-stem hardcoding.
3. [Task 3] Post-adoption `crossover_brief.md` excluding superseded `ancestor_digests` (Run #3 Gen 6
   resurrecting `g4b x b1b` after `g5a` replaced `b1b`) and `tried_pairs`, plus strictly tiering
   incumbent-beating blends above sub-incumbent pairs (`g5a x g5b` over `g3a x g3b`).
4. [Task 4] Compact LLM-facing artifact summaries in `list_model_tools()` and `train_standalone_model()`
   stripping `*_col_stats*` & summarizing `tensor_schema` (<200B) without modifying full on-disk manifests,
   plus `artifact_predict_contract` on ready built-in trainers (`tabm`, `realmlp`, etc.).
5. [Task 5] Probe-safe `blend_w` step-down search (Run #4 Gen 7 `nsm_ude_pulse` `w=0.35` -> `0.15` preserving
   `unconstrained_blend_w`/`unconstrained_blend_probe_pass_rate`) and calibrated standalone `probe_passed`
   (`>= CALIBRATED_PROBE_FLOOR`, 0 errors) alongside strict `all_probes_passed`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits, calibration_pre_stage, file_digest, save_predictions
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import evolver
from ecogym.evolution.ensemble import version_diversity
from ecogym.evolution.evolver import (
    CALIBRATED_PROBE_FLOOR,
    DEFAULT_LOCAL_SELECTION,
    DEFAULT_STANDALONE_PROBE_FLOOR,
    PRE_LOCAL_STAGE,
    EvolverSettings,
    EvolverTools,
    _aggregate_probe_summaries,
    _collect_ancestor_digests,
    _collect_tried_crossover_pairs,
    _compact_artifact_summary_for_llm,
    _make_evolver_budget_hint_callback,
    _rank_crossover_pairwise_rows,
    copy_tree,
    render_crossover_brief,
    run_evolver,
    smoke_cache_key,
    target_stem_hardcoding_problems,
    template_scratch_file_problems,
)
from ecogym.evolution.pareto import ArchivePoint, crossover_pairs
from ecogym.harness import Harness, normalize, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(
    folder: Path,
    *,
    name: str,
    predictor_code: str,
    summary: str = "",
) -> Harness:
    base = seed()
    folder.mkdir(parents=True, exist_ok=True)
    copy_tree(base.root, folder)
    (folder / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    if summary:
        toml_path = folder / "harness.toml"
        txt = toml_path.read_text(encoding="utf-8")
        toml_path.write_text(txt + f'\nsummary = "{summary}"\n', encoding="utf-8")
    normalize(folder, name=name, parent="", author="test")
    return Harness.load(folder)


def _make_action_bench(
    *,
    task_id: str,
    dataset: str = "ds_v24",
    targets: tuple[str, ...] = ("y_main",),
    horizons: tuple[int, ...] = (1, 2, 4, 8),
    with_probes: bool = True,
    days: int = 60,
    seed_val: int = 11,
):
    rng = np.random.default_rng(seed_val)
    n = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    u = np.clip(np.sin(2.0 * np.pi * (hours % 24) / 24.0) + rng.normal(0.0, 0.25, size=n), -2.0, 2.0)
    cols: dict[str, np.ndarray] = {"u": u.astype(np.float64)}
    col_specs: dict[str, ColumnSpec] = {"u": ColumnSpec("u", "action", "u")}
    for idx, tname in enumerate(targets):
        y = (
            10.0
            + idx
            + 1.5 * np.sin(2.0 * np.pi * (hours % 24) / 24.0)
            + 0.8 * u
            + rng.normal(0.0, 0.1, size=n)
        )
        cols[tname] = y.astype(np.float64)
        col_specs[tname] = ColumnSpec(tname, "state", "u")
    frame = Frame.build(dataset, "1h", [("A", hours, cols)], col_specs)
    probes = (
        (
            {
                "name": "act_monotone",
                "column": "u",
                "target": targets[0],
                "delta": 1.0,
                "expected_sign": 1,
                "horizons": horizons[:2],
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=tuple(Target(t, 1.0, lo=0.0, hi=30.0) for t in targets),
        horizons=horizons,
        exogenous_roles=("action",),
        known_future_roles=("action",),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=frame)


def _make_tools(
    root: Path,
    *,
    benches: list,
    names: tuple[str, ...] = ("a", "b"),
    suite_gates: SuiteGates | None = None,
    incumbent_episode_probe_rate: float | None = None,
    fast_track_active: bool = False,
    bootstrap_mode: bool = False,
    bootstrap_probe_floor: float | None = None,
    model_context: ModelToolsContext | None = None,
    incumbent: Harness | None = None,
) -> EvolverTools:
    inc = incumbent or seed()
    work = root / "work"
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    (work / "evidence").mkdir(parents=True, exist_ok=True)
    for cname in names:
        copy_tree(inc.root, work / "candidates" / cname)
        (work / "proposals" / f"{cname}.md").write_text(
            f"# 候选 {cname}\n\n## 起点\nincumbent\n\n## 改了什么\n"
            + ("实质建模改进与控制通路优化，用于验证 V24 门控行为。" * 3)
            + "\n",
            encoding="utf-8",
        )
    events: list[tuple[str, dict]] = []
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v24",
        smoke=benches[0],
        others=benches[1:],
        runtime=SimpleNamespace(python=Path(sys.executable), sandbox=None),
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 1800.0,
        usage=lambda: {},
        event=lambda kind, body: events.append((kind, dict(body))),
        generation=1,
        workers=1,
        suite_gates=suite_gates,
        incumbent_episode_probe_rate=incumbent_episode_probe_rate,
        fast_track_active=fast_track_active,
        bootstrap_mode=bootstrap_mode,
        bootstrap_probe_floor=bootstrap_probe_floor,
        model_context=model_context,
    )


def _eval_from_scale(bench, stage_name: str, scale: float, *, solver: str = "cand") -> Evaluation:
    if stage_name == PRE_LOCAL_STAGE:
        pre_pair = calibration_pre_stage(bench)
        assert pre_pair is not None
        stg = pre_pair[1]
    else:
        stg = bench.stage(stage_name)
    obs = np.asarray(stg.observed, dtype=np.float64)
    base = np.asarray(stg.baseline, dtype=np.float64)
    pred = base + float(scale) * (obs - base)
    return Evaluation(
        SimpleNamespace(solver=solver),
        stg,
        pred,
        np.zeros(len(stg.cells), dtype=np.int64),
    )


def _seed_cached_evals(tools: EvolverTools, stage: str, tpl_dig: str, benches: list, evals_dict: dict) -> None:
    key = smoke_cache_key(
        stage, tpl_dig, tuple(b.digest for b in benches), tools.limits, model_tools_digest=tools._model_tools_digest()
    )
    tools._evals_store()[key] = dict(evals_dict)


def _make_suite(task_ids: tuple[str, ...]) -> SuiteSpec:
    return SuiteSpec(
        id="v24.suite",
        title="V24 test suite",
        train=task_ids,
        holdout=(),
        gates=SuiteGates(min_delta=0.005, confidence=0.95),
    )


def _fake_gateway() -> SimpleNamespace:
    return SimpleNamespace(
        deadline=clock.now() + 1500.0,
        token_budget=100_000,
        has_search=False,
        has_free_search=False,
        has_deepseek=False,
        search_enabled=False,
        usage=lambda: {},
        effective_deadline=None,
        on_call=None,
        budget_hint_callback=None,
        close=lambda: None,
    )


def _fake_runtime(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        python=Path(sys.executable),
        python_roots=(),
        home=root / "home",
        sandbox=None,
        dsh=Path("/bin/true"),
        node_root=root / "node",
    )


def _fake_session() -> SimpleNamespace:
    return SimpleNamespace(
        status="finished",
        activity={"tool_calls": {}},
        to_dict=lambda: {"status": "finished", "seconds": 1.0, "activity": {"tool_calls": {}}, "final_text": ""},
    )


# ---------------------------------------------------------------------------
# TASK 1: gateway.budget_hint_callback wired in run_evolver()
# ---------------------------------------------------------------------------


class TestV24Task1EvolverBudgetHintCallback(unittest.TestCase):
    def test_milestones_fire_once_per_tier_and_report_unpassed_slots(self) -> None:
        now_box = [1000.0]
        base_budget = 1500.0  # 25 minutes (Run #1 g1r2 budget)
        deadline = now_box[0] + base_budget
        tools_stub = SimpleNamespace(
            names=("a", "b"),
            checks={"a": {"ok": False, "problems": ["err"]}},
        )
        cb = _make_evolver_budget_hint_callback(
            tools_stub,
            base_budget=base_budget,
            deadline_fn=lambda: deadline,
            now_fn=lambda: now_box[0],
        )

        # 30% elapsed (17.5m left): silent
        now_box[0] = 1000.0 + 0.30 * base_budget
        self.assertIsNone(cb())

        # 56% elapsed (11.0m left): fires mid milestone once mentioning 2/2 unpassed slots
        now_box[0] = 1000.0 + 0.56 * base_budget
        mid_hint = cb()
        self.assertIsNotNone(mid_hint)
        assert mid_hint is not None
        self.assertIn("2/2", mid_hint)
        self.assertIn("a、b", mid_hint)
        self.assertIn("check_candidate", mid_hint)
        # Non-spammy: subsequent call in same tier returns None
        now_box[0] = 1000.0 + 0.60 * base_budget
        self.assertIsNone(cb())

        # Slot 'a' now passes check_candidate; slot 'b' still unpassed
        tools_stub.checks["a"] = {"ok": True, "problems": []}

        # 76% elapsed (6.0m left): fires warn milestone once naming only unpassed slot 'b'
        now_box[0] = 1000.0 + 0.76 * base_budget
        warn_hint = cb()
        self.assertIsNotNone(warn_hint)
        assert warn_hint is not None
        self.assertIn("1/2", warn_hint)
        self.assertIn("（b）", warn_hint)
        self.assertIn("check_candidate", warn_hint)
        self.assertIsNone(cb())

        # 90% elapsed (2.5m left): fires urgent milestone once
        now_box[0] = 1000.0 + 0.90 * base_budget
        urgent_hint = cb()
        self.assertIsNotNone(urgent_hint)
        assert urgent_hint is not None
        self.assertIn("告急", urgent_hint)
        self.assertIn("1/2", urgent_hint)
        self.assertIn("check_candidate", urgent_hint)
        # Already fired all milestones -> silent afterwards
        now_box[0] = 1000.0 + 0.95 * base_budget
        self.assertIsNone(cb())

    def test_six_minute_remaining_triggers_warn_on_20m_budget(self) -> None:
        now_box = [2000.0]
        base_budget = 1200.0  # 20 minutes
        deadline = now_box[0] + base_budget
        tools_stub = SimpleNamespace(names=("a", "b"), checks={})
        cb = _make_evolver_budget_hint_callback(
            tools_stub,
            base_budget=base_budget,
            deadline_fn=lambda: deadline,
            now_fn=lambda: now_box[0],
        )

        # 5.9 minutes remaining (70.5% used, <= 6m floor) jumps straight to warn tier
        now_box[0] = deadline - 354.0
        hint = cb()
        self.assertIsNotNone(hint)
        assert hint is not None
        self.assertIn("停止新增探索性", hint)
        self.assertIn("2/2", hint)
        # Mid tier was superseded and will not fire later
        self.assertIsNone(cb())

    def test_all_slots_passed_and_defensive_when_clock_or_deadline_missing(self) -> None:
        now_box = [500.0]
        base_budget = 1000.0
        deadline = now_box[0] + base_budget
        tools_ok = SimpleNamespace(
            names=("a", "b"),
            checks={"a": {"ok": True}, "b": {"ok": True}},
        )
        cb_ok = _make_evolver_budget_hint_callback(
            tools_ok,
            base_budget=base_budget,
            deadline_fn=lambda: deadline,
            now_fn=lambda: now_box[0],
        )
        now_box[0] = deadline - 100.0
        hint = cb_ok()
        self.assertIsNotNone(hint)
        assert hint is not None
        self.assertIn("全部 2/2 个候选槽位已通过 check_candidate", hint)

        # Missing/broken deadline, clock, or zero budget MUST NEVER crash
        cb_none = _make_evolver_budget_hint_callback(None, base_budget=1000.0, deadline_fn=lambda: None)
        self.assertIsNone(cb_none())
        cb_zero = _make_evolver_budget_hint_callback(tools_ok, base_budget=0.0, deadline_fn=lambda: deadline)
        self.assertIsNone(cb_zero())
        cb_boom = _make_evolver_budget_hint_callback(
            tools_ok,
            base_budget=1000.0,
            deadline_fn=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            now_fn=lambda: (_ for _ in ()).throw(RuntimeError("clock boom")),
        )
        self.assertIsNone(cb_boom())

    def test_run_evolver_wires_gateway_budget_hint_callback(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="v24.bh@1", dataset="ds_bh"), frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                inc = _make_harness(root / "inc", name="inc_v24", predictor_code="# inc\nclass Predictor: pass\n")
                store(inc)
                ledger_path = root / "ledger.sqlite3"
                with Ledger(ledger_path):
                    pass
                view = {
                    "run_id": "run:v24bh",
                    "seed": {"digest": inc.digest, "name": "seed"},
                    "incumbent": inc.digest,
                    "rounds": [],
                    "adoptions": [],
                }
                fake_gw = _fake_gateway()
                captured_cb = []

                def _capture_run_agent(*_args, **kwargs):
                    gw = kwargs.get("gateway")
                    captured_cb.append(getattr(gw, "budget_hint_callback", None))
                    return _fake_session()

                with (
                    patch.object(evolver, "discover_runtime", return_value=_fake_runtime(root)),
                    patch.object(evolver, "make_gateway", return_value=fake_gw),
                    patch.object(evolver, "run_agent", side_effect=_capture_run_agent),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, {})),
                    patch.object(evolver, "scratch_root", return_value=root / "scratch"),
                    patch.object(evolver, "ecogym_home", return_value=root / "home"),
                ):
                    run_evolver(
                        run_id="run:v24bh",
                        generation=1,
                        suite=_make_suite((bench.task.id,)),
                        tasks=(bench.task,),
                        benches={bench.task.id: bench},
                        incumbent=inc,
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=25.0, candidates=2),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=100_000,
                        model=None,
                        limits=Limits(),
                        local_selection=DEFAULT_LOCAL_SELECTION,
                        method_research="internal",
                    )

                self.assertEqual(len(captured_cb), 1)
                self.assertTrue(callable(captured_cb[0]))
                # Advance clock to 80% used -> callback fires real milestone hint
                with patch.object(clock, "now", return_value=float(fake_gw.deadline) - 300.0):
                    msg = captured_cb[0]()
                self.assertIsNotNone(msg)
                assert msg is not None
                self.assertIn("check_candidate", msg)
                self.assertIn("2/2", msg)


# ---------------------------------------------------------------------------
# TASK 2: screen_templates pre-flight blockers, probe wording, scratch hygiene
# ---------------------------------------------------------------------------


class TestV24Task2PreflightScreenWarningsProbeWordingAndScratchHygiene(unittest.TestCase):
    def test_screen_templates_surfaces_boot2_zero_skill_cell_blocker(self) -> None:
        # Reproduces Run #1 boot2: strong mean gain (+0.12) & non-empty skill on task 2 (so dead_horizons=[]),
        # but task 1 has 2/4 = 50% zero-skill cells (|skill| <= 1e-6), which check_candidate hard-blocks!
        b1 = _make_action_bench(task_id="v24.zc1@1", dataset="g1", with_probes=False, seed_val=1)
        b2 = _make_action_bench(task_id="v24.zc2@1", dataset="g2", with_probes=False, seed_val=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1, b2])
            for vname, tag in (("v_boot2", "boot2"), ("v_clean", "clean")):
                vdir = tools.work / "variants" / vname
                copy_tree(seed().root / "template", vdir)
                (vdir / "predictor.py").write_text(
                    (vdir / "predictor.py").read_text(encoding="utf-8") + f"\n# {tag}\n",
                    encoding="utf-8",
                )

            inc_rep = {
                b1.task.id: {
                    "status": "ok", "score": 0.0, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "",
                    "cells": [{"cell": f"y_main@{h}", "skill": 0.0} for h in (1, 2, 4, 8)],
                },
                b2.task.id: {
                    "status": "ok", "score": 0.0, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "",
                    "cells": [{"cell": f"y_main@{h}", "skill": 0.0} for h in (1, 2, 4, 8)],
                },
            }

            # Also stage a >75% (4/5=80%) severe zero-cell variant to verify V28 retains hard blocker on >75%
            v_severe = tools.work / "variants" / "v_severe"
            copy_tree(seed().root / "template", v_severe)
            (v_severe / "predictor.py").write_text(
                (v_severe / "predictor.py").read_text(encoding="utf-8") + "\n# severe80\n",
                encoding="utf-8",
            )

            def _fake_judge(template_dir: Path, *_args, **_kw):
                txt = (template_dir / "predictor.py").read_text(encoding="utf-8")
                if "# boot2" in txt:
                    return {
                        b1.task.id: {
                            "status": "ok", "score": 0.08, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                            "errors": [], "stderr": "",
                            # 2/4 = 50% zero-skill cells on improving (+0.08 over naive) task -> V28 advisory warning
                            "cells": [
                                {"cell": "y_main@1", "skill": 0.16},
                                {"cell": "y_main@2", "skill": 0.16},
                                {"cell": "y_main@4", "skill": 0.0},
                                {"cell": "y_main@8", "skill": 0.0},
                            ],
                        },
                        b2.task.id: {
                            "status": "ok", "score": 0.17, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                            "errors": [], "stderr": "",
                            # All horizons active on task 2 so all-task dead_horizons is EMPTY!
                            "cells": [
                                {"cell": "y_main@1", "skill": 0.20},
                                {"cell": "y_main@2", "skill": 0.18},
                                {"cell": "y_main@4", "skill": 0.16},
                                {"cell": "y_main@8", "skill": 0.14},
                            ],
                        },
                    }
                if "# severe80" in txt:
                    return {
                        b1.task.id: {
                            "status": "ok", "score": 0.06, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                            "errors": [], "stderr": "",
                            # 4/5 = 80% (>75%) zero-skill cells -> STILL hard-blocked!
                            "cells": [
                                {"cell": "y_main@1", "skill": 0.30},
                                {"cell": "y_main@2", "skill": 0.0},
                                {"cell": "y_main@4", "skill": 0.0},
                                {"cell": "y_main@8", "skill": 0.0},
                                {"cell": "y_main@16", "skill": 0.0},
                            ],
                        },
                        b2.task.id: {
                            "status": "ok", "score": 0.17, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                            "errors": [], "stderr": "",
                            "cells": [
                                {"cell": "y_main@1", "skill": 0.20},
                                {"cell": "y_main@2", "skill": 0.18},
                                {"cell": "y_main@4", "skill": 0.16},
                                {"cell": "y_main@8", "skill": 0.14},
                            ],
                        },
                    }
                return {
                    tid: {
                        "status": "ok", "score": 0.15, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                        "errors": [], "stderr": "",
                        "cells": [{"cell": f"y_main@{h}", "skill": 0.15} for h in (1, 2, 4, 8)],
                    }
                    for tid in (b1.task.id, b2.task.id)
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=_fake_judge),
                patch.object(tools, "_attach_pre_screen", return_value=None),
            ):
                out = tools.screen_templates(["v_boot2", "v_severe", "v_clean"], scope="full")

            by_v = {v["name"]: v for v in out["variants"]}
            boot2 = by_v["v_boot2"]
            self.assertNotIn("dead_horizons", boot2)  # old check was 100% blind to this!
            # V28 P1-2: 50% zero-cell improving task downgrades to advisory warning (no hard blocker)
            self.assertIn("zero_cell_advisory_tasks", boot2)
            self.assertTrue(any("v24.zc1@1" in t and "50%" in t for t in boot2["zero_cell_advisory_tasks"]))
            self.assertIn("zero_cell_advisory", boot2)
            self.assertNotIn("check_candidate_blockers", boot2)
            self.assertTrue(any("收缩回持续性基线提醒" in w for w in boot2.get("warnings") or ()), boot2)

            # >75% (80%) collapse STILL surfaces hard blocker in screen_templates & note!
            severe = by_v["v_severe"]
            self.assertIn("zero_cell_tasks", severe)
            self.assertTrue(any("v24.zc1@1" in t and "80%" in t for t in severe["zero_cell_tasks"]))
            self.assertIn("zero_cell_warning", severe)
            self.assertTrue(
                any("零技能格塌陷硬拦截" in b for b in severe.get("check_candidate_blockers") or ()),
                severe,
            )
            self.assertTrue(any("零技能格塌陷硬拦截" in w for w in severe.get("warnings") or ()), severe)
            self.assertIn("零技能格硬拦截预检", out["note"])

            clean = by_v["v_clean"]
            self.assertNotIn("zero_cell_warning", clean)
            self.assertNotIn("zero_cell_advisory", clean)
            self.assertNotIn("check_candidate_blockers", clean)

    def test_screen_templates_surfaces_static_modularity_hardcoding_and_scratch_blockers(self) -> None:
        bench = _make_action_bench(
            task_id="v24.static@1",
            dataset="g_stat",
            targets=("log_alphaent", "log_betaent", "log_gammaent", "log_deltaent"),
            with_probes=False,
            seed_val=19,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench])
            base_pred = (seed().root / "template" / "predictor.py").read_text(encoding="utf-8")

            # 1) Anti-DoS huge monolith (> 3500L non-stock) -> HARD BLOCKED; 560L passes cleanly under V31!
            v_mono = tools.work / "variants" / "v_mono"
            copy_tree(seed().root / "template", v_mono)
            (v_mono / "predictor.py").write_text(
                base_pred + "\n" + "\n".join(f"_pad_{i} = {i}" for i in range(3600)) + "\n",
                encoding="utf-8",
            )

            # 2) Target-stem hardcoding variant
            v_hc = tools.work / "variants" / "v_hardcode"
            copy_tree(seed().root / "template", v_hc)
            (v_hc / "predictor.py").write_text(
                base_pred + "\nPRIORS = {'alphaent': 1, 'betaent': -1, 'gammaent': 1}\n",
                encoding="utf-8",
            )

            # 3) Extraneous unimported scratch script (_smoke.py containing target stems!)
            v_scr = tools.work / "variants" / "v_scratch"
            copy_tree(seed().root / "template", v_scr)
            (v_scr / "predictor.py").write_text(base_pred + "\n# clean predictor\n", encoding="utf-8")
            (v_scr / "_smoke.py").write_text(
                "COLS = ['alphaent', 'betaent', 'gammaent', 'deltaent']\nprint(COLS)\n",
                encoding="utf-8",
            )

            ok_rep = {
                bench.task.id: {
                    "status": "ok", "score": 0.20, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "",
                    "cells": [{"cell": "log_alphaent@1", "skill": 0.20}],
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "_attach_pre_screen", return_value=None),
            ):
                out = tools.screen_templates(["v_mono", "v_hardcode", "v_scratch"], scope="full")

            by_v = {v["name"]: v for v in out["variants"]}
            self.assertTrue(
                any("模板总代码规模硬拦截" in b for b in by_v["v_mono"].get("check_candidate_blockers") or ()),
                by_v["v_mono"],
            )
            self.assertTrue(
                any("模板硬编码目标列" in b for b in by_v["v_hardcode"].get("check_candidate_blockers") or ()),
                by_v["v_hardcode"],
            )
            scr_blockers = by_v["v_scratch"].get("check_candidate_blockers") or []
            self.assertTrue(any("_smoke.py" in b and "杂项/临时调试脚本" in b for b in scr_blockers), scr_blockers)
            # MUST NOT mislabel unimported _smoke.py as target-stem hardcoding!
            self.assertFalse(any("模板硬编码目标列" in b for b in scr_blockers), scr_blockers)
            self.assertIn("静态检查硬拦截预检", out["note"])

    def test_scratch_file_hygiene_vs_imported_hardcoding_in_check_candidate(self) -> None:
        bench = _make_action_bench(
            task_id="v24.hyg@1",
            dataset="g_hyg",
            targets=("log_alphaent", "log_betaent", "log_gammaent", "log_deltaent"),
            with_probes=False,
            seed_val=23,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench])
            cand_dir = tools.work / "candidates" / "a"
            base_pred = (cand_dir / "template" / "predictor.py").read_text(encoding="utf-8")

            # (a) Unimported template/_smoke.py & template/debug_check.py containing target stems
            (cand_dir / "template" / "predictor.py").write_text(base_pred + "\n# edit\n", encoding="utf-8")
            (cand_dir / "template" / "_smoke.py").write_text(
                "TARGETS = ['alphaent', 'betaent', 'gammaent']\n", encoding="utf-8"
            )
            (cand_dir / "template" / "debug_check.py").write_text("x = 1\n", encoding="utf-8")
            scratch_probs = template_scratch_file_problems(cand_dir)
            self.assertTrue(scratch_probs)
            self.assertIn("template/_smoke.py", scratch_probs[0])
            self.assertIn("template/debug_check.py", scratch_probs[0])
            # Not mislabeled as target-stem hardcoding!
            self.assertEqual(target_stem_hardcoding_problems(cand_dir, [bench.task]), [])

            ok_rep = {
                bench.task.id: {
                    "status": "ok", "score": 0.25, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "",
                    "cells": [{"cell": "log_alphaent@1", "skill": 0.25}],
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                chk = tools.check_candidate("a")
            self.assertFalse(chk["ok"])
            self.assertTrue(
                any("_smoke.py" in p and "杂项/临时调试脚本" in p for p in chk["problems"]),
                chk["problems"],
            )
            self.assertFalse(any("模板硬编码目标列" in p for p in chk["problems"]), chk["problems"])

            # (b) If predictor.py actually imports _smoke, anti-bypass STILL catches target-stem hardcoding!
            (cand_dir / "template" / "debug_check.py").unlink()
            (cand_dir / "template" / "predictor.py").write_text(
                "import _smoke\n" + base_pred, encoding="utf-8"
            )
            self.assertEqual(template_scratch_file_problems(cand_dir), [])
            hc_probs = target_stem_hardcoding_problems(cand_dir, [bench.task])
            self.assertTrue(hc_probs)
            self.assertIn("模板硬编码目标列", hc_probs[0])

            # (c) Clean imported helper template/ecotk/_helpers.py triggers ZERO false positives!
            (cand_dir / "template" / "_smoke.py").unlink()
            (cand_dir / "template" / "ecotk" / "_helpers.py").write_text(
                "def helper(x): return x\n", encoding="utf-8"
            )
            (cand_dir / "template" / "predictor.py").write_text(
                "from ecotk._helpers import helper\n" + base_pred, encoding="utf-8"
            )
            self.assertEqual(template_scratch_file_problems(cand_dir), [])
            self.assertEqual(target_stem_hardcoding_problems(cand_dir, [bench.task]), [])

    def test_probe_rejection_wording_distinguishes_floor_and_actual_incumbent_rates(self) -> None:
        bench = _make_action_bench(task_id="v24.probe_msg@1", dataset="g_pm", with_probes=True, seed_val=29)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        inc_rep = {
            bench.task.id: {
                "status": "ok", "score": 0.0, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y_main@1", "skill": 0.0}],
                "probes": {
                    "probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False,
                    "failed_probes": ["act_monotone"], "sample_size": 32,
                },
            }
        }
        cand_rep_weak = {
            bench.task.id: {
                "status": "ok", "score": 0.10, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y_main@1", "skill": 0.10}],
                "probes": {
                    "probe_status": "failed", "probe_pass_rate": 0.55, "probe_passed": False,
                    "failed_probes": ["act_monotone"], "sample_size": 32,
                },
            }
        }
        cand_rep = {
            bench.task.id: {
                "status": "ok", "score": 0.22, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y_main@1", "skill": 0.22}],
                "probes": {
                    "probe_status": "failed", "probe_pass_rate": 0.55, "probe_passed": False,
                    "failed_probes": ["act_monotone"], "sample_size": 32,
                },
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case A1: weak cold-start candidate (< 0.15) keeps soft floor 70.0%, distinguishing 0.0% tpl / 91.9% ep
            tools = _make_tools(
                root / "cap",
                benches=[bench],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.919,
                fast_track_active=False,
            )
            pred_p = tools.work / "candidates" / "a" / "template" / "predictor.py"
            pred_p.write_text(pred_p.read_text(encoding="utf-8") + "\n# cand_a\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_weak),
            ):
                chk = tools.check_candidate("a")
            self.assertFalse(chk["ok"])
            probe_prob = next(p for p in chk["problems"] if "反事实物理单调性探针门控未通过" in p)
            # V31 Pillar 1: naive seed screen floor = max(0.50, 0.70 - SCREEN_PROBE_JITTER_TOL=0.10) = 60.0%
            # (monotonic in candidate score; distinguishes floor 60.0% vs actual 0.0% tpl / 91.9% ep).
            self.assertIn("门槛下限 60.0%", probe_prob)
            self.assertIn("0.0%", probe_prob)
            self.assertIn("91.9%", probe_prob)
            self.assertNotIn("在任通过率 60.0%", probe_prob)
            pg = chk["smoke"]["probe_gate"]
            self.assertAlmostEqual(pg["required_pass_rate"], 0.60, places=4)
            self.assertIsNone(pg["incumbent_pass_rate"])
            self.assertAlmostEqual(pg["actual_incumbent_template_pass_rate"], 0.0, places=4)
            self.assertAlmostEqual(pg["actual_incumbent_episode_pass_rate"], 0.919, places=4)

            # Case A2: strong candidate (>= 0.15) on naive seed gets IDENTICAL monotonic screen floor 60.0%!
            tools_s = _make_tools(
                root / "cap_strong",
                benches=[bench],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.919,
                fast_track_active=False,
            )
            pred_s = tools_s.work / "candidates" / "a" / "template" / "predictor.py"
            pred_s.write_text(pred_s.read_text(encoding="utf-8") + "\n# cand_s\n", encoding="utf-8")
            with (
                patch.object(tools_s, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools_s, "_judge_template", return_value=cand_rep),
            ):
                chk_s = tools_s.check_candidate("a")
            self.assertFalse(chk_s["ok"])
            probe_prob_s = next(p for p in chk_s["problems"] if "反事实物理单调性探针门控未通过" in p)
            self.assertIn("门槛下限 60.0%", probe_prob_s)
            self.assertIn("0.0%", probe_prob_s)
            self.assertIn("91.9%", probe_prob_s)
            self.assertAlmostEqual(chk_s["smoke"]["probe_gate"]["required_pass_rate"], 0.60, places=4)

            # Case B: bootstrap floor 60.0%, actual incumbent 0.0% tpl / 91.9% episode
            tools_boot = _make_tools(
                root / "boot",
                benches=[bench],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.919,
                bootstrap_mode=True,
                bootstrap_probe_floor=0.60,
            )
            pred_b = tools_boot.work / "candidates" / "a" / "template" / "predictor.py"
            pred_b.write_text(pred_b.read_text(encoding="utf-8") + "\n# cand_b\n", encoding="utf-8")
            with (
                patch.object(tools_boot, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools_boot, "_judge_template", return_value=cand_rep),
            ):
                chk_b = tools_boot.check_candidate("a")
            self.assertFalse(chk_b["ok"])
            probe_prob_b = next(p for p in chk_b["problems"] if "反事实物理单调性探针门控未通过" in p)
            self.assertIn("门槛下限 60.0%", probe_prob_b)
            self.assertIn("0.0%", probe_prob_b)
            self.assertIn("91.9%", probe_prob_b)
            self.assertNotIn("在任通过率 60.0%", probe_prob_b)
            self.assertIsNone(chk_b["smoke"]["probe_gate"]["incumbent_pass_rate"])


# ---------------------------------------------------------------------------
# TASK 3: crossover_brief.md ancestor exclusion & incumbent-beating tiering
# ---------------------------------------------------------------------------


class TestV24Task3CrossoverBriefNoAncestorResurrectionAndTieredRanking(unittest.TestCase):
    def test_run3_gen6_excludes_superseded_ancestor_b1b_and_tried_pairs(self) -> None:
        # Reproduces Run #3 Gen 6 right after g5a (+0.2788) replaced b1b:
        # crossover_pairs=[] and g4b x b1b had a huge raw blend_gain -> MUST NOT resurrect b1b!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = _make_harness(root / "seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
            h_b1b = _make_harness(root / "b1b", name="b1b", predictor_code="# b1b old parent\nclass Predictor: pass\n")
            h_g4b = _make_harness(root / "g4b", name="g4b", predictor_code="# g4b\nclass Predictor: pass\n")
            h_g3a = _make_harness(root / "g3a", name="g3a", predictor_code="# g3a\nclass Predictor: pass\n")
            h_g3b = _make_harness(root / "g3b", name="g3b", predictor_code="# g3b\nclass Predictor: pass\n")
            h_g5a = _make_harness(
                root / "g5a", name="g5a", predictor_code="# g5a new incumbent with fix\nclass Predictor: pass\n"
            )
            archived = {"seed": h_seed, "b1b": h_b1b, "g4b": h_g4b, "g3a": h_g3a, "g3b": h_g3b}
            diversity = {
                "err_corr_vs_incumbent": {
                    h_b1b.digest: 0.72,
                    h_g4b.digest: 0.88,
                    h_g3a.digest: 0.85,
                    h_g3b.digest: 0.84,
                },
                "pairwise": [
                    {
                        "a_digest": h_g4b.digest,
                        "b_digest": h_b1b.digest,
                        "tasks": 4,
                        "err_corr": 0.75,
                        "score_a": 0.2650,
                        "score_b": 0.2600,
                        "blend_score": 0.2820,
                        "blend_gain": 0.0170,
                    },
                    {
                        "a_digest": h_g3a.digest,
                        "b_digest": h_g3b.digest,
                        "tasks": 4,
                        "err_corr": 0.82,
                        "score_a": 0.2600,
                        "score_b": 0.2580,
                        "blend_score": 0.2707,
                        "blend_gain": 0.0107,
                    },
                ],
            }
            points = [
                ArchivePoint(
                    label="b1b", digest=h_b1b.digest, delta=0.001, win_share=0.5,
                    horizons={}, groups={}, status="adopted", parent=h_seed.digest,
                ),
                ArchivePoint(
                    label="g4b", digest=h_g4b.digest, delta=0.002, win_share=0.5,
                    horizons={}, groups={}, status="not_adopted", parent=h_b1b.digest,
                ),
            ]

            # Excluding superseded ancestor b1b AND already-tried (g3a, g3b) -> NO stale reverse-diff brief!
            md_empty = render_crossover_brief(
                h_g5a,
                archived,
                pairs=(),
                points=points,
                diversity=diversity,
                incumbent_score=0.2788,
                ancestor_digests={h_seed.digest, h_b1b.digest},
                tried_pairs={(h_g3a.digest, h_g3b.digest)},
            )
            self.assertEqual(md_empty, "")

            # Primary `pairs` path also skips superseded ancestors & tried pairs!
            stale_pairs = [
                {"a": "g4b", "b": "b1b", "a_strength": "h=1", "b_strength": "h=8"},
                {"a": "g3a", "b": "g3b", "a_strength": "h=1", "b_strength": "h=4"},
            ]
            md_primary_filtered = render_crossover_brief(
                h_g5a,
                archived,
                pairs=stale_pairs,
                points=points,
                diversity=diversity,
                incumbent_score=0.2788,
                ancestor_digests={h_seed.digest, h_b1b.digest},
                tried_pairs={(h_g3a.digest, h_g3b.digest)},
            )
            self.assertEqual(md_primary_filtered, "")

    def test_rank_crossover_pairwise_rows_strictly_tiers_incumbent_beating_above_sub_incumbent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_g5a = _make_harness(root / "g5a", name="g5a", predictor_code="# g5a inc\nclass Predictor: pass\n")
            h_g5b = _make_harness(root / "g5b", name="g5b", predictor_code="# g5b\nclass Predictor: pass\n")
            h_g5c = _make_harness(root / "g5c", name="g5c", predictor_code="# g5c\nclass Predictor: pass\n")
            h_g3a = _make_harness(root / "g3a", name="g3a", predictor_code="# g3a\nclass Predictor: pass\n")
            h_g3b = _make_harness(root / "g3b", name="g3b", predictor_code="# g3b\nclass Predictor: pass\n")
            archived = {"g5b": h_g5b, "g5c": h_g5c, "g3a": h_g3a, "g3b": h_g3b}

            rows = [
                # Sub-incumbent pair with HUGE internal blend_gain (+0.0150) but blend_score 0.2707 < 0.2788!
                {
                    "a_digest": h_g3a.digest,
                    "b_digest": h_g3b.digest,
                    "tasks": 4,
                    "err_corr": 0.78,
                    "score_a": 0.2557,
                    "score_b": 0.2550,
                    "blend_score": 0.2707,
                    "blend_gain": 0.0150,
                },
                # Incumbent-beating pair with modest internal gain (+0.0022) and blend_score 0.2810 > 0.2788
                {
                    "a_digest": h_g5a.digest,
                    "b_digest": h_g5b.digest,
                    "tasks": 4,
                    "err_corr": 0.91,
                    "score_a": 0.2788,
                    "score_b": 0.2775,
                    "blend_score": 0.2810,
                    "blend_gain": 0.0022,
                },
                # Highest incumbent-beating pair (excess +0.0047 > +0.0022)
                {
                    "a_digest": h_g5a.digest,
                    "b_digest": h_g5c.digest,
                    "tasks": 4,
                    "err_corr": 0.93,
                    "score_a": 0.2788,
                    "score_b": 0.2825,
                    "blend_score": 0.2835,
                    "blend_gain": 0.0010,
                },
            ]
            ranked = _rank_crossover_pairwise_rows(rows, incumbent_score=0.2788)
            self.assertEqual(ranked[0]["b_digest"], h_g5c.digest)
            self.assertEqual(ranked[1]["b_digest"], h_g5b.digest)
            self.assertEqual(ranked[2]["a_digest"], h_g3a.digest)

            md = render_crossover_brief(
                h_g5a,
                archived,
                pairs=(),
                points=(),
                diversity={"pairwise": rows, "err_corr_vs_incumbent": {}},
                incumbent_score=0.2788,
            )
            # Top recommended inspiration MUST be incumbent-beating g5c (NOT sub-incumbent g3a x g3b!)
            self.assertIn("## 存档 `g5c`", md)
            self.assertNotIn("## 存档 `g3a`", md)
            self.assertLess(md.index("| `incumbent` | `g5c` |"), md.index("| `g3a` | `g3b` |"))

    def test_run_evolver_passes_ancestor_digests_and_tried_pairs_to_render_crossover_brief(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="v24.xo@1", dataset="ds_xo"), frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = _make_harness(root / "seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
                h_b1b = _make_harness(root / "b1b", name="b1b", predictor_code="# b1b\nclass Predictor: pass\n")
                h_g4b = _make_harness(root / "g4b", name="g4b", predictor_code="# g4b\nclass Predictor: pass\n")
                h_g5a = _make_harness(root / "g5a", name="g5a", predictor_code="# g5a\nclass Predictor: pass\n")
                for h in (h_seed, h_b1b, h_g4b, h_g5a):
                    store(h)

                view = {
                    "run_id": "run:v24xo",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_g5a.digest,
                    "bootstrap_graduated_candidate": {"digest": h_b1b.digest, "label": "b1b"},
                    "adoptions": [{"generation": 5, "name": "a", "digest": h_g5a.digest}],
                    "rounds": [
                        {
                            "generation": 4,
                            "incumbent": h_b1b.digest,
                            "incumbent_after": h_b1b.digest,
                            "finished": True,
                            "episodes": [],
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_g4b.digest,
                                    "status": "not_adopted",
                                    "summary": "尝试交叉 b1b × g4b",
                                    "proposal": "",
                                    "decision": {
                                        "adopted": False,
                                        "reason": "below_min_delta",
                                        "delta": 0.001,
                                        "interval": [-0.002, 0.004],
                                        "tasks": [],
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 5,
                            "incumbent": h_b1b.digest,
                            "incumbent_after": h_g5a.digest,
                            "finished": True,
                            "episodes": [],
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_g5a.digest,
                                    "status": "adopted",
                                    "base": {"digest": h_b1b.digest, "label": "b1b"},
                                    "summary": "g5a replaces b1b",
                                    "decision": {
                                        "adopted": True,
                                        "reason": "adopted",
                                        "delta": 0.015,
                                        "interval": [0.008, 0.022],
                                        "tasks": [],
                                    },
                                }
                            ],
                        },
                    ],
                }
                anc = _collect_ancestor_digests(view, h_g5a.digest)
                self.assertIn(h_b1b.digest, anc)
                self.assertIn(h_seed.digest, anc)
                self.assertNotIn(h_g5a.digest, anc)
                # Self-mentioning candidate digest excludes self-pair; test distinct pair g4b x b1b on a 3rd candidate
                tried_self = _collect_tried_crossover_pairs(
                    view, label_to_digest={"b1b": h_b1b.digest, "g4b": h_g4b.digest}
                )
                self.assertEqual(tried_self, set())
                view["rounds"][0]["candidates"].append(
                    {
                        "name": "c",
                        "digest": "dig_g4c_other",
                        "status": "not_adopted",
                        "summary": "交叉合并 b1b × g4b 方案",
                        "proposal": "",
                        "decision": {
                            "adopted": False,
                            "reason": "below_min_delta",
                            "delta": -0.001,
                            "interval": [-0.005, 0.003],
                            "tasks": [],
                        },
                    }
                )
                tried2 = _collect_tried_crossover_pairs(
                    view, label_to_digest={"b1b": h_b1b.digest, "g4b": h_g4b.digest}
                )
                self.assertIn((min(h_b1b.digest, h_g4b.digest), max(h_b1b.digest, h_g4b.digest)), tried2)

                ledger_path = root / "ledger.sqlite3"
                with Ledger(ledger_path):
                    pass
                seen_kwargs: list[dict] = []

                def _spy_render(*_args, **kwargs):
                    seen_kwargs.append(dict(kwargs))
                    return ""

                with (
                    patch.object(evolver, "discover_runtime", return_value=_fake_runtime(root)),
                    patch.object(evolver, "make_gateway", return_value=_fake_gateway()),
                    patch.object(evolver, "run_agent", return_value=_fake_session()),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, {})),
                    patch.object(evolver, "render_crossover_brief", side_effect=_spy_render),
                    patch.object(evolver, "archive_versions", return_value={"b1b": h_b1b, "g4b": h_g4b}),
                    patch.object(evolver, "scratch_root", return_value=root / "scratch"),
                    patch.object(evolver, "ecogym_home", return_value=root / "home"),
                ):
                    run_evolver(
                        run_id="run:v24xo",
                        generation=6,
                        suite=_make_suite((bench.task.id,)),
                        tasks=(bench.task,),
                        benches={bench.task.id: bench},
                        incumbent=h_g5a,
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=10.0, candidates=2),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=100_000,
                        model=None,
                        limits=Limits(),
                        local_selection=DEFAULT_LOCAL_SELECTION,
                        method_research="internal",
                    )

                self.assertEqual(len(seen_kwargs), 1)
                self.assertIn(h_b1b.digest, seen_kwargs[0]["ancestor_digests"])
                self.assertIn(
                    (min(h_b1b.digest, h_g4b.digest), max(h_b1b.digest, h_g4b.digest)),
                    seen_kwargs[0]["tried_pairs"],
                )

    def test_double_pass_runner_up_not_banned_as_ancestor_across_diversity_pairs_and_brief(self) -> None:
        # Regression for Run #3 Gen 5 double-pass round:
        # BOTH g5a (status="adopted", winner) and g5b (status="passed", runner-up, NOT incumbent)
        # carry decision.adopted=True. _collect_ancestor_digests MUST NOT classify g5b as an ancestor,
        # so g5b stays eligible in version_diversity, crossover_pairs, and render_crossover_brief.
        bench = synthetic_bench(
            task=synthetic_task(id="v24.dp@2", dataset="ds_dp", horizons=(1, 2, 4, 8)),
            frame=synthetic_frame(days=24, seed=55),
        )
        stg = bench.stage("model_selection")
        obs = np.asarray(stg.observed, dtype=np.float64)
        base = np.asarray(stg.baseline, dtype=np.float64)
        diff_arr = obs - base

        def _make_orth_eval(scale: float, noise_seed: int, noise_amp: float, solver: str) -> Evaluation:
            rng = np.random.default_rng(noise_seed)
            pred = base + scale * diff_arr + rng.normal(0.0, noise_amp * float(np.std(diff_arr)), size=obs.shape)
            return Evaluation(SimpleNamespace(solver=solver), stg, pred, np.zeros(len(stg.cells), dtype=np.int64))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = _make_harness(root / "seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
            h_g1a = _make_harness(root / "g1a", name="g1a", predictor_code="# g1a old inc\nclass Predictor: pass\n")
            h_g4b = _make_harness(root / "g4b", name="g4b", predictor_code="# g4b peer\nclass Predictor: pass\n")
            h_g5a = _make_harness(root / "g5a", name="g5a", predictor_code="# g5a winner\nclass Predictor: pass\n")
            h_g5b = _make_harness(root / "g5b", name="g5b", predictor_code="# g5b runner-up\nclass Predictor: pass\n")
            h_g6a = _make_harness(root / "g6a", name="g6a", predictor_code="# g6a next inc\nclass Predictor: pass\n")

            ep_by_lbl: dict[str, dict] = {}
            for lbl, h, sc, nseed, namp in (
                ("seed", h_seed, 0.05, 1, 0.30),
                ("g1a", h_g1a, 0.25, 2, 0.25),
                ("g4b", h_g4b, 0.27, 3, 0.22),
                ("g5a", h_g5a, 0.30, 4, 0.20),
                ("g5b", h_g5b, 0.295, 5, 0.20),
            ):
                ev = _make_orth_eval(sc, nseed, namp, lbl)
                p = root / f"{lbl}.npz"
                save_predictions(p, bench, ev)
                ep_by_lbl[lbl] = {
                    "episode": f"ep:{lbl}",
                    "harness": h.digest,
                    "role": "incumbent" if lbl in ("seed", "g1a", "g5a") else "candidate",
                    "task": bench.task.id,
                    "status": "finished",
                    "score_status": "ok",
                    "score": float(ev.score()),
                    "fast_track": True,
                    "predictions": str(p),
                    "predictions_digest": file_digest(p),
                }

            view = {
                "run_id": "run:v24dp",
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": h_g5a.digest,
                "adoptions": [
                    {"generation": 1, "name": "a", "digest": h_g1a.digest},
                    {"generation": 5, "name": "a", "digest": h_g5a.digest},
                ],
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "outcome": "adopted",
                        "adopted": "a",
                        "incumbent": h_seed.digest,
                        "incumbent_after": h_g1a.digest,
                        "episodes": [ep_by_lbl["seed"], ep_by_lbl["g1a"]],
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_g1a.digest,
                                "parent": h_seed.digest,
                                "status": "adopted",
                                "decision": {"adopted": True, "delta": 0.03},
                            }
                        ],
                    },
                    {
                        "generation": 4,
                        "finished": True,
                        "outcome": "kept",
                        "adopted": None,
                        "incumbent": h_g1a.digest,
                        "incumbent_after": h_g1a.digest,
                        "episodes": [ep_by_lbl["g4b"]],
                        "candidates": [
                            {
                                "name": "b",
                                "digest": h_g4b.digest,
                                "parent": h_g1a.digest,
                                "status": "not_adopted",
                                "decision": {"adopted": False, "delta": 0.005},
                            }
                        ],
                    },
                    {
                        "generation": 5,
                        "finished": True,
                        "outcome": "adopted",
                        "adopted": "a",
                        "incumbent": h_g1a.digest,
                        "incumbent_after": h_g5a.digest,
                        "episodes": [ep_by_lbl["g5a"], ep_by_lbl["g5b"]],
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_g5a.digest,
                                "parent": h_g1a.digest,
                                "status": "adopted",
                                "decision": {"adopted": True, "delta": 0.0135},
                            },
                            {
                                "name": "b",
                                "digest": h_g5b.digest,
                                "parent": h_g1a.digest,
                                "status": "passed",
                                "decision": {"adopted": True, "delta": 0.0117},
                            },
                        ],
                    },
                ],
            }

            anc = _collect_ancestor_digests(view, h_g5a.digest)
            self.assertIn(h_seed.digest, anc)
            self.assertIn(h_g1a.digest, anc)
            self.assertNotIn(h_g5a.digest, anc)
            self.assertNotIn(h_g5b.digest, anc)

            # Even after a subsequent Gen 6 adopts g6a (superseding g5a), g5b STILL is not an ancestor!
            view_g6 = {
                **view,
                "incumbent": h_g6a.digest,
                "rounds": [
                    *view["rounds"],
                    {
                        "generation": 6,
                        "finished": True,
                        "outcome": "adopted",
                        "adopted": "a",
                        "incumbent": h_g5a.digest,
                        "incumbent_after": h_g6a.digest,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_g6a.digest,
                                "parent": h_g5a.digest,
                                "status": "adopted",
                                "decision": {"adopted": True, "delta": 0.01},
                            }
                        ],
                    },
                ],
            }
            anc_g6 = _collect_ancestor_digests(view_g6, h_g6a.digest)
            self.assertIn(h_g5a.digest, anc_g6)
            self.assertNotIn(h_g5b.digest, anc_g6)

            # Minimal legacy fixture without status / rd["adopted"] / rd["incumbent_after"] preserves fallback,
            # while status="passed" without rd["adopted"]/rd["incumbent_after"] still NEVER bans g5b.
            legacy_view = {
                "rounds": [
                    {
                        "generation": 1,
                        "candidates": [
                            {"digest": h_g1a.digest, "decision": {"adopted": True}},
                        ],
                    },
                    {
                        "generation": 2,
                        "candidates": [
                            {"digest": h_g5b.digest, "status": "passed", "decision": {"adopted": True}},
                        ],
                    },
                ],
            }
            anc_legacy = _collect_ancestor_digests(legacy_view, h_g5a.digest)
            self.assertIn(h_g1a.digest, anc_legacy)
            self.assertNotIn(h_g5b.digest, anc_legacy)

            # 1) version_diversity keeps g5a x g5b while still excluding superseded ancestor g1a
            inc_sc = ep_by_lbl["g5a"]["score"]
            div = version_diversity(
                view,
                lambda tid: bench if tid == bench.task.id else None,
                incumbent=h_g5a.digest,
                incumbent_score=inc_sc,
                ancestor_digests=anc,
            )
            pair_sets = [{row["a_digest"], row["b_digest"]} for row in div["pairwise"]]
            self.assertIn({h_g5a.digest, h_g5b.digest}, pair_sets)
            self.assertFalse(any(h_g1a.digest in ps for ps in pair_sets))

            # 2) crossover_pairs keeps g5b eligible
            inc_abs = {"score": 0.2788, "horizons": {1: 0.300, 8: 0.250}, "groups": {}, "tasks": {}}
            points = [
                ArchivePoint(
                    label="g1a",
                    digest=h_g1a.digest,
                    delta=0.03,
                    win_share=1.0,
                    horizons={1: 0.03, 8: 0.03},
                    groups={},
                    status="adopted",
                    parent=h_seed.digest,
                    abs_score=0.265,
                    abs_horizons={1: 0.290, 8: 0.240},
                ),
                ArchivePoint(
                    label="g5b",
                    digest=h_g5b.digest,
                    delta=0.0117,
                    win_share=0.75,
                    horizons={1: 0.005, 8: 0.025},
                    groups={},
                    status="passed",
                    parent=h_g1a.digest,
                    abs_score=0.2770,
                    abs_horizons={1: 0.295, 8: 0.265},
                ),
                ArchivePoint(
                    label="g4b",
                    digest=h_g4b.digest,
                    delta=0.0054,
                    win_share=0.75,
                    horizons={1: 0.025, 8: 0.002},
                    groups={},
                    status="not_adopted",
                    parent=h_g1a.digest,
                    abs_score=0.2740,
                    abs_horizons={1: 0.312, 8: 0.245},
                ),
            ]
            xo_pairs = crossover_pairs(
                points,
                incumbent_abs=inc_abs,
                incumbent_digest=h_g5a.digest,
                ancestor_digests=anc,
            )
            self.assertTrue(any({p["a"], p["b"]} == {"g5b", "g4b"} for p in xo_pairs))

            # 3) render_crossover_brief surfaces g5b cleanly (both via pairwise incumbent-pair mode and pairs)
            archived = {"seed": h_seed, "g1a": h_g1a, "g4b": h_g4b, "g5b": h_g5b}
            md_div = render_crossover_brief(
                h_g5a,
                archived,
                pairs=(),
                points=points,
                diversity=div,
                incumbent_score=inc_sc,
                ancestor_digests=anc,
            )
            self.assertIn("`g5b`", md_div)
            self.assertNotIn("`g1a`", md_div)

            md_pairs = render_crossover_brief(
                h_g5a,
                archived,
                pairs=xo_pairs,
                points=points,
                diversity=div,
                incumbent_score=inc_sc,
                ancestor_digests=anc,
            )
            self.assertIn("`g5b`", md_pairs)
            self.assertNotIn("`g1a`", md_pairs)


# ---------------------------------------------------------------------------
# TASK 4: Compact LLM artifact payloads & tabular artifact_predict_contract
# ---------------------------------------------------------------------------


class TestV24Task4CompactArtifactPayloadsAndTabularContract(unittest.TestCase):
    def _bloated_feature_schema(self) -> dict:
        return {
            "schema_version": "tabular_v2",
            "lookback": 48,
            "horizons": [1, 2, 4, 8],
            "channel_independent": True,
            "exog_names": ["u", "temp"],
            "exog_col_stats": {f"col_{i}": [float(i), 1.5] for i in range(40)},
            "exog_col_stats_by_task": {
                f"task_{t}": {f"col_{i}": [float(i), 1.5] for i in range(40)}
                for t in range(8)
            },
            "future_col_stats": {f"fut_{i}": [0.5, 0.25] for i in range(20)},
            "future_col_stats_by_task": {
                f"task_{t}": {f"fut_{i}": [0.5, 0.25] for i in range(20)}
                for t in range(8)
            },
        }

    def _bloated_tensors(self, count: int = 32) -> dict[str, np.ndarray]:
        return {f"encoder.layer_{i}.weight": np.zeros((16, 16), dtype=np.float32) for i in range(count)}

    def test_compact_artifact_summary_strips_col_stats_and_summarizes_tensor_schema(self) -> None:
        raw_fs = self._bloated_feature_schema()
        raw_ts = {f"layer_{i}.w": {"shape": [16, 16], "dtype": "float32"} for i in range(48)}
        raw = {
            "digest": "abc123",
            "name": "nsm_ude_pulse_v1",
            "feature_schema": raw_fs,
            "tensor_schema": raw_ts,
        }
        raw_bytes = len(json.dumps(raw))
        compact = _compact_artifact_summary_for_llm(raw)
        compact_bytes = len(json.dumps(compact))

        self.assertGreater(raw_bytes, 10_000)
        self.assertLess(compact_bytes, 600)
        # Compact feature_schema keeps metadata & strips all *_col_stats*
        c_fs = compact["feature_schema"]
        self.assertEqual(c_fs["schema_version"], "tabular_v2")
        self.assertEqual(c_fs["lookback"], 48)
        self.assertEqual(c_fs["exog_names"], ["u", "temp"])
        self.assertFalse(any("col_stats" in k for k in c_fs))
        # tensor_schema summarized to <200 bytes
        c_ts = compact["tensor_schema"]
        self.assertEqual(c_ts["tensor_count"], 48)
        self.assertEqual(c_ts["total_params"], 48 * 256)
        self.assertEqual(c_ts["dtypes"], ["float32"])
        self.assertLess(len(json.dumps(c_ts)), 200)
        # Original dict MUST NOT be mutated!
        self.assertIn("exog_col_stats_by_task", raw["feature_schema"])
        self.assertIn("layer_0.w", raw["tensor_schema"])

    def test_list_model_tools_compact_payload_and_artifact_predict_contract(self) -> None:
        bench = _make_action_bench(task_id="v24.mt@1", dataset="ds_mt", with_probes=False, seed_val=31)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "artifacts")
            saved_digests = []
            for idx in range(4):
                saved = art_store.save(
                    name=f"art_{idx}",
                    kind="sequence_forecaster",
                    trainer="nsm_ude_pulse",
                    weights=self._bloated_tensors(32),
                    train_tasks=[bench.task.id],
                    max_stage="calibration_fit_prefix",
                    config={"epochs": 10},
                    feature_schema=self._bloated_feature_schema(),
                    metrics={"blend_uq_gain": 0.02},
                )
                saved_digests.append(saved["digest"])

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                allowed_models=("tabm", "realmlp", "lightgbm", "nsm_ude_pulse", "builtin_ridge_mlp"),
                artifacts=art_store,
                run_id="run_v24_mt",
                generation=7,
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx)
            fake_caps = {
                "hardware": {"effective_device": "cuda"},
                "model_runtime_ready": True,
                "models": {
                    "tabm": {"status": "ready", "device": "cuda"},
                    "realmlp": {"status": "ready", "device": "cuda"},
                    "lightgbm": {"status": "ready", "device": "cpu"},
                    "nsm_ude_pulse": {"status": "ready", "device": "cuda"},
                    "builtin_ridge_mlp": {"status": "ready", "device": "cpu"},
                },
            }
            with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
                res = tools.list_model_tools()

            # 1) All 4 artifacts are compact (< 6KB total instead of ~45KB!) with ZERO col_stats bloat
            payload_str = json.dumps(res)
            self.assertNotIn("col_stats", payload_str)
            self.assertEqual(len(res["artifacts"]), 4)
            for art in res["artifacts"]:
                self.assertEqual(art["tensor_schema"]["tensor_count"], 32)
                self.assertEqual(art["tensor_schema"]["total_params"], 32 * 256)
                self.assertLess(len(json.dumps(art["tensor_schema"])), 200)
                self.assertEqual(art["feature_schema"]["lookback"], 48)

            # 2) Full on-disk manifests in ArtifactStore remain 100% intact!
            for dig in saved_digests:
                on_disk = art_store.get(dig)
                self.assertIsNotNone(on_disk)
                assert on_disk is not None
                self.assertIn("exog_col_stats_by_task", on_disk["feature_schema"])
                self.assertIn("encoder.layer_0.weight", on_disk["tensor_schema"])

            # 3) Ready built-in trainers (including tabm & realmlp!) expose artifact_predict_contract
            by_trainer = {tr["id"]: tr for tr in res["trainers"]}
            expected_contract = "predict_artifact(digest, raw_history, future=future, spec=spec)"
            for tid in ("tabm", "realmlp", "lightgbm", "nsm_ude_pulse", "builtin_ridge_mlp"):
                self.assertEqual(by_trainer[tid].get("artifact_predict_contract"), expected_contract)

    def test_train_standalone_model_returns_compact_manifest_while_disk_stays_full(self) -> None:
        bench = _make_action_bench(task_id="v24.tsm@1", dataset="ds_tsm", with_probes=False, seed_val=37)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "artifacts")
            saved = art_store.save(
                name="tabm_compact",
                kind="tabular_regressor",
                trainer="tabm",
                weights=self._bloated_tensors(24),
                train_tasks=[bench.task.id],
                max_stage="calibration_fit_prefix",
                config={"seed": 0},
                feature_schema=self._bloated_feature_schema(),
                metrics={"train_loss": 0.05},
            )
            dig = saved["digest"]

            class _FakeBroker:
                def train_standalone(self, **_kw):
                    return {"artifact_digest": dig, "manifest": saved, "device_used": "cuda"}

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                allowed_models=("tabm",),
                broker=_FakeBroker(),
                artifacts=art_store,
                run_id="run_v24_tsm",
                generation=7,
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx)
            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.20}):
                out = tools.train_standalone_model("tabm_compact", "tabular_regressor", "tabm", eval_scope="fast")

            # LLM-facing returned manifest is compact
            ret_m = out["manifest"]
            self.assertFalse(any("col_stats" in k for k in ret_m["feature_schema"]))
            self.assertEqual(ret_m["tensor_schema"]["tensor_count"], 24)
            self.assertEqual(ret_m["tensor_schema"]["total_params"], 24 * 256)
            self.assertLess(len(json.dumps(ret_m["tensor_schema"])), 200)

            # On-disk manifest preserves full feature_schema & tensor_schema untouched!
            disk_m = art_store.get(dig)
            assert disk_m is not None
            self.assertIn("exog_col_stats_by_task", disk_m["feature_schema"])
            self.assertIn("encoder.layer_0.weight", disk_m["tensor_schema"])


# ---------------------------------------------------------------------------
# TASK 5: Probe-safe blend_w step-down & calibrated standalone probe_passed
# ---------------------------------------------------------------------------


class TestV24Task5ProbeSafeBlendStepDownAndCalibratedStandaloneProbes(unittest.TestCase):
    def test_calibrated_standalone_probe_passed_and_all_probes_passed(self) -> None:
        # 0.933 with 1 minor failed probe, 0 errors -> calibrated passed=True, all_probes_passed=False
        agg_93 = _aggregate_probe_summaries({
            "t1": {"probe_passed": False, "probe_pass_rate": 0.933, "probe_status": "failed", "failed_probes": ["p1"]}
        })
        assert agg_93 is not None
        self.assertTrue(agg_93["passed"])
        self.assertFalse(agg_93["all_probes_passed"])
        self.assertEqual(agg_93["probe_errors"], 0)

        # Exact standalone fallback floor (0.70, 0 errors) -> passed=True, all_probes_passed=False
        # (while canonical gates.CALIBRATED_PROBE_FLOOR == 0.50).
        self.assertAlmostEqual(CALIBRATED_PROBE_FLOOR, 0.50, places=4)
        self.assertAlmostEqual(DEFAULT_STANDALONE_PROBE_FLOOR, 0.70, places=4)
        agg_floor = _aggregate_probe_summaries({
            "t1": {
                "probe_passed": False,
                "probe_pass_rate": DEFAULT_STANDALONE_PROBE_FLOOR,
                "probe_status": "failed",
                "failed_probes": ["p1"],
            }
        })
        assert agg_floor is not None
        self.assertTrue(agg_floor["passed"])
        self.assertFalse(agg_floor["all_probes_passed"])

        # Below floor (0.65) -> passed=False, all_probes_passed=False
        agg_low = _aggregate_probe_summaries({
            "t1": {"probe_passed": False, "probe_pass_rate": 0.65, "probe_status": "failed", "failed_probes": ["p1"]}
        })
        assert agg_low is not None
        self.assertFalse(agg_low["passed"])
        self.assertFalse(agg_low["all_probes_passed"])

        # Perfect (1.0, 0 failed, 0 errors) -> both True
        agg_perf = _aggregate_probe_summaries({
            "t1": {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed", "failed_probes": []}
        })
        assert agg_perf is not None
        self.assertTrue(agg_perf["passed"])
        self.assertTrue(agg_perf["all_probes_passed"])

        # Fail-closed on probe error even if other tasks hit 100%
        agg_err = _aggregate_probe_summaries({
            "t1": {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed"},
            "t2": {"probe_passed": False, "probe_pass_rate": 0.0, "probe_status": "error", "failed_probes": ["boom"]},
        })
        assert agg_err is not None
        self.assertFalse(agg_err["passed"])
        self.assertFalse(agg_err["all_probes_passed"])
        self.assertEqual(agg_err["probe_errors"], 1)

        # Also verify train_standalone_model persists calibrated probe_passed & strict all_probes_passed
        bench = _make_action_bench(task_id="v24.sp@1", dataset="ds_sp", with_probes=True, seed_val=41)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "artifacts")
            saved = art_store.save(
                name="nsm_probe",
                kind="sequence_forecaster",
                trainer="nsm_ude_pulse",
                weights={"w": np.ones((4,), dtype=np.float32)},
                train_tasks=[bench.task.id],
                max_stage="calibration_fit_prefix",
                config={},
                feature_schema={},
                metrics={},
            )
            dig = saved["digest"]

            class _FakeBroker:
                def train_standalone(self, **_kw):
                    return {"artifact_digest": dig, "manifest": saved, "device_used": "cuda"}

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=True
                ),
                allowed_models=("nsm_ude_pulse",),
                broker=_FakeBroker(),
                artifacts=art_store,
                run_id="run_v24_sp",
                generation=7,
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx)
            fake_eval = {
                "status": "ok",
                "mean": 0.25,
                "probes": {
                    "tasks": 1,
                    "evaluated_tasks": 1,
                    "passed": True,
                    "all_probes_passed": False,
                    "pass_rate": 0.933,
                    "probe_errors": 0,
                    "failed_tasks": {bench.task.id: ["minor_probe"]},
                },
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=fake_eval):
                out = tools.train_standalone_model("nsm_probe", "sequence_forecaster", "nsm_ude_pulse")

            m_metrics = out["manifest"]["metrics"]
            self.assertTrue(m_metrics["probe_passed"])
            self.assertFalse(m_metrics["all_probes_passed"])
            self.assertAlmostEqual(m_metrics["probe_pass_rate"], 0.933, places=4)

    def test_probe_safe_blend_w_step_down_recovers_nsm_ude_pulse_scenario(self) -> None:
        # Reproduces Run #4 Gen 7 nsm_ude_pulse (calibrated probe_bar aligned with suite.py:381-383 = 0.90):
        # Incumbent has 0.94 probe pass rate -> calibrated probe_bar = min(0.94 - 0.02, 0.90) = 0.90;
        # unconstrained peak-pre bw=0.35 gets 0.8700 (<0.90); step-down checks 0.20 (0.8850 < 0.90),
        # then 0.15 (0.9150 >= 0.90 with positive gain) -> promotes w=0.15!
        bench = _make_action_bench(task_id="v24.blend@1", dataset="ds_bl", with_probes=True, seed_val=43)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc_strong", name="g5b", predictor_code="# inc g5b\nclass Predictor: pass\n")
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                incumbent_episode_probe_rate=0.94,
                incumbent=inc,
            )
            art_tpl = root / "art_tpl"
            copy_tree(seed().root / "template", art_tpl)
            (art_tpl / "predictor.py").write_text("# nsm_ude_pulse\nclass Predictor: pass\n", encoding="utf-8")

            # Seed cached pre & uq evals so w=0.35 maximizes pre_gain while w=0.15 still has positive gain:
            # inc predicts 0.5*(obs-base) and cand predicts 1.9*(obs-base) -> optimal w = 0.5/1.4 ~= 0.357 -> grid 0.35.
            inc_dig = tools._incumbent_template_digest()
            cand_dig = evolver.template_digest(art_tpl)
            inc_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 0.5, solver="inc")
            cand_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 1.9, solver="cand")
            inc_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 0.5, solver="inc")
            cand_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 1.9, solver="cand")

            _seed_cached_evals(tools, PRE_LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_pre_ev})
            _seed_cached_evals(tools, PRE_LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_pre_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_uq_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_uq_ev})

            inc_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(inc_uq_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
                    "cells": inc_uq_ev.cells(),
                    "probes": {
                        "probe_status": "failed",
                        "probe_pass_rate": 0.94,
                        "probe_passed": False,
                        "sample_size": 32,
                    },
                }
            }
            inc_pre_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(inc_pre_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
                    "cells": inc_pre_ev.cells(),
                }
            }
            cand_uq_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(cand_uq_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
                    "cells": cand_uq_ev.cells(),
                    "probes": {"probe_status": "failed", "probe_pass_rate": 0.7031, "probe_passed": False},
                }
            }
            cand_pre_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(cand_pre_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
                    "cells": cand_pre_ev.cells(),
                }
            }

            probed_weights: list[float] = []

            def _fake_run_probes(_bench, tpl_dir: Path, *_args, **_kw):
                # Read BLEND_W from the generated convex blend wrapper template
                pred_txt = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                w_line = next(ln for ln in pred_txt.splitlines() if ln.startswith("BLEND_W = "))
                w_val = float(w_line.split("=", 1)[1].strip())
                probed_weights.append(w_val)
                rate_by_w = {
                    0.35: 0.8700,
                    0.20: 0.8850,
                    0.15: 0.9150,
                    0.10: 0.9350,
                    0.05: 0.9500,
                }
                pr = rate_by_w[round(w_val, 2)]
                return {
                    "probe_passed": False,
                    "probe_pass_rate": pr,
                    "probe_status": "failed",
                    "failed_probes": ["p_minor"],
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_pre_rep),
                patch.object(tools, "_judge_template", return_value=cand_uq_rep),
                patch.object(tools, "_judge_template_pre", return_value=cand_pre_rep),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=_fake_run_probes),
            ):
                res = tools._evaluate_probe_template(
                    art_tpl,
                    label="artifact:nsm_ude_pulse",
                    scope="full",
                    run_probes=True,
                    evaluate_blend_gates=True,
                )

            # Probed unconstrained 0.35 -> stepped down on V31 BLEND_WEIGHT_GRID (0.10, 0.20, 0.35, ...) to 0.20 -> 0.10
            self.assertEqual(probed_weights, [0.35, 0.20, 0.10])
            # Primary recommendation promoted to probe-safe w=0.10
            self.assertAlmostEqual(res["blend_w"], 0.10, places=4)
            self.assertAlmostEqual(res["blend_probe_pass_rate"], 0.935, places=4)
            self.assertAlmostEqual(res["blend_probe_bar"], 0.90, places=4)
            self.assertTrue(res["blend_probe_safe"])
            self.assertGreater(res["blend_pre_gain"], 0.0)
            self.assertGreater(res["blend_uq_gain"], 0.0)
            # Unconstrained peak-pre weight & probe rate preserved transparently!
            self.assertAlmostEqual(res["unconstrained_blend_w"], 0.35, places=4)
            self.assertAlmostEqual(res["unconstrained_blend_probe_pass_rate"], 0.87, places=4)
            self.assertGreater(res["unconstrained_blend_pre_gain"], res["blend_pre_gain"])

    def test_probe_safe_blend_w_fallback_to_calibrated_floor_and_fast_path_when_safe(self) -> None:
        bench = _make_action_bench(task_id="v24.blend2@1", dataset="ds_bl2", with_probes=True, seed_val=47)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc_plain", name="g1a", predictor_code="# inc g1a\nclass Predictor: pass\n")
            # No incumbent probe rate available -> falls back to CALIBRATED_PROBE_FLOOR (0.70)
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                incumbent_episode_probe_rate=None,
                incumbent=inc,
            )
            art_tpl = root / "art_tpl"
            copy_tree(seed().root / "template", art_tpl)
            (art_tpl / "predictor.py").write_text("# cand2\nclass Predictor: pass\n", encoding="utf-8")

            inc_dig = tools._incumbent_template_digest()
            cand_dig = evolver.template_digest(art_tpl)
            inc_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 0.5, solver="inc")
            cand_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 1.9, solver="cand")
            inc_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 0.5, solver="inc")
            cand_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 1.9, solver="cand")
            _seed_cached_evals(tools, PRE_LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_pre_ev})
            _seed_cached_evals(tools, PRE_LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_pre_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_uq_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_uq_ev})

            inc_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(inc_uq_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "cells": inc_uq_ev.cells(),
                }
            }
            inc_pre_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(inc_pre_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "cells": inc_pre_ev.cells(),
                }
            }
            cand_uq_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(cand_uq_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "cells": cand_uq_ev.cells(),
                }
            }
            cand_pre_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(cand_pre_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "cells": cand_pre_ev.cells(),
                }
            }

            # (a) Unconstrained 0.35 fails CALIBRATED_PROBE_FLOOR (0.62 < 0.70) -> steps down to w=0.10 (0.78 >= 0.70)
            def _probe_floor_fallback(_bench, tpl_dir: Path, *_args, **_kw):
                w_line = next(
                    ln for ln in (tpl_dir / "predictor.py").read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BLEND_W = ")
                )
                w_val = round(float(w_line.split("=", 1)[1].strip()), 2)
                rates = {0.35: 0.62, 0.20: 0.66, 0.15: 0.68, 0.10: 0.78, 0.05: 0.85}
                return {"probe_passed": False, "probe_pass_rate": rates[w_val], "probe_status": "failed"}

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_pre_rep),
                patch.object(tools, "_judge_template", return_value=cand_uq_rep),
                patch.object(tools, "_judge_template_pre", return_value=cand_pre_rep),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=_probe_floor_fallback),
            ):
                res_step = tools._evaluate_probe_template(
                    art_tpl, label="artifact:floor_step", scope="full", run_probes=True, evaluate_blend_gates=True
                )

            self.assertAlmostEqual(res_step["blend_probe_bar"], DEFAULT_STANDALONE_PROBE_FLOOR, places=4)
            self.assertAlmostEqual(res_step["blend_w"], 0.10, places=4)
            self.assertAlmostEqual(res_step["blend_probe_pass_rate"], 0.78, places=4)
            self.assertTrue(res_step["blend_probe_safe"])
            self.assertAlmostEqual(res_step["unconstrained_blend_w"], 0.35, places=4)
            self.assertAlmostEqual(res_step["unconstrained_blend_probe_pass_rate"], 0.62, places=4)

            # (b) When unconstrained w=0.35 ALREADY passes probe bar (>= 0.70), zero step-down runs!
            calls_safe: list[float] = []

            def _probe_already_safe(_bench, tpl_dir: Path, *_args, **_kw):
                w_line = next(
                    ln for ln in (tpl_dir / "predictor.py").read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BLEND_W = ")
                )
                calls_safe.append(round(float(w_line.split("=", 1)[1].strip()), 2))
                return {"probe_passed": False, "probe_pass_rate": 0.85, "probe_status": "failed"}

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_pre_rep),
                patch.object(tools, "_judge_template", return_value=cand_uq_rep),
                patch.object(tools, "_judge_template_pre", return_value=cand_pre_rep),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=_probe_already_safe),
            ):
                res_ok = tools._evaluate_probe_template(
                    art_tpl, label="artifact:already_safe", scope="full", run_probes=True, evaluate_blend_gates=True
                )

            self.assertEqual(calls_safe, [0.35])
            self.assertAlmostEqual(res_ok["blend_w"], 0.35, places=4)
            self.assertTrue(res_ok["blend_probe_safe"])
            self.assertNotIn("unconstrained_blend_w", res_ok)


if __name__ == "__main__":
    unittest.main()
