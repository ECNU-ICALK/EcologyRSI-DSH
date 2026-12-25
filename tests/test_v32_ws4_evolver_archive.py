"""V32 Workstream 4 regression tests: Evolver, Beam, Playbook, Experience, Pareto & Evidence.

Covers all 10 verified WS-4 root-cause fixes:
- O7:  ``exp_artifacts.get("attribution_records")`` restores local->holdout shrinkage calibration
- O8:  ``trivial_doc_edit`` functional/twin dedup parity under fast-track while keeping inner co-evolution intact
- O9:  ``dead_ends`` covers same-run ``delta >= min_delta`` rejected candidates for exact-twin dedup only
- O10: ``_incumbent_is_naive_template`` prefers full smoke, cache hydration before ``_fast_benches``,
       and ``_warm_incumbent_evals`` runs inline probes in a single ``fit()``
- O11: ``train_standalone_model`` ``dedup_hit=True`` skips OOF/disk-downgrade/events/markdown duplication;
       ``_evaluate_probe_template`` uses ``COLD_START_NAIVE_LOCAL_SCORE`` & drops ``inc_ep_pr`` ratchet;
       ``_augment_model_artifacts_md`` V30 idempotency; ``evolver_follow_up`` V31 ``trivial_doc_edit`` wording;
       installed ``chronos2_cov``/``chronos_bolt`` hints preferred over uninstalled ``chronos3_*``
- DI-2: Track-2 ``custom:*`` 2-strike same-hash dry-run circuit breaker
- DI-3: Zero-extra-fit advisory ``se_uq``/``t_uq`` and ``se_pre``/``t_pre`` in ``screen_templates``
- O13: ``beam.select_top_k_frontier`` scale-purity across ``template_direct`` <-> ``agent_episode`` &
       V31 probe/diagnostic/incumbent-timeout rejection filtering
- O14: Unified ``beam.py`` <-> ``playbook.py`` canonical axis taxonomy (no duplicate Mode B charters)
- O16: Deterministic ``MECHANISM_UNADOPTED_COOLDOWN_ROUNDS=2`` in ``build_experience_playbook`` &
       negative-ref-isolated ``mode_b_scopes`` in ``build_experience_artifacts``
- O15/O17: ``pareto.build_structural_directives`` ``pre_agg``-first priority, ``extract_points`` scale & gate
           guards, V31 prose sync, ``pred_rms_dist_by_digest`` / ``playbook_dead_ends`` wiring, and
           single-pass O(1)-scan provenance index in ``evidence.related_runs``
"""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation, Genome
from ecogym.evolution import beam, evidence, experience, pareto, playbook
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution.evolver import (
    COLD_START_NAIVE_LOCAL_SCORE,
    CUSTOM_DRY_RUN_MAX_CONSECUTIVE_FAILURES,
    EvolverSettings,
    EvolverTools,
    _augment_model_artifacts_md,
    _warm_incumbent_evals,
    brief,
    dead_ends,
    evolver_follow_up,
    run_evolver,
    saturated_mechanisms,
    smoke_cache_key,
    template_digest,
)
from ecogym.evolution.fold import EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE, fold
from ecogym.harness import Harness, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(root: Path, *, name: str = "h", predictor: str = "def predict(): return 0\n") -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "summary {name}"\n\n[agent]\nmodel = "deepseek/deepseek-chat"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("Use walk_forward/1 multi-window validation.\n", encoding="utf-8")
    (root / "memory").mkdir(exist_ok=True)
    (root / "memory" / "lessons.md").write_text("# Lessons\n", encoding="utf-8")
    (root / "template").mkdir(exist_ok=True)
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    return Harness.load(root)


def _ok_report(
    score: float,
    *,
    forecast_digest: str = "fd_default",
    seconds: float = 2.0,
    probes: dict | None = None,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "fit_seconds": 0.5,
        "seconds": float(seconds),
        "errors": [],
        "stderr": "",
        "cells": [],
        "forecast_digest": forecast_digest,
    }
    if probes is not None:
        rep["probes"] = probes
    return rep


def _eval_from_scale(stage, scale: float, *, noise_seed: int | None = None) -> Evaluation:
    baseline = stage.baseline
    observed = stage.observed
    predicted = observed - scale * (observed - baseline)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        err_rms = float(np.sqrt(np.nanmean((observed - baseline) ** 2))) or 1.0
        predicted = predicted + rng.normal(0.0, 0.15 * err_rms, size=predicted.shape)
    return Evaluation(
        genome=Genome(solver="m"),
        stage=stage,
        predicted=predicted,
        clipped=np.zeros(len(stage.cells), dtype=np.int64),
    )


class TestV32WS4O7ShrinkageWiring(unittest.TestCase):
    """O7: run_evolver reads exp_artifacts['attribution_records'] so shrinkage calibration activates."""

    def test_o7_build_experience_artifacts_and_run_evolver_activate_shrinkage_alert(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="s.t1@1", dataset="g1"), frame=synthetic_frame(days=40, seed=71))
        view_90 = {
            "run_id": "evo:o7_shrink",
            "seed": {"digest": "s" * 64, "name": "seed"},
            "incumbent": "s" * 64,
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "s" * 64,
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "a" * 64,
                            "parent": "s" * 64,
                            "status": "not_adopted",
                            "smoke": {"tasks": {b1.task.id: {"score": 0.25, "incumbent_score": 0.20}}},
                            "decision": {
                                "adopted": False,
                                "delta": 0.005,
                                "interval": [-0.001, 0.011],
                                "reason": "below_practical_delta",
                                "tasks": [{"task": b1.task.id, "candidate": 0.205, "incumbent": 0.20, "delta": 0.005}],
                            },
                        }
                    ],
                },
                {
                    "generation": 2,
                    "finished": True,
                    "incumbent": "s" * 64,
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "b" * 64,
                            "parent": "s" * 64,
                            "status": "not_adopted",
                            "smoke": {"tasks": {b1.task.id: {"score": 0.24, "incumbent_score": 0.20}}},
                            "decision": {
                                "adopted": False,
                                "delta": 0.004,
                                "interval": [-0.001, 0.009],
                                "reason": "below_practical_delta",
                                "tasks": [{"task": b1.task.id, "candidate": 0.204, "incumbent": 0.20, "delta": 0.004}],
                            },
                        }
                    ],
                },
            ],
        }
        ea = experience.build_experience_artifacts(view_90)
        self.assertIn("attribution_records", ea)
        self.assertNotIn("records", ea)
        shrink = evolver_mod._compute_local_to_holdout_shrinkage(ea["attribution_records"])
        self.assertIsNotNone(shrink)
        assert shrink is not None
        self.assertTrue(shrink["alert"])
        self.assertAlmostEqual(shrink["shrinkage_ratio"], 0.9, places=4)

        captured: dict = {}

        class _FakeGateway:
            token_budget = 200_000
            deadline = 9e12
            has_search = False
            has_deepseek = False
            search_enabled = False
            on_call = None
            budget_hint_callback = None

            def usage(self) -> dict:
                return {"tokens": 0}

        class _FakeSession:
            def __init__(self) -> None:
                self.status = "finished"
                self.activity: dict = {"tool_calls": {}}

            def to_dict(self) -> dict:
                return {"status": "finished", "activity": {"tool_calls": {}}, "continuations": 0}

        def _fake_run_agent(*, root: Path, **_kw):
            captured["evolve_md"] = (root / "work" / "EVOLVE.md").read_text(encoding="utf-8")
            return _FakeSession()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "home")}):
                h_seed = seed()
                store(h_seed)
                view_90["seed"]["digest"] = h_seed.digest
                view_90["incumbent"] = h_seed.digest
                for rd in view_90["rounds"]:
                    rd["incumbent"] = h_seed.digest
                    rd["candidates"][0]["parent"] = h_seed.digest
                lp = root / "ledger.sqlite3"
                with Ledger(lp):
                    pass
                fake_rt = SimpleNamespace(python=Path("/usr/bin/python3"), available_packages=(), has=lambda _p: False)
                with (
                    patch.object(evolver_mod, "discover_runtime", return_value=fake_rt),
                    patch.object(evolver_mod, "make_gateway", return_value=_FakeGateway()),
                    patch.object(evolver_mod, "run_agent", side_effect=_fake_run_agent),
                    patch.object(evolver_mod, "_warm_incumbent_evals", return_value=({}, {}, False)),
                    patch.object(evolver_mod, "archive_versions", return_value={}),
                    patch.object(evolver_mod, "scratch_root", return_value=root / "scratch"),
                    patch.object(evolver_mod, "ecogym_home", return_value=root / "home"),
                ):
                    run_evolver(
                        run_id="evo:o7_shrink",
                        generation=3,
                        suite=SuiteSpec(id="s.o7", title="o7", train=(b1.task.id,), holdout=(), gates=SuiteGates()),
                        tasks=(b1.task,),
                        benches={b1.task.id: b1},
                        incumbent=h_seed,
                        view=view_90,
                        ledger_path=lp,
                        settings=EvolverSettings(minutes=10.0, candidates=2),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=100_000,
                        model=None,
                        limits=Limits(),
                        method_research="internal",
                    )
        self.assertIn("自适应本地过拟合警报", captured["evolve_md"])
        self.assertIn("est_holdout_gain = local_gain * max(0.0, 1.0 - trailing_shrinkage)", captured["evolve_md"])


class TestV32WS4O8O9TrivialDocDedupAndRejectedTwins(unittest.TestCase):
    """O8 & O9: trivial_doc_edit functional/twin dedup parity and delta >= min_delta rejected twins."""

    def test_o8_trivial_doc_edit_blocked_for_incumbent_dup_and_rejected_twin_in_fast_track(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="s.t1@1", dataset="g1"), frame=synthetic_frame(days=30, seed=11))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc", predictor="X = 1\n")
            dead_list = [
                {
                    "label": "g1a",
                    "same_run": True,
                    "delta": 0.025,
                    "reason": "probe_gate_failed:s.t1@1",
                    "above_min_delta": True,
                    "lines": {"template/predictor.py:X = 9"},
                    "template_sig": ("fd_rej_twin",),
                    "template_digest": "r" * 64,
                    "local_mean": 0.25,
                    "smoke_tasks": {b1.task.id: {"status": "ok", "score": 0.25, "seconds": 2.0}},
                }
            ]
            tools = EvolverTools(
                root=root,
                incumbent=h_inc,
                names=("a", "b"),
                tag="t",
                smoke=b1,
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                fast_track_active=True,
                dead_ends=dead_list,
            )
            for slot in ("a", "b"):
                _make_harness(root / "work" / "candidates" / slot, name=slot, predictor="X = 1\n")
                (root / "work" / "proposals" / f"{slot}.md").parent.mkdir(parents=True, exist_ok=True)
                (root / "work" / "proposals" / f"{slot}.md").write_text(
                    "# Proposal\n\nDetailed hypothesis explaining structural rationale and verification.\n" * 2,
                    encoding="utf-8",
                )

            inc_rep = {b1.task.id: _ok_report(0.20, forecast_digest="fd_inc")}
            rej_rep = {b1.task.id: _ok_report(0.25, forecast_digest="fd_rej_twin")}

            # (1) Template no-op + 1-line memory/lessons.md (trivial_doc_edit) -> MUST block as incumbent dup!
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text("X = 2\n", encoding="utf-8")
            (root / "work" / "candidates" / "a" / "memory" / "lessons.md").write_text(
                "# Lessons\n- tiny note\n", encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=inc_rep),
            ):
                chk_noop = tools.check_candidate("a")
            self.assertFalse(chk_noop["ok"])
            self.assertEqual(chk_noop["status"], "duplicate")
            self.assertTrue(any("与在任版本模板完全一致" in p for p in chk_noop["problems"]), chk_noop["problems"])

            # (2) Rejected-twin template + 1-line lessons edit -> MUST hard-block as cross-gen rejected twin!
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text("X = 9\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=rej_rep),
            ):
                chk_twin = tools.check_candidate("a")
            self.assertFalse(chk_twin["ok"])
            self.assertEqual(chk_twin["status"], "duplicate")
            self.assertTrue(any("跨代失败克隆硬拦截" in p for p in chk_twin["problems"]), chk_twin["problems"])

            # (3) Substantive workflow edit (>15L instructions.md) is NOT trivial_doc_edit -> allowed!
            (root / "work" / "candidates" / "a" / "instructions.md").write_text(
                "Use walk_forward/1 multi-window validation.\n" + "".join(f"- rule {i}\n" for i in range(20)),
                encoding="utf-8",
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=rej_rep),
            ):
                chk_sub = tools.check_candidate("a")
            self.assertTrue(chk_sub["ok"], chk_sub["problems"])

    def test_o9_dead_ends_includes_same_run_above_min_delta_for_twin_dedup_not_saturation(self) -> None:
        run_id = "evo:o9_test"
        view = {
            "run_id": run_id,
            "seed": {"digest": "s" * 64},
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "a" * 64,
                            "template_sig": ["fd_probe_fail"],
                            "template_digest": "ta" * 32,
                            "changes": [{"path": "template/predictor.py", "patch": "+VAL_MAX = 200\n"}],
                            "decision": {"adopted": False, "delta": 0.025, "reason": "probe_gate_failed:t1"},
                        },
                        {
                            "name": "b",
                            "digest": "b" * 64,
                            "template_sig": ["fd_ci_fail"],
                            "template_digest": "tb" * 32,
                            "changes": [{"path": "template/predictor.py", "patch": "+VAL_MAX = 300\n"}],
                            "decision": {"adopted": False, "delta": 0.012, "reason": "interval_crosses_zero"},
                        },
                        {
                            "name": "c",
                            "digest": "c" * 64,
                            "template_sig": ["fd_neg"],
                            "template_digest": "tc" * 32,
                            "changes": [{"path": "template/predictor.py", "patch": "+VAL_MAX = 400\n"}],
                            "decision": {"adopted": False, "delta": -0.010, "reason": "below_practical_delta"},
                        },
                    ],
                }
            ],
        }
        failed = dead_ends([view], min_delta=0.005, current=run_id)
        by_lbl = {item["label"]: item for item in failed}
        self.assertEqual(set(by_lbl.keys()), {"g1a", "g1b", "g1c"})
        self.assertTrue(by_lbl["g1a"].get("above_min_delta"))
        self.assertTrue(by_lbl["g1b"].get("above_min_delta"))
        self.assertFalse(by_lbl["g1c"].get("above_min_delta"))
        # saturated_mechanisms excludes above_min_delta entries (only g1c counts, < min_count=2)
        self.assertEqual(saturated_mechanisms(failed, min_count=2), {})


class TestV32WS4O10ScreeningAndWarmProbes(unittest.TestCase):
    """O10: full-smoke naiveness preference, cache hydration before _fast_benches, inline warm probes."""

    def test_o10_incumbent_is_naive_prefers_full_smoke_over_hard_subset_ref_reports(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="g1.easy@1", dataset="g1"), frame=synthetic_frame(days=30, seed=1))
        b2 = synthetic_bench(task=synthetic_task(id="g2.hard@1", dataset="g2"), frame=synthetic_frame(days=30, seed=2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc")
            inc_dig = template_digest(h_inc.root / "template")
            limits = Limits()
            shared_judged = {
                smoke_cache_key(LOCAL_STAGE, inc_dig, (b1.digest, b2.digest), limits): {
                    b1.task.id: _ok_report(0.35),
                    b2.task.id: _ok_report(0.01),
                }
            }
            tools = EvolverTools(
                root=root,
                incumbent=h_inc,
                names=("a",),
                tag="t",
                smoke=b1,
                others=(b2,),
                runtime=SimpleNamespace(),
                limits=limits,
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                shared_judged=shared_judged,
            )
            # Hydrated immediately from shared_judged without judging!
            self.assertIsNotNone(tools._incumbent_smoke)
            self.assertFalse(tools._incumbent_is_naive_template())
            # Passing partial hard subset ref_reports MUST NOT flip inc_is_naive to True!
            self.assertFalse(
                tools._incumbent_is_naive_template(ref_reports={b2.task.id: _ok_report(0.01)})
            )

    def test_o10_warm_incumbent_evals_runs_inline_probes_in_single_fit(self) -> None:
        probe = SimpleNamespace(name="p1")
        task = synthetic_task(id="g1.probe@1", dataset="g1", probes=(probe,))
        bench = synthetic_bench(task=task, frame=synthetic_frame(days=35, seed=13))
        st_local = bench.stage(LOCAL_STAGE)
        fake_ev = _eval_from_scale(st_local, 0.7)
        fake_rt = Runtime(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None)
        seen_probe_scenarios: list = []

        def _fake_judge(b, prog, stage_name, rt, *, probe_scenarios=None, **_kw):
            seen_probe_scenarios.append((stage_name, probe_scenarios))
            rep = _ok_report(0.30, forecast_digest="fd_warm_p")
            if probe_scenarios is not None:
                return rep, fake_ev, [{"scenario": "p1"}]
            return rep, fake_ev

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc")
            shared_judged: dict = {}
            shared_evals: dict = {}
            fake_psum = {"probe_status": "passed", "probe_pass_rate": 0.90, "probe_passed": True}
            with (
                patch.object(evolver_mod, "judge_program", side_effect=_fake_judge),
                patch.object(evolver_mod, "plan_local_probe_scenarios", return_value=[SimpleNamespace(name="p1")]),
                patch.object(
                    evolver_mod,
                    "run_program_counterfactual_probes",
                    return_value=fake_psum,
                ) as mock_probe_fn,
                patch.object(evolver_mod, "_REAL_RUN_PROGRAM_PROBES", mock_probe_fn),
            ):
                _warm_incumbent_evals(
                    incumbent=h_inc,
                    tasks=(task,),
                    benches={task.id: bench},
                    runtime=fake_rt,
                    limits=Limits(),
                    workers=1,
                    cancel=None,
                    shared_judged=shared_judged,
                    shared_evals=shared_evals,
                    local_evals=None,
                    pre_evals=None,
                    run_probes=True,
                )
            local_calls = [sc for st, sc in seen_probe_scenarios if st == LOCAL_STAGE]
            self.assertEqual(len(local_calls), 1)
            self.assertIsNotNone(local_calls[0])
            inc_dig = template_digest(h_inc.root / "template")
            lkey = smoke_cache_key(LOCAL_STAGE, inc_dig, (bench.digest,), Limits())
            self.assertIn(lkey, shared_judged)
            self.assertIn("probes", shared_judged[lkey][task.id])
            self.assertAlmostEqual(shared_judged[lkey][task.id]["probes"]["probe_pass_rate"], 0.90, places=4)


class TestV32WS4O11ModeBEvolverFixes(unittest.TestCase):
    """O11: dedup_hit skip, V30 marker idempotency, COLD_START_NAIVE_LOCAL_SCORE, follow-up & chronos hints."""

    def test_o11_train_standalone_dedup_hit_skips_oof_disk_downgrade_event_and_md_dup(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="s.dd@1", dataset="g1"), frame=synthetic_frame(days=45, seed=5))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            h_inc = _make_harness(root / "inc", name="inc")
            (root / "work" / "evidence").mkdir(parents=True, exist_ok=True)
            events: list[tuple[str, dict]] = []

            class _FakeBroker:
                def __init__(self) -> None:
                    self.calls = 0

                def train_standalone(self, **kwargs):
                    self.calls += 1
                    buf = io.BytesIO()
                    np.savez(buf, w=np.ones((2,), dtype=np.float32))
                    man = arts.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=buf.getvalue(),
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=list(kwargs["train_tasks"]),
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        code_digest="a" * 64,
                        metrics={"val_loss": 0.1},
                        device_used="cpu",
                    )
                    return {"artifact_digest": man["digest"], "manifest": man, "device_used": "cpu"}

            broker = _FakeBroker()
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_pretrained_enabled=False,
                model_max_trains_per_gen=4,
                model_device="cpu",
            )
            ctx = ModelToolsContext(config=cfg, artifacts=arts, broker=broker, train_budget_remaining=4)
            tools = EvolverTools(
                root=root,
                incumbent=h_inc,
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda kind, body: events.append((kind, body)),
                generation=2,
                model_context=ctx,
            )
            eval_calls = 0

            def _fake_probe_eval(*_a, scope="full", **_kw):
                nonlocal eval_calls
                eval_calls += 1
                return {"status": "ok", "scope": scope, "mean": 0.42 if scope == "full" else 0.11, "gain": 0.05}

            fake_prep = ({"X_train": np.zeros((4, 2)), "y_train": np.zeros((4, 1))}, False, {"control_blind": True})
            with evolver_mod._STANDALONE_TRAIN_DEDUP_LOCK:
                evolver_mod._STANDALONE_TRAIN_CACHE.clear()
            with (
                patch.object(tools, "_prepare_standalone_train_data", return_value=fake_prep),
                patch.object(tools, "_evaluate_probe_template", side_effect=_fake_probe_eval),
            ):
                r1 = tools.train_standalone_model(
                    name="m_full",
                    kind="tabular_regressor",
                    trainer_or_script="tabm",
                    config={"seed": 0},
                    control_blind=True,
                    eval_scope="full",
                )
                r2 = tools.train_standalone_model(
                    name="m_fast_dup",
                    kind="tabular_regressor",
                    trainer_or_script="tabm",
                    config={"seed": 0},
                    control_blind=True,
                    eval_scope="fast",
                )
            self.assertEqual(broker.calls, 1)
            self.assertEqual(eval_calls, 1)
            self.assertTrue(r2.get("dedup_hit"))
            self.assertEqual(r1["artifact_digest"], r2["artifact_digest"])
            self.assertEqual(len([e for e in events if e[0] == "evolver_model_trained"]), 1)
            # Disk metrics kept "full" (0.42), never overwritten by "fast" (0.11)
            disk_man = arts.verify(r1["artifact_digest"], require_prefix_stage=True)["manifest"]
            self.assertEqual(disk_man["metrics"]["eval_scope"], "full")
            self.assertAlmostEqual(float(disk_man["metrics"]["calibration_uq_mean"]), 0.42, places=4)
            # Markdown has exactly 1 appended row (no duplicate on dedup hit)
            md_text = (root / "work" / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertEqual(md_text.count("本代新训"), 1)

    def test_o11_augment_model_artifacts_md_v30_idempotent_and_followup_and_chronos_hints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev_dir = Path(tmp) / "evidence"
            ev_dir.mkdir()
            view = {
                "run_id": "evo:aug",
                "model_artifacts": [
                    {
                        "generation": 1,
                        "name": "m1",
                        "trainer": "tabm",
                        "artifact_digest": "a" * 64,
                        "metrics": {"calibration_uq_mean": 0.15},
                    }
                ],
            }
            _augment_model_artifacts_md(ev_dir, view, mode_b=True)
            _augment_model_artifacts_md(ev_dir, view, mode_b=True)
            text = (ev_dir / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertEqual(text.count("## 契约分组与调研蓝图覆盖追踪（V30）"), 1)

        ask = evolver_follow_up(deadline=clock.now() + 1200.0, minutes=20.0, widest=("ep_a", "ep_b"))
        fu_prompt = ask(1, "done")
        assert fu_prompt is not None
        self.assertIn("template_only", fu_prompt)
        self.assertIn("40 行 `memory/lessons.md`", fu_prompt)
        self.assertIn("15 行 `instructions.md`", fu_prompt)
        self.assertNotIn("破坏纯模板快速通道资格", fu_prompt)

        # brief() prefers chronos2_cov / chronos_bolt over uninstalled chronos3_cov
        b1 = synthetic_bench(task=synthetic_task(id="s.b@1", dataset="g1"), frame=synthetic_frame(days=30, seed=3))
        with tempfile.TemporaryDirectory() as tmp:
            h_inc = _make_harness(Path(tmp) / "inc", name="inc")
            mcfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                model_training_enabled=False,
                enabled_models=("chronos3_cov", "chronos2_cov", "chronos_bolt"),
            )
            mctx = ModelToolsContext(config=mcfg, allowed_models=("chronos3_cov", "chronos2_cov", "chronos_bolt"))
            txt = brief(
                generation=1,
                suite=SuiteSpec(id="s", title="s", train=(b1.task.id,), holdout=(), gates=SuiteGates()),
                tasks=(b1.task,),
                benches={b1.task.id: b1},
                names=("a",),
                repeats=1,
                episode_minutes=10.0,
                episode_tokens=100_000,
                model=None,
                incumbent=h_inc,
                limits=Limits(),
                forbidden=(),
                minutes=10.0,
                tokens=100_000,
                deadline=clock.now() + 600.0,
                model_context=mctx,
            )
            self.assertIn('"model_id": "chronos2_cov"', txt)

    def test_o11_evaluate_probe_template_uses_cold_start_threshold_and_no_inc_ep_pr_ratchet(self) -> None:
        probe = SimpleNamespace(name="p1")
        b1 = synthetic_bench(
            task=synthetic_task(id="s.pt@1", dataset="g1", probes=(probe,)),
            frame=synthetic_frame(days=80, seed=19),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc")
            tools = EvolverTools(
                root=root,
                incumbent=h_inc,
                names=("a",),
                tag="t",
                smoke=b1,
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
                incumbent_episode_probe_rate=0.98,
            )
            # Score 0.03 is > 0.01 (old stale threshold) yet <= COLD_START_NAIVE_LOCAL_SCORE (0.05) -> naive!
            inc_rep = {
                b1.task.id: _ok_report(
                    COLD_START_NAIVE_LOCAL_SCORE - 0.02,
                    probes={"probe_status": "passed", "probe_pass_rate": 0.40, "probe_passed": False},
                )
            }
            cand_rep = {
                b1.task.id: _ok_report(
                    0.25,
                    probes={"probe_status": "passed", "probe_pass_rate": 0.78, "probe_passed": True},
                )
            }
            tpl_dir = root / "probe_tpl"
            tpl_dir.mkdir()
            (tpl_dir / "predictor.py").write_text("def predict(): return 1\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(tools, "_judge_template_pre", return_value=cand_rep),
                patch.object(
                    tools,
                    "_compute_causal_blend",
                    return_value={"blend_w": 0.5, "blend_pre_gain": 0.02, "blend_uq_gain": 0.02},
                ),
                patch.object(
                    evolver_mod,
                    "run_program_counterfactual_probes",
                    return_value={"probe_pass_rate": 0.78, "probe_passed": True, "probe_status": "passed"},
                ),
            ):
                res = tools._evaluate_probe_template(
                    tpl_dir,
                    label="artifact:test",
                    scope="full",
                    run_probes=True,
                    evaluate_blend_gates=True,
                )
            # Without stale inc_ep_pr=0.98 fallback, blend_probe_bar stays at protocol floor 0.70 (not 0.88/0.96)!
            self.assertLessEqual(float(res.get("blend_probe_bar", 1.0)), 0.70 + 1e-6)
            self.assertTrue(res.get("blend_probe_safe"))


class TestV32WS4DI2CustomDryRunCircuitBreaker(unittest.TestCase):
    """DI-2: 2-strike per-session same-hash dry-run circuit breaker on custom:* scripts."""

    def test_di2_two_identical_dry_run_failures_trip_circuit_breaker_and_edit_resets(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="s.di2@1", dataset="g1"), frame=synthetic_frame(days=30, seed=7))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc")
            (root / "work").mkdir(parents=True, exist_ok=True)
            script = root / "work" / "train_custom.py"
            script.write_text("# v1 script\n", encoding="utf-8")
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_pretrained_enabled=False,
                model_device="cpu",
            )
            ctx = ModelToolsContext(config=cfg, artifacts=ArtifactStore(root / "arts"))
            tools = EvolverTools(
                root=root,
                incumbent=h_inc,
                names=("a",),
                tag="t",
                smoke=b1,
                runtime=Runtime(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=ctx,
            )
            train_data = [
                {
                    "task_id": b1.task.id,
                    "stage": evolver_mod.MAX_STAGE_STANDALONE,
                    "time": np.arange(10),
                    "values": np.ones((10, 1), dtype=np.float64),
                    "columns": ["y"],
                    "spec": {"targets": ["y"], "horizons": [1]},
                    "rows": 10,
                }
            ]
            popen_calls = 0

            class _FakeProc:
                def __init__(self, rc: int) -> None:
                    self.returncode = rc
                    self.stdout = io.BytesIO(b"")
                    self.stderr = io.BytesIO(b"bad shape")

                def poll(self):
                    return self.returncode

                def wait(self, timeout=None):
                    return self.returncode

            def _fake_popen(cmd, cwd=None, **_kw):
                nonlocal popen_calls
                popen_calls += 1
                # First call per attempt = trainer.py -> emits model_def.py + weights.npz
                # Second call per attempt = dry_run.py -> fails with rc=1
                out_dir = Path(cwd) / "output"
                if "--output-dir" in cmd:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "model_def.py").write_text(
                        "def predict(weights_path, arrays, manifest, spec):\n    return None\n",
                        encoding="utf-8",
                    )
                    np.savez(out_dir / "weights.npz", w=np.ones((2,), dtype=np.float32))
                    return _FakeProc(0)
                return _FakeProc(1)

            self.assertEqual(CUSTOM_DRY_RUN_MAX_CONSECUTIVE_FAILURES, 2)
            with (
                patch.object(evolver_mod, "confine_custom_trainer", side_effect=lambda _d, _rt, _p, argv, **kw: argv),
                patch.object(evolver_mod.subprocess, "Popen", side_effect=_fake_popen),
            ):
                for _ in range(2):
                    with self.assertRaises(ToolError) as ctx_err:
                        tools._run_custom_trainer_script(
                            script_rel="train_custom.py",
                            name="c1",
                            kind="custom_sandbox",
                            train_data=train_data,
                            train_task_ids=[b1.task.id],
                            feature_schema={},
                            config={},
                            timeout=30.0,
                        )
                    self.assertIn("model_def.py contract dry-run failed", str(ctx_err.exception))
                calls_after_two = popen_calls
                # 3rd identical-hash call MUST fast-fail BEFORE spawning any subprocess!
                with self.assertRaises(ToolError) as ctx_cb:
                    tools._run_custom_trainer_script(
                        script_rel="train_custom.py",
                        name="c1",
                        kind="custom_sandbox",
                        train_data=train_data,
                        train_task_ids=[b1.task.id],
                        feature_schema={},
                        config={},
                        timeout=30.0,
                    )
                self.assertIn("circuit breaker", str(ctx_cb.exception))
                self.assertEqual(popen_calls, calls_after_two)

                # Modifying the script changes code_digest -> breaker resets and runs again
                script.write_text("# v2 modified script\n", encoding="utf-8")
                with self.assertRaises(ToolError) as ctx_v2:
                    tools._run_custom_trainer_script(
                        script_rel="train_custom.py",
                        name="c1",
                        kind="custom_sandbox",
                        train_data=train_data,
                        train_task_ids=[b1.task.id],
                        feature_schema={},
                        config={},
                        timeout=30.0,
                    )
                self.assertIn("model_def.py contract dry-run failed", str(ctx_v2.exception))
                self.assertGreater(popen_calls, calls_after_two)


class TestV32WS4DI3ScreenPairedSE(unittest.TestCase):
    """DI-3: zero-extra-fit advisory se_uq/t_uq & se_pre/t_pre in screen_templates."""

    def test_di3_screen_templates_attaches_advisory_se_and_t_without_extra_fit(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="s.di3@1", dataset="g1"),
            frame=synthetic_frame(days=60, seed=29),
        )
        st_uq = bench.stage(LOCAL_STAGE)
        pre_pair = evolver_mod.calibration_pre_stage(bench)
        assert pre_pair is not None
        _, st_pre = pre_pair
        inc_uq_ev = _eval_from_scale(st_uq, 0.85, noise_seed=101)
        cand_uq_ev = _eval_from_scale(st_uq, 0.55, noise_seed=102)
        inc_pre_ev = _eval_from_scale(st_pre, 0.85, noise_seed=103)
        cand_pre_ev = _eval_from_scale(st_pre, 0.57, noise_seed=104)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc", predictor="MODE = 'inc'\n")
            var_dir = root / "work" / "variants" / "v1"
            var_dir.mkdir(parents=True)
            (var_dir / "predictor.py").write_text("MODE = 'v1'\n", encoding="utf-8")
            judge_calls: list[str] = []

            def _fake_judge(b, prog, stage_name, _rt, **_kw):
                judge_calls.append(f"{stage_name}:{(prog / 'predictor.py').read_text(encoding='utf-8').strip()}")
                is_inc = "inc" in (prog / "predictor.py").read_text(encoding="utf-8")
                if stage_name == LOCAL_STAGE:
                    ev = inc_uq_ev if is_inc else cand_uq_ev
                else:
                    ev = inc_pre_ev if is_inc else cand_pre_ev
                return _ok_report(float(ev.score()), forecast_digest=f"fd_{stage_name}_{is_inc}"), ev

            tools = EvolverTools(
                root=root,
                incumbent=h_inc,
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=SimpleNamespace(),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
            )
            with patch.object(evolver_mod, "judge_program", side_effect=_fake_judge):
                out = tools.screen_templates(["v1"], scope="full")

            v1 = out["variants"][0]
            self.assertEqual(v1["status"], "ok")
            self.assertIsNotNone(v1.get("se_uq"))
            self.assertGreaterEqual(float(v1["se_uq"]), 0.0)
            self.assertIsNotNone(v1.get("t_uq"))
            self.assertGreater(float(v1["t_uq"]), 0.0)
            self.assertIsNotNone(v1.get("se_pre"))
            self.assertIsNotNone(v1.get("t_pre"))
            # Exactly 1 uq + 1 pre judge per template (inc + v1 = 4 total) -> ZERO extra fit()!
            self.assertEqual(len(judge_calls), 4)


class TestV32WS4O13O14BeamScaleAndTaxonomy(unittest.TestCase):
    """O13 & O14: beam scale purity, V31 gate filtering, and unified playbook/beam taxonomy."""

    def test_o13_beam_frontier_scale_purity_and_v31_gate_filtering(self) -> None:
        prev_frontier = [
            {
                "digest": "d_inc",
                "behavior": "b_inc",
                "label": "inc",
                "score": 0.52,
                "delta": 0.0,
                "generation": 1,
                "role": "incumbent",
                "passed": True,
                "eval_scale": EVAL_SCALE_EPISODE,
            },
            {
                "digest": "d_g1a",
                "behavior": "b_g1a",
                "label": "g1a",
                "score": 0.515,
                "delta": -0.005,
                "generation": 1,
                "role": "elite",
                "passed": False,
                "eval_scale": EVAL_SCALE_EPISODE,
            },
        ]
        round_candidates = [
            {
                "name": "a",
                "digest": "d_g2a",
                "behavior": "b_g2a",
                "status": "not_adopted",
                "fast_track": True,
                "decision": {
                    "adopted": False,
                    "delta": 0.010,
                    "reason": "below_practical_delta",
                    "tasks": [{"task": "t1", "candidate": 0.460, "incumbent": 0.450, "delta": 0.010}],
                },
            },
            {
                "name": "b",
                "digest": "d_g2b",
                "behavior": "b_g2b",
                "status": "not_adopted",
                "fast_track": True,
                "decision": {
                    "adopted": False,
                    "delta": 0.030,
                    "reason": "probe_gate_failed:t1",
                    "tasks": [{"task": "t1", "candidate": 0.480, "incumbent": 0.450, "delta": 0.030}],
                },
            },
            {
                "name": "c",
                "digest": "d_g2c",
                "behavior": "b_g2c",
                "status": "not_adopted",
                "fast_track": True,
                "decision": {
                    "adopted": False,
                    "delta": 0.025,
                    "reason": "under_replicated_timeout_incumbent",
                    "tasks": [{"task": "t1", "candidate": 0.475, "incumbent": 0.450, "delta": 0.025}],
                },
            },
            {
                "name": "d",
                "digest": "d_g2d",
                "behavior": "b_g2d",
                "status": "not_adopted",
                "fast_track": True,
                "decision": {
                    "adopted": False,
                    "delta": 0.028,
                    "reason": "diagnostic_violation_above_cap:t1",
                    "tasks": [{"task": "t1", "candidate": 0.478, "incumbent": 0.450, "delta": 0.028}],
                },
            },
        ]
        frontier = beam.select_top_k_frontier(
            prev_frontier,
            incumbent_digest="d_inc",
            incumbent_score=0.450,
            generation=2,
            round_candidates=round_candidates,
            beam_width=3,
            eval_scale=EVAL_SCALE_TEMPLATE,
        )
        digests = [f["digest"] for f in frontier]
        self.assertEqual(digests, ["d_inc", "d_g2a", "d_g1a"])
        # g2a ranks ahead of stale losing g1a; g1a keeps true paired delta -0.005 (NOT +0.065!)
        self.assertAlmostEqual(frontier[1]["delta"], 0.010, places=5)
        self.assertAlmostEqual(frontier[2]["delta"], -0.005, places=5)
        self.assertEqual(frontier[1]["eval_scale"], EVAL_SCALE_TEMPLATE)
        self.assertEqual(frontier[2]["eval_scale"], EVAL_SCALE_EPISODE)

        # Reverse transition template_direct -> agent_episode preserves valid template_direct elite g2a!
        frontier_rev = beam.select_top_k_frontier(
            frontier,
            incumbent_digest="d_inc",
            incumbent_score=0.520,
            generation=3,
            round_candidates=[],
            beam_width=3,
            eval_scale=EVAL_SCALE_EPISODE,
        )
        self.assertIn("d_g2a", [f["digest"] for f in frontier_rev])
        g2a_rev = next(f for f in frontier_rev if f["digest"] == "d_g2a")
        self.assertAlmostEqual(g2a_rev["delta"], 0.010, places=5)

    def test_o14_unified_taxonomy_produces_distinct_mode_b_charters(self) -> None:
        cov = playbook.audit_mechanism_coverage([])
        charters = beam.assign_beam_branch_charters(
            3,
            coverage_audit=cov,
            fast_track_active=True,
            model_tools_enabled=True,
        )
        dims = [c["dimension"] for c in charters]
        canon_dims = [playbook.canonical_exploration_dimension(d) for d in dims]
        self.assertEqual(len(set(canon_dims)), 3, f"duplicate canonical axes: {dims} -> {canon_dims}")
        # Mode B reserves Branch 1 for model-family ("nonlinear_model") without duplicating "model_family"
        self.assertEqual(playbook.canonical_exploration_dimension(dims[1]), "nonlinear_model")
        self.assertNotIn("model_family", dims)
        for ch in charters:
            self.assertNotIn("探索实质性新机制", ch["directive"])
            for bad in ("严禁", "禁止侵入", "强制错位"):
                self.assertNotIn(bad, ch["markdown"])


class TestV32WS4O16PlaybookCooldownAndModeBScopes(unittest.TestCase):
    """O16: deterministic unadopted cooldown in build_experience_playbook & isolated mode_b_scopes."""

    def test_o16_deterministic_playbook_activates_unadopted_cooldown(self) -> None:
        rounds = []
        for g in (1, 2, 3):
            rounds.append(
                {
                    "generation": g,
                    "finished": True,
                    "incumbent": "d_seed",
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": f"d_g{g}a",
                            "parent": "d_seed",
                            "status": "not_adopted",
                            "proposal": "---\nmechanism_tags: [linear_ridge]\n---\n# micro\n",
                            "changes": [{"path": "template/predictor.py", "patch": f"+w = {g}\n"}],
                            "decision": {
                                "adopted": False,
                                "delta": 0.0035,
                                "interval": [0.001, 0.006],
                                "reason": "below_practical_delta",
                                "tasks": [
                                    {"task": f"t{i}", "incumbent": 0.20, "candidate": 0.2035, "delta": 0.0035}
                                    for i in range(4)
                                ],
                            },
                        }
                    ],
                }
            )
        view = {
            "run_id": "evo:o16_cool",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "rounds": rounds,
        }
        pb = playbook.build_experience_playbook(view)
        by_m = {e["mechanism_id"]: e for e in pb["entries"]}
        self.assertIn("linear_ridge", by_m)
        entry = by_m["linear_ridge"]
        # G1 & G2 count; G3 hits cooldown -> helpful_count stays 2, status downgraded from confirmed, cooldown active!
        self.assertEqual(entry["helpful_count"], 2)
        self.assertEqual(entry["status"], "provisional")
        self.assertTrue(entry.get("cooldown_active"))
        self.assertEqual(entry.get("cooldown_suppressed"), 1)
        summary_md = playbook.render_evolve_experience_summary(pb)
        self.assertNotIn("`linear_ridge`", summary_md)

        # Once adopted on trunk in G4 and followed by a post-adopt micro-step in G5,
        # cooldown clears cleanly (not stuck in provisional/cooldown_active)!
        rounds_adopted = [
            *rounds,
            {
                "generation": 4,
                "finished": True,
                "incumbent": "d_seed",
                "incumbent_after": "d_g4a",
                "adopted": "a",
                "episodes": [],
                "candidates": [
                    {
                        "name": "a",
                        "digest": "d_g4a",
                        "parent": "d_seed",
                        "status": "adopted",
                        "proposal": "---\nmechanism_tags: [linear_ridge]\n---\n# adopted\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+w = 4\n"}],
                        "decision": {
                            "adopted": True,
                            "delta": 0.015,
                            "interval": [0.008, 0.022],
                            "reason": "adopted",
                            "tasks": [
                                {"task": f"t{i}", "incumbent": 0.20, "candidate": 0.215, "delta": 0.015}
                                for i in range(4)
                            ],
                        },
                    }
                ],
            },
            {
                "generation": 5,
                "finished": True,
                "incumbent": "d_g4a",
                "episodes": [],
                "candidates": [
                    {
                        "name": "a",
                        "digest": "d_g5a",
                        "parent": "d_g4a",
                        "status": "not_adopted",
                        "proposal": "---\nmechanism_tags: [linear_ridge]\n---\n# post adopt micro\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+w = 5\n"}],
                        "decision": {
                            "adopted": False,
                            "delta": 0.0035,
                            "interval": [0.001, 0.006],
                            "reason": "below_practical_delta",
                            "tasks": [
                                {"task": f"t{i}", "incumbent": 0.215, "candidate": 0.2185, "delta": 0.0035}
                                for i in range(4)
                            ],
                        },
                    }
                ],
            },
        ]
        view_adopted = {
            "run_id": "evo:o16_cool",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g4a",
            "adoptions": [{"generation": 4, "name": "a", "digest": "d_g4a"}],
            "rounds": rounds_adopted,
        }
        pb_adopted = playbook.build_experience_playbook(view_adopted)
        entry_adopted = {e["mechanism_id"]: e for e in pb_adopted["entries"]}["linear_ridge"]
        self.assertEqual(entry_adopted["status"], "confirmed")
        self.assertFalse(entry_adopted.get("cooldown_active"))

    def test_o16_experience_mode_b_scopes_isolated_to_negative_evidence_refs(self) -> None:
        view = {
            "run_id": "evo:o16_mb",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "rounds": [],
        }
        records = [
            {
                "generation": 1,
                "label": "g1a",
                "digest": "d1",
                "verdict": experience.VERDICT_CONFIRMED_REGRESSION,
                "hidden_delta": -0.02,
                "adopted": False,
                "mechanism_tags": ["causal_model_training"],
                "mode_b_scopes": [{"trainer": "dlinear_revin", "action_policy_enforced": True}],
            },
            {
                "generation": 2,
                "label": "g2a",
                "digest": "d2",
                "verdict": experience.VERDICT_CONFIRMED_REGRESSION,
                "hidden_delta": -0.015,
                "adopted": False,
                "mechanism_tags": ["causal_model_training"],
                "mode_b_scopes": [{"trainer": "dlinear_revin", "action_policy_enforced": True}],
            },
            {
                "generation": 3,
                "label": "g3a",
                "digest": "d3",
                "verdict": experience.VERDICT_INCONCLUSIVE_NOISE,
                "hidden_delta": 0.001,
                "adopted": False,
                "mechanism_tags": ["causal_model_training"],
                "mode_b_scopes": [{"trainer": "patchtst_revin", "action_policy_enforced": True}],
            },
        ]
        with patch.object(experience, "build_attribution_records", return_value=records):
            artifacts = experience.build_experience_artifacts(view)
        dead = {d["mechanism_id"]: d for d in artifacts["playbook_dead_ends"]}
        self.assertIn("causal_model_training", dead)
        trainers = [sc.get("trainer") for sc in dead["causal_model_training"]["mode_b_scopes"]]
        self.assertEqual(trainers, ["dlinear_revin"])
        self.assertNotIn("patchtst_revin", trainers)


class TestV32WS4O15O17ParetoAndEvidence(unittest.TestCase):
    """O15/O17: pre_agg-first directives, extract_points guards, V31 prose, and O(1) related_runs."""

    def test_o15_build_structural_directives_prefers_pre_agg_over_uq_agg(self) -> None:
        atlas = SimpleNamespace(
            residual_stats={
                "pre": {
                    "h_acf_med": {6: 0.10},
                    "phase_mse_share": {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25},
                },
                "uq": {
                    "h_acf_med": {6: 0.52},
                    "phase_mse_share": {2: 0.61},
                },
            },
            confirmed_signals=[],
            audit_findings=[],
        )
        dirs = pareto.build_structural_directives([], atlas=atlas)
        joined = "\n".join(dirs)
        self.assertNotIn("0.52", joined)
        self.assertNotIn("61%", joined)

        # Fallback to uq_agg still works when pre_agg is absent
        atlas_uq_only = SimpleNamespace(
            residual_stats={"uq": {"h_acf_med": {6: 0.52}, "phase_mse_share": {2: 0.61}}},
            confirmed_signals=[],
            audit_findings=[],
        )
        dirs_fb = pareto.build_structural_directives([], atlas=atlas_uq_only)
        joined_fb = "\n".join(dirs_fb)
        self.assertIn("0.52", joined_fb)
        self.assertIn("61%", joined_fb)

    def test_o17_pareto_extract_points_filters_gates_and_prevents_scale_mixing_and_updates_v31_prose(self) -> None:
        inc_abs = {"score": 0.45, "tasks": {"t1": 0.45}, "eval_scale": EVAL_SCALE_TEMPLATE}
        abs_by_digest = {
            "d_inc": inc_abs,
            "d_pruned": {
                "score": 0.49,
                "tasks": {"t1": 0.49},
                "by_scale": {EVAL_SCALE_TEMPLATE: {"score": 0.49, "tasks": {"t1": 0.49}}},
            },
            "d_pfail": {
                "score": 0.48,
                "tasks": {"t1": 0.48},
                "by_scale": {EVAL_SCALE_TEMPLATE: {"score": 0.48, "tasks": {"t1": 0.48}}},
            },
            "d_mixed": {
                "score": 0.40,
                "tasks": {"t1": 0.40},
                "by_scale": {
                    EVAL_SCALE_TEMPLATE: {"score": 0.40, "tasks": {"t1": 0.40}},
                    EVAL_SCALE_EPISODE: {"score": 0.57, "tasks": {"t1": 0.57}},
                },
            },
        }
        by_label = {
            "g1a": {
                "parent": "d_inc",
                "status": "not_adopted",
                "decision": {
                    "adopted": False,
                    "delta": 0.04,
                    "reason": "pruned_after_replicate_0",
                    "tasks": [{"task": "t1", "candidate": 0.49, "delta": 0.04}],
                },
            },
            "g1b": {
                "parent": "d_inc",
                "status": "not_adopted",
                "decision": {
                    "adopted": False,
                    "delta": 0.03,
                    "reason": "probe_gate_failed:t1",
                    "tasks": [{"task": "t1", "candidate": 0.48, "delta": 0.03}],
                },
            },
            "g1c": {
                "parent": "d_inc",
                "status": "not_adopted",
                "eval_scale": EVAL_SCALE_EPISODE,
                "decision": {
                    "adopted": False,
                    "delta": 0.05,
                    "reason": "below_practical_delta",
                    "tasks": [{"task": "t1", "candidate": 0.57, "delta": 0.05}],
                },
            },
        }
        digests = {"g1a": "d_pruned", "g1b": "d_pfail", "g1c": "d_mixed"}
        pts = pareto.extract_points(
            by_label,
            digests,
            parent="d_inc",
            cross_generation=True,
            incumbent_abs=inc_abs,
            abs_by_digest=abs_by_digest,
            pred_rms_dist_by_digest={"d_mixed": 0.22},
        )
        # g1a (pruned) & g1b (probe_gate_failed) filtered out; g1c re-anchored on template_direct (-0.05, NOT +0.05!)
        self.assertEqual([p.label for p in pts], ["g1c"])
        self.assertAlmostEqual(pts[0].delta, -0.05, places=6)
        self.assertAlmostEqual(pts[0].pred_rms_dist or 0.0, 0.22, places=6)

        # V31 prose sync in operator_schedule_section
        op_cs = pareto.operator_schedule_section(
            ("a", "b", "c"),
            generation=2,
            clean_slate_slots={"b"},
            fast_track_active=True,
            playbook_dead_ends=("val_window_tweak",),
        )
        self.assertNotIn("硬门禁要求 `err_corr < 0.992`", op_cs)
        self.assertNotIn("勿改动 instructions.md", op_cs)
        self.assertIn("val_window_tweak", op_cs)

    def test_o17_related_runs_builds_single_pass_provenance_index_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                # 5 prior runs x 8 digests each (4 clean + 1 tainted holdout chain)
                ledger.append("evo:tainted", "evolve_started", {
                    "seed": {"digest": "d_seed", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1", "t_holdout"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                ledger.append("evo:tainted", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "d_bad", "delta": 0.05,
                })
                ledger.append("evo:tainted", "round_finished", {
                    "generation": 1, "incumbent": "d_bad", "adopted": "a", "outcome": "adopted",
                })
                for r_idx in range(5):
                    rid = f"evo:r{r_idx}"
                    seed_dig = "d_bad" if r_idx == 0 else "d_seed"
                    ledger.append(rid, "evolve_started", {
                        "seed": {"digest": seed_dig, "name": "seed"},
                        "suite": {"id": "s", "train": ["t1"]},
                        "config": {"model_tools_enabled": False, "method_research": "internal"},
                    })
                    for g in range(1, 9):
                        ledger.append(rid, "round_started", {"generation": g, "incumbent": seed_dig})
                        ledger.append(rid, "candidate_proposed", {
                            "generation": g, "name": "a", "digest": f"d_{r_idx}_{g}", "parent": seed_dig,
                        })
                        ledger.append(rid, "round_finished", {
                            "generation": g, "incumbent": seed_dig, "adopted": None, "outcome": "kept",
                        })

                ledger.append("evo:cur", "evolve_started", {
                    "seed": {"digest": "d_seed", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                cur_view = fold(ledger.events("evo:cur"))

                real_events_by_runs = ledger.events_by_runs
                scan_count = 0

                def _counting_events_by_runs(*args, **kwargs):
                    nonlocal scan_count
                    scan_count += 1
                    return real_events_by_runs(*args, **kwargs)

                with patch.object(ledger, "events_by_runs", side_effect=_counting_events_by_runs):
                    rel = evidence.related_runs(ledger, cur_view)

                rel_ids = {r["run_id"] for r in rel}
                self.assertEqual(rel_ids, {"evo:r1", "evo:r2", "evo:r3", "evo:r4"})
                self.assertNotIn("evo:r0", rel_ids)
                self.assertNotIn("evo:tainted", rel_ids)
                # Single-pass provenance index -> at most 1 full-ledger events_by_runs scan (was 40+ before)!
                self.assertLessEqual(scan_count, 1)


if __name__ == "__main__":
    unittest.main()
