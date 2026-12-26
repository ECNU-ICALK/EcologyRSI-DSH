"""V34 Cluster 4 comprehensive regression tests — Evolver Observability, Cold-Start Pivot,
Gen-1 Near-Clone Guard, ``reset_candidate`` Completeness & Stock ``ecotk`` Physics Hygiene.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from scripts.build_colab_release import validate_core_purity

from ecogym.episodes.judge import Limits
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evolution import evolver
from ecogym.evolution.evolver import (
    DRAFT_LOCAL_TO_OUTER_COLLAPSE_GAP,
    LOCAL_STAGE,
    EvolverTools,
    _draft_local_to_outer_collapse_alerts,
    _normalize_draft_record,
    _prior_cold_start_template_lost_to_seed,
    brief,
    copy_tree,
    smoke_cache_key,
    template_digest,
)
from ecogym.harness import Harness, seed
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, Target
from ecogym.task.suite import SuiteGates, SuiteSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
ECOTK_DIR = REPO_ROOT / "src" / "ecogym" / "harness" / "seed" / "template" / "ecotk"
GREENHOUSE_KNOWLEDGE_CONTROL = REPO_ROOT / "src" / "ecogym" / "domains" / "greenhouse" / "knowledge_control.md"
SEED_FEATURES_SKILL = (
    REPO_ROOT / "src" / "ecogym" / "harness" / "seed" / "skills" / "time-series-features" / "SKILL.md"
)


@contextmanager
def _import_stock_ecotk():
    """Import stock ``ecotk`` cleanly without leaving ``sys.path`` or ``sys.modules['ecotk*']`` polluted."""

    tpl_parent = str(ECOTK_DIR.parent)
    saved_path = list(sys.path)
    saved_mods = {
        k: v for k, v in sys.modules.items() if k == "ecotk" or k.startswith("ecotk.")
    }
    for k in list(saved_mods):
        sys.modules.pop(k, None)
    sys.path.insert(0, tpl_parent)
    try:
        import ecotk  # type: ignore[import-not-found]

        yield ecotk
    finally:
        sys.path[:] = saved_path
        for k in [m for m in sys.modules if m == "ecotk" or m.startswith("ecotk.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)


def _make_eval(
    *,
    observed: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
) -> Evaluation:
    n_obs, n_h, n_t = observed.shape
    targets = tuple(f"y{i}" for i in range(n_t))
    cells = tuple(Cell(target=t, horizon=h + 1) for t in targets for h in range(n_h))
    n_cells = len(cells)
    obs = np.empty((n_cells, n_obs), dtype=np.float64)
    pred = np.empty((n_cells, n_obs), dtype=np.float64)
    base = np.empty((n_cells, n_obs), dtype=np.float64)
    idx = 0
    for ti in range(n_t):
        for hi in range(n_h):
            obs[idx] = observed[:, hi, ti]
            pred[idx] = predicted[:, hi, ti]
            base[idx] = baseline[:, hi, ti]
            idx += 1
    fake_origins = SimpleNamespace(
        time=np.arange(n_obs, dtype=np.int64),
        stage=LOCAL_STAGE,
        target_names=targets,
    )
    stage = StageData(
        name=LOCAL_STAGE,
        origins=fake_origins,  # type: ignore[arg-type]
        cells=cells,
        observed=obs,
        baseline=base,
        blocks=np.arange(n_obs, dtype=np.int64) // 5,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.full(n_cells, 1.0 / n_cells, dtype=np.float64),
    )
    return Evaluation(
        genome=Genome(solver="test"),
        stage=stage,
        predicted=pred,
        clipped=np.zeros(n_cells, dtype=np.int64),
        raw_predicted=pred.copy(),
    )


def _make_bench(
    task_id: str,
    *,
    dataset: str = "ds0",
    step: str = "1h",
    horizons: tuple[int, ...] = (1, 6, 24),
    season_steps: int = 24,
) -> Any:
    task = SimpleNamespace(
        id=task_id,
        dataset=dataset,
        step=step,
        season_steps=season_steps,
        target_names=["y0", "y1"],
        targets=[Target("y0", 0.5), Target("y1", 0.5)],
        horizons=list(horizons),
        max_horizon=max(horizons),
        history_steps=24,
        block_steps=24,
        protocol=SimpleNamespace(embargo=0, min_history_finite=None),
        episodes=["ep0"],
        known_future_roles=("action", "environment"),
        probes=[],
        diagnostics=[],
    )
    return SimpleNamespace(
        task=task,
        digest=f"bench_{task_id}",
        frame=SimpleNamespace(
            step=step,
            season_steps=season_steps,
            time=np.arange(0, dtype=np.int64),
            columns=(),
            episode_rows=lambda _ep: np.arange(0, dtype=np.int64),
        ),
        partitions=SimpleNamespace(
            intervals={
                "calibration_fit": {"ep0": (0, 20)},
                "calibration_uq": {"ep0": (20, 60)},
                "model_selection": {"ep0": (100, 220)},
            }
        ),
        stage=lambda _name: SimpleNamespace(size=40),
        reference_scores=lambda _stage: {"ridge": 0.20},
        local_origins=40,
        has_pre_stage=False,
    )


def _make_harness(
    root: Path,
    *,
    name: str = "seed",
    predictor: str = (
        "class Predictor:\n"
        "    def __init__(self, spec): self.spec = spec\n"
        "    def fit(self, history, future=None): return None\n"
        "    def forecast(self, history, future=None):\n"
        "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
    ),
    instructions: str = "Use walk_forward/1 multi-window validation.\n",
    include_ecotk: bool = True,
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\n'
        f'summary = "summary for {name}"\n\n'
        "[agent]\n"
        'model = "deepseek-v4-pro"\n'
        'reasoning_effort = "low"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "memory").mkdir(exist_ok=True)
    (root / "memory" / "lessons.md").write_text("# Lessons\n", encoding="utf-8")
    (root / "template").mkdir(exist_ok=True)
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    if include_ecotk:
        copy_tree(ECOTK_DIR, root / "template" / "ecotk")
    return Harness.load(root)


def _ok_report(
    score: float,
    *,
    forecast_digest: str,
    stderr: str = "",
    cells: list[dict[str, Any]] | None = None,
    seconds: float = 0.4,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "fit_seconds": 0.1,
        "seconds": float(seconds),
        "errors": [],
        "stderr": stderr,
        "cells": (
            cells
            if cells is not None
            else [
                {"cell": "y0@1", "skill": float(score), "n": 25},
                {"cell": "y0@6", "skill": float(score), "n": 25},
            ]
        ),
        "forecast_digest": forecast_digest,
        "stage_origins": 25,
    }


def _setup_tools(
    root: Path,
    *,
    benches: list[Any],
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a", "b"),
    generation: int = 1,
    stagnant_rounds: int = 0,
    relay_stage: int | None = None,
    stage_prefix: str = "",
    force_template_only: bool = False,
    prior_cold_start_template_lost: bool = False,
    dead_ends: tuple[dict[str, Any], ...] = (),
    drafts: dict[str, dict[str, Any]] | list[dict[str, Any]] | None = None,
) -> EvolverTools:
    inc = incumbent if incumbent is not None else _make_harness(root / "inc", name="seed")
    work = root / "work"
    for nm in names:
        cdir = work / "candidates" / nm
        cdir.parent.mkdir(parents=True, exist_ok=True)
        copy_tree(inc.root, cdir)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    for nm in names:
        (work / "proposals" / f"{nm}.md").write_text(
            "Hypothesis: structured modeling experiment with clear rationale, evidence, and verification plan.\n" * 2,
            encoding="utf-8",
        )
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v34",
        smoke=benches[0],
        others=benches[1:],
        runtime=SimpleNamespace(python="python3", model_python=None),
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=dict,
        event=lambda *_: None,
        generation=generation,
        stagnant_rounds=stagnant_rounds,
        relay_stage=relay_stage,
        stage_prefix=stage_prefix,
        force_template_only=force_template_only,
        prior_cold_start_template_lost=prior_cold_start_template_lost,
        dead_ends=dead_ends,
        drafts=drafts,
        shared_judged={},
        shared_evals={},
    )


# ===========================================================================
# 1. screen_templates / check_candidate stderr, silent-fallback & cache_hit
# ===========================================================================


class TestV34ObservabilityStderrAndSilentFallback(unittest.TestCase):
    def test_screen_templates_surfaces_stderr_silent_fallback_and_cache_hit(self) -> None:
        b1 = _make_bench("suite.t1@1", dataset="d1")
        b2 = _make_bench("suite.t2@1", dataset="d2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1, b2], names=("a",))
            inc_rep = {
                b1.task.id: _ok_report(0.0, forecast_digest="fd_inc_1"),
                b2.task.id: _ok_report(0.0, forecast_digest="fd_inc_2"),
            }
            tools._incumbent_smoke = inc_rep

            v_buggy = root / "work" / "variants" / "v_buggy"
            v_ok = root / "work" / "variants" / "v_ok"
            copy_tree(tools.incumbent.root / "template", v_buggy)
            copy_tree(tools.incumbent.root / "template", v_ok)
            (v_buggy / "predictor.py").write_text(
                (v_buggy / "predictor.py").read_text(encoding="utf-8") + "\n# buggy_v1\n",
                encoding="utf-8",
            )
            (v_ok / "predictor.py").write_text(
                (v_ok / "predictor.py").read_text(encoding="utf-8") + "\n# healthy_v1\n",
                encoding="utf-8",
            )

            rng = np.random.default_rng(42)
            obs = rng.normal(0.0, 1.0, size=(30, 2, 1))
            base = np.zeros_like(obs)
            pred_healthy = obs * 0.55 + rng.normal(0.0, 0.15, size=obs.shape)

            def fake_judge(bench, prog_dir, stage, runtime, **kwargs):
                src = (Path(prog_dir) / "predictor.py").read_text(encoding="utf-8")
                if "buggy_v1" in src:
                    # Swallowed ValueError: status="ok", coverage=1.0, zero skill, non-empty stderr!
                    err_txt = (
                        "DIAG: ValueError: operands could not be broadcast together with shapes (1,) (48,)\n"
                        "Falling back to delta = 0.0\n"
                    )
                    rep = _ok_report(0.0, forecast_digest=f"fd_bug_{bench.task.id}", stderr=err_txt)
                    ev = _make_eval(observed=obs, predicted=base.copy(), baseline=base)
                    return rep, ev
                rep = _ok_report(0.18, forecast_digest=f"fd_ok_{bench.task.id}", stderr="")
                ev = _make_eval(observed=obs, predicted=pred_healthy, baseline=base)
                return rep, ev

            with patch.object(evolver, "judge_program", side_effect=fake_judge):
                res1 = tools.screen_templates(["v_buggy", "v_ok"], scope="full")
                by_name = {v["name"]: v for v in res1["variants"]}

                bug = by_name["v_buggy"]
                self.assertEqual(bug["status"], "ok")
                self.assertFalse(bug["cache_hit"])
                self.assertFalse(bug["cached"])
                # stderr MUST be surfaced even when status == "ok" and coverage == 1.0
                self.assertIn("could not be broadcast", bug.get("stderr_tail", ""))
                self.assertIn(b1.task.id, bug.get("stderr_by_task", {}))
                self.assertIn("could not be broadcast", bug["tasks"][b1.task.id].get("stderr_tail", ""))
                # Silent-fallback detector fires cleanly
                fb = bug.get("silent_fallback")
                self.assertIsInstance(fb, dict)
                assert isinstance(fb, dict)
                self.assertTrue(fb["detected"])
                self.assertIn("exception_in_stderr", fb["reasons"])
                self.assertIn("near_zero_skill_with_stderr", fb["reasons"])
                self.assertIn("baseline_identical_predictions", fb["reasons"])
                self.assertIn("silent_fallback", bug.get("silent_fallback_warning", ""))
                self.assertTrue(any("silent_fallback" in w for w in bug.get("warnings", ())))
                self.assertIn("静默回退", res1["note"])

                # Healthy variant has zero false-positive warnings
                ok_v = by_name["v_ok"]
                self.assertEqual(ok_v["status"], "ok")
                self.assertNotIn("stderr_tail", ok_v)
                self.assertNotIn("silent_fallback", ok_v)
                self.assertFalse(ok_v["cache_hit"])

                # Second call mixing 1 cached + 1 new variant MUST surface cache_hit & cache_note
                v_new = root / "work" / "variants" / "v_new"
                copy_tree(v_ok, v_new)
                (v_new / "predictor.py").write_text(
                    (v_new / "predictor.py").read_text(encoding="utf-8") + "\n# healthy_v2\n",
                    encoding="utf-8",
                )
                res2 = tools.screen_templates(["v_ok", "v_new"], scope="full")
                by_name2 = {v["name"]: v for v in res2["variants"]}
                self.assertTrue(by_name2["v_ok"]["cache_hit"])
                self.assertTrue(by_name2["v_ok"]["cached"])
                self.assertFalse(by_name2["v_new"]["cache_hit"])
                self.assertEqual(res2.get("cache_hit_variants"), ["v_ok"])
                self.assertIn("cache_hit", res2["note"])

    def test_screen_templates_flags_baseline_identical_predictions_even_with_empty_stderr(self) -> None:
        b1 = _make_bench("suite.t1@1", dataset="d1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a",))
            tools._incumbent_smoke = {b1.task.id: _ok_report(0.0, forecast_digest="fd_inc")}
            v_zero = root / "work" / "variants" / "v_zero"
            copy_tree(tools.incumbent.root / "template", v_zero)
            (v_zero / "predictor.py").write_text(
                (v_zero / "predictor.py").read_text(encoding="utf-8") + "\n# silently_falls_back_to_baseline\n",
                encoding="utf-8",
            )
            rng = np.random.default_rng(9)
            obs = rng.normal(0.0, 1.0, size=(24, 2, 1))
            base = np.zeros_like(obs)

            def fake_judge(bench, prog_dir, stage, runtime, **kwargs):
                rep = _ok_report(0.0, forecast_digest="fd_zero_silent", stderr="")
                ev = _make_eval(observed=obs, predicted=base.copy(), baseline=base)
                return rep, ev

            with patch.object(evolver, "judge_program", side_effect=fake_judge):
                res = tools.screen_templates(["v_zero"], scope="full")
            item = res["variants"][0]
            self.assertEqual(item["status"], "ok")
            self.assertNotIn("stderr_tail", item)
            fb = item.get("silent_fallback")
            self.assertIsInstance(fb, dict)
            assert isinstance(fb, dict)
            self.assertTrue(fb["detected"])
            self.assertIn("baseline_identical_predictions", fb["reasons"])
            self.assertGreaterEqual(fb["baseline_identical_share"], 0.99)

    def test_check_candidate_and_probe_template_surface_other_task_stderr_fallback_and_cache_hit(self) -> None:
        b1 = _make_bench("suite.t1@1", dataset="d1")
        b2 = _make_bench("suite.t2@1", dataset="d2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1, b2], names=("a",))
            inc_rep = {
                b1.task.id: _ok_report(0.0, forecast_digest="fd_inc_1"),
                b2.task.id: _ok_report(0.0, forecast_digest="fd_inc_2"),
            }
            tools._incumbent_smoke = inc_rep
            pred_a = root / "work" / "candidates" / "a" / "template" / "predictor.py"
            pred_a.write_text(pred_a.read_text(encoding="utf-8") + "\n# cand_a_stderr\n", encoding="utf-8")

            # Smoke task (b1) has empty stderr, while non-smoke task (b2) has swallowed ValueError stderr!
            cand_reps = {
                b1.task.id: _ok_report(0.05, forecast_digest="fd_a1", stderr=""),
                b2.task.id: _ok_report(
                    0.0,
                    forecast_digest="fd_a2",
                    stderr="Traceback (most recent call last):\nValueError: hours shape mismatch\n",
                ),
            }
            with (
                patch.object(tools, "_judge_template", return_value=cand_reps),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk1 = tools.check_candidate("a")
                self.assertFalse(chk1["cache_hit"])
                self.assertFalse(chk1["smoke"]["cache_hit"])
                self.assertIn("hours shape mismatch", chk1["smoke"]["stderr_tail"])
                self.assertIn(b2.task.id, chk1["smoke"]["stderr_by_task"])
                self.assertIn("hours shape mismatch", chk1["smoke"]["tasks"][b2.task.id]["stderr_tail"])
                self.assertTrue(chk1["smoke"]["silent_fallback"]["detected"])
                self.assertTrue(any("silent_fallback" in w for w in chk1["warnings"]))

                # Pre-populate cache for same template digest -> check_candidate surfaces cache_hit=True
                tpl_dig = template_digest(root / "work" / "candidates" / "a" / "template")
                tools._judged[(tpl_dig, (b1.digest, b2.digest))] = cand_reps
                chk2 = tools.check_candidate("a")
                self.assertTrue(chk2["cache_hit"])
                self.assertTrue(chk2["smoke"]["cache_hit"])

                # _evaluate_probe_template ALSO preserves stderr_tail / task_diagnostics when status == "ok"
                probe_res = tools._evaluate_probe_template(
                    root / "work" / "candidates" / "a" / "template",
                    label="probe_a",
                    scope="full",
                    run_probes=False,
                )
                self.assertTrue(probe_res["cache_hit"])
                self.assertIn("hours shape mismatch", probe_res.get("stderr_tail", ""))
                self.assertIn(b2.task.id, probe_res.get("task_diagnostics", {}))
                self.assertIn("hours shape mismatch", probe_res["task_diagnostics"][b2.task.id]["stderr_tail"])
                self.assertTrue(probe_res["silent_fallback"]["detected"])


# ===========================================================================
# 2. Separated draft.json schema & local_to_outer_gap collapse alerts
# ===========================================================================


class TestV34DraftSchemaAndLocalToOuterGapAlerts(unittest.TestCase):
    def test_normalize_draft_record_separated_and_legacy_and_never_aliases_outer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl_dir = root / "drafts" / "b1b" / "template"
            tpl_dir.mkdir(parents=True)
            (tpl_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            # Case 1: New V34 separated draft.json reproducing evo:94ce5d006d16 b2 collapse
            raw_v34 = {
                "draft_id": "b1b",
                "template_dir": str(tpl_dir),
                "digest": "h" * 64,
                "template_digest": "t" * 64,
                "local_smoke_score": 0.1785,
                "local_task_scores": {
                    "suite.b1": 0.2490,
                    "suite.b2": 0.1918,
                },
                "outer_score": 0.1849,
                "outer_task_scores": {
                    "suite.b1": 0.1852,
                    "suite.b2": -0.0039,
                },
                "outer_stage": "model_selection",
                "probe_pass_rate": 1.0,
                "blockers": ["single_step_stepping_stone"],
            }
            rec = _normalize_draft_record(raw_v34)
            assert rec is not None
            self.assertEqual(rec["digest"], "h" * 64)
            self.assertEqual(rec["template_digest"], "t" * 64)
            self.assertAlmostEqual(rec["local_smoke_score"], 0.1785, places=4)
            self.assertAlmostEqual(rec["local_score"], 0.1785, places=4)
            self.assertAlmostEqual(rec["outer_score"], 0.1849, places=4)
            self.assertEqual(rec["outer_stage"], "model_selection")
            self.assertAlmostEqual(rec["local_to_outer_gap"], 0.0064, places=4)
            self.assertAlmostEqual(rec["local_to_outer_task_gaps"]["suite.b2"], -0.1957, places=4)
            alerts = rec.get("local_to_outer_collapse_alerts") or []
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["task"], "suite.b2")
            self.assertLessEqual(alerts[0]["gap"], DRAFT_LOCAL_TO_OUTER_COLLAPSE_GAP)
            self.assertEqual(alerts[0]["severity"], "severe_collapse")

            # Case 2: Outer-only draft MUST NEVER alias outer_score into local_score / local_smoke_score
            raw_outer_only = {
                "draft_id": "outer_only",
                "template_dir": str(tpl_dir),
                "local_score": 0.1849,
                "local_smoke_score": None,
                "outer_score": 0.1849,
                "outer_stage": "model_selection",
                "score_source": "model_selection",
            }
            rec_outer = _normalize_draft_record(raw_outer_only)
            assert rec_outer is not None
            self.assertIsNone(rec_outer["local_score"])
            self.assertIsNone(rec_outer["local_smoke_score"])
            self.assertAlmostEqual(rec_outer["outer_score"], 0.1849, places=4)

            # Case 3: Legacy draft.json (only local_score + task_diagnostics) falls back gracefully
            raw_legacy = {
                "draft_id": "legacy1",
                "template_dir": str(tpl_dir),
                "local_score": 0.165,
                "task_diagnostics": {"suite.b1": {"status": "ok", "score": 0.165}},
            }
            rec_leg = _normalize_draft_record(raw_legacy)
            assert rec_leg is not None
            self.assertAlmostEqual(rec_leg["local_smoke_score"], 0.165, places=4)
            self.assertAlmostEqual(rec_leg["local_score"], 0.165, places=4)
            self.assertEqual(rec_leg.get("local_task_scores"), {"suite.b1": 0.165})
            self.assertNotIn("outer_score", rec_leg)
            self.assertEqual(_draft_local_to_outer_collapse_alerts(rec_leg), [])

    def test_evolve_md_and_reset_candidate_render_separated_scores_and_collapse_alerts(self) -> None:
        b1 = _make_bench("suite.b1@2", dataset="b1")
        b2 = _make_bench("suite.b2@2", dataset="b2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl_dir = root / "drafts" / "b1b" / "template"
            tpl_dir.mkdir(parents=True)
            (tpl_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            draft_raw = {
                "draft_id": "b1b",
                "template_dir": str(tpl_dir),
                "local_smoke_score": 0.1785,
                "local_task_scores": {b1.task.id: 0.2490, b2.task.id: 0.1918},
                "outer_score": 0.1849,
                "outer_task_scores": {b1.task.id: 0.1852, b2.task.id: -0.0039},
                "outer_stage": "model_selection",
                "probe_pass_rate": 1.0,
                "blockers": ["single_step_stepping_stone"],
            }
            rec = _normalize_draft_record(draft_raw)
            assert rec is not None

            tools = _setup_tools(root, benches=[b1, b2], names=("a",), drafts=[rec])
            suite = SuiteSpec(
                id="test.suite@1",
                title="test",
                train=(b1.task.id, b2.task.id),
                holdout=(),
                gates=SuiteGates(),
            )
            evolve_md = brief(
                generation=1,
                suite=suite,
                tasks=[b1.task, b2.task],
                benches={b1.task.id: b1, b2.task.id: b2},
                names=("a", "b"),
                repeats=2,
                episode_minutes=30.0,
                episode_tokens=1_000_000,
                model="test/model",
                incumbent=tools.incumbent,
                limits=Limits(),
                forbidden=(),
                minutes=45.0,
                tokens=6_000_000,
                deadline=clock.now() + 2700.0,
                cold_start_drafts=[rec],
            )
            self.assertIn("local_smoke_score (calibration_uq) = +0.1785", evolve_md)
            self.assertIn("outer_score (model_selection) = +0.1849", evolve_md)
            self.assertIn("本地→外循环泛化塌陷警报", evolve_md)
            self.assertIn(b2.task.id, evolve_md)
            self.assertIn("-0.1957", evolve_md)
            self.assertIn("旧版/不兼容本地回测协议", evolve_md)

            rst = tools.reset_candidate("a", rec["label"], scope="template")
            self.assertAlmostEqual(rst["local_smoke_score"], 0.1785, places=4)
            self.assertAlmostEqual(rst["outer_score"], 0.1849, places=4)
            self.assertEqual(rst["outer_stage"], "model_selection")
            self.assertAlmostEqual(rst["local_to_outer_task_gaps"][b2.task.id], -0.1957, places=4)
            self.assertTrue(rst.get("local_to_outer_collapse_alerts"))
            self.assertTrue(any("本地→外循环泛化塌陷警报" in w for w in rst.get("warnings", ())))


# ===========================================================================
# 3. Cold-Start Pivot Slot, Gen-1 Clonal Sibling Guard & Draft ecotk Restore
# ===========================================================================


class TestV34ColdStartPivotClonalGen1AndResetDraft(unittest.TestCase):
    @staticmethod
    def _substantive_distillation_text(tag: str) -> str:
        lines = [
            f"# Empirical Workflow Distillation ({tag})",
            "1. Always inspect seasonal vs persistence baseline alignment before constructing known-future deltas.",
            "2. For seasonal baseline cells anchor control deltas to t + h - season_steps rather than origin t.",
            "3. Guard sparse historical control series using bounded causal forward-fill and fit-time median fallback.",
            "4. Separate residual fitting from post-hoc action responses so cross-validation scores true full error.",
            "5. Enforce sign-constrained ridge via projected coordinate descent to prevent confounding flips.",
            "6. Run ecotk.synthetic_smoke before local screening to detect broadcast errors and silent zero fallbacks.",
            "7. Prefer modular multi-horizon feature builders with O(1) streaming inference instead of O(N^2) loops.",
            "8. Audit per-horizon local-to-outer gaps explicitly whenever local skill exceeds +0.10 on sparse panels.",
            "9. Filter structurally inactive zero-dose rows during training when forecasting active target responses.",
        ]
        return "\n".join(lines) + "\n"

    def test_cold_start_prose_pivot_relay_stage2_single_slot_and_anti_churn(self) -> None:
        b1 = _make_bench("suite.t1@1", dataset="d1")
        inc_naive = {b1.task.id: _ok_report(0.0, forecast_digest="fd_seed")}

        # 1) Relay Stage 1 (no empirical loss): substantive prose-only MUST stay hard-blocked
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_s1 = _setup_tools(root, benches=[b1], names=("a", "b"), relay_stage=1)
            tools_s1._incumbent_smoke = inc_naive
            (root / "work" / "candidates" / "a" / "instructions.md").write_text(
                self._substantive_distillation_text("s1"), encoding="utf-8"
            )
            res_s1 = tools_s1.check_candidate("a")
            self.assertFalse(res_s1["ok"])
            self.assertTrue(res_s1.get("cold_start_prose_only"))

        # 2) Relay Stage 2:
        #    (a) zero-substance prose churn -> STILL hard-blocked
        #    (b) substantive distillation on slot a -> ALLOWED (cold_start_prose_pivot=True)
        #    (c) second slot b ALSO attempting prose-only -> HARD-BLOCKED (only 1 slot allowed!)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_s2 = _setup_tools(root, benches=[b1], names=("a", "b"), relay_stage=2)
            tools_s2._incumbent_smoke = inc_naive

            # (a) Zero-substance churn (2 trivial lines + repeated stub)
            (root / "work" / "candidates" / "a" / "instructions.md").write_text(
                "Use walk_forward/1 multi-window validation.\n"
                "<!-- cosmetic comment -->\n"
                + ("- tiny trivial note\n" * 20),
                encoding="utf-8",
            )
            res_churn = tools_s2.check_candidate("a")
            self.assertFalse(res_churn["ok"])
            self.assertTrue(res_churn.get("cold_start_prose_only"))
            self.assertTrue(any("无实质提炼" in p for p in res_churn["problems"]))

            # (b) Substantive knowledge/workflow distillation on slot a -> ALLOWED
            (root / "work" / "candidates" / "a" / "instructions.md").write_text(
                self._substantive_distillation_text("s2_a"), encoding="utf-8"
            )
            (root / "work" / "candidates" / "a" / "memory" / "lessons.md").write_text(
                "# Lessons\n- Phase-align seasonal control deltas and verify sparse-past fallbacks.\n",
                encoding="utf-8",
            )
            res_a = tools_s2.check_candidate("a")
            self.assertTrue(res_a["ok"], res_a.get("problems"))
            self.assertTrue(res_a.get("cold_start_prose_pivot"))

            # Re-checking slot a itself must continue passing (not conflict with itself!)
            res_a_again = tools_s2.check_candidate("a")
            self.assertTrue(res_a_again["ok"], res_a_again.get("problems"))

            # (c) Slot b also attempting substantive prose-only -> HARD-BLOCKED because slot a owns the 1 pivot slot
            (root / "work" / "candidates" / "b" / "instructions.md").write_text(
                self._substantive_distillation_text("s2_b_other"), encoding="utf-8"
            )
            res_b = tools_s2.check_candidate("b")
            self.assertFalse(res_b["ok"])
            self.assertTrue(res_b.get("cold_start_prose_only"))
            self.assertTrue(any("已占用本代唯一允许" in p for p in res_b["problems"]))

            # (d) force_template_only=True ALWAYS blocks prose-only even in Relay Stage 2
            tools_s2.force_template_only = True
            res_fto = tools_s2.check_candidate("a")
            self.assertFalse(res_fto["ok"])

        # 3) Empirical prior cold-start template loss vs seed (without relay_stage=2) unlocks 1 pivot slot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="seed")
            view_lost = {
                "seed": {"digest": inc.digest, "name": "seed"},
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": inc.digest,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "cand_lost_1",
                                "template_only": True,
                                "changes": [{"path": "template/predictor.py", "added": 40, "removed": 5}],
                                "smoke": {"suite_score": 0.16},
                                "decision": {"adopted": False, "delta": -0.024, "reason": "below_practical_delta"},
                            }
                        ],
                    }
                ],
            }
            self.assertTrue(_prior_cold_start_template_lost_to_seed(view_lost, inc, seed_digest=inc.digest))
            tools_lost = _setup_tools(
                root,
                benches=[b1],
                incumbent=inc,
                names=("a", "b"),
                relay_stage=None,
                prior_cold_start_template_lost=True,
            )
            tools_lost._incumbent_smoke = inc_naive
            (root / "work" / "candidates" / "a" / "instructions.md").write_text(
                self._substantive_distillation_text("empirical_pivot"), encoding="utf-8"
            )
            res_emp = tools_lost.check_candidate("a")
            self.assertTrue(res_emp["ok"], res_emp.get("problems"))
            self.assertTrue(res_emp.get("cold_start_prose_pivot"))

        # 4) ecotk/ helper + substantive prose pivot (predictor.py untouched) unlocked in Relay Stage 2 for 1 slot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_ec = _setup_tools(root, benches=[b1], names=("a", "b"), relay_stage=2)
            tools_ec._incumbent_smoke = inc_naive
            (root / "work" / "candidates" / "a" / "template" / "ecotk" / "workflow_utils.py").write_text(
                "def residual_shrink(x, lam=0.5):\n    return lam * x\n",
                encoding="utf-8",
            )
            (root / "work" / "candidates" / "a" / "instructions.md").write_text(
                self._substantive_distillation_text("ecotk_pivot_a"), encoding="utf-8"
            )
            (root / "work" / "candidates" / "b" / "instructions.md").write_text(
                self._substantive_distillation_text("prose_pivot_b"), encoding="utf-8"
            )
            with (
                patch.object(tools_ec, "_judge_template", return_value=inc_naive),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                res_ec_a = tools_ec.check_candidate("a")
                self.assertTrue(res_ec_a["ok"], res_ec_a.get("problems"))
                self.assertTrue(res_ec_a.get("cold_start_prose_pivot"), res_ec_a)
                # Slot b prose-only edit MUST be rejected because slot a already claimed the unique pivot slot!
                res_ec_b = tools_ec.check_candidate("b")
                self.assertFalse(res_ec_b["ok"], res_ec_b)
                self.assertTrue(res_ec_b.get("cold_start_prose_only"), res_ec_b)
                # collect() independently enforces at most 1 cold_start_prose_pivot slot even if b is checked directly
                tools_ec._validated.clear()
                tools_ec._cold_start_prose_pivot_slots.clear()
                tools_ec.checks.clear()
                collected = {item["name"]: item for item in tools_ec.collect()}
                self.assertTrue(collected["a"]["ok"] and collected["a"].get("cold_start_prose_pivot"), collected)
                self.assertFalse(collected["b"]["ok"], collected)
                ok_pivots = [nm for nm, it in collected.items() if it.get("ok") and it.get("cold_start_prose_pivot")]
                self.assertEqual(ok_pivots, ["a"], collected)

    def test_clonal_sibling_problem_enforced_in_gen1_stagnant_rounds_zero(self) -> None:
        b1 = _make_bench("suite.t1@1", dataset="d1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a", "b"), generation=1, stagnant_rounds=0)
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "TAG = 'a'\nclass Predictor:\n    def __init__(self, s): self.s = s\n",
                encoding="utf-8",
            )
            (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                "TAG = 'b'\nclass Predictor:\n    def __init__(self, s): self.s = s\n",
                encoding="utf-8",
            )
            # Trivial prose edit on b (must NOT bypass Gen-1 clonal sibling rejection!)
            (root / "work" / "candidates" / "b" / "memory" / "lessons.md").write_text(
                "# Lessons\n- Minor 1-line note for b.\n", encoding="utf-8"
            )
            rng = np.random.default_rng(19)
            obs = rng.normal(0.0, 1.0, size=(40, 2, 1))
            base = np.zeros_like(obs)
            pred_a = obs * 0.65 + rng.normal(0.0, 0.2, size=obs.shape)
            pred_b_clone = pred_a + 1e-4  # err_corr > 0.9999, rms_dist < 0.001

            dig_a = template_digest(root / "work" / "candidates" / "a" / "template")
            dig_b = template_digest(root / "work" / "candidates" / "b" / "template")
            bdigs = (b1.digest,)
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_a, bdigs, tools.limits)] = {
                b1.task.id: _make_eval(observed=obs, predicted=pred_a, baseline=base)
            }
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_b, bdigs, tools.limits)] = {
                b1.task.id: _make_eval(observed=obs, predicted=pred_b_clone, baseline=base)
            }
            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="fd_inc")}
            rep_a = {b1.task.id: _ok_report(0.2500, forecast_digest="fd_a")}
            rep_b = {b1.task.id: _ok_report(0.2503, forecast_digest="fd_b")}

            def fake_judge_tpl(tpl_path, folder, **kwargs):
                src = (Path(tpl_path) / "predictor.py").read_text(encoding="utf-8")
                return rep_a if "TAG = 'a'" in src else rep_b

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=fake_judge_tpl),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk_a = tools.check_candidate("a")
                chk_b = tools.check_candidate("b")
                self.assertTrue(chk_a["ok"], chk_a.get("problems"))
                self.assertFalse(chk_b["ok"], "Gen-1 near-clonal sibling MUST be blocked!")
                self.assertEqual(chk_b["status"], "duplicate")
                self.assertTrue(any("预测克隆硬拦截" in p for p in chk_b["problems"]), chk_b["problems"])

                # Distinct predictions (err_corr < 0.999) in Gen 1 -> ALLOWED
                pred_b_distinct = obs * 0.50 + rng.normal(0.0, 0.25, size=obs.shape)
                tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_b, bdigs, tools.limits)] = {
                    b1.task.id: _make_eval(observed=obs, predicted=pred_b_distinct, baseline=base)
                }
                chk_b_ok = tools.check_candidate("b")
                self.assertTrue(chk_b_ok["ok"], chk_b_ok.get("problems"))

                # Restore clone evals -> collect() independently enforces Gen-1 near-clonal rejection too
                tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_b, bdigs, tools.limits)] = {
                    b1.task.id: _make_eval(observed=obs, predicted=pred_b_clone, baseline=base)
                }
                tools._validated.clear()
                collected = {item["name"]: item for item in tools.collect()}
                self.assertTrue(collected["a"]["ok"])
                self.assertFalse(collected["b"]["ok"])
                self.assertEqual(collected["b"]["status"], "duplicate")

    def test_reset_candidate_draft_restores_complete_stock_ecotk_package(self) -> None:
        b1 = _make_bench("suite.t1@1", dataset="d1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Incumbent itself stripped of ecotk/ to prove fallback to stock seed template/ecotk/!
            inc_stripped = _make_harness(root / "inc", name="inc_no_ecotk", include_ecotk=False)
            draft_tpl = root / "drafts" / "b1b" / "template"
            draft_tpl.mkdir(parents=True)
            (draft_tpl / "predictor.py").write_text(
                "MARKER = 'draft_b1b'\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            # Also add a custom draft helper to ensure reset does NOT overwrite draft-owned files
            (draft_tpl / "ecotk").mkdir()
            (draft_tpl / "ecotk" / "custom_helper.py").write_text("CUSTOM_HELPER = 42\n", encoding="utf-8")

            rec = _normalize_draft_record({"draft_id": "b1b", "template_dir": str(draft_tpl), "local_score": 0.18})
            assert rec is not None
            tools = _setup_tools(root, benches=[b1], incumbent=inc_stripped, names=("a",), drafts=[rec])

            rst = tools.reset_candidate("a", rec["label"], scope="template")
            self.assertTrue(rst["reset"])
            self.assertTrue(rst["quarantined_draft"])
            self.assertTrue(rst.get("upgraded_backtest"))
            cand_ecotk = root / "work" / "candidates" / "a" / "template" / "ecotk"
            for fname in ("__init__.py", "backtest.py", "features.py", "models.py", "custom_helper.py"):
                self.assertTrue((cand_ecotk / fname).is_file(), f"Missing restored file {fname}")
            self.assertIn("CUSTOM_HELPER = 42", (cand_ecotk / "custom_helper.py").read_text(encoding="utf-8"))
            restored = set(rst.get("restored_ecotk_files") or ())
            self.assertTrue(
                {"ecotk/__init__.py", "ecotk/backtest.py", "ecotk/features.py", "ecotk/models.py"}.issubset(restored),
                restored,
            )

            # Verify quarantine invariant: untouched draft still fails check_candidate
            chk_untouched = tools.check_candidate("a")
            self.assertFalse(chk_untouched["ok"])


# ===========================================================================
# 4. Stock ecotk Physics Hygiene & Knowledge Docs
# ===========================================================================


class TestV34StockEcotkPhysicsAndPurity(unittest.TestCase):
    def test_phase_aligned_control_delta_diurnal_alignment_sparse_past_and_step_parity(self) -> None:
        with _import_stock_ecotk() as ecotk:
            self._check_phase_aligned_control_delta(ecotk)

    def _check_phase_aligned_control_delta(self, ecotk: Any) -> None:
        self.assertEqual(ecotk.baseline_anchor_lag(6, 24, "seasonal"), 18)
        self.assertEqual(ecotk.baseline_anchor_lag(1, 24, "persistence"), 0)
        self.assertEqual(ecotk.baseline_anchor_lag(24, 24, "seasonal"), 0)
        self.assertEqual(ecotk.baseline_anchor_lag(30, 24, "seasonal"), 0)
        self.assertEqual(
            ecotk.cell_baseline_anchor_lag({"season_steps": 24, "baselines": {"y0@6": "seasonal"}}, "y0", 6),
            18,
        )

        # Routine 24h diurnal schedule + single +2.5 override at t=66 (origin t=60, h=6)
        n = 96
        t = np.arange(n, dtype=np.float64)
        routine = 18.0 + 4.0 * np.sin(2.0 * np.pi * t / 24.0)
        act = routine.copy()
        act[66] += 2.5
        fut_2d = np.full((n, 6), np.nan, dtype=np.float64)
        for i in range(n):
            for h_step in range(1, 7):
                if i + h_step < n:
                    fut_2d[i, h_step - 1] = act[i + h_step]

        # Phase-aligned delta at h=6 ("seasonal"): ZERO diurnal noise on routine hours, exact +2.5 on override!
        d_phase = ecotk.phase_aligned_control_delta(
            act, fut_2d, horizon=6, season_steps=24, baseline_kind="seasonal", max_fill_age=6
        )
        d_naive = ecotk.phase_aligned_control_delta(
            act, fut_2d, horizon=6, season_steps=24, baseline_kind="persistence", max_fill_age=6
        )
        # Routine origins [24..59]: phase-aligned delta is identically 0.0, naive has large diurnal SD!
        self.assertLess(float(np.max(np.abs(d_phase[24:60]))), 1e-12)
        self.assertGreater(float(np.std(d_naive[24:60])), 2.0)
        # Override at origin i=60 (target t=66): phase-aligned recovers exact +2.5 override!
        self.assertAlmostEqual(float(d_phase[60]), 2.5, places=10)

        # Exact bit-for-bit parity between vectorized fit() helper and O(1) streaming forecast() step helper!
        for origin_idx in (10, 24, 59, 60, 72):
            step_val = ecotk.phase_aligned_control_delta_step(
                act[: origin_idx + 1],
                fut_2d[origin_idx],
                horizon=6,
                season_steps=24,
                baseline_kind="seasonal",
                max_fill_age=6,
                path_weight=0.25,
                clamp=5.0,
            )
            vec_val = float(
                ecotk.phase_aligned_control_delta(
                    act,
                    fut_2d,
                    horizon=6,
                    season_steps=24,
                    baseline_kind="seasonal",
                    max_fill_age=6,
                    path_weight=0.25,
                    clamp=5.0,
                )[origin_idx]
            )
            self.assertAlmostEqual(step_val, vec_val, places=12)

        # Sparse-past test (75%+ NaN in past while future is finite) + segment boundary isolation
        sparse_past = np.full(40, np.nan, dtype=np.float64)
        sparse_past[5] = 20.0
        seg_id = np.zeros(40, dtype=np.int64)
        seg_id[15:18] = -1
        seg_id[18:] = 1
        # Within max_fill_age=6 in segment 0 -> recovers 20.0 at idx 10; across barrier at idx 19 -> fallback
        sp_series = ecotk.safe_past_series(sparse_past, lag=0, max_fill_age=6, fallback=19.0, segment_id=seg_id)
        self.assertAlmostEqual(float(sp_series[10]), 20.0, places=12)
        self.assertAlmostEqual(float(sp_series[19]), 19.0, places=12)
        self.assertAlmostEqual(
            ecotk.safe_past_value(sparse_past[:20], lag=0, max_fill_age=6, fallback=19.0, segment_id=seg_id[:20]),
            19.0,
            places=12,
        )
        # Counterfactual +2.0 perturbation when past(t) & past(t-18) are both NaN preserves exact +2.0 delta!
        fut_base = np.full((40, 6), 21.0, dtype=np.float64)
        fut_pert = fut_base + 2.0
        db = ecotk.phase_aligned_control_delta(
            sparse_past, fut_base, horizon=6, season_steps=24, baseline_kind="seasonal", fallback=19.0
        )
        dp = ecotk.phase_aligned_control_delta(
            sparse_past, fut_pert, horizon=6, season_steps=24, baseline_kind="seasonal", fallback=19.0
        )
        self.assertAlmostEqual(float(dp[30] - db[30]), 2.0, places=12)

    def test_projected_ridge_enforces_sign_box_constraints_and_predict_one_parity(self) -> None:
        with _import_stock_ecotk() as ecotk:
            self._check_projected_ridge(ecotk)

    def _check_projected_ridge(self, ecotk: Any) -> None:
        rng = np.random.default_rng(7)
        n = 200
        # Closed-loop confounded data: x0 negatively correlated with y in obs, but physical sign is +1!
        x0 = rng.normal(0.0, 1.0, size=n)
        x1 = rng.normal(0.0, 1.0, size=n)
        x2 = rng.normal(0.0, 1.0, size=n)
        x_const = np.full(n, 3.14, dtype=np.float64)
        y = -0.8 * x0 + 0.9 * x1 + 0.5 * x2 + 0.1 * rng.normal(size=n)
        X = np.column_stack([x0, x1, x2, x_const])
        X[5, 2] = np.nan  # NaN imputation safety

        # Unconstrained Ridge learns wrong signs (- on x0, + on x1)
        unc = ecotk.Ridge(alpha=1.0).fit(X, y)
        self.assertLess(float(unc.coef[0]), -0.5)
        self.assertGreater(float(unc.coef[1]), 0.5)

        # ProjectedRidge strictly enforces signs=[+1, -1, 0, 0] and prior_min=[0.05, 0.02, 0.0, 0.0]
        pr = ecotk.ProjectedRidge(
            alpha=1.0,
            signs=[1, -1, 0, 0],
            prior_min=[0.05, 0.02, 0.0, 0.0],
        ).fit(X, y)
        self.assertGreaterEqual(float(pr.coef[0]), 0.05 - 1e-12)
        self.assertLessEqual(float(pr.coef[1]), -0.02 + 1e-12)
        self.assertGreater(float(pr.coef[2]), 0.2)
        self.assertEqual(float(pr.coef[3]), 0.0)  # constant column zeroed

        # O(p) predict_one matches vectorized predict() identically (including on NaN input)
        preds_mat = pr.predict(X[:10])
        for i in range(10):
            self.assertAlmostEqual(pr.predict_one(X[i]), float(preds_mat[i]), places=12)

        # Explicit box bounds + sample_weight
        weights = np.linspace(0.5, 2.0, n)
        pr_box = ecotk.ProjectedRidge(
            alpha=2.0,
            lower=[0.1, -0.3, -0.4, -1.0],
            upper=[0.2, -0.1, 0.4, 1.0],
        ).fit(X, y, sample_weight=weights)
        self.assertGreaterEqual(float(pr_box.coef[0]), 0.1 - 1e-12)
        self.assertLessEqual(float(pr_box.coef[0]), 0.2 + 1e-12)
        self.assertGreaterEqual(float(pr_box.coef[1]), -0.3 - 1e-12)
        self.assertLessEqual(float(pr_box.coef[1]), -0.1 + 1e-12)
        self.assertLessEqual(abs(float(pr_box.coef[2])), 0.4 + 1e-12)

    def test_synthetic_smoke_healthy_naive_crashing_and_segmented(self) -> None:
        seed_pred_path = seed().root / "template" / "predictor.py"
        if importlib.util.find_spec("pandas") is None:
            rt = discover_runtime()
            py_exec = str(rt.python) if (rt is not None and rt.python is not None) else None
            self.assertIsNotNone(py_exec, "sandbox runtime python with pandas required to test synthetic_smoke")
            script = (
                "import importlib.util, json, sys\n"
                "import numpy as np\n"
                f"sys.path.insert(0, {str(ECOTK_DIR.parent)!r})\n"
                "import ecotk\n"
                "class HealthyControlPredictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec; self.targets = spec['targets']; self.horizons = spec['horizons']\n"
                "        self.season = int(spec.get('season_steps') or 1)\n"
                "        self.baselines = spec.get('baselines') or {}\n"
                "        self.medians = {}; self.models = {}\n"
                "    def _base(self, vals, t, h):\n"
                "        if self.baselines.get(f'{t}@{h}') == 'seasonal' and h <= self.season:\n"
                "            back = self.season - h\n"
                "            if len(vals) > back and np.isfinite(vals[-1 - back]): return float(vals[-1 - back])\n"
                "        return float(vals[-1])\n"
                "    def fit(self, history, future=None):\n"
                "        for col in ('act_0', 'act_sparse'):\n"
                "            if col in history.columns:\n"
                "                fin = history[col].to_numpy(dtype=float); fin = fin[np.isfinite(fin)]\n"
                "                self.medians[col] = float(np.median(fin)) if fin.size else 0.0\n"
                "        for t in self.targets:\n"
                "            y_arr = history[t].to_numpy(dtype=float)\n"
                "            for h in self.horizons:\n"
                "                kind = self.baselines.get(f'{t}@{h}', 'persistence')\n"
                "                d0 = ecotk.phase_aligned_control_delta(history['act_0'], future['act_0'], horizon=h, "
                "season_steps=self.season, baseline_kind=kind, fallback=self.medians.get('act_0', 0.0))\n"
                "                ds = ecotk.phase_aligned_control_delta(\n"
                "                    history['act_sparse'], future['act_sparse'], horizon=h,\n"
                "                    season_steps=self.season, baseline_kind=kind,\n"
                "                    fallback=self.medians.get('act_sparse', 0.0))\n"
                "                lag_b = ecotk.baseline_anchor_lag(h, self.season, kind)\n"
                "                base_s = ecotk.safe_past_series(y_arr, lag=lag_b, max_fill_age=0)\n"
                "                y_fut = np.roll(y_arr, -h); y_fut[-h:] = np.nan\n"
                "                self.models[(t, h)] = ecotk.ProjectedRidge(alpha=5.0, signs=[1, 1], "
                "prior_min=[0.05, 0.05]).fit(np.column_stack([d0, ds]), y_fut - base_s)\n"
                "    def forecast(self, history, future=None):\n"
                "        out = {}\n"
                "        for t in self.targets:\n"
                "            y_arr = history[t].to_numpy(dtype=float); preds = []\n"
                "            for h in self.horizons:\n"
                "                kind = self.baselines.get(f'{t}@{h}', 'persistence')\n"
                "                b = self._base(y_arr, t, h)\n"
                "                d0 = ecotk.phase_aligned_control_delta_step(history['act_0'], future['act_0'], "
                "horizon=h, season_steps=self.season, baseline_kind=kind, fallback=self.medians.get('act_0', 0.0))\n"
                "                ds = ecotk.phase_aligned_control_delta_step(history['act_sparse'], "
                "future['act_sparse'], horizon=h, season_steps=self.season, baseline_kind=kind, "
                "fallback=self.medians.get('act_sparse', 0.0))\n"
                "                preds.append(b + self.models[(t, h)].predict_one([d0, ds]))\n"
                "            out[t] = preds\n"
                "        return out\n"
                "res_ok = ecotk.synthetic_smoke(HealthyControlPredictor, with_future=True, with_sparse_past=True)\n"
                f"sp = importlib.util.spec_from_file_location('sp_seed', {str(seed_pred_path)!r})\n"
                "sm = importlib.util.module_from_spec(sp); sp.loader.exec_module(sm)\n"
                "res_naive = ecotk.synthetic_smoke(sm.Predictor, with_segments=True)\n"
                "class BrokenPredictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): raise ValueError('simulated fit broadcast crash')\n"
                "    def forecast(self, history, future=None): return {}\n"
                "res_err = ecotk.synthetic_smoke(BrokenPredictor)\n"
                "print(json.dumps({'ok': res_ok, 'naive': res_naive, 'err': res_err}))\n"
            )
            proc = subprocess.run([str(py_exec), "-c", script], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            res_ok, res_naive, res_err = payload["ok"], payload["naive"], payload["err"]
            self.assertTrue(res_ok["ok"], res_ok)
            self.assertEqual(res_ok["coverage"], 1.0)
            self.assertGreater(res_ok["score"], 0.0)
            self.assertFalse(res_ok["silent_zero_delta"])
            self.assertTrue(res_ok["future_action_responsive"])
            self.assertTrue(res_ok["sparse_past_responsive"])
            self.assertLess(res_ok["elapsed_seconds"], 5.0)
            self.assertTrue(res_naive["ok"], res_naive)
            self.assertTrue(res_naive["silent_zero_delta"])
            self.assertTrue(any("silent_zero_delta" in w for w in res_naive["warnings"]))
            self.assertFalse(res_err["ok"])
            self.assertIn("ValueError", res_err.get("error", ""))
            return

        with _import_stock_ecotk() as ecotk:
            self._check_synthetic_smoke_inprocess(ecotk, seed_pred_path)

    def _check_synthetic_smoke_inprocess(self, ecotk: Any, seed_pred_path: Path) -> None:

        class HealthyControlPredictor:
            def __init__(self, spec):
                self.spec = spec
                self.targets = spec["targets"]
                self.horizons = spec["horizons"]
                self.season = int(spec.get("season_steps") or 1)
                self.baselines = spec.get("baselines") or {}
                self.medians: dict[str, float] = {}
                self.models: dict[tuple[str, int], Any] = {}

            def _base(self, vals, t, h):
                if self.baselines.get(f"{t}@{h}") == "seasonal" and h <= self.season:
                    back = self.season - h
                    if len(vals) > back and np.isfinite(vals[-1 - back]):
                        return float(vals[-1 - back])
                return float(vals[-1])

            def fit(self, history, future=None):
                for col in ("act_0", "act_sparse"):
                    if col in history.columns:
                        fin = history[col].to_numpy(dtype=float)
                        fin = fin[np.isfinite(fin)]
                        self.medians[col] = float(np.median(fin)) if fin.size else 0.0
                for t in self.targets:
                    y_arr = history[t].to_numpy(dtype=float)
                    for h in self.horizons:
                        kind = self.baselines.get(f"{t}@{h}", "persistence")
                        d0 = (
                            ecotk.phase_aligned_control_delta(
                                history["act_0"], future["act_0"],
                                horizon=h, season_steps=self.season, baseline_kind=kind,
                                fallback=self.medians.get("act_0", 0.0),
                            )
                            if (future and "act_0" in future and "act_0" in history.columns)
                            else np.zeros(len(history))
                        )
                        ds = (
                            ecotk.phase_aligned_control_delta(
                                history["act_sparse"], future["act_sparse"],
                                horizon=h, season_steps=self.season, baseline_kind=kind,
                                fallback=self.medians.get("act_sparse", 0.0),
                            )
                            if (future and "act_sparse" in future and "act_sparse" in history.columns)
                            else np.zeros(len(history))
                        )
                        lag_b = ecotk.baseline_anchor_lag(h, self.season, kind)
                        base_s = ecotk.safe_past_series(y_arr, lag=lag_b, max_fill_age=0)
                        y_fut = np.roll(y_arr, -h)
                        y_fut[-h:] = np.nan
                        X = np.column_stack([d0, ds])
                        self.models[(t, h)] = ecotk.ProjectedRidge(
                            alpha=5.0, signs=[1, 1], prior_min=[0.05, 0.05]
                        ).fit(X, y_fut - base_s)

            def forecast(self, history, future=None):
                out = {}
                for t in self.targets:
                    y_arr = history[t].to_numpy(dtype=float)
                    preds = []
                    for h in self.horizons:
                        kind = self.baselines.get(f"{t}@{h}", "persistence")
                        b = self._base(y_arr, t, h)
                        d0 = (
                            ecotk.phase_aligned_control_delta_step(
                                history["act_0"], future["act_0"],
                                horizon=h, season_steps=self.season, baseline_kind=kind,
                                fallback=self.medians.get("act_0", 0.0),
                            )
                            if (future is not None and "act_0" in future.columns and "act_0" in history.columns)
                            else 0.0
                        )
                        ds = (
                            ecotk.phase_aligned_control_delta_step(
                                history["act_sparse"], future["act_sparse"],
                                horizon=h, season_steps=self.season, baseline_kind=kind,
                                fallback=self.medians.get("act_sparse", 0.0),
                            )
                            if (
                                future is not None
                                and "act_sparse" in future.columns
                                and "act_sparse" in history.columns
                            )
                            else 0.0
                        )
                        preds.append(b + self.models[(t, h)].predict_one([d0, ds]))
                    out[t] = preds
                return out

        res_ok = ecotk.synthetic_smoke(HealthyControlPredictor, with_future=True, with_sparse_past=True)
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertEqual(res_ok["coverage"], 1.0)
        self.assertGreater(res_ok["score"], 0.0)
        self.assertFalse(res_ok["silent_zero_delta"])
        self.assertTrue(res_ok["future_action_responsive"])
        self.assertTrue(res_ok["sparse_past_responsive"])
        self.assertLess(res_ok["elapsed_seconds"], 5.0)

        # Stock naive seed predictor -> ok=True, flags silent_zero_delta=True!
        sp = importlib.util.spec_from_file_location("_test_v34_seed_pred", str(seed_pred_path))
        assert sp is not None and sp.loader is not None
        seed_mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(seed_mod)
        res_naive = ecotk.synthetic_smoke(seed_mod.Predictor, with_segments=True)
        self.assertTrue(res_naive["ok"], res_naive)
        self.assertTrue(res_naive["silent_zero_delta"])
        self.assertTrue(any("silent_zero_delta" in w for w in res_naive["warnings"]))

        # Crashing predictor -> ok=False with explicit error text!
        class BrokenPredictor:
            def __init__(self, spec):
                self.spec = spec

            def fit(self, history, future=None):
                raise ValueError("simulated fit broadcast crash")

            def forecast(self, history, future=None):
                return {}

        res_err = ecotk.synthetic_smoke(BrokenPredictor)
        self.assertFalse(res_err["ok"])
        self.assertIn("ValueError", res_err.get("error", ""))

    def test_ecotk_standalone_purity_and_control_guidance_docs(self) -> None:
        # 1) validate_core_purity passes with 0 violations across entire repo
        self.assertEqual(validate_core_purity(REPO_ROOT), [])

        # 2) Standalone subprocess import of stock ecotk never imports ecogym
        probe = (
            "import sys\n"
            f"sys.path.insert(0, {str(ECOTK_DIR.parent)!r})\n"
            "import ecotk\n"
            "assert 'ecogym' not in sys.modules, 'ecotk must never import ecogym'\n"
            "required = {'Ridge', 'ProjectedRidge', 'solve_projected_ridge', 'baseline_anchor_lag', "
            "'safe_past_series', 'safe_past_value', 'phase_aligned_control_delta', "
            "'phase_aligned_control_delta_step', 'synthetic_smoke', 'apply_sign_preserving_blend'}\n"
            "missing = required - set(ecotk.__all__)\n"
            "assert not missing, f'missing exports: {missing}'\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # 3) Control knowledge doc preserves physical principles without coupling to stock ecotk symbol names
        gh_doc = GREENHOUSE_KNOWLEDGE_CONTROL.read_text(encoding="utf-8")
        self.assertIn("heating_setpoint", gh_doc)
        self.assertIn("past_missing_share", gh_doc)
        self.assertIn("a(t + h) - a(t + h - season_steps)", gh_doc)
        self.assertIn("season_steps", gh_doc)
        self.assertNotIn("ecotk.", gh_doc)

        skill_doc = SEED_FEATURES_SKILL.read_text(encoding="utf-8")
        self.assertIn("a(t+h) - a(t+h-P)", skill_doc)
        self.assertIn("past_missing_share", skill_doc)
        self.assertIn("ProjectedRidge", skill_doc)
        self.assertIn("synthetic_smoke", skill_doc)


if __name__ == "__main__":
    unittest.main()
