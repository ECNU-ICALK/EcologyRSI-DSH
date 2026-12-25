"""V31 WS-2 unit & regression tests for ``ecogym.evolution.evolver``.

Covers:
- Pillar 1: ``SCREEN_PROBE_JITTER_TOL = 0.10``, ``seed_digest``, ``_incumbent_is_naive_template``,
  ``_resolve_probe_gate_incumbent``, and ``_evaluate_screen_probe_gate`` (naive-seed escape,
  static non-naive anchor, bootstrap mode, and single-group active-control safety floor).
- Pillar 2:
  - ``_template_monolith_check`` + ``_BUILTIN_ECOTK_FILES`` byte-identical stock loophole closure;
  - Demotion of Goodhart pre-eval blocks (``FRONTIER_DROP``, ``local_smoke_degraded``,
    ``HARD_OVERLAP_EDITS``, raw line-overlap ``dead_end_problems``, ``PARADIGM_SWITCH_MAX_ERR_CORR``)
    to advisory warnings while retaining safety/integrity hard blockers;
  - Tightened ``_clonal_sibling_problem`` (``0.999`` / ``0.002`` / ``pred_rms_dist <= 0.01``);
  - Cross-generation persistent rejected-twin dedup (``dead_ends`` + ``_rejected_prediction_twin_problem``)
    across fresh ``EvolverTools`` instances with affine, workflow co-evolution, and verified speedup exemptions;
  - ``TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH`` & ``force_template_only`` doc co-evolution compatibility;
  - Recalibrated ``_compute_causal_blend`` (``lambda=0.002``, ``starved_max_w=0.35``, grid up to ``0.80``).
- Pillar 4 & 6: Unified modular Mode B ``brief()`` (``<= 10,000`` chars across all ``2^3`` flag combos,
  fixing the ``pretrained_on & acquire_on`` tool omission bug, documenting ``apply_sign_preserving_blend``)
  plus zero core-purity violations.
"""

from __future__ import annotations

import inspect
import itertools
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.evaluation.harness import Cell, Evaluation, Genome, StageData
from ecogym.evolution.evolver import (
    _STOCK_SEED_TEMPLATE_DIR,
    BLEND_L2_SHRINKAGE_LAMBDA,
    BLEND_STARVED_PRE_MAX_W,
    BLEND_WEIGHT_GRID,
    CLONAL_SIBLING_ERR_CORR,
    CLONAL_SIBLING_MAX_RMS_DIST,
    CLONAL_SIBLING_SCORE_GAP,
    COLD_START_NAIVE_LOCAL_SCORE,
    LOCAL_STAGE,
    PRE_LOCAL_STAGE,
    REJECTED_TWIN_ERR_CORR,
    REJECTED_TWIN_MAX_RMS_DIST,
    REJECTED_TWIN_MAX_SCORE_GAP,
    SCREEN_PROBE_JITTER_TOL,
    TEMPLATE_MODULE_WARN_LINES,
    TEMPLATE_TOTAL_HARD_MAX_LINES,
    TEMPLATE_TOTAL_WARN_LINES,
    TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH,
    EvolverTools,
    _resolve_probe_gate_incumbent,
    _template_monolith_check,
    _template_user_python_modules,
    brief,
    copy_tree,
    dead_ends,
    run_evolver,
    smoke_cache_key,
    template_digest,
)
from ecogym.harness import seed
from ecogym.kernel import clock
from ecogym.task.suite import SuiteGates, SuiteSpec

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_eval(
    *,
    observed: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
    horizons: tuple[int, ...] = (1, 3),
    targets: tuple[str, ...] = ("y0",),
) -> Evaluation:
    """Build a minimal valid ``Evaluation`` with ``StageData`` layout ``(C, N)``."""

    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    if obs.ndim == 3:
        # Input shape (N, H, K) -> (C, N)
        obs = obs.reshape(obs.shape[0], -1).T
        pred = pred.reshape(pred.shape[0], -1).T
        base = base.reshape(base.shape[0], -1).T
    n_cells, n_obs = obs.shape
    cells = tuple(Cell(target=t, horizon=h) for t in targets for h in horizons)
    assert len(cells) == n_cells
    fake_origins = SimpleNamespace(
        size=n_obs,
        rows=np.arange(n_obs, dtype=np.int64),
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


def _make_fake_bench(task_id: str, *, dataset: str = "ds_a", targets: tuple[str, ...] = ("y0", "y1")) -> Any:
    """Lightweight bench object matching ``EvolverTools`` and ``brief()`` expectations."""

    task = SimpleNamespace(
        id=task_id,
        dataset=dataset,
        target_names=list(targets),
        targets=list(targets),
        horizons=[1, 6, 24],
        episodes=["ep0"],
        known_future_roles=("control",),
        probes=[SimpleNamespace(name="p1")],
        diagnostics=[],
    )
    return SimpleNamespace(
        task=task,
        digest=f"bench_{task_id}",
        frame=SimpleNamespace(step="1h"),
        partitions=SimpleNamespace(intervals={"model_selection": {"ep0": (100, 220)}}),
        stage=lambda _name: SimpleNamespace(size=120),
        reference_scores=lambda _stage: {"ridge": 0.25},
    )


def _make_smoke_report(
    *,
    score: float,
    forecast_digest: str,
    seconds: float = 1.0,
    probes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "fit_seconds": 0.2,
        "seconds": float(seconds),
        "errors": [],
        "stderr": "",
        "cells": [
            {"cell": "y0:h1", "skill": float(score), "n": 20},
            {"cell": "y0:h6", "skill": float(score), "n": 20},
        ],
        "forecast_digest": forecast_digest,
        "stage_origins": 20,
        **({"probes": probes} if probes is not None else {}),
    }


def _make_tools_workspace(
    tmp: str,
    *,
    names: tuple[str, ...] = ("a", "b"),
    benches: list[Any] | None = None,
    stagnant_rounds: int = 0,
    dead_ends_list: list[dict[str, Any]] | None = None,
    shared_evals: dict[tuple[Any, ...], dict[str, Any]] | None = None,
    suite_gates: SuiteGates | None = None,
    force_template_only: bool = False,
    fast_track_active: bool = False,
    bootstrap_mode: bool = False,
    bootstrap_probe_floor: float | None = None,
    seed_digest: str = "",
    incumbent_episode_probe_rate: float | None = None,
    frontier_local_scores: dict[str, float] | None = None,
    paradigm_switch_slots: tuple[str, ...] = (),
    forbidden: tuple[str, ...] = (),
) -> tuple[EvolverTools, list[Any], Any]:
    root = Path(tmp) / "evo_root"
    work = root / "work"
    inc = seed()
    for nm in names:
        cand_dir = work / "candidates" / nm
        cand_dir.parent.mkdir(parents=True, exist_ok=True)
        copy_tree(inc.root, cand_dir)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    for nm in names:
        (work / "proposals" / f"{nm}.md").write_text(
            "Hypothesis: structured improvement test with enough content to exceed the proposal body minimum "
            "length threshold cleanly for verification.\n",
            encoding="utf-8",
        )
    all_b = benches if benches is not None else [
        _make_fake_bench("suite.t1", dataset="g1"),
        _make_fake_bench("suite.t2", dataset="g2"),
    ]
    tools = EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="test",
        smoke=all_b[0],
        others=all_b[1:],
        runtime=SimpleNamespace(python="python3"),
        limits=Limits(),
        forbidden=forbidden,
        deadline=clock.now() + 3600.0,
        usage=lambda: {},
        event=lambda _k, _v: None,
        generation=2,
        stagnant_rounds=stagnant_rounds,
        dead_ends=dead_ends_list or (),
        shared_evals=shared_evals if shared_evals is not None else {},
        suite_gates=suite_gates,
        force_template_only=force_template_only,
        fast_track_active=fast_track_active,
        bootstrap_mode=bootstrap_mode,
        bootstrap_probe_floor=bootstrap_probe_floor,
        seed_digest=seed_digest,
        incumbent_episode_probe_rate=incumbent_episode_probe_rate,
        frontier_local_scores=frontier_local_scores,
        paradigm_switch_slots=paradigm_switch_slots,
    )
    return tools, all_b, inc


class TestV31Pillar1ProbeAnchorAndJitter(unittest.TestCase):
    def test_constants_and_signatures(self) -> None:
        self.assertAlmostEqual(SCREEN_PROBE_JITTER_TOL, 0.10, places=6)
        self.assertIn("seed_digest", inspect.signature(EvolverTools.__init__).parameters)
        self.assertIn("seed_digest", inspect.signature(run_evolver).parameters)

    def test_incumbent_is_naive_template_by_digest_or_local_mean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, all_b, inc = _make_tools_workspace(tmp, seed_digest="")
            # Non-naive local mean -> False when seed_digest empty
            tools._incumbent_smoke = {
                b.task.id: _make_smoke_report(score=0.25, forecast_digest="inc")
                for b in all_b
            }
            self.assertFalse(tools._incumbent_is_naive_template())
            self.assertAlmostEqual(tools._incumbent_template_local_mean() or 0.0, 0.25, places=6)

            # Warm-started strong champion (seed_digest == inc.digest, measured local mean 0.25 > 0.05) -> False!
            tools.seed_digest = inc.digest
            self.assertFalse(tools._incumbent_is_naive_template())

            # Unmeasured seed (seed_digest == inc.digest, no local score yet) -> True!
            tools._incumbent_smoke = None
            tools.smoke = None
            self.assertTrue(tools._incumbent_is_naive_template())

            # Different seed_digest but naive local mean <= 0.05 -> True
            tools.seed_digest = "other_seed_digest"
            tools._incumbent_smoke = {
                b.task.id: _make_smoke_report(score=COLD_START_NAIVE_LOCAL_SCORE, forecast_digest="inc")
                for b in all_b
            }
            self.assertTrue(tools._incumbent_is_naive_template())

    def test_resolve_probe_gate_incumbent_deletes_fast_track_and_episode_inflation(self) -> None:
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        naive_reports = {"t1": {"status": "ok", "score": 0.0}}
        non_naive_reports = {"t1": {"status": "ok", "score": 0.25}}
        ref_probes = {"t1": {"probe_pass_rate": 0.85, "probe_passed": False, "active_control_pass_rate": 0.80}}

        # Naive template with fast_track=True and high episode probe rate MUST return (None, None)
        res_probes, res_rate = _resolve_probe_gate_incumbent(
            ref_probes,
            gates,
            0.953,
            ref_reports=naive_reports,
            fast_track=True,
            cand_mean_score=0.35,
            bootstrap_mode=False,
        )
        self.assertIsNone(res_probes)
        self.assertIsNone(res_rate)

        # Non-naive template anchors strictly to static ref_probes (never promotes 0.953 episode rate)
        res_probes2, res_rate2 = _resolve_probe_gate_incumbent(
            ref_probes,
            gates,
            0.953,
            ref_reports=non_naive_reports,
            fast_track=True,
            cand_mean_score=0.35,
        )
        self.assertEqual(res_probes2, ref_probes)
        self.assertIsNone(res_rate2)

    def test_evaluate_screen_probe_gate_naive_escape_jitter_and_active_control_floor(self) -> None:
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            b1 = _make_fake_bench("suite.t1", dataset="single_grp")
            inc_dig = seed().digest
            tools, _, inc = _make_tools_workspace(
                tmp,
                benches=[b1],
                suite_gates=gates,
                seed_digest=inc_dig,
                incumbent_episode_probe_rate=0.953,
                fast_track_active=True,
            )
            self.assertEqual(inc.digest, inc_dig)
            naive_ref_reports = {"suite.t1": _make_smoke_report(score=0.0, forecast_digest="inc")}
            naive_ref_probes = {"suite.t1": {"probe_pass_rate": 0.953, "active_control_pass_rate": 0.95}}

            # cd782ddd5c (63.8%) and dacf6171d8 (68.5%) PASS screen with jitter 0.10 (floor 0.60)
            for cand_rate, cand_score in ((0.638, 0.05), (0.638, 0.35), (0.685, 0.30)):
                cand_probe_row = {
                    "probe_pass_rate": cand_rate,
                    "active_control_pass_rate": 0.60,
                    "active_control_total": 5,
                }
                v = tools._evaluate_screen_probe_gate(
                    {"suite.t1": cand_probe_row},
                    ref_probes=naive_ref_probes,
                    ref_reports=naive_ref_reports,
                    cand_mean_score=cand_score,
                    task_groups={"suite.t1": "single_grp"},
                )
                self.assertTrue(v.passed, f"Expected pass at {cand_rate} (score={cand_score}): {v}")
                self.assertAlmostEqual(v.required_pass_rate or 0.0, 0.60, places=4)

            # Below jittered floor 0.60 -> HARD BLOCKED
            v_low = tools._evaluate_screen_probe_gate(
                {"suite.t1": {"probe_pass_rate": 0.55, "active_control_pass_rate": 0.55, "active_control_total": 5}},
                ref_probes=naive_ref_probes,
                ref_reports=naive_ref_reports,
                cand_mean_score=0.35,
                task_groups={"suite.t1": "single_grp"},
            )
            self.assertFalse(v_low.passed)

            # Single-group active-control safety floor: 100% overall / 20% active-control -> HARD BLOCKED
            v_ac_bad = tools._evaluate_screen_probe_gate(
                {"suite.t1": {"probe_pass_rate": 0.85, "active_control_pass_rate": 0.20, "active_control_total": 5}},
                ref_probes=naive_ref_probes,
                ref_reports=naive_ref_reports,
                cand_mean_score=0.35,
                task_groups={"suite.t1": "single_grp"},
            )
            self.assertFalse(v_ac_bad.passed)

            # Non-naive incumbent anchors strictly to static ref_probes (0.85 -> outer 0.83 -> screen 0.73)
            tools.seed_digest = "different_seed"
            strong_ref_reports = {"suite.t1": _make_smoke_report(score=0.25, forecast_digest="inc")}
            static_ref_probes = {"suite.t1": {"probe_pass_rate": 0.85, "active_control_pass_rate": 0.80}}
            v_pass = tools._evaluate_screen_probe_gate(
                {"suite.t1": {"probe_pass_rate": 0.75, "active_control_pass_rate": 0.80, "active_control_total": 5}},
                ref_probes=static_ref_probes,
                ref_reports=strong_ref_reports,
                task_groups={"suite.t1": "single_grp"},
            )
            self.assertTrue(v_pass.passed)
            self.assertAlmostEqual(v_pass.required_pass_rate or 0.0, 0.73, places=4)

            v_fail = tools._evaluate_screen_probe_gate(
                {"suite.t1": {"probe_pass_rate": 0.70, "active_control_pass_rate": 0.80, "active_control_total": 5}},
                ref_probes=static_ref_probes,
                ref_reports=strong_ref_reports,
                task_groups={"suite.t1": "single_grp"},
            )
            self.assertFalse(v_fail.passed)

            # Bootstrap mode uses mode="bootstrap" with screen_jitter_tol=0.0 (no double jitter!)
            tools.bootstrap_mode = True
            tools.bootstrap_probe_floor = 0.60
            v_boot = tools._evaluate_screen_probe_gate(
                {"suite.t1": {"probe_pass_rate": 0.58, "active_control_pass_rate": 0.60, "active_control_total": 5}},
                ref_probes=static_ref_probes,
                ref_reports=strong_ref_reports,
                task_groups={"suite.t1": "single_grp"},
            )
            self.assertFalse(v_boot.passed)
            self.assertAlmostEqual(v_boot.required_pass_rate or 0.0, 0.60, places=4)


class TestV31Pillar2MonolithAndBuiltinLoophole(unittest.TestCase):
    def test_per_file_caps_demoted_to_warnings_and_builtin_ecotk_loophole_closed(self) -> None:
        self.assertEqual(TEMPLATE_MODULE_WARN_LINES, 1200)
        self.assertEqual(TEMPLATE_TOTAL_WARN_LINES, 2500)
        self.assertEqual(TEMPLATE_TOTAL_HARD_MAX_LINES, 3500)
        self.assertTrue((_STOCK_SEED_TEMPLATE_DIR / "ecotk" / "features.py").is_file())
        self.assertTrue((_STOCK_SEED_TEMPLATE_DIR / "ecotk" / "backtest.py").is_file())
        self.assertTrue((_STOCK_SEED_TEMPLATE_DIR / "ecotk" / "models.py").is_file())

        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            shutil.copytree(_STOCK_SEED_TEMPLATE_DIR, tpl)

            # Stock builtin ecotk/*.py files are exempt (0 lines counted)
            mods_stock = {rel: lc for rel, _, lc in _template_user_python_modules(tpl)}
            self.assertIn("predictor.py", mods_stock)
            for builtin_name in ("__init__.py", "backtest.py", "features.py", "models.py"):
                self.assertNotIn(f"ecotk/{builtin_name}", mods_stock)

            # 600L and 1100L predictor.py -> zero blocker AND zero warning
            for n_lines in (600, 1100):
                (tpl / "predictor.py").write_text("\n".join(["x = 1"] * n_lines) + "\n", encoding="utf-8")
                blk, warn = _template_monolith_check(tpl)
                self.assertIsNone(blk)
                self.assertIsNone(warn)

            # 1300L predictor.py -> advisory warning ONLY, no hard blocker
            (tpl / "predictor.py").write_text("\n".join(["x = 1"] * 1300) + "\n", encoding="utf-8")
            blk, warn = _template_monolith_check(tpl)
            self.assertIsNone(blk)
            self.assertIsNotNone(warn)

            # Closing _BUILTIN_ECOTK_FILES loophole: editing ecotk/features.py counts honestly!
            (tpl / "predictor.py").write_text("\n".join(["x = 1"] * 1100) + "\n", encoding="utf-8")
            (tpl / "ecotk" / "features.py").write_text("\n".join(["y = 2"] * 2500) + "\n", encoding="utf-8")
            mods_edited = {rel: lc for rel, _, lc in _template_user_python_modules(tpl)}
            self.assertEqual(mods_edited.get("ecotk/features.py"), 2500)
            blk, warn = _template_monolith_check(tpl, ref_template_dir=_STOCK_SEED_TEMPLATE_DIR)
            self.assertIsNotNone(blk, "3600L total including edited ecotk/features.py MUST hard-block")
            self.assertIsNone(warn)

            # Even stuffing 3600L into ecotk/backtest.py alone is counted & hard-blocked!
            shutil.rmtree(tpl)
            shutil.copytree(_STOCK_SEED_TEMPLATE_DIR, tpl)
            (tpl / "ecotk" / "backtest.py").write_text("\n".join(["z = 3"] * 3550) + "\n", encoding="utf-8")
            blk_bt, _ = _template_monolith_check(tpl, ref_template_dir=_STOCK_SEED_TEMPLATE_DIR)
            self.assertIsNotNone(blk_bt, "Edited ecotk/backtest.py > 3500L MUST hard-block")


class TestV31Pillar2GoodhartDemotionsAndSafetyRetention(unittest.TestCase):
    def _edit_cand_predictor(self, tools: EvolverTools, name: str, extra_code: str) -> None:
        pred = tools.work / "candidates" / name / "template" / "predictor.py"
        base = pred.read_text(encoding="utf-8")
        pred.write_text(base + "\n" + extra_code + "\n", encoding="utf-8")

    def test_goodhart_blockers_demoted_to_warnings_in_check_candidate_and_collect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, all_b, _ = _make_tools_workspace(
                tmp,
                names=("a", "b"),
                stagnant_rounds=2,
                frontier_local_scores={"g1a": 0.40},
                paradigm_switch_slots=("a",),
                dead_ends_list=[
                    {
                        "label": "g1a",
                        "same_run": True,
                        "delta": -0.01,
                        "reason": "below_practical_delta",
                        "lines": {f"template/predictor.py:SHARED_LINE_{i} = {i}" for i in range(40)},
                        "summary": "old failed attempt",
                        "mechanisms": [],
                    }
                ],
            )
            shared_block = "\n".join(f"SHARED_LINE_{i} = {i}" for i in range(40))
            self._edit_cand_predictor(tools, "a", shared_block + "\nA_VARIANT = 1")
            self._edit_cand_predictor(tools, "b", shared_block + "\nB_VARIANT = 2")

            inc_rep = {
                all_b[0].task.id: _make_smoke_report(score=0.30, forecast_digest="inc_0"),
                all_b[1].task.id: _make_smoke_report(score=0.30, forecast_digest="inc_1"),
            }
            tools._incumbent_smoke = inc_rep

            # Candidate "a" triggers ALL 5 demoted Goodhart conditions simultaneously:
            # 1) FRONTIER_DROP (0.40 -> 0.15, drop 0.25 > 0.05)
            # 2) local_smoke_degraded (0.30 -> 0.15, 0/2 tasks improved)
            # 3) dead_end raw line overlap (>80% with g1a under stagnant_rounds=2)
            # 4) PARADIGM_SWITCH_MAX_ERR_CORR (err_corr = 0.996 vs incumbent on paradigm_switch slot)
            # 5) HARD_OVERLAP_EDITS (>80% line overlap with sibling "b")
            rng = np.random.default_rng(7)
            obs = rng.normal(0.0, 1.0, size=(30, 2, 1))
            base_p = np.zeros_like(obs)
            inc_p = obs * 0.5 + rng.normal(0.0, 0.2, size=obs.shape)
            cand_a_p = inc_p + 0.05 * (inc_p - obs) + rng.normal(0.0, 0.01, size=obs.shape)
            cand_b_p = obs * 0.6 + rng.normal(0.0, 0.3, size=obs.shape)

            dig_inc = template_digest(tools.incumbent.root / "template")
            dig_a = template_digest(tools.work / "candidates" / "a" / "template")
            dig_b = template_digest(tools.work / "candidates" / "b" / "template")
            bench_digs = tuple(b.digest for b in all_b)
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_inc, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=inc_p, baseline=base_p) for b in all_b
            }
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_a, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=cand_a_p, baseline=base_p) for b in all_b
            }
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_b, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=cand_b_p, baseline=base_p) for b in all_b
            }

            def fake_judge(tpl_dir: Path, _folder: Path) -> dict[str, dict[str, Any]]:
                d = template_digest(tpl_dir)
                if d == dig_a:
                    return {
                        all_b[0].task.id: _make_smoke_report(score=0.15, forecast_digest="a_0"),
                        all_b[1].task.id: _make_smoke_report(score=0.15, forecast_digest="a_1"),
                    }
                return {
                    all_b[0].task.id: _make_smoke_report(score=0.35, forecast_digest="b_0"),
                    all_b[1].task.id: _make_smoke_report(score=0.35, forecast_digest="b_1"),
                }

            with patch.object(tools, "_judge_template", side_effect=fake_judge):
                res_a = tools.check_candidate("a")
                res_b = tools.check_candidate("b")
                self.assertTrue(res_a["ok"], f"Demoted Goodhart checks should warn only: {res_a['problems']}")
                self.assertEqual(res_a["problems"], [])
                self.assertTrue(res_a["smoke"].get("local_smoke_degraded"))
                warns_a = "\n".join(res_a["warnings"])
                self.assertIn("前沿回退提醒", warns_a)
                self.assertIn("local_smoke_degraded", warns_a)
                self.assertIn("g1a", warns_a)
                self.assertIn("停滞期高相关", warns_a)

                self.assertTrue(res_b["ok"], f"Sibling line overlap must warn only: {res_b['problems']}")
                self.assertEqual(res_b["problems"], [])
                self.assertTrue(any("相同" in w or "重叠" in w for w in res_b["warnings"]))

                # collect() must ALSO keep both candidates (no collect-time local_smoke_degraded or overlap block)
                collected = tools.collect()
                by_name = {c["name"]: c for c in collected}
                self.assertTrue(by_name["a"]["ok"], by_name["a"].get("problems"))
                self.assertTrue(by_name["b"]["ok"], by_name["b"].get("problems"))

    def test_clonal_sibling_tightened_to_true_prediction_clones_only(self) -> None:
        self.assertAlmostEqual(CLONAL_SIBLING_ERR_CORR, 0.999, places=6)
        self.assertAlmostEqual(CLONAL_SIBLING_SCORE_GAP, 0.002, places=6)
        self.assertAlmostEqual(CLONAL_SIBLING_MAX_RMS_DIST, 0.01, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            tools, all_b, _ = _make_tools_workspace(tmp, names=("a", "b"), stagnant_rounds=2)
            rng = np.random.default_rng(11)
            obs = rng.normal(0.0, 1.0, size=(40, 2, 1))
            base_p = np.zeros_like(obs)
            pred_a = obs * 0.6 + rng.normal(0.0, 0.2, size=obs.shape)
            # 1) True clone: near-identical predictions (corr > 0.9999, rms_dist < 0.001, gap < 0.002)
            pred_clone = pred_a + 1e-4
            # 2) Affine-scaled distinct amplitude (corr == 1.0, rms_dist >> 0.01)
            pred_affine = obs + 1.12 * (pred_a - obs)
            # 3) Moderately correlated sibling (corr ~ 0.996 < 0.999)
            pred_996 = pred_a + rng.normal(0.0, 0.08, size=obs.shape)

            bench_digs = tuple(b.digest for b in all_b)
            tools._template_digests = {"a": "dig_a", "b": "dig_b"}
            tools._template_means = {"a": 0.2500, "b": 0.2505}
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, "dig_a", bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=pred_a, baseline=base_p) for b in all_b
            }

            # True clone -> HARD BLOCKED
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, "dig_b", bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=pred_clone, baseline=base_p) for b in all_b
            }
            self.assertIsNotNone(tools._clonal_sibling_problem("b", ["a"]))

            # Score gap >= 0.002 -> ALLOWED
            tools._template_means["b"] = 0.2550
            self.assertIsNone(tools._clonal_sibling_problem("b", ["a"]))
            tools._template_means["b"] = 0.2505

            # Affine-scaled (rms_dist > 0.01 despite corr == 1.0) -> ALLOWED
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, "dig_b", bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=pred_affine, baseline=base_p) for b in all_b
            }
            self.assertIsNone(tools._clonal_sibling_problem("b", ["a"]))

            # 0.996 corr (< 0.999) -> ALLOWED
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, "dig_b", bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=pred_996, baseline=base_p) for b in all_b
            }
            self.assertIsNone(tools._clonal_sibling_problem("b", ["a"]))

    def test_target_stem_hardcoding_and_term_problems_stay_hard_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b1 = _make_fake_bench(
                "suite.alpha",
                targets=("alpha_metric_one", "beta_metric_two", "gamma_metric_three"),
            )
            tools, _, _ = _make_tools_workspace(
                tmp,
                names=("a",),
                benches=[b1],
                forbidden=("forbidden_site_token",),
            )
            tools._incumbent_smoke = {b1.task.id: _make_smoke_report(score=0.20, forecast_digest="inc")}
            self._edit_cand_predictor(
                tools,
                "a",
                'HARDCODED = ("alpha_metric_one", "beta_metric_two", "gamma_metric_three", "forbidden_site_token")',
            )
            with patch.object(
                tools,
                "_judge_template",
                return_value={b1.task.id: _make_smoke_report(score=0.25, forecast_digest="cand_a")},
            ):
                res = tools.check_candidate("a")
            self.assertFalse(res["ok"])
            joined = "\n".join(res["problems"])
            self.assertIn("forbidden_site_token", joined)
            self.assertTrue("目标" in joined or "hardcod" in joined.lower() or "词干" in joined)

    def test_exact_duplicate_and_cold_start_prose_only_and_backtest_bloat_stay_hard_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools, all_b, _ = _make_tools_workspace(tmp, names=("a", "b"))
            tools._incumbent_smoke = {
                all_b[0].task.id: _make_smoke_report(score=0.0, forecast_digest="inc_0"),
                all_b[1].task.id: _make_smoke_report(score=0.0, forecast_digest="inc_1"),
            }
            # 1) Cold-start prose-only edit (no template/ changes) -> HARD BLOCKED
            instr = tools.work / "candidates" / "a" / "instructions.md"
            instr.write_text(instr.read_text(encoding="utf-8") + "\n- Extra prose note.\n", encoding="utf-8")
            res_prose = tools.check_candidate("a")
            self.assertFalse(res_prose["ok"])
            self.assertTrue(res_prose.get("cold_start_prose_only"))

            # 2) Exact prediction duplicate vs incumbent (sig == inc_sig, no speedup) -> HARD BLOCKED
            self._edit_cand_predictor(tools, "b", "NOOP_CONST = 1")
            with patch.object(tools, "_judge_template", return_value=tools._incumbent_smoke):
                res_dup = tools.check_candidate("b")
            self.assertFalse(res_dup["ok"])
            self.assertEqual(res_dup["status"], "duplicate")

            # 3) Editing template/ecotk/backtest.py past 3500L -> HARD BLOCKED inside check_candidate!
            bt_path = tools.work / "candidates" / "b" / "template" / "ecotk" / "backtest.py"
            bt_path.write_text("\n".join(["BT_PAD = 1"] * 3550) + "\n", encoding="utf-8")
            distinct_reports = {
                all_b[0].task.id: _make_smoke_report(score=0.25, forecast_digest="bt_0"),
                all_b[1].task.id: _make_smoke_report(score=0.25, forecast_digest="bt_1"),
            }
            with patch.object(tools, "_judge_template", return_value=distinct_reports):
                res_bt = tools.check_candidate("b")
            self.assertFalse(res_bt["ok"])
            self.assertTrue(any("总代码规模硬拦截" in p for p in res_bt["problems"]))


class TestV31Pillar2CrossGenRejectedTwinDedup(unittest.TestCase):
    def test_dead_ends_persists_functional_twin_fields_and_blocks_across_fresh_evolvers(self) -> None:
        self.assertAlmostEqual(REJECTED_TWIN_ERR_CORR, 0.9995, places=6)
        self.assertAlmostEqual(REJECTED_TWIN_MAX_RMS_DIST, 0.01, places=6)
        self.assertAlmostEqual(REJECTED_TWIN_MAX_SCORE_GAP, 1e-4, places=7)

        run_id = "run:v31_dedup"
        rej_sig = ("fd_task1_rej", "fd_task2_rej")
        rej_tpl_dig = "r" * 64
        view = {
            "run_id": run_id,
            "seed": {"digest": "s" * 64},
            "rounds": [
                {
                    "generation": 7,
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "c" * 64,
                            "summary": "rejected variant",
                            "template_sig": list(rej_sig),
                            "template_digest": rej_tpl_dig,
                            "changes": [{"path": "template/predictor.py", "patch": "+ALPHA = 1\n"}],
                            "smoke": {
                                "tasks": {
                                    "suite.t1": {
                                        "status": "ok",
                                        "score": 0.24,
                                        "incumbent_score": 0.25,
                                        "seconds": 30.0,
                                    },
                                    "suite.t2": {
                                        "status": "ok",
                                        "score": 0.26,
                                        "incumbent_score": 0.25,
                                        "seconds": 25.0,
                                    },
                                }
                            },
                            "decision": {
                                "adopted": False,
                                "delta": -0.008,
                                "reason": "interval_crosses_zero",
                                "tasks": [{"task": "suite.t1", "delta": -0.008}],
                            },
                        }
                    ],
                }
            ],
        }
        failed = dead_ends([view], min_delta=0.005, current=run_id)
        self.assertEqual(len(failed), 1)
        entry = failed[0]
        self.assertEqual(entry["template_sig"], rej_sig)
        self.assertEqual(entry["template_digest"], rej_tpl_dig)
        self.assertAlmostEqual(entry["local_mean"], 0.25, places=6)
        self.assertIn("suite.t1", entry["smoke_tasks"])
        self.assertAlmostEqual(entry["smoke_tasks"]["suite.t1"]["seconds"], 30.0, places=4)

        # Fresh EvolverTools instance (simulating Gen 8 / crash-resume) initialized from view's dead_ends!
        with tempfile.TemporaryDirectory() as tmp:
            shared_evals: dict[tuple[Any, ...], dict[str, Any]] = {}
            tools, all_b, _ = _make_tools_workspace(
                tmp,
                names=("a",),
                dead_ends_list=failed,
                shared_evals=shared_evals,
            )
            task_ids = [b.task.id for b in all_b]
            bench_digs = tuple(b.digest for b in all_b)

            rng = np.random.default_rng(19)
            obs = rng.normal(0.0, 1.0, size=(35, 2, 1))
            base_p = np.zeros_like(obs)
            rej_p = obs * 0.55 + rng.normal(0.0, 0.2, size=obs.shape)
            shared_evals[smoke_cache_key(LOCAL_STAGE, rej_tpl_dig, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=rej_p, baseline=base_p) for b in all_b
            }

            slow_reports = {
                "suite.t1": _make_smoke_report(score=0.25, forecast_digest=rej_sig[0], seconds=29.0),
                "suite.t2": _make_smoke_report(score=0.25, forecast_digest=rej_sig[1], seconds=24.0),
            }
            fast_reports = {
                "suite.t1": _make_smoke_report(score=0.25, forecast_digest=rej_sig[0], seconds=4.0),
                "suite.t2": _make_smoke_report(score=0.25, forecast_digest=rej_sig[1], seconds=3.0),
            }

            # (1) Exact template_sig clone -> HARD BLOCKED
            msg_exact = tools._rejected_prediction_twin_problem(
                "a",
                sig=rej_sig,
                cand_evals=None,
                cand_mean=0.25,
                reports=slow_reports,
                task_ids=task_ids,
                non_template_changed=False,
            )
            self.assertIsNotNone(msg_exact)

            # (2) Near-exact functional clone via shared_evals (different sig, corr>=0.9995, rms<=0.01, gap<=1e-4)
            near_p = rej_p + 1e-4
            near_evals = {b.task.id: _make_eval(observed=obs, predicted=near_p, baseline=base_p) for b in all_b}
            msg_near = tools._rejected_prediction_twin_problem(
                "a",
                sig=("fd_diff_1", "fd_diff_2"),
                cand_evals=near_evals,
                cand_mean=0.25002,
                reports=slow_reports,
                task_ids=task_ids,
                non_template_changed=False,
            )
            self.assertIsNotNone(msg_near)

            # Exemption (i): Affine-scaled distinct candidate (corr == 1.0, pred_rms_dist > 0.01) -> ALLOWED
            affine_p = obs + 1.15 * (rej_p - obs)
            affine_evals = {b.task.id: _make_eval(observed=obs, predicted=affine_p, baseline=base_p) for b in all_b}
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "a",
                    sig=("fd_aff_1", "fd_aff_2"),
                    cand_evals=affine_evals,
                    cand_mean=0.25001,
                    reports=slow_reports,
                    task_ids=task_ids,
                    non_template_changed=False,
                )
            )

            # Exemption (ii): Workflow/instruction co-evolution (non_template_changed=True) -> ALLOWED
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "a",
                    sig=rej_sig,
                    cand_evals=near_evals,
                    cand_mean=0.25,
                    reports=slow_reports,
                    task_ids=task_ids,
                    non_template_changed=True,
                )
            )

            # Exemption (iii): Verified runtime speedup (>= 2x faster) -> ALLOWED
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "a",
                    sig=rej_sig,
                    cand_evals=near_evals,
                    cand_mean=0.25,
                    reports=fast_reports,
                    task_ids=task_ids,
                    non_template_changed=False,
                )
            )

            # Other-run dead ends (same_run=False) do NOT trigger same-run rejected-twin blocking
            other_run_failed = dead_ends([view], min_delta=0.005, current="run:different_run")
            self.assertEqual(len(other_run_failed), 1)
            self.assertFalse(other_run_failed[0]["same_run"])
            tools.dead_ends = tuple(other_run_failed)
            self.assertIsNone(
                tools._rejected_prediction_twin_problem(
                    "a",
                    sig=rej_sig,
                    cand_evals=near_evals,
                    cand_mean=0.25,
                    reports=slow_reports,
                    task_ids=task_ids,
                    non_template_changed=False,
                )
            )
            tools.dead_ends = tuple(failed)

            # End-to-end check_candidate() hard-blocks exact sig clone and marks status == "duplicate"
            pred = tools.work / "candidates" / "a" / "template" / "predictor.py"
            pred.write_text(pred.read_text(encoding="utf-8") + "\nREJ_CLONE = 1\n", encoding="utf-8")
            tools._incumbent_smoke = {
                "suite.t1": _make_smoke_report(score=0.25, forecast_digest="inc_t1", seconds=5.0),
                "suite.t2": _make_smoke_report(score=0.25, forecast_digest="inc_t2", seconds=5.0),
            }
            with patch.object(tools, "_judge_template", return_value=slow_reports):
                res = tools.check_candidate("a")
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "duplicate")
            self.assertTrue(any("跨代失败克隆" in p for p in res["problems"]))


class TestV31Pillar2DocCoEvolutionAndBlendRecalibration(unittest.TestCase):
    def test_force_template_only_allows_bounded_lessons_and_gen1_allows_substantive_docs(self) -> None:
        self.assertEqual(
            TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH,
            {"memory/lessons.md": 40, "instructions.md": 15},
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Cold-start bootstrap (force_template_only=True): template + <=40L lessons PASSES
            tools, all_b, _ = _make_tools_workspace(
                tmp, names=("a",), force_template_only=True, fast_track_active=True
            )
            tools._incumbent_smoke = {
                b.task.id: _make_smoke_report(score=0.0, forecast_digest=f"inc_{i}")
                for i, b in enumerate(all_b)
            }
            pred = tools.work / "candidates" / "a" / "template" / "predictor.py"
            pred.write_text(pred.read_text(encoding="utf-8") + "\nBOOT_EDIT = 1\n", encoding="utf-8")
            lessons = tools.work / "candidates" / "a" / "memory" / "lessons.md"
            lessons.parent.mkdir(parents=True, exist_ok=True)
            lessons.write_text(
                "\n".join(f"- Empirical lesson {i}: clean domain-agnostic finding." for i in range(1, 25)) + "\n",
                encoding="utf-8",
            )
            cand_reports = {
                b.task.id: _make_smoke_report(score=0.22, forecast_digest=f"cand_{i}")
                for i, b in enumerate(all_b)
            }
            with patch.object(tools, "_judge_template", return_value=cand_reports):
                res_ok = tools.check_candidate("a")
            self.assertTrue(res_ok["ok"], res_ok.get("problems"))
            self.assertTrue(res_ok.get("trivial_doc_edit"))

            # Exceeding 40L in lessons.md under force_template_only=True -> BLOCKED
            lessons.write_text(
                "\n".join(f"- Empirical lesson {i}: clean domain-agnostic finding." for i in range(1, 55)) + "\n",
                encoding="utf-8",
            )
            with patch.object(tools, "_judge_template", return_value=cand_reports):
                res_over = tools.check_candidate("a")
            self.assertFalse(res_over["ok"])
            self.assertTrue(any("force_template_only=True" in p for p in res_over["problems"]))

            # Gen 1+ (force_template_only=False): substantive instructions.md + skills/ PASS cleanly!
            tools.force_template_only = False
            lessons.write_text("- Concise note.\n", encoding="utf-8")
            instr = tools.work / "candidates" / "a" / "instructions.md"
            instr.write_text(
                instr.read_text(encoding="utf-8")
                + "\n"
                + "\n".join(f"- Structured ablation note {i}." for i in range(25))
                + "\n",
                encoding="utf-8",
            )
            with patch.object(tools, "_judge_template", return_value=cand_reports):
                res_gen1 = tools.check_candidate("a")
            self.assertTrue(res_gen1["ok"], res_gen1.get("problems"))
            self.assertFalse(res_gen1.get("trivial_doc_edit", False))
            self.assertTrue(any("协同进化路由提示" in w for w in res_gen1["warnings"]))

    def test_causal_blend_recalibration_selects_high_weight_and_starved_cap_035(self) -> None:
        self.assertAlmostEqual(BLEND_L2_SHRINKAGE_LAMBDA, 0.002, places=6)
        self.assertAlmostEqual(BLEND_STARVED_PRE_MAX_W, 0.35, places=6)
        self.assertEqual(BLEND_WEIGHT_GRID, (0.10, 0.20, 0.35, 0.50, 0.65, 0.80))

        with tempfile.TemporaryDirectory() as tmp:
            shared_evals: dict[tuple[Any, ...], dict[str, Any]] = {}
            tools, all_b, _ = _make_tools_workspace(tmp, names=("a",), shared_evals=shared_evals)
            inc_dig = template_digest(tools.incumbent.root / "template")
            cand_dig = "cand_strong_aux"
            bench_digs = tuple(b.digest for b in all_b)

            rng = np.random.default_rng(42)
            obs = rng.normal(0.0, 1.0, size=(50, 2, 1))
            base_p = np.zeros_like(obs)
            # Case 1: clearly superior low-noise auxiliary model -> picks w == 0.80 (or >= 0.65)
            inc_pred = 0.25 * obs + rng.normal(0.0, 0.35, size=obs.shape)
            aux_pred = 0.90 * obs + rng.normal(0.0, 0.05, size=obs.shape)
            for stage in (PRE_LOCAL_STAGE, LOCAL_STAGE):
                shared_evals[smoke_cache_key(stage, inc_dig, bench_digs, tools.limits)] = {
                    b.task.id: _make_eval(observed=obs, predicted=inc_pred, baseline=base_p) for b in all_b
                }
                shared_evals[smoke_cache_key(stage, cand_dig, bench_digs, tools.limits)] = {
                    b.task.id: _make_eval(observed=obs, predicted=aux_pred, baseline=base_p) for b in all_b
                }
            res = tools._compute_causal_blend(cand_dig, active_benches=all_b, pre_benches=all_b)
            self.assertIn(res["blend_w"], (0.65, 0.80), f"Expected high weight 0.65/0.80, got {res}")

            # Case 2: incumbent starved on calibration_pre (inc_uq - inc_pre >= 0.10) -> caps at 0.35, NOT 0.20
            inc_pre_starved = -0.15 * obs + rng.normal(0.0, 0.50, size=obs.shape)
            inc_uq_strong = 0.60 * obs + rng.normal(0.0, 0.20, size=obs.shape)
            shared_evals[smoke_cache_key(PRE_LOCAL_STAGE, inc_dig, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=inc_pre_starved, baseline=base_p) for b in all_b
            }
            shared_evals[smoke_cache_key(LOCAL_STAGE, inc_dig, bench_digs, tools.limits)] = {
                b.task.id: _make_eval(observed=obs, predicted=inc_uq_strong, baseline=base_p) for b in all_b
            }
            res_starved = tools._compute_causal_blend(cand_dig, active_benches=all_b, pre_benches=all_b)
            self.assertTrue(res_starved.get("blend_pre_starvation_guarded"))
            self.assertAlmostEqual(res_starved["blend_w"], 0.35, places=4)


class TestV31Pillar4And6UnifiedModeBBriefAndPurity(unittest.TestCase):
    def test_unified_mode_b_brief_all_8_combos_under_10k_and_exact_tools(self) -> None:
        all_b = [_make_fake_bench(f"suite.t{i}", dataset=f"g{i % 2}") for i in range(6)]
        tasks = [b.task for b in all_b]
        benches = {b.task.id: b for b in all_b}
        suite = SuiteSpec(
            id="v31.suite@1",
            title="V31",
            train=tuple(t.id for t in tasks),
            holdout=(),
            gates=SuiteGates(
                confidence=0.95,
                min_delta=0.005,
                task_cap=0.05,
                require_probes=True,
                min_probe_pass_rate=0.70,
                probe_regression_tol=0.02,
                max_diagnostic_violation_rate=0.05,
            ),
        )
        inc = seed()

        for pre_on, train_on, acq_on in itertools.product((False, True), repeat=3):
            with self.subTest(pretrained_on=pre_on, training_on=train_on, acquire_on=acq_on), \
                    tempfile.TemporaryDirectory() as tmp:
                if pre_on or train_on:
                    ctx: Any = ModelToolsContext.from_config(
                        ModelToolsConfig(
                            model_tools_enabled=True,
                            model_pretrained_enabled=pre_on,
                            model_training_enabled=train_on,
                            model_acquire_enabled=acq_on,
                        ),
                        run_id="evo:v31_brief",
                        generation=3,
                        artifacts=ArtifactStore(Path(tmp) / "arts"),
                    )
                else:
                    ctx = SimpleNamespace(
                        enabled=True,
                        config=SimpleNamespace(
                            model_pretrained_enabled=False,
                            model_training_enabled=False,
                            model_acquire_enabled=acq_on,
                            model_device="cpu",
                            model_train_seconds=300.0,
                            model_max_trains_per_gen=3,
                        ),
                        is_model_allowed=lambda _mid, category=None: False,
                    )
                md = brief(
                    generation=3,
                    suite=suite,
                    tasks=tasks,
                    benches=benches,
                    names=("a", "b"),
                    repeats=2,
                    episode_minutes=35.0,
                    episode_tokens=1_000_000,
                    model=None,
                    incumbent=inc,
                    limits=Limits(),
                    forbidden=("term_x",),
                    minutes=60.0,
                    tokens=6_000_000,
                    deadline=clock.now() + 3600.0,
                    archived={"g1a": inc, "g2a": inc},
                    has_crossover_brief=True,
                    has_data_atlas=True,
                    has_experience_bank=True,
                    has_attribution_ledger=True,
                    has_lineage_chain=True,
                    has_trial_journal=True,
                    model_context=ctx,
                    has_model_artifacts=True,
                    has_model_trainers=True,
                    model_artifact_count=2,
                    has_acquired_resources=acq_on,
                    model_acquire_enabled=acq_on,
                    stagnant_rounds=2,
                    acquired_resource_count=1 if acq_on else 0,
                    agent_local_baseline={"suite.t0": 0.22},
                    has_sibling_screens=True,
                    unused_acquired_packages=["custom_pkg==1.0.0"],
                    is_model_family_branch=True,
                )
                self.assertLessEqual(
                    len(md),
                    10_000,
                    f"Mode B brief ({pre_on},{train_on},{acq_on}) exceeded 10,000 chars: {len(md)}",
                )
                self.assertIn("list_model_tools()", md)
                self.assertEqual("probe_pretrained_model(" in md, pre_on)
                self.assertEqual("train_standalone_model(" in md, train_on)
                self.assertEqual("search_hf_hub(" in md, acq_on)
                self.assertEqual("install_model_package(" in md, acq_on)
                self.assertEqual("download_model_weights(" in md, acq_on)
                # Pillar 6 primitive documented in every Mode B combo
                self.assertIn("ecotk.models.apply_sign_preserving_blend(", md)
                self.assertIn("ecotk.models.select_skill_blend_weights(", md)
                self.assertIn("ecotk.models.calibrate_artifact_residuals(", md)
                # Factual inventory includes unused package without bullying imperative blocks
                self.assertIn("custom_pkg==1.0.0", md)
                self.assertNotIn("立即交接指令", md)
                self.assertNotIn("Discovery → Builder 落地要求", md)

    def test_evolver_core_purity_zero_violations(self) -> None:
        import sys

        sys.path.insert(0, str(REPO_ROOT))
        from scripts.build_colab_release import validate_core_purity

        viols = validate_core_purity(REPO_ROOT)
        self.assertEqual(viols, [], f"Core purity violations: {viols}")


if __name__ == "__main__":
    unittest.main()
