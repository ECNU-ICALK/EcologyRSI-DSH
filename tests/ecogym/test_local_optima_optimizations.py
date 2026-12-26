"""Deterministic unit tests for local-optima prevention optimizations (P0-1, P0-2, P1-1, P1-2, P1-3)."""

from __future__ import annotations

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import (
    PRE_LOCAL_STAGE,
    Limits,
    Run,
    calibration_pre_stage,
    file_digest,
    load_predictions,
    report_of,
    save_predictions,
)
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.tools import WALK_FORWARD_SELECTION, template_structure_warnings
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evolution.discovery import should_discover_methods
from ecogym.evolution.ensemble import (
    EVERY,
    ensemble_scores,
    error_correlation,
    version_diversity,
)
from ecogym.evolution.evidence import triage
from ecogym.evolution.evolver import (
    ARCHIVE_LIMIT,
    MAX_SHARED_EVALS,
    PROPOSAL_MIN,
    SCREEN_TOTAL,
    EvolverSettings,
    EvolverTools,
    _children_counts,
    _discovery_bottleneck_hint,
    _proposal_body_text,
    archive_versions,
    classify_mechanisms,
    instruction_warnings,
    render_crossover_brief,
    run_evolver,
    smoke_cache_key,
)
from ecogym.evolution.loop import Evolution, EvolveConfig, _step_down_reasoning_effort
from ecogym.evolution.pareto import (
    ArchivePoint,
    build_island_table,
    build_structural_directives,
    clade_progress,
    crossover_pairs,
    dgm_parent_weights,
    extract_absolute_scores,
    extract_model_families,
    extract_points,
    niche_leaders,
    operator_schedule_section,
    pareto_front,
    unused_ml_families,
)
from ecogym.harness import Harness, behavior_digest, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(
    root: Path,
    *,
    name: str = "h",
    summary: str = "test harness",
    instructions: str = "Use walk_forward/1 multi-window validation before submitting.\n",
    lessons: str = "- Keep feature transformations causal.\n",
    predictor: str = "SCALE = 1.0\nclass Predictor:\n    pass\n",
    backtest: str = "def windows(df, spec):\n    _ = spec.get('local_fit_end')\n    return []\n",
    extra_files: dict[str, str] | None = None,
) -> Harness:
    (root / "template" / "ecotk").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{summary}"\n\n[agent]\nmodel = "deepseek-v4-flash"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    (root / "template" / "ecotk" / "backtest.py").write_text(backtest, encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return Harness.load(root)


def _mock_gateway() -> SimpleNamespace:
    return SimpleNamespace(has_deepseek=True, on_call=None, usage=dict, token_budget=100_000, deadline=0.0)


def _stage_of(bench: Bench, stage_name: str) -> StageData:
    if stage_name == PRE_LOCAL_STAGE:
        pre = calibration_pre_stage(bench)
        assert pre is not None
        return pre[1]
    return bench.stage(stage_name)


def _eval_from_errors(stage: StageData, err: np.ndarray, *, label: str = "m") -> Evaluation:
    pred = np.asarray(stage.observed, dtype=np.float64) + np.asarray(err, dtype=np.float64)
    return Evaluation(Genome("submission", {"label": label}), stage, pred, np.zeros(len(stage.cells), dtype=np.int64))


def _report_from_eval(bench: Bench, ev: Evaluation, *, seconds: float = 0.2) -> dict:
    return report_of(
        bench,
        ev,
        Run(predicted=ev.predicted, status="ok", errors=[], fit_seconds=0.05, seconds=seconds, stderr=""),
    )


def _save_pred(path: Path, bench: Bench, ev: Evaluation) -> str:
    save_predictions(path, bench, ev)
    return file_digest(path)


def _fake_session() -> Session:
    return Session(
        status="finished",
        exit_code=0,
        killed=None,
        seconds=1.0,
        tokens=100,
        metered_tokens=100,
        llm_calls=1,
        answered_calls=1,
        failed_calls=0,
        refused_calls=0,
        trajectory={},
        final_text="done",
        activity={},
    )


def _two_group_benches() -> tuple[list, dict[str, Bench]]:
    """Build 2 dataset groups x 2 tasks = 4 synthetic benches supporting both calibration_pre and calibration_uq."""

    tasks = []
    benches: dict[str, Bench] = {}
    specs = (
        ("g1_ep1", "group_alpha", 11),
        ("g1_ep2", "group_alpha", 12),
        ("g2_ep1", "group_beta", 21),
        ("g2_ep2", "group_beta", 22),
    )
    for tid, dataset, seed in specs:
        task = synthetic_task(id=tid, dataset=dataset)
        bench = synthetic_bench(task, frame=synthetic_frame(seed=seed))
        assert calibration_pre_stage(bench) is not None
        tasks.append(task)
        benches[tid] = bench
    return tasks, benches


class P01LineageIslandsEnsembleTests(unittest.TestCase):
    def test_cross_generation_pareto_and_crossover_preserve_g1_siblings(self) -> None:
        # Gen 1 produced g1a (adopted -> current incumbent, abs=0.210) and g1b (rejected, abs=0.205, strong on h=24/B).
        # Gen 2 produced g2a (parent=g1a, abs=0.211, strong on h=1/A).
        # Legacy cross_generation=False drops g1b; cross_generation=True retains g1b re-anchored to g1a (-0.005).
        digests = {"g1b": "dig_g1b", "g2a": "dig_g2a", "g1c_no_abs": "dig_g1c"}
        view = {
            "seed": {"digest": "dig_seed"},
            "incumbent": "dig_g1a",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "dig_seed",
                    "finished": True,
                    "episodes": [
                        {
                            "harness": "dig_g1a",
                            "task": "tA",
                            "status": "finished",
                            "score": 0.230,
                            "horizons": {"1": 0.250, "24": 0.200},
                        },
                        {
                            "harness": "dig_g1a",
                            "task": "tB",
                            "status": "finished",
                            "score": 0.190,
                            "horizons": {"1": 0.210, "24": 0.170},
                        },
                        {
                            "harness": "dig_g1b",
                            "task": "tA",
                            "status": "finished",
                            "score": 0.195,
                            "horizons": {"1": 0.190, "24": 0.205},
                        },
                        {
                            "harness": "dig_g1b",
                            "task": "tB",
                            "status": "finished",
                            "score": 0.215,
                            "horizons": {"1": 0.195, "24": 0.235},
                        },
                    ],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "dig_g1a",
                            "parent": "dig_seed",
                            "status": "adopted",
                            "decision": {
                                "adopted": True,
                                "delta": 0.180,
                                "tasks": [
                                    {"task": "tA", "candidate": 0.230, "incumbent": 0.050, "delta": 0.180},
                                    {"task": "tB", "candidate": 0.190, "incumbent": 0.010, "delta": 0.180},
                                ],
                                "horizons": {"1": 0.180, "24": 0.180},
                            },
                        },
                        {
                            "name": "b",
                            "digest": "dig_g1b",
                            "parent": "dig_seed",
                            "status": "rejected",
                            "decision": {
                                "adopted": False,
                                "delta": 0.175,
                                "tasks": [
                                    {"task": "tA", "candidate": 0.195, "incumbent": 0.050, "delta": 0.145},
                                    {"task": "tB", "candidate": 0.215, "incumbent": 0.010, "delta": 0.205},
                                ],
                                "horizons": {"1": 0.150, "24": 0.200},
                            },
                        },
                        {
                            "name": "c",
                            "digest": "dig_g1c",
                            "parent": "dig_seed",
                            "status": "rejected",
                            # No absolute scores -> MUST NOT leak stale +0.170 delta when incumbent is dig_g1a!
                            "decision": {"adopted": False, "delta": 0.170, "tasks": [{"task": "tA", "delta": 0.170}]},
                        },
                    ],
                },
                {
                    "generation": 2,
                    "incumbent": "dig_g1a",
                    "finished": True,
                    "episodes": [
                        {
                            "harness": "dig_g2a",
                            "task": "tA",
                            "status": "finished",
                            "score": 0.238,
                            "horizons": {"1": 0.260, "24": 0.202},
                        },
                        {
                            "harness": "dig_g2a",
                            "task": "tB",
                            "status": "finished",
                            "score": 0.184,
                            "horizons": {"1": 0.212, "24": 0.165},
                        },
                    ],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "dig_g2a",
                            "parent": "dig_g1a",
                            "status": "rejected",
                            "decision": {
                                "adopted": False,
                                "delta": 0.001,
                                "tasks": [
                                    {"task": "tA", "candidate": 0.238, "incumbent": 0.230, "delta": 0.008},
                                    {"task": "tB", "candidate": 0.184, "incumbent": 0.190, "delta": -0.006},
                                ],
                                "horizons": {"1": 0.006, "24": -0.0015},
                            },
                        }
                    ],
                },
            ],
        }
        by_label = {
            "g1b": view["rounds"][0]["candidates"][1],
            "g1c_no_abs": view["rounds"][0]["candidates"][2],
            "g2a": view["rounds"][1]["candidates"][0],
        }
        task_groups = {"tA": "grpA", "tB": "grpB"}
        abs_by_digest = extract_absolute_scores(view, task_groups=task_groups)
        self.assertIn("dig_g1a", abs_by_digest)
        self.assertIn("dig_g1b", abs_by_digest)
        self.assertNotIn("dig_g1c", abs_by_digest)
        self.assertAlmostEqual(abs_by_digest["dig_g1a"]["score"], 0.210, places=4)
        self.assertAlmostEqual(abs_by_digest["dig_g1b"]["score"], 0.205, places=4)

        # Legacy mode drops g1b because parent != dig_g1a
        legacy = extract_points(by_label, digests, parent="dig_g1a", cross_generation=False)
        self.assertEqual([p.label for p in legacy], ["g2a"])

        # Cross-generation mode keeps g1b (re-anchored to -0.005, NOT stale +0.175) and still drops g1c_no_abs
        fams = {"dig_g1b": frozenset({"gbdt"}), "dig_g2a": frozenset({"linear_ridge"})}
        err_corr = {"dig_g1b": 0.82, "dig_g2a": 0.992}
        pts = extract_points(
            by_label,
            digests,
            parent="dig_g1a",
            cross_generation=True,
            incumbent_abs=abs_by_digest["dig_g1a"],
            abs_by_digest=abs_by_digest,
            families_by_digest=fams,
            err_corr_by_digest=err_corr,
            task_groups=task_groups,
        )
        by_name = {p.label: p for p in pts}
        self.assertEqual(set(by_name), {"g1b", "g2a"})
        self.assertAlmostEqual(by_name["g1b"].effective_delta or 0.0, -0.005, places=4)
        self.assertAlmostEqual(by_name["g1b"].groups["grpB"], 0.025, places=4)
        self.assertAlmostEqual(by_name["g1b"].horizons[24], 0.035, places=4)

        front = pareto_front(pts)
        self.assertEqual({p.label for p in front}, {"g1b", "g2a"})
        leaders = niche_leaders(pts)
        self.assertEqual(leaders["h=24"].label, "g1b")
        self.assertEqual(leaders["group:grpB"].label, "g1b")
        self.assertEqual(leaders["group:grpA"].label, "g2a")

        pairs = crossover_pairs(pts)
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]["cross_generation"])
        self.assertTrue(pairs[0]["distinct_families"])
        self.assertEqual({pairs[0]["a"], pairs[0]["b"]}, {"g1b", "g2a"})

        # Cross-parent points WITHOUT abs_score remain blocked in crossover_pairs
        no_abs_pts = [
            ArchivePoint("a", "da", 0.005, 0.5, {1: 0.01, 24: -0.002}, {}, "rejected", "p1"),
            ArchivePoint("b", "db", 0.005, 0.5, {1: -0.002, 24: 0.01}, {}, "rejected", "p2"),
        ]
        self.assertEqual(crossover_pairs(no_abs_pts), [])

    def test_cmp_clade_decay_and_stateless_3_niche_islands(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "candidates": [
                        {"digest": "d_stag_c1", "parent": "d_stag", "decision": {"delta": 0.0004}},
                        {"digest": "d_stag_c2", "parent": "d_stag", "decision": {"delta": -0.0012}},
                        {"digest": "d_prod_c1", "parent": "d_prod", "decision": {"delta": 0.0085}},
                    ],
                }
            ]
        }
        stats = clade_progress(view)
        self.assertTrue(stats["d_stag"]["stagnant"])
        self.assertFalse(stats["d_prod"]["stagnant"])

        pts = [
            ArchivePoint(
                "stag", "d_stag", 0.004, 0.6, {1: 0.004, 24: 0.001}, {"A": 0.004, "B": 0.001},
                "rejected", "inc", abs_score=0.214, effective_delta=0.004,
                families=frozenset({"linear_ridge"}), err_corr=0.996,
            ),
            ArchivePoint(
                "prod", "d_prod", 0.004, 0.6, {1: 0.003, 24: 0.003}, {"A": 0.003, "B": 0.003},
                "rejected", "inc", abs_score=0.214, effective_delta=0.004,
                families=frozenset({"linear_ridge"}), err_corr=0.994,
            ),
            ArchivePoint(
                "hetero_ok", "d_het", -0.025, 0.3, {1: -0.030, 24: -0.010}, {"A": -0.020, "B": -0.025},
                "rejected", "seed", abs_score=0.185, effective_delta=-0.025,
                families=frozenset({"random_forest"}), err_corr=0.81,
            ),
            ArchivePoint(
                "hetero_too_bad", "d_bad", -0.038, 0.1, {1: -0.04, 24: -0.03}, {"A": -0.04, "B": -0.03},
                "rejected", "seed", abs_score=0.172, effective_delta=-0.038,
                families=frozenset({"mlp_neural"}), err_corr=0.60,
            ),
            ArchivePoint(
                "spec_h24", "d_spec", -0.004, 0.5, {1: -0.012, 24: 0.018}, {"A": -0.010, "B": 0.014},
                "rejected", "inc", abs_score=0.206, effective_delta=-0.004,
                families=frozenset({"linear_ridge"}), err_corr=0.988,
            ),
        ]
        # CMP decay pushes stagnant clade strictly below equally-scored productive lineage
        ranked = dgm_parent_weights(pts[:2], {"d_stag": 2, "d_prod": 2}, clade_stats=stats)
        self.assertEqual(ranked[0]["label"], "prod")
        self.assertTrue(next(item for item in ranked if item["label"] == "stag")["stagnant_clade"])

        islands = build_island_table(
            pts,
            incumbent_digest="inc",
            incumbent_families=("linear_ridge",),
            incumbent_abs={"horizons": {1: 0.25, 24: 0.15}, "groups": {"A": 0.24, "B": 0.18}},
            children_counts={"d_stag": 2, "d_prod": 1},
            clade_stats=stats,
        )
        self.assertEqual(islands["island_0"]["leader"]["label"], "prod")
        # Island 1 picks hetero_ok (-0.025 >= -0.03) and excludes hetero_too_bad (-0.038 < -0.03)
        self.assertEqual(islands["island_1"]["leader"]["label"], "hetero_ok")
        self.assertNotIn("hetero_too_bad", [m["label"] for m in islands["island_1"]["members"]])
        # Island 2 picks specialist on incumbent's weakest horizon h=24 (0.15)
        self.assertEqual(islands["island_2"]["weakest_horizon"], 24)
        self.assertEqual(islands["island_2"]["leader"]["label"], "spec_h24")

    def test_ensemble_fast_track_diversity_scale_invariance_and_crossover_brief(self) -> None:
        task = synthetic_task(id="scale_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=42))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(7)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        # Scale one cell's errors by 1000x (simulating ppm vs degC) -> error_correlation must be invariant
        orth_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        proj = np.sum(orth_err * base_err, axis=1, keepdims=True) / np.sum(base_err ** 2, axis=1, keepdims=True)
        orth_err -= proj * base_err
        ev_inc = _eval_from_errors(stage, base_err, label="inc")
        ev_orth = _eval_from_errors(stage, orth_err, label="orth")
        ev_clone = _eval_from_errors(stage, 0.99 * base_err + 0.01 * orth_err, label="clone")
        c_raw = error_correlation(ev_inc, ev_orth)
        self.assertIsNotNone(c_raw)
        self.assertLess(abs(c_raw or 0.0), 0.15)

        scale_vec = np.array([[1000.0] if i == 0 else [1.0] for i in range(len(stage.cells))])
        scaled_stage = replace(stage, observed=stage.observed * scale_vec)
        ev_inc_s = _eval_from_errors(scaled_stage, base_err * scale_vec, label="inc_s")
        ev_orth_s = _eval_from_errors(scaled_stage, orth_err * scale_vec, label="orth_s")
        self.assertAlmostEqual(error_correlation(ev_inc_s, ev_orth_s) or 0.0, c_raw or 0.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            p_inc = Path(tmp) / "inc.npz"
            p_orth = Path(tmp) / "orth.npz"
            p_clone = Path(tmp) / "clone.npz"
            d_inc = _save_pred(p_inc, bench, ev_inc)
            d_orth = _save_pred(p_orth, bench, ev_orth)
            d_clone = _save_pred(p_clone, bench, ev_clone)

            view_orth = {
                "incumbent": "dig_inc",
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "episodes": [
                            {
                                "harness": "dig_inc", "task": task.id, "status": "finished",
                                "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                            },
                            {
                                "harness": "dig_orth", "task": task.id, "status": "finished",
                                "fast_track": True, "predictions": str(p_orth), "predictions_digest": d_orth,
                            },
                        ],
                    }
                ],
            }
            # Legacy default excludes fast_track
            self.assertEqual(ensemble_scores(view_orth, lambda _t: bench), {})
            # Opt-in include_fast_track populates cross-version EVERY
            ens_ft = ensemble_scores(view_orth, lambda _t: bench, include_fast_track=True)
            self.assertIn(EVERY, ens_ft)
            self.assertEqual(ens_ft[EVERY][task.id]["n"], 2)
            self.assertGreater(ens_ft[EVERY][task.id]["score"], ens_ft[EVERY][task.id]["mean"])

            div_orth = version_diversity(view_orth, lambda _t: bench, incumbent="dig_inc")
            self.assertEqual(div_orth["compared_count"], 1)
            self.assertLess(div_orth["err_corr_vs_incumbent"]["dig_orth"], 0.25)
            self.assertFalse(div_orth["all_collapsed_985"])
            self.assertEqual(len(div_orth["pairwise"]), 1)
            self.assertGreater(div_orth["pairwise"][0]["blend_gain"], 0.0)

            # Collapsed run: 2 candidates both with err_corr > 0.99 against incumbent
            p_clone2 = Path(tmp) / "clone2.npz"
            d_clone2 = _save_pred(p_clone2, bench, _eval_from_errors(stage, 0.98 * base_err + 0.02 * orth_err))
            view_collapsed = {
                "incumbent": "dig_inc",
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "episodes": [
                            {
                                "harness": "dig_inc", "task": task.id, "status": "finished",
                                "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                            },
                            {
                                "harness": "dig_c1", "task": task.id, "status": "finished",
                                "fast_track": True, "predictions": str(p_clone), "predictions_digest": d_clone,
                            },
                            {
                                "harness": "dig_c2", "task": task.id, "status": "finished",
                                "fast_track": True, "predictions": str(p_clone2), "predictions_digest": d_clone2,
                            },
                        ],
                    }
                ],
            }
            div_col = version_diversity(view_collapsed, lambda _t: bench, incumbent="dig_inc")
            self.assertTrue(div_col["all_collapsed_985"])
            self.assertTrue(div_col["all_collapsed_990"])

            # render_crossover_brief surfaces pairwise err_corr, blend_gain, and AST families
            h_inc = _make_harness(
                Path(tmp) / "h_inc", name="inc", predictor="from sklearn.linear_model import Ridge\n"
            )
            h_orth = _make_harness(
                Path(tmp) / "h_orth", name="g1b", predictor="from sklearn.ensemble import ExtraTreesRegressor\n"
            )
            div_for_brief = {
                "err_corr_vs_incumbent": {h_orth.digest: 0.72},
                "pairwise": [
                    {
                        "a_digest": h_inc.digest, "b_digest": h_orth.digest,
                        "err_corr": 0.72, "score_a": 0.210, "score_b": 0.205,
                        "blend_score": 0.228, "blend_gain": 0.018, "tasks": 2,
                    }
                ],
            }
            brief_md = render_crossover_brief(
                h_inc,
                {"g1b": h_orth},
                [],
                [
                    ArchivePoint(
                        "g1b", h_orth.digest, -0.005, 0.4, {}, {}, "rejected", "seed",
                        abs_score=0.205, effective_delta=-0.005,
                    )
                ],
                diversity=div_for_brief,
                families_by_label={"g1b": frozenset({"random_forest"})},
            )
            self.assertIn("版本对误差相关性与 50/50 互补融合估计", brief_md)
            self.assertIn("0.7200", brief_md)
            self.assertIn("+0.0180", brief_md)
            self.assertIn("random_forest", brief_md)

    def test_gen1_dual_track_and_clean_slate_island_reset_in_run_evolver(self) -> None:
        task = synthetic_task(id="cs_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=9))
        suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(19)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        noise = rng.normal(0.0, 1.0, size=stage.observed.shape)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            ledger_path = home / "ledger.sqlite"
            home.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                h_seed = store(
                    _make_harness(
                        root / "src_seed",
                        name="seed",
                        instructions="Seed baseline instructions.\n",
                        predictor="# SEED_BASELINE_TEMPLATE\nclass Predictor:\n    pass\n",
                        backtest=(
                            "# SEED_BACKTEST\ndef windows(df, spec):\n"
                            "    _ = spec.get('local_fit_end')\n    return []\n"
                        ),
                    )
                )
                h_inc = store(
                    _make_harness(
                        root / "src_inc",
                        name="g1a",
                        instructions="Improved incumbent instructions.\nUse walk_forward/1.\n",
                        predictor=(
                            "from sklearn.linear_model import Ridge\n"
                            "# INCUMBENT_RIDGE\nclass Predictor:\n    pass\n"
                        ),
                        backtest=(
                            "# IMPROVED_BACKTEST\ndef windows(df, spec):\n"
                            "    _ = spec.get('local_fit_end')\n    return []\n"
                        ),
                    )
                )
                h_c1 = store(
                    _make_harness(
                        root / "src_c1",
                        name="g2a",
                        predictor="from sklearn.linear_model import Ridge\n# CLONE_1\nclass Predictor:\n    pass\n",
                    )
                )
                h_c2 = store(
                    _make_harness(
                        root / "src_c2",
                        name="g2b",
                        predictor="from sklearn.linear_model import Ridge\n# CLONE_2\nclass Predictor:\n    pass\n",
                    )
                )

                # 1) Gen 1 from seed -> EVOLVE.md has dual-track paradigm A vs B guidance
                view_g1 = {
                    "id": "evo:test_g1",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_seed.digest,
                    "config": {"use_prior_runs": False, "generations": 4},
                    "rounds": [],
                }
                captured_g1: dict[str, str] = {}

                def fake_agent_g1(**kwargs):
                    w = kwargs["root"] / "work"
                    captured_g1["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                    return _fake_session()

                with (
                    Ledger(ledger_path),
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_g1),
                ):
                    run_evolver(
                        run_id="evo:test_g1", generation=1, incumbent=h_seed, suite=suite, tasks=[task],
                        benches={task.id: bench}, view=view_g1, ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                        episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                        method_research="internal",
                    )
                self.assertIn("范式 A", captured_g1["evolve_md"])
                self.assertIn("范式 B", captured_g1["evolve_md"])

                # 2) Collapsed stagnant round -> Clean-Slate reset of slot b to seed template while keeping
                # improved instructions + improved backtest + saturated-family ban + proposal < PROPOSAL_MIN
                p_inc = root / "p_inc.npz"
                p_c1 = root / "p_c1.npz"
                p_c2 = root / "p_c2.npz"
                d_inc = _save_pred(p_inc, bench, _eval_from_errors(stage, base_err))
                d_c1 = _save_pred(p_c1, bench, _eval_from_errors(stage, 0.99 * base_err + 0.01 * noise))
                d_c2 = _save_pred(p_c2, bench, _eval_from_errors(stage, 0.985 * base_err + 0.015 * noise))

                view_collapsed = {
                    "id": "evo:test_cs",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "config": {"use_prior_runs": False, "generations": 5},
                    "rounds": [
                        {
                            "generation": 1,
                            "incumbent": h_seed.digest,
                            "finished": True,
                            "outcome": "adopted",
                            "notes": [],
                            "episodes": [
                                {
                                    "harness": h_inc.digest, "task": task.id, "status": "finished",
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                }
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_inc.digest, "parent": h_seed.digest,
                                    "status": "adopted",
                                    "decision": {
                                        "adopted": True, "delta": 0.12, "interval": [0.10, 0.14],
                                        "reason": "adopted", "tasks": [{"task": task.id, "delta": 0.12}],
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 2,
                            "incumbent": h_inc.digest,
                            "finished": True,
                            "outcome": "kept",
                            "notes": [],
                            "episodes": [
                                {
                                    "harness": h_inc.digest, "task": task.id, "status": "finished",
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "harness": h_c1.digest, "task": task.id, "status": "finished",
                                    "fast_track": True, "predictions": str(p_c1), "predictions_digest": d_c1,
                                },
                                {
                                    "harness": h_c2.digest, "task": task.id, "status": "finished",
                                    "fast_track": True, "predictions": str(p_c2), "predictions_digest": d_c2,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_c1.digest, "parent": h_inc.digest,
                                    "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": 0.0005, "interval": [-0.002, 0.003],
                                        "reason": "kept", "tasks": [{"task": task.id, "delta": 0.0005}],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_c2.digest, "parent": h_inc.digest,
                                    "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": -0.0003, "interval": [-0.003, 0.002],
                                        "reason": "kept", "tasks": [{"task": task.id, "delta": -0.0003}],
                                    },
                                },
                            ],
                        },
                    ],
                }
                captured_cs: dict[str, object] = {}

                def fake_agent_cs(**kwargs):
                    w = kwargs["root"] / "work"
                    captured_cs["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                    captured_cs["b_pred"] = (w / "candidates" / "b" / "template" / "predictor.py").read_text("utf-8")
                    captured_cs["b_instr"] = (w / "candidates" / "b" / "instructions.md").read_text("utf-8")
                    captured_cs["b_bt"] = (
                        w / "candidates" / "b" / "template" / "ecotk" / "backtest.py"
                    ).read_text("utf-8")
                    captured_cs["b_prop"] = (w / "proposals" / "b.md").read_text("utf-8").strip()
                    return _fake_session()

                with (
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_cs),
                ):
                    run_evolver(
                        run_id="evo:test_cs", generation=3, incumbent=h_inc, suite=suite, tasks=[task],
                        benches={task.id: bench}, view=view_collapsed, ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                        episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                        method_research="internal",
                    )

                self.assertIn("SEED_BASELINE_TEMPLATE", str(captured_cs["b_pred"]))
                self.assertIn("Improved incumbent instructions", str(captured_cs["b_instr"]))
                self.assertIn("IMPROVED_BACKTEST", str(captured_cs["b_bt"]))
                self.assertLess(len(_proposal_body_text(str(captured_cs["b_prop"]))), PROPOSAL_MIN)
                self.assertIn("Clean-Slate", str(captured_cs["evolve_md"]))
                self.assertIn("饱和模型族禁令", str(captured_cs["evolve_md"]))
                self.assertIn("ExtraTreesRegressor", str(captured_cs["evolve_md"]))

                # 3) Non-collapsed stagnant round with unexplored Island 1 leader -> seeds slot b from Island 1!
                h_het = store(
                    _make_harness(
                        root / "src_het",
                        name="g1b",
                        predictor=(
                            "from sklearn.ensemble import ExtraTreesRegressor\n"
                            "# ISLAND1_HETERO\nclass Predictor:\n    pass\n"
                        ),
                    )
                )
                proj = np.sum(noise * base_err, axis=1, keepdims=True) / (
                    np.sum(base_err ** 2, axis=1, keepdims=True) + 1e-12
                )
                orth_noise = noise - proj * base_err
                orth_noise *= np.linalg.norm(base_err, axis=1, keepdims=True) / (
                    np.linalg.norm(orth_noise, axis=1, keepdims=True) + 1e-12
                )
                p_het = root / "p_het.npz"
                d_het = _save_pred(p_het, bench, _eval_from_errors(stage, 0.30 * base_err + 0.98 * orth_noise))
                view_island1 = copy.deepcopy(view_collapsed)
                view_island1["rounds"][0]["episodes"].append(
                    {
                        "harness": h_het.digest, "task": task.id, "status": "finished", "score": 0.195,
                        "fast_track": True, "predictions": str(p_het), "predictions_digest": d_het,
                    }
                )
                view_island1["rounds"][0]["episodes"][0]["score"] = 0.210
                view_island1["rounds"][0]["candidates"].append(
                    {
                        "name": "b", "digest": h_het.digest, "parent": h_seed.digest,
                        "status": "rejected",
                        "decision": {
                            "adopted": False, "delta": 0.105, "interval": [0.09, 0.12], "reason": "not best",
                            "tasks": [{"task": task.id, "candidate": 0.195, "incumbent": 0.090, "delta": 0.105}],
                        },
                    }
                )
                view_island1["rounds"][0]["candidates"][0]["decision"]["tasks"] = [
                    {"task": task.id, "candidate": 0.210, "incumbent": 0.090, "delta": 0.120}
                ]
                captured_i1: dict[str, str] = {}

                def fake_agent_i1(**kwargs):
                    w = kwargs["root"] / "work"
                    captured_i1["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                    captured_i1["b_pred"] = (w / "candidates" / "b" / "template" / "predictor.py").read_text("utf-8")
                    return _fake_session()

                with (
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_i1),
                ):
                    run_evolver(
                        run_id="evo:test_i1", generation=3, incumbent=h_inc, suite=suite, tasks=[task],
                        benches={task.id: bench}, view=view_island1, ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                        episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                        method_research="internal",
                    )
                self.assertIn("ISLAND1_HETERO", captured_i1["b_pred"])
                self.assertIn("Island 1 异构正交岛", captured_i1["evolve_md"])


class P02ScreeningCascadeAndNoveltyGatesTests(unittest.TestCase):
    def test_screen_templates_fast_vs_full_cascade_and_cache_isolation(self) -> None:
        tasks, benches = _two_group_benches()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            (work / "variants" / "v1").mkdir(parents=True)
            h_inc = _make_harness(root / "inc", name="inc", predictor="MODE = 'inc'\n")
            (work / "variants" / "v1" / "predictor.py").write_text("MODE = 'v1'\n", encoding="utf-8")

            calls: list[tuple[str, str, str]] = []

            def fake_judge(bench: Bench, program: Path, stage_name: str, _runtime, **_kwargs):
                src = (program / "predictor.py").read_text(encoding="utf-8")
                mode = "v1" if "'v1'" in src else "inc"
                calls.append((mode, stage_name, bench.task.id))
                stage = _stage_of(bench, stage_name)
                rng = np.random.default_rng(abs(hash((bench.task.id, stage_name))) % (2**32))
                base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
                noise_v = rng.normal(0.0, 1.0, size=stage.observed.shape)
                err = base_err if mode == "inc" else 0.75 * base_err + 0.35 * noise_v
                ev = _eval_from_errors(stage, err, label=mode)
                return _report_from_eval(bench, ev), ev

            tools = EvolverTools(
                root=root, incumbent=h_inc, names=("a", "b"), tag="t",
                smoke=benches[tasks[0].id], others=[benches[t.id] for t in tasks[1:]],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None, generation=2,
            )

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                res_fast = tools.screen_templates(["v1"], scope="fast")
                self.assertEqual(res_fast["scope"], "fast")
                # 1 deterministic representative task per dataset group -> 2/4 tasks
                self.assertEqual(res_fast["tasks"], ["g1_ep1", "g2_ep1"])
                self.assertAlmostEqual(res_fast["left"], SCREEN_TOTAL - 0.5, places=4)
                v1_fast = res_fast["variants"][0]
                self.assertEqual(v1_fast["status"], "ok")
                self.assertIn("err_corr", v1_fast)
                self.assertIn("pre_gain", v1_fast)
                self.assertIn("walk_forward_gain", v1_fast)
                self.assertIn("blend_w", v1_fast)
                self.assertIn("blend_wf_gain", v1_fast)
                self.assertIn("group_gains", v1_fast)
                self.assertEqual(set(v1_fast["group_gains"]), {"group_alpha", "group_beta"})

                # Calling scope="full" MUST judge all 4 tasks (cache must NOT conflate fast and full!)
                res_full = tools.screen_templates(["v1"], scope="full")
                self.assertEqual(res_full["scope"], "full")
                self.assertEqual(len(res_full["tasks"]), 4)
                self.assertAlmostEqual(res_full["left"], SCREEN_TOTAL - 1.5, places=4)

                # Calling scope="fast" AFTER scope="full" hits subset cache -> ZERO extra judge_program calls!
                calls_before = len(calls)
                res_fast_cached = tools.screen_templates(["v1"], scope="fast")
                self.assertEqual(len(calls), calls_before)
                self.assertEqual(res_fast_cached["tasks"], ["g1_ep1", "g2_ep1"])
                self.assertIn("blend_wf_gain", res_fast_cached["variants"][0])

                with self.assertRaises(ToolError):
                    tools.screen_templates(["v1"], scope="invalid")

    def test_dual_track_pre_screen_and_strict_zero_uq_peeking_causal_blend(self) -> None:
        tasks, benches = _two_group_benches()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            h_inc = _make_harness(root / "inc", name="inc", predictor="MODE = 'inc'\n")

            variant_specs = ("v1", "v2", "v3", "v4", "v_orth1", "v_orth2", "v_too_bad")
            for vname in variant_specs:
                (work / "variants" / vname).mkdir(parents=True)
                (work / "variants" / vname / "predictor.py").write_text(f"MODE = '{vname}'\n", encoding="utf-8")

            # Deterministic synthetic error vectors per (task, stage)
            def make_fake_judge(*, flip_uq_orth1: bool = False):
                def fake_judge(bench: Bench, program: Path, stage_name: str, _runtime, **_kwargs):
                    src = (program / "predictor.py").read_text(encoding="utf-8")
                    mode = src.split("'")[1]
                    stage = _stage_of(bench, stage_name)
                    rng = np.random.default_rng(1000 + abs(hash((bench.task.id, stage_name))) % 10000)
                    base_err = rng.normal(0.0, 2.0, size=stage.observed.shape)
                    orth_unit = rng.normal(0.0, 2.0, size=stage.observed.shape)
                    # Make orth_unit strictly orthogonal and equal-RMS to base_err on every cell
                    dot = np.sum(orth_unit * base_err, axis=1, keepdims=True)
                    norm = np.sum(base_err ** 2, axis=1, keepdims=True) + 1e-12
                    orth_unit = orth_unit - (dot / norm) * base_err
                    orth_unit *= np.linalg.norm(base_err, axis=1, keepdims=True) / (
                        np.linalg.norm(orth_unit, axis=1, keepdims=True) + 1e-12
                    )

                    if mode == "inc":
                        err = base_err
                    elif mode == "v1":
                        err = 0.88 * base_err
                    elif mode == "v2":
                        err = 0.90 * base_err
                    elif mode == "v3":
                        err = 0.92 * base_err
                    elif mode == "v4":
                        err = 0.94 * base_err
                    elif mode == "v_orth1":
                        if stage_name == LOCAL_STAGE and flip_uq_orth1:
                            # Adversarially degrade on calibration_uq ONLY (staying >= -0.05 so pre-screen runs)
                            # -> blend_w MUST remain 100% invariant to calibration_uq!
                            err = 1.04 * base_err + 0.12 * orth_unit
                        else:
                            # Norm ≈ 1.05 * ||base|| -> strictly negative solo gain (~ -0.025) yet strong blend gain!
                            err = -0.15 * base_err + 1.04 * orth_unit
                    elif mode == "v_orth2":
                        err = 0.30 * base_err + 1.01 * orth_unit
                    else:  # v_too_bad: very bad solo gain (< -0.05) even though orthogonal
                        err = 1.90 * orth_unit
                    ev = _eval_from_errors(stage, err, label=mode)
                    return _report_from_eval(bench, ev), ev

                return fake_judge

            tools_a = EvolverTools(
                root=root / "run_a", incumbent=h_inc, names=("a", "b"), tag="t",
                smoke=benches[tasks[0].id], others=[benches[t.id] for t in tasks[1:]],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None, generation=2,
            )
            for vname in variant_specs:
                (root / "run_a" / "work" / "variants" / vname).mkdir(parents=True)
                (root / "run_a" / "work" / "variants" / vname / "predictor.py").write_text(
                    f"MODE = '{vname}'\n", encoding="utf-8"
                )

            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_fake_judge(flip_uq_orth1=False)):
                res_a = tools_a.screen_templates(list(variant_specs), scope="full")

            by_name_a = {item["name"]: item for item in res_a["variants"]}
            # Track 1: Top-3 positive gain (v1, v2, v3) get pre_gain; v4 (4th positive) does NOT
            for winner in ("v1", "v2", "v3"):
                self.assertIn("pre_gain", by_name_a[winner])
            self.assertNotIn("pre_gain", by_name_a["v4"])
            # Track 2: v_orth1 and v_orth2 promoted despite negative solo gain (>= -0.05) and low err_corr
            self.assertLess(by_name_a["v_orth1"]["gain"], 0.0)
            self.assertLess(by_name_a["v_orth1"]["err_corr"], 0.5)
            self.assertIn("pre_gain", by_name_a["v_orth1"])
            self.assertIn("blend_w", by_name_a["v_orth1"])
            self.assertGreater(by_name_a["v_orth1"]["blend_wf_gain"], 0.0)
            self.assertIn("pre_gain", by_name_a["v_orth2"])
            # v_too_bad (< -0.05) MUST NOT be promoted
            self.assertLess(by_name_a["v_too_bad"]["gain"], -0.05)
            self.assertNotIn("pre_gain", by_name_a["v_too_bad"])

            # Strict ZERO-uq-peeking check: flipping uq predictions of v_orth1 leaves blend_w 100% invariant!
            tools_b = EvolverTools(
                root=root / "run_b", incumbent=h_inc, names=("a", "b"), tag="t",
                smoke=benches[tasks[0].id], others=[benches[t.id] for t in tasks[1:]],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None, generation=2,
            )
            (root / "run_b" / "work" / "variants" / "v_orth1").mkdir(parents=True)
            (root / "run_b" / "work" / "variants" / "v_orth1" / "predictor.py").write_text(
                "MODE = 'v_orth1'\n", encoding="utf-8"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_fake_judge(flip_uq_orth1=True)):
                res_b = tools_b.screen_templates(["v_orth1"], scope="fast")
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_fake_judge(flip_uq_orth1=False)):
                tools_a2 = EvolverTools(
                    root=root / "run_a2", incumbent=h_inc, names=("a", "b"), tag="t",
                    smoke=benches[tasks[0].id], others=[benches[t.id] for t in tasks[1:]],
                    runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                    deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None, generation=2,
                )
                (root / "run_a2" / "work" / "variants" / "v_orth1").mkdir(parents=True)
                (root / "run_a2" / "work" / "variants" / "v_orth1" / "predictor.py").write_text(
                    "MODE = 'v_orth1'\n", encoding="utf-8"
                )
                res_a_fast = tools_a2.screen_templates(["v_orth1"], scope="fast")

            item_a = res_a_fast["variants"][0]
            item_b = res_b["variants"][0]
            # blend_w and blend_pre_gain are 100% identical despite adversarially flipped uq predictions!
            self.assertEqual(item_a["blend_w"], item_b["blend_w"])
            self.assertEqual(item_a["blend_pre_gain"], item_b["blend_pre_gain"])
            # Meanwhile blend_uq_gain and blend_wf_gain properly reflect the degraded uq reality
            self.assertGreater(item_a["blend_uq_gain"], item_b["blend_uq_gain"])
            self.assertGreater(item_a["blend_wf_gain"], item_b["blend_wf_gain"])

    def test_screen_sort_key_and_group_split(self) -> None:
        items = [
            {"name": "v_unverified", "gain": 0.009},
            {"name": "v_wf", "gain": 0.007, "walk_forward_gain": 0.006},
            {"name": "v_blend", "gain": -0.010, "walk_forward_gain": -0.005, "blend_wf_gain": 0.004},
            {"name": "v_overfit", "gain": 0.015, "walk_forward_gain": -0.003, "blend_wf_gain": -0.002},
            {"name": "v_neg_unverified", "gain": -0.004},
            {"name": "v_failed", "status": "failed"},
        ]
        ordered = [item["name"] for item in sorted(items, key=EvolverTools._screen_sort_key)]
        self.assertEqual(
            ordered,
            ["v_wf", "v_blend", "v_unverified", "v_overfit", "v_neg_unverified", "v_failed"],
        )

        # Group split flag check via _screen_result
        res_split = EvolverTools._screen_result(
            "vs",
            {
                "t1": {"status": "ok", "coverage": 1.0, "score": 0.23, "cells": []},
                "t2": {"status": "ok", "coverage": 1.0, "score": 0.17, "cells": []},
            },
            {"t1": {"score": 0.20}, "t2": {"score": 0.20}},
            task_groups={"t1": "G1", "t2": "G2"},
        )
        self.assertTrue(res_split["group_split"])
        self.assertEqual(res_split["group_gains"], {"G1": 0.03, "G2": -0.03})

    def test_stagnation_behavioral_novelty_hard_gates(self) -> None:
        task = synthetic_task(id="gate_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=31))
        stage = _stage_of(bench, LOCAL_STAGE)
        rng = np.random.default_rng(77)
        base_err = rng.normal(0.0, 2.0, size=stage.observed.shape)
        orth_err = rng.normal(0.0, 2.0, size=stage.observed.shape)
        proj = np.sum(orth_err * base_err, axis=1, keepdims=True) / np.sum(base_err ** 2, axis=1, keepdims=True)
        orth_err -= proj * base_err

        def fake_judge(_bench: Bench, program: Path, _stage: str, _runtime, **_kwargs):
            src = (program / "predictor.py").read_text(encoding="utf-8")
            if "MODE = 'a_clone'" in src:
                err = 0.992 * base_err + 0.02 * orth_err
            elif "MODE = 'b_clone'" in src:
                err = 0.990 * base_err + 0.025 * orth_err  # err_corr > 0.999, small gain < 0.02, score gap < 0.005
            elif "MODE = 'b_orth'" in src:
                err = 0.50 * base_err + 0.70 * orth_err  # low err_corr vs both inc and a
            elif "MODE = 'b_breakthrough'" in src:
                err = 0.65 * base_err  # high err_corr but genuine large amplitude reduction (+>0.10 gain!)
            else:
                err = base_err
            ev = _eval_from_errors(stage, err)
            return _report_from_eval(_bench, ev), ev

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc", predictor="MODE = 'inc'\nclass Predictor:\n    pass\n")
            dead = [
                {
                    "label": "g1a", "delta": -0.002, "reason": "kept", "same_run": True,
                    "lines": {
                        "template/predictor.py:dead_line_1 = 1",
                        "template/predictor.py:dead_line_2 = 2",
                        "template/predictor.py:dead_line_3 = 3",
                    },
                },
                {
                    "label": "prior-g1a", "delta": -0.002, "reason": "kept", "same_run": False,
                    "lines": {
                        "template/predictor.py:prior_line_1 = 1",
                        "template/predictor.py:prior_line_2 = 2",
                        "template/predictor.py:prior_line_3 = 3",
                    },
                },
            ]
            tools = EvolverTools(
                root=root, incumbent=h_inc, names=("a", "b"), tag="t", smoke=bench,
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None,
                generation=3, stagnant_rounds=1, dead_ends=dead, paradigm_switch_slots={"b"},
            )
            for slot in ("a", "b"):
                _make_harness(root / "work" / "candidates" / slot, name=slot)
                (root / "work" / "proposals" / f"{slot}.md").parent.mkdir(parents=True, exist_ok=True)
                (root / "work" / "proposals" / f"{slot}.md").write_text(
                    "# 提案\n\n详细说明本次结构性改动的原因、实验依据、预期收益以及验证风险，超过八十个字符。\n" * 2,
                    encoding="utf-8",
                )

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                # 1) V31 Pillar 2: raw line-overlap dead-end is demoted to soft warning (functional clones are
                #    hard-blocked by _rejected_prediction_twin_problem instead)
                (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "MODE = 'a_clone'\ndead_line_1 = 1\ndead_line_2 = 2\ndead_line_3 = 3\n", encoding="utf-8"
                )
                r_dead = tools.check_candidate("a")
                self.assertTrue(r_dead["ok"], r_dead["problems"])
                self.assertTrue(any("g1a" in w for w in r_dead["warnings"]), r_dead["warnings"])

                # Prior-run dead-end overlap >= 60% also stays WARNING, NOT hard rejected
                (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "MODE = 'a_clone'\nprior_line_1 = 1\nprior_line_2 = 2\nprior_line_3 = 3\n", encoding="utf-8"
                )
                r_prior = tools.check_candidate("a")
                self.assertTrue(r_prior["ok"])
                self.assertTrue(any("prior-g1a" in w for w in r_prior["warnings"]))

                # 2) V31 Pillar 2: paradigm_switch_slots err_corr >= 0.992 emits non-blocking advisory warning
                #    (and substantive non-template instruction co-evolution is never blocked by clonal gate;
                #    cosmetic 1-line comment edits are now structurally blocked by V33 clonal-twin integrity!)
                (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "MODE = 'b_clone'\nunique_b_feature = 42\n", encoding="utf-8"
                )
                (root / "work" / "candidates" / "b" / "instructions.md").write_text(
                    "Use walk_forward/1 multi-window validation.\n"
                    + "".join(
                        f"- Workflow directive {i}: run orthogonal residual check #{i} before submit.\n"
                        for i in range(18)
                    ),
                    encoding="utf-8",
                )
                r_ps = tools.check_candidate("b")
                self.assertTrue(r_ps["ok"], r_ps["problems"])
                self.assertTrue(any("停滞期高相关提醒" in w for w in r_ps["warnings"]), r_ps["warnings"])

                # 3) Clonal sibling rejection (template-only clone b vs a STILL hard-blocked under stagnation!)
                tools.paradigm_switch_slots.clear()
                (root / "work" / "candidates" / "b" / "instructions.md").write_text(
                    "Use walk_forward/1 multi-window validation before submitting.\n", encoding="utf-8"
                )
                r_clone = tools.check_candidate("b")
                self.assertFalse(r_clone["ok"])
                self.assertEqual(r_clone["status"], "duplicate")
                self.assertTrue(any("停滞期预测克隆硬拦截" in p for p in r_clone["problems"]), r_clone["problems"])

                # 4) Orthogonal candidate b passes BOTH paradigm-switch and clonal sibling gates
                tools.paradigm_switch_slots.add("b")
                (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "MODE = 'b_orth'\nnew_orth_model = 1\n", encoding="utf-8"
                )
                r_orth = tools.check_candidate("b")
                self.assertTrue(r_orth["ok"])
                self.assertLess(r_orth["smoke"]["err_corr"], 0.85)

                # 5) Genuine breakthrough (large gain >= 0.02 despite high err_corr) ALSO passes
                (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "MODE = 'b_breakthrough'\ndedamped_model = 1\n", encoding="utf-8"
                )
                r_bt = tools.check_candidate("b")
                self.assertTrue(r_bt["ok"])

                # 6) collect() also enforces clonal sibling rejection even without interactive check_candidate
                tools.paradigm_switch_slots.clear()
                tools._validated.clear()
                (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "MODE = 'b_clone'\nunique_b_feature = 42\n", encoding="utf-8"
                )
                collected = {item["name"]: item for item in tools.collect()}
                self.assertTrue(collected["a"]["ok"])
                self.assertFalse(collected["b"]["ok"])
                self.assertTrue(
                    any("停滞期预测克隆硬拦截" in p for p in collected["b"]["problems"]),
                    collected["b"]["problems"],
                )


class P1DiagnosticsDiscoveryDirectivesAndRoutingTests(unittest.TestCase):
    def test_p1_1_cross_target_detection_and_domain_agnostic_wording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case-insensitive uppercase VPD token suppresses false positive
            t1 = root / "t_upper"
            t1.mkdir()
            (t1 / "predictor.py").write_text(
                "class M:\n"
                "    def _pick_exog(self, df):\n"
                "        VPD_LAG = df['a'] - df['b']\n"
                "        return [c for c in df.columns if c not in self.targets]\n",
                encoding="utf-8",
            )
            self.assertFalse(any("跨目标" in w for w in template_structure_warnings(t1, target_count=3)))

            # AST nested loop over self.targets suppresses false positive without greenhouse keywords
            t2 = root / "t_ast"
            t2.mkdir()
            (t2 / "predictor.py").write_text(
                "class M:\n"
                "    def _pick_exog(self, df):\n"
                "        exog = [c for c in df.columns if c not in self.targets]\n"
                "        for other in self.targets:\n"
                "            if other != self.cur:\n"
                "                exog.append(other)\n"
                "        return exog\n",
                encoding="utf-8",
            )
            self.assertFalse(any("跨目标" in w for w in template_structure_warnings(t2, target_count=3)))

            # Static AST cross-target heuristic retired in favor of data-driven DataAtlas residual coupling.
            warns = template_structure_warnings(t2, target_count=3)
            self.assertEqual(warns, [])

    def test_p1_1_triage_demotes_repeated_static_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inc = _make_harness(
                Path(tmp) / "inc",
                name="inc",
                predictor=(
                    "class Predictor:\n"
                    "    def _pick_exog(self, df):\n"
                    "        for name in df.columns:\n"
                    "            if name in self.targets:\n"
                    "                continue\n"
                    "        return []\n"
                ),
            )
            # 2 consecutive finished rounds with failed cross-target attempts -> static warning demoted
            view_two_fails = {
                "incumbent": inc.digest,
                "rounds": [
                    {
                        "generation": 1, "finished": True, "episodes": [],
                        "candidates": [
                            {
                                "name": "a", "status": "rejected", "decision": {"adopted": False},
                                "patch": "+# add cross_target lag from other_target\n",
                                "proposal": "跨目标滞后特征实验",
                            }
                        ],
                    },
                    {
                        "generation": 2, "finished": True, "episodes": [],
                        "candidates": [
                            {
                                "name": "b", "status": "rejected", "decision": {"adopted": False},
                                "patch": "+cross_t = df[other_target].shift(1)\n",
                                "proposal": "跨目标耦合实验 2",
                            }
                        ],
                    },
                ],
            }
            # Static AST warnings were retired; triage() emits zero spurious static AST sections.
            md_demoted = triage(
                view_two_fails, {}, {inc.digest: "inc"}, harnesses={inc.digest: inc}, target_count=3
            )
            self.assertNotIn("在任版本模板存在计算复杂度或结构衰减瓶颈", md_demoted)
            self.assertNotIn("已降级静态提示", md_demoted)

            view_one_fail = {"incumbent": inc.digest, "rounds": [view_two_fails["rounds"][1]]}
            md_active = triage(
                view_one_fail, {}, {inc.digest: "inc"}, harnesses={inc.digest: inc}, target_count=3
            )
            self.assertNotIn("在任版本模板存在计算复杂度或结构衰减瓶颈", md_active)
            self.assertNotIn("已降级静态提示", md_active)

    def test_p1_1_mechanism_clusters_ast_families_and_sanitized_discovery_hint(self) -> None:
        # Hardcoded keyword regex taxonomy was retired: classify_mechanisms returns empty set
        # rather than firing brittle identifier-based regex matches.
        self.assertEqual(
            classify_mechanisms({"template/predictor.py: fill = np.nanmedian(X_train, axis=0)"}),
            set(),
        )
        self.assertEqual(
            classify_mechanisms({"template/predictor.py: median_profile[h] = np.nanmedian(vals)"}),
            set(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "tpl"
            (tpl / "ecotk").mkdir(parents=True)
            (tpl / "predictor.py").write_text(
                "import numpy as np\n"
                "from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor\n"
                "from sklearn.preprocessing import SplineTransformer\n"
                "def fit(X, y):\n"
                "    return np.linalg.lstsq(X, y, rcond=None)\n",
                encoding="utf-8",
            )
            # ecotk/ should be ignored by AST family extractor
            (tpl / "ecotk" / "helper.py").write_text("from sklearn.neural_network import MLPRegressor\n", "utf-8")
            fams = extract_model_families(tpl)
            self.assertEqual(fams, frozenset({"random_forest", "gbdt", "spline_gam", "linear_ridge"}))
            self.assertNotIn("mlp_neural", fams)

            unused = unused_ml_families(fams, runtime=SimpleNamespace(python_roots=()))
            joined_unused = "\n".join(unused)
            self.assertIn("MLPRegressor", joined_unused)
            self.assertIn("ExponentialSmoothing", joined_unused)
            self.assertNotIn("ExtraTreesRegressor", joined_unused)
            self.assertNotIn("SplineTransformer", joined_unused)

            # _discovery_bottleneck_hint includes AST families + saturated ban + unused libs and strips task IDs
            task = synthetic_task(id="secret_greenhouse_2019_teamA", title="Secret Greenhouse 2019 TeamA")
            hint = _discovery_bottleneck_hint(
                3,
                {"rounds": [{"generation": 2, "finished": True, "outcome": "kept", "candidates": []}]},
                [task],
                used_families={"linear_ridge", "gbdt"},
                saturated_families={"linear_ridge"},
                unused_ml_hints=unused,
            )
            self.assertIn("本轮进化已尝试的模型族", hint)
            self.assertIn("已饱和停滞", hint)
            self.assertIn("尚未探索的异构 ML 模型族", hint)
            self.assertNotIn("secret_greenhouse", hint)

    def test_p1_1_accelerated_discovery_triggers(self) -> None:
        # Short run (generations <= 5): triggers at Gen 3 after 1 stagnant non-discovery round
        short_view_g2 = {
            "config": {"generations": 5},
            "rounds": [
                {
                    "generation": 1, "finished": True, "outcome": "kept",
                    "evolver": {"method_research": {"discovery": {"status": "complete"}}},
                },
            ],
        }
        self.assertFalse(should_discover_methods("autonomous", 2, short_view_g2))  # cooldown after Gen 1 discovery

        short_view_g3 = {
            "config": {"generations": 5},
            "rounds": [
                *short_view_g2["rounds"],
                {"generation": 2, "finished": True, "outcome": "kept", "evolver": {}},
            ],
        }
        self.assertTrue(should_discover_methods("autonomous", 3, short_view_g3))

        # Short run where Gen 2 adopted -> do NOT trigger discovery at Gen 3
        short_view_adopted = {
            "config": {"generations": 5},
            "rounds": [
                *short_view_g2["rounds"],
                {"generation": 2, "finished": True, "outcome": "adopted", "evolver": {}},
            ],
        }
        self.assertFalse(should_discover_methods("autonomous", 3, short_view_adopted))

        # Long run (generations=10) with collapsed=False requires 2 stagnant rounds,
        # while collapsed=True triggers after 1 stagnant non-discovery round
        long_view_1stag = {
            "config": {"generations": 10},
            "rounds": [
                {
                    "generation": 1, "finished": True, "outcome": "adopted",
                    "evolver": {"method_research": {"discovery": {"status": "complete"}}},
                },
                {"generation": 2, "finished": True, "outcome": "kept", "evolver": {}},
            ],
        }
        self.assertFalse(should_discover_methods("autonomous", 3, long_view_1stag, collapsed=False))
        self.assertTrue(should_discover_methods("autonomous", 3, long_view_1stag, collapsed=True))

    def test_p1_2_structural_directives_de_damping_speed_and_atlas_hints(self) -> None:
        atlas = SimpleNamespace(
            residual_stats={
                "uq": {
                    "h_acf1_med": {1: 0.20, 6: 0.58, 24: 0.65},
                    "phase_mse_share": {0: 0.12, 1: 0.48, 2: 0.25, 3: 0.15},
                }
            },
            confirmed_signals=[{"kind": "self_level", "pre_med_r": -0.32, "horizon": 6}],
            audit_findings=["单调累计列 `cum_counter` 存在跨期漂移风险"],
        )
        directives = build_structural_directives(
            [
                "已知未来协变量未生效：联合扰动输出零变化",
                "自定义结构告警：多层残差收缩导致新特征信号被压制",
            ],
            max_local_seconds=28.5,
            atlas=atlas,
        )
        joined = "\n".join(directives)
        self.assertIn("已知未来协变量有效消费算子", joined)
        self.assertIn("运行期黑盒诊断整改与直接残差 OOF 堆叠算子", joined)
        self.assertIn("nnls", joined)
        self.assertIn("推理提速", joined)
        self.assertIn("28.5s", joined)
        self.assertIn("AR(1)", joined)
        self.assertIn("均值回归阻尼", joined)
        self.assertIn("Regime Gating", joined)
        self.assertIn("单调累计列差分/剔除", joined)
        for domain_term in ("VPD", "CO2", "温室"):
            self.assertNotIn(domain_term, joined)

        sched = operator_schedule_section(
            ("a", "b"),
            structural_directives=directives,
            incumbent_families=("linear_ridge",),
            used_families=("linear_ridge",),
            saturated_families=("linear_ridge",),
            unused_ml_hints=["`ExtraTreesRegressor`"],
        )
        self.assertIn("结构化算子指令", sched)
        self.assertIn("饱和模型族黑名单", sched)
        self.assertIn("ExtraTreesRegressor", sched)

    def test_p1_3_health_and_diversity_aware_evolver_model_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m1, m2, m3 = "deepseek-v4-pro", "deepseek-v4-flash", "openai/gpt-5"
            evo = Evolution(
                EvolveConfig(
                    suite="greenhouse.climate@1",
                    evolver_model=m1,
                    evolver_models=(m1, m2, m3),
                    evolver_minutes=20.0,
                ),
                Path(tmp) / "ledger.sqlite",
            )
            # Without view: deterministic rotation
            self.assertEqual([evo._evolver_model_for(g) for g in (1, 2, 3, 4)], [m1, m2, m3, m1])

            # Healthy run where m1 just ran -> picks unused healthy m2 next
            view_healthy = {
                "rounds": [
                    {
                        "generation": 1, "outcome": "kept",
                        "evolver": {
                            "model": m1, "status": "finished", "stalled_seconds": 0.0,
                            "candidates": [{"name": "a", "status": "proposed"}],
                        },
                    }
                ]
            }
            self.assertEqual(evo._evolver_model_for(2, view=view_healthy), m2)

            # Run where m2 timed out empty & stalled while m1 succeeded and m3 is healthy -> routes around m2 to m3!
            view_unhealthy_m2 = {
                "rounds": [
                    {
                        "generation": 1, "outcome": "adopted",
                        "evolver": {
                            "model": m1, "status": "finished", "stalled_seconds": 0.0,
                            "candidates": [{"name": "a", "status": "proposed"}],
                        },
                    },
                    {
                        "generation": 2, "outcome": "kept",
                        "evolver": {
                            "model": m2, "status": "timeout", "stalled_seconds": 500.0,
                            "candidates": [],
                        },
                    },
                ]
            }
            self.assertEqual(evo._evolver_model_for(3, view=view_unhealthy_m2), m3)
            # Even after m3 runs once, healthy m1/m3 still beat broken m2
            view_unhealthy_m2["rounds"].append(
                {
                    "generation": 3, "outcome": "kept",
                    "evolver": {
                        "model": m3, "status": "finished", "stalled_seconds": 0.0,
                        "candidates": [{"name": "a", "status": "proposed"}],
                    },
                }
            )
            self.assertIn(evo._evolver_model_for(4, view=view_unhealthy_m2), (m1, m3))

    def test_p1_3_reasoning_effort_step_down_on_empty_timeout_and_stall(self) -> None:
        self.assertEqual(_step_down_reasoning_effort("max"), "high")
        self.assertEqual(_step_down_reasoning_effort("high"), "low")
        self.assertEqual(_step_down_reasoning_effort("medium"), "low")
        self.assertEqual(_step_down_reasoning_effort("low"), "low")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite"
            inc = _make_harness(root / "inc", name="inc")
            evo = Evolution(
                EvolveConfig(suite="greenhouse.climate@1", evolver_minutes=10.0, evolver_model="deepseek-v4-pro"),
                ledger_path,
            )
            evo._suite = SimpleNamespace(gates=SuiteGates())
            t1 = synthetic_task(id="t1")
            evo._tasks = [t1]
            evo._benches = {"t1": synthetic_bench(t1, frame=synthetic_frame(seed=5))}

            # Seed ledger with a minimal run so _log succeeds
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:retry", "run_started", {"config": {}})

            efforts_seen: list[str] = []
            def _no_wait(_cancel):
                raise AssertionError("should not wait")

            gate = SimpleNamespace(confirm=lambda _msg: True, wait=_no_wait)
            evo._gate = lambda _model: gate

            def fake_run_evolver(**kwargs):
                eff = kwargs["settings"].reasoning_effort
                efforts_seen.append(eff)
                if len(efforts_seen) == 1:
                    return {
                        "session": {
                            "status": "timeout", "seconds": 600.0, "tokens": 1000, "metered_tokens": 1000,
                            "llm_calls": 4, "answered_calls": 4, "failed_calls": 0, "stalled_seconds": 0.0,
                            "final_text": "", "activity": {},
                        },
                        "candidates": [{"name": "a", "status": "unchanged"}],
                    }
                return {
                    "session": {
                        "status": "finished", "seconds": 120.0, "tokens": 500, "metered_tokens": 500,
                        "llm_calls": 3, "answered_calls": 3, "failed_calls": 0, "stalled_seconds": 0.0,
                        "final_text": "ok", "activity": {},
                    },
                    "candidates": [{"name": "a", "status": "proposed", "harness": inc}],
                }

            with patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver):
                outcome = evo._run_evolver_session(
                    "evo:retry", 2, inc, {"rounds": []}, SimpleNamespace(expert_text="", until=None),
                    settings=EvolverSettings(model="deepseek-v4-pro", reasoning_effort="high", minutes=10.0),
                )

            self.assertEqual(efforts_seen, ["high", "low"])
            self.assertEqual(outcome["session"].get("reasoning_effort"), "low")
            with Ledger(ledger_path) as ledger:
                events = [row.body for row in ledger.events("evo:retry") if row.kind == "evolver_finished"]
            self.assertEqual(len(events), 1)
            self.assertTrue(events[0].get("rerun"))
            self.assertIn("high->low", events[0].get("timeout_retry", ""))

            # Also test crippled (high stalled_seconds) stepping down reasoning_effort on retry
            efforts_stall: list[str] = []
            gate_ok = SimpleNamespace(confirm=lambda _msg: False, wait=lambda _c: None, limit=60.0)
            evo._gate = lambda _model: gate_ok

            def fake_run_evolver_stall(**kwargs):
                efforts_stall.append(kwargs["settings"].reasoning_effort)
                if len(efforts_stall) == 1:
                    return {
                        "session": {
                            "status": "finished", "seconds": 600.0, "tokens": 500, "metered_tokens": 500,
                            "llm_calls": 5, "answered_calls": 2, "failed_calls": 3, "stalled_seconds": 450.0,
                            "final_text": "", "activity": {},
                        },
                        "candidates": [{"name": "a", "status": "unchanged"}],
                    }
                return {
                    "session": {
                        "status": "finished", "seconds": 90.0, "tokens": 400, "metered_tokens": 400,
                        "llm_calls": 3, "answered_calls": 3, "failed_calls": 0, "stalled_seconds": 0.0,
                        "final_text": "ok", "activity": {},
                    },
                    "candidates": [{"name": "a", "status": "proposed", "harness": inc}],
                }

            with patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver_stall):
                out_stall = evo._run_evolver_session(
                    "evo:retry", 3, inc, {"rounds": []}, SimpleNamespace(expert_text="", until=None),
                    settings=EvolverSettings(model="deepseek-v4-pro", reasoning_effort="max", minutes=10.0),
                )
            self.assertEqual(efforts_stall, ["max", "high"])
            self.assertEqual(out_stall["session"].get("reasoning_effort"), "high")

    def test_p1_3_seed_instructions_early_cadence_guardrail(self) -> None:
        seed_root = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "harness" / "seed"
        instr = (seed_root / "instructions.md").read_text(encoding="utf-8")
        self.assertIn("15%", instr)
        self.assertIn("keep_start", instr)
        self.assertIn("evaluate_local", instr)
        self.assertEqual(instruction_warnings(seed_root, local_selection=WALK_FORWARD_SELECTION), [])
        # Ensure seed predictor still loads cleanly without syntax errors
        seed_harness = Harness.load(seed_root)
        self.assertTrue((seed_harness.root / "template" / "predictor.py").is_file())


class ReviewRegressionTests(unittest.TestCase):
    def test_version_diversity_excludes_seed_and_ancestor_incumbents_from_collapse_flags(self) -> None:
        task = synthetic_task(id="seed_exc_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=61))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(101)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        orth_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        proj = np.sum(orth_err * base_err, axis=1, keepdims=True) / (
            np.sum(base_err ** 2, axis=1, keepdims=True) + 1e-12
        )
        orth_err -= proj * base_err

        with tempfile.TemporaryDirectory() as tmp:
            p_seed = Path(tmp) / "seed.npz"
            p_inc = Path(tmp) / "inc.npz"
            p_c1 = Path(tmp) / "c1.npz"
            p_c2 = Path(tmp) / "c2.npz"
            # Seed has LOW correlation with trained incumbent (as in every real Round-0 baseline!)
            d_seed = _save_pred(p_seed, bench, _eval_from_errors(stage, 0.2 * base_err + 1.5 * orth_err))
            d_inc = _save_pred(p_inc, bench, _eval_from_errors(stage, base_err))
            d_c1 = _save_pred(p_c1, bench, _eval_from_errors(stage, 0.992 * base_err + 0.015 * orth_err))
            d_c2 = _save_pred(p_c2, bench, _eval_from_errors(stage, 0.988 * base_err + 0.018 * orth_err))

            view = {
                "seed": {"digest": "dig_seed"},
                "incumbent": "dig_inc",
                "rounds": [
                    {
                        "generation": 0, "incumbent": "dig_seed", "finished": True,
                        "episodes": [
                            {
                                "episode": "ep0", "harness": "dig_seed", "role": "incumbent",
                                "task": task.id, "status": "finished",
                                "predictions": str(p_seed), "predictions_digest": d_seed,
                            }
                        ],
                        "candidates": [],
                    },
                    {
                        "generation": 1, "incumbent": "dig_seed", "finished": True,
                        "episodes": [
                            {
                                "episode": "ep1_seed", "harness": "dig_seed", "role": "incumbent",
                                "task": task.id, "status": "finished",
                                "predictions": str(p_seed), "predictions_digest": d_seed,
                            },
                            {
                                "episode": "ep1_inc", "harness": "dig_inc", "role": "candidate",
                                "task": task.id, "status": "finished",
                                "predictions": str(p_inc), "predictions_digest": d_inc,
                            },
                        ],
                        "candidates": [{"name": "a", "digest": "dig_inc", "status": "adopted"}],
                    },
                    {
                        "generation": 2, "incumbent": "dig_inc", "finished": True,
                        "episodes": [
                            {
                                "episode": "ep2_inc", "harness": "dig_inc", "role": "incumbent",
                                "task": task.id, "status": "finished", "fast_track": True,
                                "predictions": str(p_inc), "predictions_digest": d_inc,
                            },
                            {
                                "episode": "ep2_c1", "harness": "dig_c1", "role": "candidate",
                                "task": task.id, "status": "finished", "fast_track": True,
                                "predictions": str(p_c1), "predictions_digest": d_c1,
                            },
                            {
                                "episode": "ep2_c2", "harness": "dig_c2", "role": "candidate",
                                "task": task.id, "status": "finished", "fast_track": True,
                                "predictions": str(p_c2), "predictions_digest": d_c2,
                            },
                        ],
                        "candidates": [
                            {"name": "a", "digest": "dig_c1", "status": "not_adopted"},
                            {"name": "b", "digest": "dig_c2", "status": "not_adopted"},
                        ],
                    },
                    # Unfinished round must be ignored
                    {
                        "generation": 3, "incumbent": "dig_inc", "finished": False,
                        "episodes": [
                            {
                                "episode": "ep3_c1", "harness": "dig_c1", "role": "candidate",
                                "task": task.id, "status": "finished",
                                "predictions": str(p_seed), "predictions_digest": d_seed,
                            }
                        ],
                        "candidates": [],
                    },
                ],
            }
            div = version_diversity(view, lambda _t: bench, incumbent="dig_inc")
            self.assertEqual(div["compared_count"], 2)
            self.assertGreater(div["min_err_corr"], 0.99)
            self.assertTrue(div["all_collapsed_985"])
            self.assertTrue(div["all_collapsed_990"])
            # Seed must NOT appear in pairwise crossover candidates
            for row in div["pairwise"]:
                self.assertNotIn("dig_seed", (row["a_digest"], row["b_digest"]))

            # render_crossover_brief must NEVER pick "seed" as a complementary partner
            h_inc = _make_harness(Path(tmp) / "hi", name="inc", predictor="X = 1\n")
            h_seed = _make_harness(Path(tmp) / "hs", name="seed", predictor="X = 0\n")
            brief_seed = render_crossover_brief(
                h_inc,
                {"seed": h_seed},
                [],
                [],
                diversity={
                    "err_corr_vs_incumbent": {h_seed.digest: 0.70},
                    "pairwise": [
                        {
                            "a_digest": h_inc.digest, "b_digest": h_seed.digest,
                            "err_corr": 0.70, "score_a": 0.22, "score_b": 0.0,
                            "blend_score": 0.16, "blend_gain": -0.06, "tasks": 1,
                        }
                    ],
                },
            )
            self.assertEqual(brief_seed, "")

    def test_extract_absolute_scores_no_double_count_multi_hop_and_clade_incremental_gain(self) -> None:
        # 1) Fast-track episode with BOTH horizons and multi-target cells + unfinished round + 5-hop delta propagation
        view = {
            "incumbent": "d5",
            "rounds": [
                {
                    "generation": 0, "incumbent": "d0", "finished": True,
                    "episodes": [
                        {
                            "episode": "e0", "harness": "d0", "task": "t1", "status": "finished",
                            "score": 0.10, "horizons": {"1": 0.10},
                            # Extreme raw skills on 3 targets must NOT pollute horizons when horizons is present!
                            "cells": [
                                {"cell": "a@1", "skill": -10.0},
                                {"cell": "b@1", "skill": -10.0},
                                {"cell": "c@1", "skill": -10.0},
                            ],
                        },
                        {
                            "episode": "e0b", "harness": "d0", "task": "t2", "status": "finished",
                            "score": 0.20, "horizons": {"1": 0.20},
                            "cells": [{"cell": "a@1", "skill": 0.20}],
                        },
                    ],
                    "candidates": [],
                },
                *[
                    {
                        "generation": g, "incumbent": f"d{g - 1}", "finished": True,
                        "episodes": [],
                        "candidates": [
                            {
                                "name": "a", "digest": f"d{g}", "parent": f"d{g - 1}", "status": "adopted",
                                "decision": {
                                    "adopted": True, "delta": 0.01,
                                    "tasks": [
                                        {
                                            "task": "t1",
                                            "candidate": 0.10 + 0.01 * g,
                                            "incumbent": 0.10 + 0.01 * (g - 1),
                                        },
                                        {
                                            "task": "t2",
                                            "candidate": 0.20 + 0.01 * g,
                                            "incumbent": 0.20 + 0.01 * (g - 1),
                                        },
                                    ],
                                    "horizons": {"1": 0.01},
                                },
                            }
                        ],
                    }
                    for g in range(1, 6)
                ],
                {
                    "generation": 6, "incumbent": "d5", "finished": False,
                    "episodes": [
                        {"episode": "e_unfin", "harness": "d5", "task": "t1", "status": "finished", "score": -9.9}
                    ],
                    "candidates": [],
                },
            ],
        }
        abs_s = extract_absolute_scores(view)
        self.assertAlmostEqual(abs_s["d0"]["horizons"][1], 0.15, places=6)
        self.assertAlmostEqual(abs_s["d5"]["horizons"][1], 0.20, places=6)
        self.assertAlmostEqual(abs_s["d5"]["tasks"]["t1"], 0.15, places=6)

        # 2) clade_progress: relay child with +0.119 vs seed (only +0.0002 over g1b!) + dedup relay vs final
        clade_view = {
            "incumbent": "g1a",
            "rounds": [
                {
                    "generation": 1, "incumbent": "seed", "finished": True,
                    "episodes": [],
                    "relay_stages": [
                        {
                            "stage": 1,
                            "candidates": [{"name": "r1b", "digest": "g1b", "parent": "seed"}],
                            "ranking": [{"name": "r1b", "mean_delta": 0.1188}],
                        },
                        {
                            "stage": 2,
                            "candidates": [
                                {"name": "r2a", "digest": "child1", "parent": "seed", "base": {"digest": "g1b"}}
                            ],
                            "ranking": [{"name": "r2a", "mean_delta": 0.1190}],
                        },
                    ],
                    "candidates": [
                        {
                            "name": "a", "digest": "g1a", "parent": "seed", "status": "adopted",
                            "decision": {
                                "adopted": True, "delta": 0.120,
                                "tasks": [{"task": "t1", "candidate": 0.220, "incumbent": 0.100}],
                            },
                        },
                        {
                            "name": "b", "digest": "g1b", "parent": "seed", "status": "not_adopted",
                            "decision": {
                                "adopted": False, "delta": 0.1188,
                                "tasks": [{"task": "t1", "candidate": 0.2188, "incumbent": 0.100}],
                            },
                        },
                        {
                            # Same child1 promoted to final -> must be deduplicated against relay stage 2
                            "name": "c", "digest": "child1", "parent": "seed", "base": {"digest": "g1b"},
                            "status": "not_adopted",
                            "decision": {
                                "adopted": False, "delta": 0.1190,
                                "tasks": [{"task": "t1", "candidate": 0.2190, "incumbent": 0.100}],
                            },
                        },
                    ],
                },
                {
                    "generation": 2, "incumbent": "g1a", "finished": True,
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a", "digest": "child2", "parent": "g1a", "base": {"digest": "g1b"},
                            "status": "not_adopted",
                            "decision": {
                                "adopted": False, "delta": -0.0009,
                                "tasks": [{"task": "t1", "candidate": 0.2191, "incumbent": 0.220}],
                            },
                        }
                    ],
                },
            ],
        }
        stats = clade_progress(clade_view)
        self.assertEqual(stats["g1b"]["children"], 2)
        self.assertLess(stats["g1b"]["max_gain"], 0.001)
        self.assertTrue(stats["g1b"]["stagnant"])

    def test_island1_rejects_strict_subset_and_collapsed_dead_imports(self) -> None:
        pts = [
            ArchivePoint(
                "subset_clone", "d_sub", 0.0, 0.5, {}, {}, "not_adopted", "inc",
                abs_score=0.22, effective_delta=0.0,
                families=frozenset({"linear_ridge"}), err_corr=0.996,
            ),
            ArchivePoint(
                "dead_import_clone", "d_dead", -0.001, 0.5, {}, {}, "not_adopted", "inc",
                abs_score=0.219, effective_delta=-0.001,
                families=frozenset({"linear_ridge", "mlp_neural"}), err_corr=0.997,
            ),
        ]
        islands = build_island_table(
            pts,
            incumbent_digest="inc",
            incumbent_families=("linear_ridge", "gbdt"),
        )
        self.assertIsNone(islands["island_1"]["leader"])
        self.assertEqual(islands["island_1"]["members"], [])

    def test_archive_versions_reserves_seed_slot_beyond_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                h_seed = store(_make_harness(root / "seed", name="seed", predictor="X = 0\n"))
                h_inc = store(_make_harness(root / "inc", name="inc", predictor="X = 999\n"))
                cands = []
                for idx in range(ARCHIVE_LIMIT + 3):
                    hc = store(_make_harness(root / f"c{idx}", name=f"c{idx}", predictor=f"X = {idx + 1}\n"))
                    cands.append({
                        "name": f"c{idx}", "digest": hc.digest, "parent": h_inc.digest,
                        "decision": {"adopted": False, "delta": 0.001, "tasks": []},
                    })
                view = {
                    "run_id": "evo:cap",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "rounds": [{"generation": 1, "incumbent": h_inc.digest, "finished": True, "candidates": cands}],
                }
                arch = archive_versions(view, h_inc)
                self.assertEqual(len(arch), ARCHIVE_LIMIT)
                self.assertIn("seed", arch)

    def test_shared_evals_lru_touch_partial_evals_clean_slate_noop_and_rollback_clonal_gate(self) -> None:
        tasks, benches = _two_group_benches()
        t_pair = [tasks[0], tasks[2]]
        b_pair = [benches[t.id] for t in t_pair]
        stages = {b.task.id: _stage_of(b, LOCAL_STAGE) for b in b_pair}
        rng = np.random.default_rng(55)
        base_errs = {tid: rng.normal(0.0, 2.0, size=stg.observed.shape) for tid, stg in stages.items()}
        orth_errs = {}
        for tid, be in base_errs.items():
            oe = rng.normal(0.0, 2.0, size=be.shape)
            oe -= (np.sum(oe * be, axis=1, keepdims=True) / (np.sum(be ** 2, axis=1, keepdims=True) + 1e-12)) * be
            orth_errs[tid] = oe

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = _make_harness(root / "seed", name="seed", predictor="MODE = 'seed'\n")
            h_inc = _make_harness(
                root / "inc", name="inc",
                instructions="Improved incumbent instructions walk_forward/1.\n",
                predictor="MODE = 'inc'\n",
            )
            shared_evals: dict = {}
            tools = EvolverTools(
                root=root / "ws", incumbent=h_inc, names=("a", "b"), tag="t",
                smoke=b_pair[0], others=[b_pair[1]],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None,
                generation=3, stagnant_rounds=1, archived={"seed": h_seed},
                known={h_seed.digest: "起点版本"},
                shared_evals=shared_evals, clean_slate_slots={"b"},
            )
            # 1) LRU touch keeps incumbent alive in shared_evals under MAX_SHARED_EVALS churn
            inc_dig = tools._incumbent_template_digest()
            assert inc_dig is not None
            inc_key = smoke_cache_key(LOCAL_STAGE, inc_dig, tuple(b.digest for b in b_pair), tools.limits)
            inc_ev_map = {b.task.id: _eval_from_errors(stages[b.task.id], base_errs[b.task.id]) for b in b_pair}
            shared_evals[inc_key] = inc_ev_map
            for i in range(MAX_SHARED_EVALS - 1):
                shared_evals[("dummy", i)] = {}
            # Touch inc_key via _get_cached_evals -> moves inc_key to MRU end!
            self.assertIsNotNone(tools._get_cached_evals(LOCAL_STAGE, inc_dig, b_pair))
            self.assertEqual(next(reversed(shared_evals)), inc_key)

            # 2) Clean-Slate slot with no-op comment edit on seed template MUST be blocked
            for slot in ("a", "b"):
                _make_harness(
                    root / "ws" / "work" / "candidates" / slot, name=slot,
                    instructions="Improved incumbent instructions walk_forward/1.\n",
                    predictor="MODE = 'seed'\n# comment only\n" if slot == "b" else "MODE = 'a_v1'\n",
                )
                (root / "ws" / "work" / "proposals" / f"{slot}.md").parent.mkdir(parents=True, exist_ok=True)
                (root / "ws" / "work" / "proposals" / f"{slot}.md").write_text("提案说明 " * 30, encoding="utf-8")
            tools.bases["b"] = "seed"
            tools._base_scopes["b"] = "template"

            def fake_judge(bench: Bench, program: Path, stage_name: str, _runtime, **_kwargs):
                src = (program / "predictor.py").read_text(encoding="utf-8")
                tid = bench.task.id
                stg = _stage_of(bench, stage_name)
                if stage_name == LOCAL_STAGE:
                    be, oe = base_errs[tid], orth_errs[tid]
                else:
                    r_pre = np.random.default_rng(700 + abs(hash((tid, stage_name))) % 1000)
                    be = r_pre.normal(0.0, 2.0, size=stg.observed.shape)
                    oe = r_pre.normal(0.0, 2.0, size=stg.observed.shape)
                if "MODE = 'seed'" in src:
                    ev = _eval_from_errors(stg, 0.3 * be + 1.2 * oe)
                    return _report_from_eval(bench, ev), ev
                if "MODE = 'partial_clone'" in src:
                    if tid == b_pair[1].task.id:
                        return {"status": "timeout", "coverage": 0.0, "score": None, "errors": ["timeout"],
                                "stderr": "", "cells": [], "fit_seconds": 0.0, "seconds": 10.0}, None
                    ev = _eval_from_errors(stg, 0.992 * be + 0.015 * oe)
                    return _report_from_eval(bench, ev), ev
                if "MODE = 'a_v1'" in src:
                    ev = _eval_from_errors(stg, 0.992 * be + 0.02 * oe)
                    return _report_from_eval(bench, ev), ev
                if "MODE = 'b_clone_a'" in src:
                    ev = _eval_from_errors(stg, 0.990 * be + 0.022 * oe)
                    return _report_from_eval(bench, ev), ev
                if "MODE = 'nan_pre'" in src:
                    ev = _eval_from_errors(stg, 0.5 * be + 0.7 * oe)
                    if stage_name == PRE_LOCAL_STAGE:
                        ev.predicted[:, :5] = np.nan  # incomplete coverage on pre!
                    return _report_from_eval(bench, ev), ev
                ev = _eval_from_errors(stg, be)
                return _report_from_eval(bench, ev), ev

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                r_noop = tools.check_candidate("b")
                self.assertFalse(r_noop["ok"])
                self.assertTrue(any("Clean-Slate" in p for p in r_noop["problems"]))

                # 3) Partial non-main timeout STILL fails closed on secondary-task timeout AND computes err_corr
                #    to emit the V31 non-blocking stagnation high-corr advisory warning!
                (root / "ws" / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "MODE = 'partial_clone'\n", encoding="utf-8"
                )
                r_part = tools.check_candidate("b")
                self.assertFalse(r_part["ok"])
                self.assertTrue(any("停滞期高相关提醒" in w for w in r_part["warnings"]), r_part["warnings"])

                # 4) Snapshot rollback on slot a still enforces clonal sibling gate against slot b in collect()
                tools.clean_slate_slots.clear()
                tools.paradigm_switch_slots.clear()
                tools.bases.pop("b", None)
                tools._base_scopes.pop("b", None)
                self.assertTrue(tools.check_candidate("a")["ok"])
                # Break slot a's workspace and mark it failed so slot b passes interactive check
                (root / "ws" / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "def broken(:\n", encoding="utf-8"
                )
                self.assertFalse(tools.check_candidate("a")["ok"])
                (root / "ws" / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "MODE = 'b_clone_a'\n", encoding="utf-8"
                )
                self.assertTrue(tools.check_candidate("b")["ok"])
                # Now collect() restores a from validated snapshot and MUST reject b as clonal sibling!
                collected = {item["name"]: item for item in tools.collect()}
                self.assertTrue(collected["a"]["ok"])
                self.assertTrue(collected["a"].get("restored_snapshot"))
                self.assertFalse(collected["b"]["ok"])
                self.assertTrue(
                    any("停滞期预测克隆硬拦截" in p for p in collected["b"]["problems"]),
                    collected["b"]["problems"],
                )

                # 5) Partial-coverage NaN pre predictions must NOT produce blend_w in _attach_pre_screen
                tools.closing.clear()
                (root / "ws" / "work" / "variants" / "nan_v").mkdir(parents=True)
                (root / "ws" / "work" / "variants" / "nan_v" / "predictor.py").write_text(
                    "MODE = 'nan_pre'\n", encoding="utf-8"
                )
                res_nan = tools.screen_templates(["nan_v"], scope="fast")
                self.assertNotIn("blend_w", res_nan["variants"][0])

    def test_triage_ignores_context_lines_and_harness_toml_and_ast_detects_eq_continue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) AST detects `for u, uv in other.items(): if u == t: continue` inside `for t in self.targets:`
            t_eq = root / "t_eq"
            t_eq.mkdir()
            (t_eq / "predictor.py").write_text(
                "class Predictor:\n"
                "    def _pick_exog(self, df):\n"
                "        return [c for c in df.columns if c not in self.targets]\n"
                "    def _build(self, df):\n"
                "        other = {t: df[t] for t in self.targets}\n"
                "        for t in self.targets:\n"
                "            for u, uv in other.items():\n"
                "                if u == t:\n"
                "                    continue\n",
                encoding="utf-8",
            )
            self.assertFalse(any("跨目标" in w for w in template_structure_warnings(t_eq, target_count=3)))

            # 2) Unchanged context lines & removed harness.toml lines MUST NOT falsely demote O(T²) or attenuation
            inc = _make_harness(
                root / "inc",
                name="inc",
                predictor=(
                    "PROFILE_SHRINK = 0.15\n"
                    "W_DIRECT = 0.20\n"
                    "class Predictor:\n"
                    "    def _pick_exog(self, df):\n"
                    "        return [c for c in df.columns if c not in self.targets]\n"
                ),
            )
            view_ctx_only = {
                "incumbent": inc.digest,
                "rounds": [
                    {
                        "generation": g, "finished": True, "episodes": [],
                        "candidates": [
                            {
                                "name": "a", "status": "not_adopted", "decision": {"adopted": False},
                                "summary": "新增周相位特征",
                                "changes": [
                                    {
                                        "path": "harness.toml",
                                        "patch": (
                                            '-summary = "旧版含尾部切片与残差收缩"\n'
                                            '+summary = "新增周相位特征"\n'
                                        ),
                                    },
                                    {
                                        "path": "template/predictor.py",
                                        "patch": " PROFILE_SHRINK = 0.15\n-old_line = 1\n+weekly_feat = 2\n",
                                    },
                                ],
                            }
                        ],
                    }
                    for g in (1, 2)
                ],
            }
            md = triage(view_ctx_only, {}, {inc.digest: "inc"}, harnesses={inc.digest: inc}, target_count=3)
            self.assertNotIn("已降级静态提示", md)
            self.assertNotIn("结构衰减提醒", md)

    def test_evolver_model_routing_deduplicates_json_deserialized_relay_view(self) -> None:
        m1, m2 = "deepseek-v4-pro", "deepseek-v4-flash"
        with tempfile.TemporaryDirectory() as tmp:
            evo = Evolution(
                EvolveConfig(suite="greenhouse.climate@1", evolver_model=m1, evolver_models=(m1, m2)),
                Path(tmp) / "ledger.sqlite",
            )
            # Simulate JSON-deserialized view where stage["evolver"] and round_["evolver"] are distinct dicts!
            ev_fail_stage = {"model": m1, "status": "timeout", "stalled_seconds": 0.0, "candidates": []}
            ev_fail_copy = dict(ev_fail_stage)
            view = {
                "rounds": [
                    {
                        "generation": 1, "finished": True, "outcome": "kept",
                        "relay_stages": [{"stage": 1, "evolver": ev_fail_stage}],
                        "evolver": ev_fail_copy,
                    }
                ]
            }
            self.assertEqual(evo._evolver_model_for(2, view=view), m2)

    def test_recent_collapse_overrides_stale_weak_gen1_outlier_for_clean_slate_and_discovery(self) -> None:
        task = synthetic_task(id="rc_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=61))
        suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(62)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        noise = rng.normal(0.0, 1.0, size=stage.observed.shape)
        proj = np.sum(noise * base_err, axis=1, keepdims=True) / (
            np.sum(base_err ** 2, axis=1, keepdims=True) + 1e-12
        )
        orth = noise - proj * base_err
        orth *= np.linalg.norm(base_err, axis=1, keepdims=True) / (
            np.linalg.norm(orth, axis=1, keepdims=True) + 1e-12
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            ledger_path = home / "ledger.sqlite"
            home.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                h_seed = store(
                    _make_harness(
                        root / "src_seed",
                        name="seed",
                        instructions="Seed baseline instructions.\n",
                        predictor="# SEED_BASELINE_TEMPLATE\nclass Predictor:\n    pass\n",
                        backtest=(
                            "# SEED_BACKTEST\ndef windows(df, spec):\n"
                            "    _ = spec.get('local_fit_end')\n    return []\n"
                        ),
                    )
                )
                h_inc = store(
                    _make_harness(
                        root / "src_inc",
                        name="g1a",
                        instructions="Improved incumbent instructions.\nUse walk_forward/1.\n",
                        predictor="from sklearn.linear_model import Ridge\n# INCUMBENT_RIDGE\n",
                        backtest=(
                            "# IMPROVED_BACKTEST\ndef windows(df, spec):\n"
                            "    _ = spec.get('local_fit_end')\n    return []\n"
                        ),
                    )
                )
                h_weak = store(
                    _make_harness(
                        root / "src_weak",
                        name="g1b",
                        predictor="from sklearn.ensemble import ExtraTreesRegressor\n# WEAK_OUTLIER\n",
                    )
                )
                h_c1 = store(
                    _make_harness(
                        root / "src_c1", name="g2a", predictor="from sklearn.linear_model import Ridge\n# C1\n"
                    )
                )
                h_c2 = store(
                    _make_harness(
                        root / "src_c2", name="g2b", predictor="from sklearn.linear_model import Ridge\n# C2\n"
                    )
                )
                h_c3 = store(
                    _make_harness(
                        root / "src_c3", name="g3a", predictor="from sklearn.linear_model import Ridge\n# C3\n"
                    )
                )
                h_c4 = store(
                    _make_harness(
                        root / "src_c4", name="g3b", predictor="from sklearn.linear_model import Ridge\n# C4\n"
                    )
                )

                # Construct predictions:
                # - h_weak has err_corr ≈ 0.85 vs h_inc (disqualified from Island 1 by delta = -0.10 < -0.03)
                # - h_c1..h_c4 all collapse onto h_inc with err_corr > 0.992
                p_inc = root / "p_inc.npz"
                p_weak = root / "p_weak.npz"
                p_c1 = root / "p_c1.npz"
                p_c2 = root / "p_c2.npz"
                p_c3 = root / "p_c3.npz"
                p_c4 = root / "p_c4.npz"
                d_inc = _save_pred(p_inc, bench, _eval_from_errors(stage, base_err))
                d_weak = _save_pred(p_weak, bench, _eval_from_errors(stage, 0.85 * base_err + 0.53 * orth))
                d_c1 = _save_pred(p_c1, bench, _eval_from_errors(stage, 0.995 * base_err + 0.08 * orth))
                d_c2 = _save_pred(p_c2, bench, _eval_from_errors(stage, 0.994 * base_err + 0.09 * orth))
                d_c3 = _save_pred(p_c3, bench, _eval_from_errors(stage, 0.996 * base_err + 0.07 * orth))
                d_c4 = _save_pred(p_c4, bench, _eval_from_errors(stage, 0.995 * base_err + 0.08 * orth))

                view = {
                    "id": "evo:test_rc",
                    "run_id": "evo:test_rc",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    # Long run (10 gens) -> Gen 3 discovery after 1 stagnant round ONLY fires if collapsed=True!
                    "config": {"use_prior_runs": False, "generations": 10},
                    "rounds": [
                        {
                            "generation": 1,
                            "incumbent": h_seed.digest,
                            "incumbent_after": h_inc.digest,
                            "finished": True,
                            "outcome": "adopted",
                            "notes": [],
                            "evolver": {"method_research": {"discovery": {"status": "complete"}}},
                            "episodes": [
                                {
                                    "episode": "e1_inc", "harness": h_inc.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.220,
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "episode": "e1_weak", "harness": h_weak.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.120,
                                    "fast_track": True, "predictions": str(p_weak), "predictions_digest": d_weak,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_inc.digest, "parent": h_seed.digest,
                                    "status": "adopted",
                                    "decision": {
                                        "adopted": True, "delta": 0.120, "interval": [0.10, 0.14], "reason": "adopted",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.220, "incumbent": 0.100, "delta": 0.120}
                                        ],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_weak.digest, "parent": h_seed.digest,
                                    "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": 0.020, "interval": [0.0, 0.04], "reason": "not best",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.120, "incumbent": 0.100, "delta": 0.020}
                                        ],
                                    },
                                },
                            ],
                        },
                        {
                            "generation": 2,
                            "incumbent": h_inc.digest,
                            "finished": True,
                            "outcome": "kept",
                            "notes": [],
                            "evolver": {},
                            "episodes": [
                                {
                                    "episode": "e2_inc", "harness": h_inc.digest, "role": "incumbent",
                                    "task": task.id, "status": "finished", "score": 0.220,
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "episode": "e2_c1", "harness": h_c1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.2204,
                                    "fast_track": True, "predictions": str(p_c1), "predictions_digest": d_c1,
                                },
                                {
                                    "episode": "e2_c2", "harness": h_c2.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.2198,
                                    "fast_track": True, "predictions": str(p_c2), "predictions_digest": d_c2,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_c1.digest, "parent": h_inc.digest,
                                    "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": 0.0004, "interval": [-0.002, 0.003],
                                        "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.2204, "incumbent": 0.220, "delta": 0.0004}
                                        ],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_c2.digest, "parent": h_inc.digest,
                                    "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": -0.0002, "interval": [-0.003, 0.002],
                                        "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.2198, "incumbent": 0.220, "delta": -0.0002}
                                        ],
                                    },
                                },
                            ],
                        },
                    ],
                }

                # 1) Direct version_diversity check: weak Gen 1 outlier masks all_collapsed, NOT recent_collapsed
                div2 = version_diversity(view, lambda _t: bench, incumbent=h_inc.digest)
                self.assertEqual(div2["compared_count"], 3)
                self.assertLess(div2["min_err_corr"], 0.90)
                self.assertFalse(div2["all_collapsed_985"])
                self.assertFalse(div2["all_collapsed_990"])
                self.assertEqual(div2["recent_compared_count"], 2)
                self.assertGreater(div2["recent_min_err_corr"], 0.99)
                self.assertTrue(div2["recent_collapsed_985"])
                self.assertTrue(div2["recent_collapsed_990"])

                # 2) Single-candidate Gen 2 against h_inc must NOT cross incumbent boundary into Gen 1;
                # adding a 1-candidate Gen 3 against h_inc reaches recent_compared_count == 2 and triggers collapse.
                view_one_per_round = copy.deepcopy(view)
                view_one_per_round["rounds"][1]["episodes"] = view_one_per_round["rounds"][1]["episodes"][:2]
                view_one_per_round["rounds"][1]["candidates"] = view_one_per_round["rounds"][1]["candidates"][:1]
                div_single = version_diversity(view_one_per_round, lambda _t: bench, incumbent=h_inc.digest)
                self.assertEqual(div_single["recent_compared_count"], 1)
                self.assertFalse(div_single["recent_collapsed_985"])
                view_one_per_round["rounds"].append(
                    {
                        "generation": 3,
                        "incumbent": h_inc.digest,
                        "finished": True,
                        "outcome": "kept",
                        "episodes": [
                            {
                                "episode": "e3_c3", "harness": h_c3.digest, "role": "candidate",
                                "task": task.id, "status": "finished", "score": 0.2201,
                                "fast_track": True, "predictions": str(p_c3), "predictions_digest": d_c3,
                            }
                        ],
                        "candidates": [
                            {
                                "name": "a", "digest": h_c3.digest, "parent": h_inc.digest,
                                "status": "rejected",
                                "decision": {"adopted": False, "delta": 0.0001, "tasks": []},
                            }
                        ],
                    }
                )
                div_two_singles = version_diversity(view_one_per_round, lambda _t: bench, incumbent=h_inc.digest)
                self.assertEqual(div_two_singles["recent_compared_count"], 2)
                self.assertTrue(div_two_singles["recent_collapsed_985"])
                self.assertTrue(div_two_singles["recent_collapsed_990"])

                # 3) Run evolver at Gen 3 (1 stagnant round in a 10-gen run) -> BOTH collapse-accelerated discovery
                # AND Clean-Slate Reset MUST fire despite weak Gen 1 outlier!
                disc_calls: list[dict] = []
                captured: dict[str, str] = {}

                def fake_discover(**kwargs):
                    disc_calls.append(kwargs)
                    return (
                        {"status": "complete", "records": [], "search_leads": [], "session": _fake_session().to_dict()},
                        _fake_session(),
                    )

                def fake_agent(**kwargs):
                    w = kwargs["root"] / "work"
                    captured["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                    captured["b_pred"] = (w / "candidates" / "b" / "template" / "predictor.py").read_text("utf-8")
                    captured["b_instr"] = (w / "candidates" / "b" / "instructions.md").read_text("utf-8")
                    captured["b_bt"] = (
                        w / "candidates" / "b" / "template" / "ecotk" / "backtest.py"
                    ).read_text("utf-8")
                    return _fake_session()

                with (
                    Ledger(ledger_path),
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver._discover_methods", side_effect=fake_discover),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent),
                ):
                    run_evolver(
                        run_id="evo:test_rc", generation=3, incumbent=h_inc, suite=suite, tasks=[task],
                        benches={task.id: bench}, view=view, ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                        episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                        method_research="autonomous",
                    )

                self.assertEqual(len(disc_calls), 1)
                self.assertIn("SEED_BASELINE_TEMPLATE", captured["b_pred"])
                self.assertIn("Improved incumbent instructions", captured["b_instr"])
                self.assertIn("IMPROVED_BACKTEST", captured["b_bt"])
                self.assertIn("Clean-Slate", captured["evolve_md"])
                self.assertIn("饱和模型族禁令", captured["evolve_md"])
                self.assertIn("linear_ridge", captured["evolve_md"])

                # 4) Adding collapsed Gen 3 (g3a, g3b) keeps recent_collapsed active at Gen 4 too
                view_g3 = copy.deepcopy(view)
                view_g3["rounds"].append(
                    {
                        "generation": 3,
                        "incumbent": h_inc.digest,
                        "finished": True,
                        "outcome": "kept",
                        "notes": [],
                        "evolver": {},
                        "episodes": [
                            {
                                "episode": "e3_c3", "harness": h_c3.digest, "role": "candidate",
                                "task": task.id, "status": "finished", "score": 0.2202,
                                "fast_track": True, "predictions": str(p_c3), "predictions_digest": d_c3,
                            },
                            {
                                "episode": "e3_c4", "harness": h_c4.digest, "role": "candidate",
                                "task": task.id, "status": "finished", "score": 0.2199,
                                "fast_track": True, "predictions": str(p_c4), "predictions_digest": d_c4,
                            },
                        ],
                        "candidates": [
                            {
                                "name": "a", "digest": h_c3.digest, "parent": h_inc.digest, "status": "rejected",
                                "decision": {
                                    "adopted": False, "delta": 0.0002, "interval": [-0.002, 0.002], "reason": "kept",
                                    "tasks": [
                                        {"task": task.id, "candidate": 0.2202, "incumbent": 0.220, "delta": 0.0002}
                                    ],
                                },
                            },
                            {
                                "name": "b", "digest": h_c4.digest, "parent": h_inc.digest, "status": "rejected",
                                "decision": {
                                    "adopted": False, "delta": -0.0001, "interval": [-0.002, 0.002], "reason": "kept",
                                    "tasks": [
                                        {"task": task.id, "candidate": 0.2199, "incumbent": 0.220, "delta": -0.0001}
                                    ],
                                },
                            },
                        ],
                    }
                )
                div3 = version_diversity(view_g3, lambda _t: bench, incumbent=h_inc.digest)
                self.assertFalse(div3["all_collapsed_985"])
                self.assertTrue(div3["recent_collapsed_985"])
                self.assertTrue(div3["recent_collapsed_990"])

                captured_g4: dict[str, str] = {}
                disc_calls_g4: list[dict] = []

                def fake_agent_g4(**kwargs):
                    w = kwargs["root"] / "work"
                    captured_g4["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                    captured_g4["b_pred"] = (w / "candidates" / "b" / "template" / "predictor.py").read_text("utf-8")
                    return _fake_session()

                with (
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch(
                        "ecogym.evolution.evolver._discover_methods",
                        side_effect=lambda **kw: (
                            disc_calls_g4.append(kw),
                            (
                                {
                                    "status": "complete", "records": [], "search_leads": [],
                                    "session": _fake_session().to_dict(),
                                },
                                _fake_session(),
                            ),
                        )[1],
                    ),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent_g4),
                ):
                    run_evolver(
                        run_id="evo:test_rc", generation=4, incumbent=h_inc, suite=suite, tasks=[task],
                        benches={task.id: bench}, view=view_g3, ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                        episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                        method_research="autonomous",
                    )
                self.assertEqual(len(disc_calls_g4), 1)
                self.assertIn("SEED_BASELINE_TEMPLATE", captured_g4["b_pred"])
                self.assertIn("Clean-Slate", captured_g4["evolve_md"])

                # 5) Latest finished round with one genuinely orthogonal candidate does NOT trigger recent_collapsed
                view_non_collapsed_latest = copy.deepcopy(view_g3)
                view_non_collapsed_latest["rounds"][2]["episodes"][1] = {
                    "episode": "e3_orth", "harness": h_weak.digest, "role": "candidate",
                    "task": task.id, "status": "finished", "score": 0.120,
                    "fast_track": True, "predictions": str(p_weak), "predictions_digest": d_weak,
                }
                view_non_collapsed_latest["rounds"][2]["candidates"][1]["digest"] = h_weak.digest
                div_non_col = version_diversity(view_non_collapsed_latest, lambda _t: bench, incumbent=h_inc.digest)
                self.assertEqual(div_non_col["recent_compared_count"], 2)
                self.assertLess(div_non_col["recent_min_err_corr"], 0.90)
                self.assertFalse(div_non_col["recent_collapsed_985"])
                self.assertFalse(div_non_col["recent_collapsed_990"])

    def test_island1_incubates_up_to_two_children_unless_clade_stagnant_then_clean_slates(self) -> None:
        task = synthetic_task(id="i1_inc_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=71))
        suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(72)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        noise = rng.normal(0.0, 1.0, size=stage.observed.shape)
        proj = np.sum(noise * base_err, axis=1, keepdims=True) / (
            np.sum(base_err ** 2, axis=1, keepdims=True) + 1e-12
        )
        orth = noise - proj * base_err
        orth *= np.linalg.norm(base_err, axis=1, keepdims=True) / (
            np.linalg.norm(orth, axis=1, keepdims=True) + 1e-12
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            ledger_path = home / "ledger.sqlite"
            home.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                h_seed = store(
                    _make_harness(
                        root / "src_seed",
                        name="seed",
                        predictor="# SEED_BASELINE_TEMPLATE\nclass Predictor:\n    pass\n",
                    )
                )
                h_inc = store(
                    _make_harness(
                        root / "src_inc",
                        name="g1a",
                        predictor="from sklearn.linear_model import Ridge\n# INCUMBENT_RIDGE\n",
                    )
                )
                h_het = store(
                    _make_harness(
                        root / "src_het",
                        name="g1b",
                        predictor="from sklearn.ensemble import ExtraTreesRegressor\n# ISLAND1_HETERO\n",
                    )
                )
                h_c1 = store(
                    _make_harness(
                        root / "src_c1", name="g2a", predictor="from sklearn.linear_model import Ridge\n# C1\n"
                    )
                )
                h_child1 = store(
                    _make_harness(
                        root / "src_ch1", name="g2b", predictor="from sklearn.linear_model import Ridge\n# CHILD1\n"
                    )
                )
                h_c2 = store(
                    _make_harness(
                        root / "src_c2", name="g3a", predictor="from sklearn.linear_model import Ridge\n# C2\n"
                    )
                )
                h_child2 = store(
                    _make_harness(
                        root / "src_ch2", name="g3b", predictor="from sklearn.linear_model import Ridge\n# CHILD2\n"
                    )
                )

                p_inc = root / "p_inc.npz"
                p_het = root / "p_het.npz"
                p_c1 = root / "p_c1.npz"
                p_ch1 = root / "p_ch1.npz"
                p_c2 = root / "p_c2.npz"
                p_ch2 = root / "p_ch2.npz"
                d_inc = _save_pred(p_inc, bench, _eval_from_errors(stage, base_err))
                d_het = _save_pred(p_het, bench, _eval_from_errors(stage, 0.30 * base_err + 0.95 * orth))
                d_c1 = _save_pred(p_c1, bench, _eval_from_errors(stage, 0.995 * base_err + 0.08 * orth))
                d_ch1 = _save_pred(p_ch1, bench, _eval_from_errors(stage, 0.994 * base_err + 0.09 * orth))
                d_c2 = _save_pred(p_c2, bench, _eval_from_errors(stage, 0.996 * base_err + 0.07 * orth))
                d_ch2 = _save_pred(p_ch2, bench, _eval_from_errors(stage, 0.995 * base_err + 0.08 * orth))

                def _run_and_capture(view_obj: dict, gen: int) -> dict[str, str]:
                    out: dict[str, str] = {}

                    def fake_agent(**kwargs):
                        w = kwargs["root"] / "work"
                        out["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                        out["b_pred"] = (w / "candidates" / "b" / "template" / "predictor.py").read_text("utf-8")
                        return _fake_session()

                    with (
                        patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                        patch(
                            "ecogym.evolution.evolver.discover_runtime",
                            return_value=SimpleNamespace(python_roots=()),
                        ),
                        patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent),
                    ):
                        run_evolver(
                            run_id="evo:test_i1_depth", generation=gen, incumbent=h_inc, suite=suite, tasks=[task],
                            benches={task.id: bench}, view=view_obj, ledger_path=ledger_path,
                            settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                            episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                            method_research="internal",
                        )
                    return out

                with Ledger(ledger_path):
                    pass

                # Case A: Island 1 leader h_het already has 1 child (children == 1 < 2, NOT clade-stagnant)
                # while Gen 2 collapsed -> MUST continue incubating h_het (2nd shot) rather than Clean-Slate Reset!
                view_one_child = {
                    "id": "evo:test_i1_depth",
                    "run_id": "evo:test_i1_depth",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "config": {"use_prior_runs": False, "generations": 6},
                    "rounds": [
                        {
                            "generation": 1,
                            "incumbent": h_seed.digest,
                            "finished": True,
                            "outcome": "adopted",
                            "notes": [],
                            "episodes": [
                                {
                                    "episode": "e1_inc", "harness": h_inc.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.210,
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "episode": "e1_het", "harness": h_het.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.195,
                                    "fast_track": True, "predictions": str(p_het), "predictions_digest": d_het,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_inc.digest, "parent": h_seed.digest, "status": "adopted",
                                    "decision": {
                                        "adopted": True, "delta": 0.120, "interval": [0.10, 0.14], "reason": "adopted",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.210, "incumbent": 0.090, "delta": 0.120}
                                        ],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_het.digest, "parent": h_seed.digest, "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": 0.105, "interval": [0.09, 0.12],
                                        "reason": "not best",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.195, "incumbent": 0.090, "delta": 0.105}
                                        ],
                                    },
                                },
                            ],
                        },
                        {
                            "generation": 2,
                            "incumbent": h_inc.digest,
                            "finished": True,
                            "outcome": "kept",
                            "notes": [],
                            "episodes": [
                                {
                                    "episode": "e2_c1", "harness": h_c1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.2102,
                                    "fast_track": True, "predictions": str(p_c1), "predictions_digest": d_c1,
                                },
                                {
                                    "episode": "e2_ch1", "harness": h_child1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.165,
                                    "fast_track": True, "predictions": str(p_ch1), "predictions_digest": d_ch1,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_c1.digest, "parent": h_inc.digest, "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": 0.0002, "interval": [-0.002, 0.002],
                                        "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.2102, "incumbent": 0.210, "delta": 0.0002}
                                        ],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_child1.digest, "parent": h_inc.digest,
                                    "base": {"label": "g1b", "digest": h_het.digest},
                                    "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": -0.045, "interval": [-0.06, -0.03], "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.165, "incumbent": 0.210, "delta": -0.045}
                                        ],
                                    },
                                },
                            ],
                        },
                    ],
                }
                cap_one = _run_and_capture(view_one_child, 3)
                self.assertIn("ISLAND1_HETERO", cap_one["b_pred"])
                self.assertIn("Island 1 异构正交岛", cap_one["evolve_md"])
                self.assertNotIn("Clean-Slate", cap_one["evolve_md"])

                # Case B: h_het still has only 1 DIRECT child, but a stagnant GRANDCHILD makes clade_stats[h_het]
                # stagnant (2 descendants, max incremental gain < 0.001) -> stops incubating & triggers Clean-Slate!
                view_clade_stagnant = copy.deepcopy(view_one_child)
                view_clade_stagnant["rounds"].append(
                    {
                        "generation": 3,
                        "incumbent": h_inc.digest,
                        "finished": True,
                        "outcome": "kept",
                        "notes": [],
                        "episodes": [
                            {
                                "episode": "e3_c2", "harness": h_c2.digest, "role": "candidate",
                                "task": task.id, "status": "finished", "score": 0.2101,
                                "fast_track": True, "predictions": str(p_c2), "predictions_digest": d_c2,
                            },
                            {
                                "episode": "e3_ch2", "harness": h_child2.digest, "role": "candidate",
                                "task": task.id, "status": "finished", "score": 0.1652,
                                "fast_track": True, "predictions": str(p_ch2), "predictions_digest": d_ch2,
                            },
                        ],
                        "candidates": [
                            {
                                "name": "a", "digest": h_c2.digest, "parent": h_inc.digest, "status": "rejected",
                                "decision": {
                                    "adopted": False, "delta": 0.0001, "interval": [-0.002, 0.002], "reason": "kept",
                                    "tasks": [
                                        {"task": task.id, "candidate": 0.2101, "incumbent": 0.210, "delta": 0.0001}
                                    ],
                                },
                            },
                            {
                                "name": "b", "digest": h_child2.digest, "parent": h_inc.digest,
                                "base": {"label": "g2b", "digest": h_child1.digest},
                                "status": "rejected",
                                "decision": {
                                    "adopted": False, "delta": -0.0448, "interval": [-0.06, -0.03], "reason": "kept",
                                    "tasks": [
                                        {"task": task.id, "candidate": 0.1652, "incumbent": 0.210, "delta": -0.0448}
                                    ],
                                },
                            },
                        ],
                    }
                )
                cap_stagnant = _run_and_capture(view_clade_stagnant, 4)
                self.assertIn("SEED_BASELINE_TEMPLATE", cap_stagnant["b_pred"])
                self.assertIn("Clean-Slate", cap_stagnant["evolve_md"])

                # Case C: Under V23 (#244 P1 #2), sub-incumbent hole-climbing clades (h_het at 0.195 < 0.210 with
                # 2 direct sub-incumbent children [0.200, 0.1652] and zero incumbent-beating descendants) are
                # exhausted & trigger Clean-Slate; when a heterogeneous descendant genuinely beats incumbent
                # (0.215 > 0.210), build_island_table suppresses the dominated parent h_het and advances Island 1
                # to the stronger descendant rather than clinging to h_het or prematurely Clean-Slating!
                view_two_hole_climb = copy.deepcopy(view_clade_stagnant)
                view_two_hole_climb["rounds"][1]["episodes"][1]["score"] = 0.200
                view_two_hole_climb["rounds"][1]["candidates"][1]["decision"] = {
                    "adopted": False, "delta": -0.010, "interval": [-0.02, 0.0], "reason": "kept",
                    "tasks": [{"task": task.id, "candidate": 0.200, "incumbent": 0.210, "delta": -0.010}],
                }
                view_two_hole_climb["rounds"][2]["candidates"][1]["base"] = {"label": "g1b", "digest": h_het.digest}
                cap_hole = _run_and_capture(view_two_hole_climb, 4)
                self.assertIn("SEED_BASELINE_TEMPLATE", cap_hole["b_pred"])
                self.assertIn("Clean-Slate", cap_hole["evolve_md"])

                view_two_productive = copy.deepcopy(view_two_hole_climb)
                view_two_productive["rounds"][2]["episodes"][1]["score"] = 0.215
                view_two_productive["rounds"][2]["episodes"][1]["predictions"] = str(p_het)
                view_two_productive["rounds"][2]["episodes"][1]["predictions_digest"] = d_het
                view_two_productive["rounds"][2]["candidates"][1]["decision"] = {
                    "adopted": False, "delta": 0.005, "interval": [-0.005, 0.015], "reason": "kept",
                    "tasks": [{"task": task.id, "candidate": 0.215, "incumbent": 0.210, "delta": 0.005}],
                }
                cap_prod = _run_and_capture(view_two_productive, 4)
                self.assertIn("CHILD2", cap_prod["b_pred"])
                self.assertIn("Island 1 异构正交岛", cap_prod["evolve_md"])
                self.assertNotIn("Clean-Slate", cap_prod["evolve_md"])

                # Case C2: h_het has 2 DIRECT children with zero progress (both <= h_het's 0.195) ->
                # exhausted by pareto._clade_exhaustion & triggers Clean-Slate!
                view_two_children = copy.deepcopy(view_two_hole_climb)
                view_two_children["rounds"][1]["episodes"][1]["score"] = 0.194
                view_two_children["rounds"][1]["candidates"][1]["decision"] = {
                    "adopted": False, "delta": -0.016, "interval": [-0.03, 0.0], "reason": "kept",
                    "tasks": [{"task": task.id, "candidate": 0.194, "incumbent": 0.210, "delta": -0.016}],
                }
                cap_two = _run_and_capture(view_two_children, 4)
                self.assertIn("SEED_BASELINE_TEMPLATE", cap_two["b_pred"])
                self.assertIn("Clean-Slate", cap_two["evolve_md"])

                # Case D: When Island 1 leader h_het is exhausted (children == 2) but a 2nd Island 1 member h_het2
                # is still fresh (children == 0), evolver incubates h_het2 rather than prematurely Clean-Slating!
                h_het2 = store(
                    _make_harness(
                        root / "src_het2",
                        name="g1c",
                        predictor="from sklearn.neural_network import MLPRegressor\n# ISLAND1_SECOND_MEMBER\n",
                    )
                )
                p_het2 = root / "p_het2.npz"
                d_het2 = _save_pred(p_het2, bench, _eval_from_errors(stage, 0.50 * base_err + 0.87 * orth))
                view_second_member = copy.deepcopy(view_two_children)
                view_second_member["rounds"][0]["episodes"].append(
                    {
                        "episode": "e1_het2", "harness": h_het2.digest, "role": "candidate",
                        "task": task.id, "status": "finished", "score": 0.194,
                        "fast_track": True, "predictions": str(p_het2), "predictions_digest": d_het2,
                    }
                )
                view_second_member["rounds"][0]["candidates"].append(
                    {
                        "name": "c", "digest": h_het2.digest, "parent": h_seed.digest, "status": "rejected",
                        "decision": {
                            "adopted": False, "delta": 0.104, "interval": [0.08, 0.12], "reason": "not best",
                            "tasks": [{"task": task.id, "candidate": 0.194, "incumbent": 0.090, "delta": 0.104}],
                        },
                    }
                )
                cap_second = _run_and_capture(view_second_member, 4)
                self.assertIn("ISLAND1_SECOND_MEMBER", cap_second["b_pred"])
                self.assertIn("Island 1 异构正交岛", cap_second["evolve_md"])
                self.assertNotIn("Clean-Slate", cap_second["evolve_md"])

                # Case E: Island 2 specialist also incubates up to children < 2 (not stagnant) when not collapsed
                h_spec = store(
                    _make_harness(
                        root / "src_spec",
                        name="g1s",
                        predictor="from sklearn.linear_model import Ridge\n# ISLAND2_SPECIALIST\n",
                    )
                )
                p_spec = root / "p_spec.npz"
                p_sp_ch1 = root / "p_sp_ch1.npz"
                # h_spec: same family & err_corr ~0.990 (not Island 1, strong h=24 -> Island 2)
                # h_child1: err_corr ~0.96 (<0.985 -> not collapsed) & delta=-0.035 (<-0.03 -> not Island 1)
                d_spec = _save_pred(p_spec, bench, _eval_from_errors(stage, 0.990 * base_err + 0.14 * orth))
                d_sp_ch1 = _save_pred(p_sp_ch1, bench, _eval_from_errors(stage, 0.960 * base_err + 0.28 * orth))
                view_i2 = {
                    "id": "evo:test_i1_depth",
                    "run_id": "evo:test_i1_depth",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "config": {"use_prior_runs": False, "generations": 6},
                    "rounds": [
                        {
                            "generation": 1,
                            "incumbent": h_seed.digest,
                            "finished": True,
                            "outcome": "adopted",
                            "notes": [],
                            "episodes": [
                                {
                                    "episode": "e1_inc_i2", "harness": h_inc.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.210,
                                    "horizons": {"1": 0.250, "24": 0.150},
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "episode": "e1_spec_i2", "harness": h_spec.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.204,
                                    "horizons": {"1": 0.230, "24": 0.175},
                                    "fast_track": True, "predictions": str(p_spec), "predictions_digest": d_spec,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_inc.digest, "parent": h_seed.digest, "status": "adopted",
                                    "decision": {
                                        "adopted": True, "delta": 0.120, "interval": [0.10, 0.14], "reason": "adopted",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.210, "incumbent": 0.090, "delta": 0.120}
                                        ],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_spec.digest, "parent": h_seed.digest, "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": 0.114, "interval": [0.09, 0.13],
                                        "reason": "not best",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.204, "incumbent": 0.090, "delta": 0.114}
                                        ],
                                    },
                                },
                            ],
                        },
                        {
                            "generation": 2,
                            "incumbent": h_inc.digest,
                            "finished": True,
                            "outcome": "kept",
                            "notes": [],
                            "episodes": [
                                {
                                    "episode": "e2_sp_ch1", "harness": h_child1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.175,
                                    "fast_track": True, "predictions": str(p_sp_ch1), "predictions_digest": d_sp_ch1,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_child1.digest, "parent": h_inc.digest,
                                    "base": {"label": "g1b", "digest": h_spec.digest},
                                    "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": -0.035, "interval": [-0.05, -0.02], "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.175, "incumbent": 0.210, "delta": -0.035}
                                        ],
                                    },
                                },
                            ],
                        },
                    ],
                }
                cap_i2_one = _run_and_capture(view_i2, 3)
                self.assertIn("ISLAND2_SPECIALIST", cap_i2_one["b_pred"])
                self.assertIn("Island 2 专长岛", cap_i2_one["evolve_md"])

                # Once Island 2 specialist reaches children == 2, it stops being re-seeded
                view_i2_two = copy.deepcopy(view_i2)
                view_i2_two["rounds"][1]["candidates"].append(
                    {
                        "name": "b", "digest": h_child2.digest, "parent": h_inc.digest,
                        "base": {"label": "g1b", "digest": h_spec.digest},
                        "status": "rejected",
                        "decision": {
                            "adopted": False, "delta": -0.036, "interval": [-0.05, -0.02], "reason": "kept",
                            "tasks": [{"task": task.id, "candidate": 0.174, "incumbent": 0.210, "delta": -0.036}],
                        },
                    }
                )
                cap_i2_two = _run_and_capture(view_i2_two, 3)
                self.assertNotIn("ISLAND2_SPECIALIST", cap_i2_two["b_pred"])

    def test_shared_prediction_cache_eliminates_duplicate_npz_loads_direct_and_in_run_evolver(self) -> None:
        task = synthetic_task(id="cache_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=81))
        suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(82)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        noise = rng.normal(0.0, 1.0, size=stage.observed.shape)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            ledger_path = home / "ledger.sqlite"
            home.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                h_seed = store(_make_harness(root / "seed", name="seed", predictor="X = 0\n"))
                h_inc = store(_make_harness(root / "inc", name="g1a", predictor="X = 1\n"))
                h_c1 = store(_make_harness(root / "c1", name="g2a", predictor="X = 2\n"))
                h_c2 = store(_make_harness(root / "c2", name="g2b", predictor="X = 3\n"))

                p_inc = root / "inc.npz"
                p_c1 = root / "c1.npz"
                p_c2 = root / "c2.npz"
                p_bad = root / "missing.npz"
                d_inc = _save_pred(p_inc, bench, _eval_from_errors(stage, base_err))
                d_c1 = _save_pred(p_c1, bench, _eval_from_errors(stage, 0.7 * base_err + 0.5 * noise))
                d_c2 = _save_pred(p_c2, bench, _eval_from_errors(stage, 0.8 * base_err - 0.4 * noise))

                view = {
                    "id": "evo:test_cache",
                    "run_id": "evo:test_cache",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "config": {"use_prior_runs": False, "generations": 4},
                    "rounds": [
                        {
                            "generation": 1,
                            "incumbent": h_inc.digest,
                            "finished": True,
                            "outcome": "kept",
                            "notes": [],
                            "episodes": [
                                {
                                    "episode": "ep_inc", "harness": h_inc.digest, "role": "incumbent",
                                    "task": task.id, "status": "finished", "score": 0.21,
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "episode": "ep_c1", "harness": h_c1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.20,
                                    "fast_track": True, "predictions": str(p_c1), "predictions_digest": d_c1,
                                },
                                {
                                    "episode": "ep_c2", "harness": h_c2.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.19,
                                    "fast_track": True, "predictions": str(p_c2), "predictions_digest": d_c2,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_c1.digest, "parent": h_inc.digest, "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": -0.01, "interval": [-0.02, 0.0], "reason": "kept",
                                        "tasks": [],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_c2.digest, "parent": h_inc.digest, "status": "rejected",
                                    "decision": {
                                        "adopted": False, "delta": -0.02, "interval": [-0.03, -0.01], "reason": "kept",
                                        "tasks": [],
                                    },
                                },
                            ],
                        }
                    ],
                }

                # 1) Direct comparison: without cache loads 6 times; with shared cache loads 3 times total
                uncached_paths: list[str] = []

                def spy_load(path: Path, *args, **kwargs):
                    uncached_paths.append(str(path))
                    return load_predictions(path, *args, **kwargs)

                with patch("ecogym.evolution.ensemble.load_predictions", side_effect=spy_load):
                    div_plain = version_diversity(view, lambda _t: bench, incumbent=h_inc.digest)
                    ens_plain = ensemble_scores(view, lambda _t: bench, include_fast_track=True)
                self.assertEqual(len(uncached_paths), 6)

                cached_paths: list[str] = []

                def spy_cached(path: Path, *args, **kwargs):
                    cached_paths.append(str(path))
                    return load_predictions(path, *args, **kwargs)

                shared_cache: dict[str, Evaluation | None] = {}
                with patch("ecogym.evolution.ensemble.load_predictions", side_effect=spy_cached):
                    div_cached = version_diversity(
                        view, lambda _t: bench, incumbent=h_inc.digest, cache=shared_cache
                    )
                    ens_cached = ensemble_scores(
                        view, lambda _t: bench, include_fast_track=True, cache=shared_cache
                    )
                self.assertEqual(len(cached_paths), 3)
                self.assertEqual(set(shared_cache), {str(p_inc), str(p_c1), str(p_c2)})
                self.assertEqual(div_cached, div_plain)
                self.assertEqual(ens_cached, ens_plain)

                # 2) Reverse order (ensemble_scores first, then version_diversity) + missing file cached as None
                view_with_bad = copy.deepcopy(view)
                view_with_bad["rounds"][0]["episodes"].append(
                    {
                        "episode": "ep_bad", "harness": "dig_bad", "role": "candidate",
                        "task": task.id, "status": "finished", "score": 0.10,
                        "fast_track": True, "predictions": str(p_bad), "predictions_digest": "deadbeef",
                    }
                )
                rev_paths: list[str] = []
                rev_cache: dict[str, Evaluation | None] = {}
                def spy_rev(path: Path, *args, **kwargs):
                    rev_paths.append(str(path))
                    return load_predictions(path, *args, **kwargs)

                with patch("ecogym.evolution.ensemble.load_predictions", side_effect=spy_rev):
                    ensemble_scores(view_with_bad, lambda _t: bench, include_fast_track=True, cache=rev_cache)
                    version_diversity(view_with_bad, lambda _t: bench, incumbent=h_inc.digest, cache=rev_cache)
                self.assertEqual(len(rev_paths), 4)
                self.assertEqual(len(set(rev_paths)), 4)
                self.assertIsNone(rev_cache[str(p_bad)])

                # 3) End-to-end run_evolver shares a single prediction cache across version_diversity & ensemble_scores
                evolver_paths: list[str] = []

                def spy_evolver_load(path: Path, *args, **kwargs):
                    evolver_paths.append(str(path))
                    return load_predictions(path, *args, **kwargs)

                with (
                    Ledger(ledger_path),
                    patch("ecogym.evolution.ensemble.load_predictions", side_effect=spy_evolver_load),
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace(python_roots=())),
                    patch("ecogym.evolution.evolver.run_agent", return_value=_fake_session()),
                ):
                    run_evolver(
                        run_id="evo:test_cache", generation=2, incumbent=h_inc, suite=suite, tasks=[task],
                        benches={task.id: bench}, view=view, ledger_path=ledger_path,
                        settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                        episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                        method_research="internal",
                    )
                self.assertEqual(len(evolver_paths), 3)
                self.assertEqual(set(evolver_paths), {str(p_inc), str(p_c1), str(p_c2)})

                # 4) Shared cache must NOT silently suppress ``failures`` on later calls (nor double-read disk)
                fail_cache: dict[str, Evaluation | None] = {}
                fail_paths: list[str] = []

                def spy_fail_load(path: Path, *args, **kwargs):
                    fail_paths.append(str(path))
                    return load_predictions(path, *args, **kwargs)

                ens_failures: list[str] = []
                with patch("ecogym.evolution.ensemble.load_predictions", side_effect=spy_fail_load):
                    version_diversity(
                        view_with_bad, lambda _t: bench, incumbent=h_inc.digest, cache=fail_cache
                    )
                    ensemble_scores(
                        view_with_bad,
                        lambda _t: bench,
                        failures=ens_failures,
                        include_fast_track=True,
                        cache=fail_cache,
                    )
                self.assertEqual(len(fail_paths), 4)
                self.assertEqual(len(ens_failures), 1)
                self.assertIn(str(p_bad), ens_failures[0])

                # Reverse direction: ensemble_scores(failures=None) then version_diversity(failures=div_failures)
                div_failures: list[str] = []
                fail_cache2: dict[str, Evaluation | None] = {}
                fail_paths2: list[str] = []

                def spy_fail_load2(path: Path, *args, **kwargs):
                    fail_paths2.append(str(path))
                    return load_predictions(path, *args, **kwargs)

                with patch("ecogym.evolution.ensemble.load_predictions", side_effect=spy_fail_load2):
                    ensemble_scores(
                        view_with_bad, lambda _t: bench, include_fast_track=True, cache=fail_cache2
                    )
                    version_diversity(
                        view_with_bad,
                        lambda _t: bench,
                        incumbent=h_inc.digest,
                        failures=div_failures,
                        cache=fail_cache2,
                    )
                self.assertEqual(len(fail_paths2), 4)
                self.assertEqual(len(div_failures), 1)
                self.assertIn(str(p_bad), div_failures[0])

    def test_relay_mode_starting_incumbent_dedup_children_and_stage1_outlier_do_not_break_collapse(self) -> None:
        task = synthetic_task(id="relay_opt_task")
        bench = synthetic_bench(task, frame=synthetic_frame(seed=91))
        suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005))
        stage = _stage_of(bench, SCORED_STAGE)
        rng = np.random.default_rng(92)
        base_err = rng.normal(0.0, 1.0, size=stage.observed.shape)
        noise = rng.normal(0.0, 1.0, size=stage.observed.shape)
        proj = np.sum(noise * base_err, axis=1, keepdims=True) / (
            np.sum(base_err ** 2, axis=1, keepdims=True) + 1e-12
        )
        orth = noise - proj * base_err
        orth *= np.linalg.norm(base_err, axis=1, keepdims=True) / (
            np.linalg.norm(orth, axis=1, keepdims=True) + 1e-12
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            ledger_path = home / "ledger.sqlite"
            home.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                h_seed = store(_make_harness(root / "seed", name="seed", predictor="# SEED_RELAY\n"))
                h_inc = store(
                    _make_harness(
                        root / "inc",
                        name="g1a",
                        predictor="from sklearn.linear_model import Ridge\n# INC_RELAY\n",
                    )
                )
                h_het = store(
                    _make_harness(
                        root / "het",
                        name="g1b",
                        predictor="from sklearn.ensemble import ExtraTreesRegressor\n# HET_RELAY\n",
                    )
                )
                h_weak = store(_make_harness(root / "weak", name="r1_weak", predictor="# WEAK_STAGE1\n"))
                h_c1 = store(
                    _make_harness(
                        root / "c1", name="g2a", predictor="from sklearn.linear_model import Ridge\n# C1_RELAY\n"
                    )
                )
                h_ch1 = store(
                    _make_harness(
                        root / "ch1", name="g2b", predictor="from sklearn.linear_model import Ridge\n# CH1_RELAY\n"
                    )
                )
                h_lead = store(
                    _make_harness(
                        root / "lead",
                        name="g3r1a",
                        predictor="from sklearn.ensemble import GradientBoostingRegressor\n# ADVANCING_LEADER\n",
                    )
                )

                p_inc = root / "inc.npz"
                p_het = root / "het.npz"
                p_weak = root / "weak.npz"
                p_c1 = root / "c1.npz"
                p_ch1 = root / "ch1.npz"
                d_inc = _save_pred(p_inc, bench, _eval_from_errors(stage, base_err))
                d_het = _save_pred(p_het, bench, _eval_from_errors(stage, 0.30 * base_err + 0.95 * orth))
                d_weak = _save_pred(p_weak, bench, _eval_from_errors(stage, 0.45 * base_err + 0.90 * orth))
                d_c1 = _save_pred(p_c1, bench, _eval_from_errors(stage, 0.996 * base_err + 0.06 * orth))
                d_ch1 = _save_pred(p_ch1, bench, _eval_from_errors(stage, 0.995 * base_err + 0.07 * orth))

                # 1) Relay round with dropped weak Stage-1 outlier + promoted collapsed finalists (including
                #    1 promoted child of Island 1 leader h_het in BOTH relay_stages and round.candidates)
                #    + uncompared invalid candidate + unfinished round must NOT double-count children or mask collapse!
                relay_view = {
                    "id": "evo:relay_reg",
                    "run_id": "evo:relay_reg",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "config": {"use_prior_runs": False, "generations": 8},
                    "rounds": [
                        {
                            "generation": 1,
                            "incumbent": h_seed.digest,
                            "finished": True,
                            "outcome": "adopted",
                            "notes": [],
                            "episodes": [
                                {
                                    "episode": "e1_inc", "harness": h_inc.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.210,
                                    "fast_track": True, "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "episode": "e1_het", "harness": h_het.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.198,
                                    "fast_track": True, "predictions": str(p_het), "predictions_digest": d_het,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_inc.digest, "parent": h_seed.digest, "status": "adopted",
                                    "decision": {
                                        "adopted": True, "delta": 0.120, "interval": [0.10, 0.14], "reason": "adopted",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.210, "incumbent": 0.090, "delta": 0.120}
                                        ],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_het.digest, "parent": h_seed.digest,
                                    "status": "not_adopted",
                                    "decision": {
                                        "adopted": False, "delta": 0.108, "interval": [0.09, 0.12], "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.198, "incumbent": 0.090, "delta": 0.108}
                                        ],
                                    },
                                },
                            ],
                        },
                        {
                            "generation": 2,
                            "incumbent": h_inc.digest,
                            "finished": True,
                            "outcome": "kept",
                            "notes": [],
                            "relay_stages": [
                                {
                                    "stage": 1,
                                    "finished": True,
                                    "candidates": [
                                        {"name": "r1a", "digest": h_weak.digest, "parent": h_inc.digest},
                                        {
                                            "name": "r1b", "digest": h_ch1.digest, "parent": h_inc.digest,
                                            "base": {"label": "g1b", "digest": h_het.digest},
                                        },
                                    ],
                                    "ranking": [
                                        {"name": "r1a", "mean_delta": -0.10},
                                        {"name": "r1b", "mean_delta": -0.015},
                                    ],
                                    "episodes": [
                                        {
                                            "episode": "e2_r1_weak", "harness": h_weak.digest, "role": "candidate",
                                            "task": task.id, "status": "finished", "score": 0.110,
                                            "fast_track": True, "predictions": str(p_weak),
                                            "predictions_digest": d_weak,
                                        },
                                        {
                                            "episode": "e2_r1_ch1", "harness": h_ch1.digest, "role": "candidate",
                                            "task": task.id, "status": "finished", "score": 0.195,
                                            "fast_track": True, "predictions": str(p_ch1),
                                            "predictions_digest": d_ch1,
                                        },
                                    ],
                                }
                            ],
                            "episodes": [
                                {
                                    "episode": "e2_c1", "harness": h_c1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.2102,
                                    "fast_track": True, "predictions": str(p_c1), "predictions_digest": d_c1,
                                },
                                {
                                    "episode": "e2_ch1", "harness": h_ch1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "score": 0.195,
                                    "fast_track": True, "predictions": str(p_ch1), "predictions_digest": d_ch1,
                                },
                            ],
                            "candidates": [
                                {
                                    "name": "a", "digest": h_c1.digest, "parent": h_inc.digest, "status": "not_adopted",
                                    "decision": {
                                        "adopted": False, "delta": 0.0002, "interval": [-0.002, 0.002],
                                        "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.2102, "incumbent": 0.210, "delta": 0.0002}
                                        ],
                                    },
                                },
                                {
                                    "name": "b", "digest": h_ch1.digest, "parent": h_inc.digest,
                                    "base": {"label": "g1b", "digest": h_het.digest},
                                    "status": "not_adopted",
                                    "decision": {
                                        "adopted": False, "delta": -0.015, "interval": [-0.02, -0.01], "reason": "kept",
                                        "tasks": [
                                            {"task": task.id, "candidate": 0.195, "incumbent": 0.210, "delta": -0.015}
                                        ],
                                    },
                                },
                                {
                                    # Uncompared proposal-rejected entry must NOT consume an incubation slot
                                    "name": "c", "digest": "uncompared_invalid", "parent": h_inc.digest,
                                    "base": {"label": "g1b", "digest": h_het.digest},
                                    "status": "invalid",
                                    "decision": None,
                                },
                            ],
                        },
                        {
                            # Unfinished interrupted round must NOT consume an incubation slot
                            "generation": 3,
                            "incumbent": h_inc.digest,
                            "finished": False,
                            "notes": [],
                            "candidates": [
                                {
                                    "name": "b", "digest": "interrupted_cand", "parent": h_inc.digest,
                                    "base": {"label": "g1b", "digest": h_het.digest},
                                    "status": "proposed",
                                    "decision": None,
                                }
                            ],
                            "relay_stages": [],
                            "episodes": [],
                        },
                    ],
                }

                # _children_counts deduplicates promoted relay child and ignores invalid/unfinished entries -> 1
                counts = _children_counts(relay_view)
                self.assertEqual(counts.get(h_het.digest), 1)

                # version_diversity ignores dropped weak Stage-1 reject for recent collapse -> True
                div_relay = version_diversity(relay_view, lambda _t: bench, incumbent=h_inc.digest)
                self.assertFalse(div_relay["all_collapsed_985"])
                self.assertEqual(div_relay["recent_compared_count"], 2)
                self.assertTrue(div_relay["recent_collapsed_985"])
                self.assertTrue(div_relay["recent_collapsed_990"])
                # Still preserves err_corr_vs_incumbent for relay candidate h_weak
                self.assertIn(h_weak.digest, div_relay["err_corr_vs_incumbent"])

                with Ledger(ledger_path):
                    pass

                def _run_relay(
                    view_obj: dict, *, starting_h, starting_lbl=None, extra_arch=None, extra_known=None
                ) -> dict[str, str]:
                    out: dict[str, str] = {}

                    def fake_agent(**kwargs):
                        w = kwargs["root"] / "work"
                        out["evolve_md"] = (w / "EVOLVE.md").read_text(encoding="utf-8")
                        out["a_pred"] = (w / "candidates" / "a" / "template" / "predictor.py").read_text("utf-8")
                        out["b_pred"] = (w / "candidates" / "b" / "template" / "predictor.py").read_text("utf-8")
                        return _fake_session()

                    with (
                        patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                        patch(
                            "ecogym.evolution.evolver.discover_runtime",
                            return_value=SimpleNamespace(python_roots=()),
                        ),
                        patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent),
                    ):
                        run_evolver(
                            run_id="evo:relay_reg", generation=3, incumbent=h_inc, suite=suite, tasks=[task],
                            benches={task.id: bench}, view=view_obj, ledger_path=ledger_path,
                            settings=EvolverSettings(candidates=2, minutes=10.0), repeats=1,
                            episode_minutes=10.0, episode_tokens=1_000_000, model=None, limits=Limits(),
                            method_research="internal", starting=starting_h, starting_label=starting_lbl,
                            extra_archived=extra_arch, extra_known=extra_known,
                        )
                    return out

                # 2) Relay Stage 1 passes starting=incumbent -> MUST still incubate Island 1 h_het (children==1 < 2)!
                cap_i1_relay = _run_relay(relay_view, starting_h=h_inc, starting_lbl=None)
                self.assertIn("HET_RELAY", cap_i1_relay["b_pred"])
                self.assertIn("Island 1 异构正交岛", cap_i1_relay["evolve_md"])

                # 3) Relay Stage 1 with NO eligible Island 1 (only weak dropped Stage-1 reject) + starting=incumbent
                #    -> MUST trigger Clean-Slate Reset on slot b!
                relay_no_i1 = copy.deepcopy(relay_view)
                relay_no_i1["rounds"][0]["episodes"] = relay_no_i1["rounds"][0]["episodes"][:1]
                relay_no_i1["rounds"][0]["candidates"] = relay_no_i1["rounds"][0]["candidates"][:1]
                relay_no_i1["rounds"][1]["candidates"][1].pop("base", None)
                relay_no_i1["rounds"][1]["relay_stages"][0]["candidates"][1].pop("base", None)
                cap_cs_relay = _run_relay(relay_no_i1, starting_h=h_inc, starting_lbl=None)
                self.assertIn("SEED_RELAY", cap_cs_relay["b_pred"])
                self.assertIn("Clean-Slate", cap_cs_relay["evolve_md"])

                # 4) Relay Stage 2 with advancing leader (starting != incumbent) still seeds BOTH slots from leader
                with patch.object(EvolverTools, "collect", return_value=[]):
                    cap_lead_relay = _run_relay(
                        relay_no_i1,
                        starting_h=h_lead,
                        starting_lbl="g3r1a",
                        extra_arch={"g3r1a": h_lead},
                        extra_known={behavior_digest(h_lead): "advancing leader g3r1a"},
                    )
                self.assertIn("ADVANCING_LEADER", cap_lead_relay["a_pred"])
                self.assertIn("ADVANCING_LEADER", cap_lead_relay["b_pred"])

                # 5) Missing round-level ``incumbent`` infers the boundary from unanimous candidate ``parent``
                no_inc_view = {
                    "seed": {"digest": h_seed.digest},
                    "incumbent": h_inc.digest,
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "episodes": [
                                {
                                    "episode": "m1_inc", "harness": h_inc.digest, "role": "incumbent",
                                    "task": task.id, "status": "finished", "fast_track": True,
                                    "predictions": str(p_inc), "predictions_digest": d_inc,
                                },
                                {
                                    "episode": "m1_weak", "harness": h_weak.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "fast_track": True,
                                    "predictions": str(p_weak), "predictions_digest": d_weak,
                                },
                            ],
                            "candidates": [
                                {"name": "b", "digest": h_weak.digest, "parent": h_seed.digest, "status": "rejected"},
                            ],
                        },
                        {
                            "generation": 2,
                            "finished": True,
                            "episodes": [
                                {
                                    "episode": "m2_c1", "harness": h_c1.digest, "role": "candidate",
                                    "task": task.id, "status": "finished", "fast_track": True,
                                    "predictions": str(p_c1), "predictions_digest": d_c1,
                                },
                            ],
                            "candidates": [
                                {"name": "a", "digest": h_c1.digest, "parent": h_inc.digest, "status": "rejected"},
                            ],
                        },
                    ],
                }
                div_boundary = version_diversity(no_inc_view, lambda _t: bench, incumbent=h_inc.digest)
                self.assertEqual(div_boundary["recent_compared_count"], 1)
                self.assertGreater(div_boundary["recent_min_err_corr"], 0.99)
                self.assertFalse(div_boundary["recent_collapsed_985"])

    def test_build_island_table_prioritizes_unexhausted_non_stagnant_members_past_top4(self) -> None:
        # 4 exhausted/stagnant Island 1 & Island 2 members MUST NOT truncate a 5th fresh member out of [:4]
        pts = [
            ArchivePoint(
                f"exh_{i}", f"d_exh_{i}", -0.005, 0.5, {1: -0.005, 24: 0.030 - 0.002 * i}, {},
                "not_adopted", "inc", abs_score=0.205, effective_delta=-0.005,
                families=frozenset({"random_forest"}), err_corr=0.70 + 0.02 * i,
            )
            for i in range(4)
        ] + [
            ArchivePoint(
                "fresh_i1", "d_fresh_i1", -0.012, 0.4, {1: -0.015, 24: -0.002}, {},
                "not_adopted", "inc", abs_score=0.198, effective_delta=-0.012,
                families=frozenset({"mlp_neural"}), err_corr=0.88,
            ),
            ArchivePoint(
                "fresh_i2", "d_fresh_i2", -0.008, 0.5, {1: -0.014, 24: 0.012}, {},
                "not_adopted", "inc", abs_score=0.202, effective_delta=-0.008,
                families=frozenset({"linear_ridge"}), err_corr=0.991,
            ),
        ]
        counts = {"d_exh_0": 2, "d_exh_1": 2, "d_exh_2": 1, "d_exh_3": 2, "d_fresh_i1": 0, "d_fresh_i2": 1}
        clade_stats = {"d_exh_2": {"children": 2, "max_gain": -0.001, "positive": 0, "stagnant": True}}
        islands = build_island_table(
            pts,
            incumbent_digest="inc",
            incumbent_families=("linear_ridge",),
            incumbent_abs={"horizons": {1: 0.25, 24: 0.15}},
            children_counts=counts,
            clade_stats=clade_stats,
        )
        self.assertEqual(islands["island_1"]["leader"]["label"], "fresh_i1")
        self.assertIn("fresh_i1", [m["label"] for m in islands["island_1"]["members"]])
        self.assertEqual(islands["island_2"]["leader"]["label"], "fresh_i2")
        self.assertIn("fresh_i2", [m["label"] for m in islands["island_2"]["members"]])


if __name__ == "__main__":
    unittest.main()
