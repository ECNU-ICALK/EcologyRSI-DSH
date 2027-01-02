"""V47 WS-E unit & regression tests: Evolver Mode B projection, zero-artifact/short-panel steering, and warning parity.

Covers:
1. V47-RC-8: ``_project_hidden_runtime`` & Mode B runtime validator subtract ``warmup_wait_seconds``,
   project pure-Python ``python_seconds`` against ``limits.total_seconds``, project active Mode B
   compute against ``limits.total_seconds + max_tool_extension + stage_warmup_reserve``, and
   strictly preserve the Mode B IPC hard cap (``12/origin`` & ``4000 total``).
2. V47-RC-9: Proactive short-panel structural steering activates from data-shape telemetry even at
   ``0`` artifacts (without hard-blocking the first sequence attempt), and concise, strictly domain-
   and library-agnostic zero-artifact + short-panel advisories surface directly in ``list_model_tools()``
   and ``brief()`` (keeping ``brief() <= 10,000`` chars and ``validate_core_purity() == []``).
3. V47-RC-13 (V46-ZHI-5):
   - (a) Outer episode probe warning caps ``ep_req`` with ``CALIBRATED_PROBE_RATCHET_CAP`` (``0.90``)
     matching ``evaluation/gates.py`` parity (eliminating false alarms on ``97.5% < 98.0%``).
   - (b) Relay stage >= 2 ``scalar_only`` diff compares against ``incumbent`` rather than the
     stage-1 relay base (eliminating false ``纯标量常数微调`` warnings when refining a new structure),
     while preserving non-relay archived stepping-stone checks.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import ColumnSpec, Frame
from ecogym.episodes.judge import DEFAULT_TOOL_CALL_SECONDS, DEFAULT_TSFM_WARMUP_SECONDS, Limits, Run, report_of
from ecogym.episodes.models import ArtifactStore, ModelToolsContext
from ecogym.episodes.models.config import ModelToolsConfig
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.gates import CALIBRATED_PROBE_RATCHET_CAP
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution.evolver import (
    IPC_CALLS_PER_ORIGIN_HARD_CAP,
    PROJECTED_HIDDEN_IPC_HARD_CAP,
    SHORT_PANEL_MAX_P90_SEGMENT_LEN,
    EvolverTools,
    _detect_short_panel_sequence_steering,
    _effective_outer_episode_probe_target,
    _mode_b_judge_active_budget,
    _needs_zero_artifact_nudge,
    _project_hidden_runtime,
    brief,
)
from ecogym.harness import Harness, behavior_digest, fork, resolve, store
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_AGNOSTIC_TOKENS = (
    "lightgbm",
    "catboost",
    "xgboost",
    "tabm",
    "realmlp",
    "chronos",
    "transformer",
    "microcosm",
    "greenhouse",
    "neon",
    "aquatics",
    "neuralforecast",
    "pygam",
    "gluonts",
    "darts",
    "prophet",
)


def _dummy_runtime(root: Path) -> Runtime:
    return Runtime(
        python=Path(sys.executable),
        python_roots=(),
        node_root=None,
        dsh=root / "dsh",
        model_python=Path(sys.executable),
    )


def _make_custom_harness(
    root: Path,
    *,
    name: str,
    summary: str,
    predictor_src: str,
    instructions: str = "Keep models physically consistent.\n",
) -> Harness:
    seed = resolve("seed")
    if root.exists():
        shutil.rmtree(root)
    fork(seed, root)
    toml_p = root / "harness.toml"
    txt = toml_p.read_text(encoding="utf-8")
    lines = []
    for ln in txt.splitlines():
        if ln.startswith("name = "):
            lines.append(f'name = "{name}"')
        elif ln.startswith("summary = "):
            lines.append(f'summary = "{summary}"')
        else:
            lines.append(ln)
    toml_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor_src, encoding="utf-8")
    return resolve(str(root))


def _short_prefix_item(bench, *, seg_len: int = 12) -> dict[str, object]:
    n_rows = len(bench.frame.time)
    return {
        "task_id": bench.task.id,
        "stage": "calibration_fit_prefix",
        "step": "1d",
        "columns": ["y"],
        "future_columns": [],
        "values": np.ones((n_rows, 1), dtype=np.float64),
        "time": np.arange(n_rows, dtype=np.int64),
        "segment_id": np.arange(n_rows, dtype=np.int64) // seg_len,
        "rows": n_rows,
        "spec": {"columns": [{"name": "y", "role": "target"}], "targets": ["y"], "horizons": [1, 2]},
    }


def _make_eval_for_stage(bench, *, stage_name: str = LOCAL_STAGE, gain: float = 0.25) -> Evaluation:
    stg = bench.stage(stage_name)
    pred = stg.baseline + gain * (stg.observed - stg.baseline)
    return Evaluation(Genome(f"g{gain}"), stg, pred, np.zeros(len(stg.cells), dtype=int))


# ---------------------------------------------------------------------------
# 1. V47-RC-8: Mode B Hidden-Runtime Projection & Warmup-Wait Separation
# ---------------------------------------------------------------------------


class TestV47RC8ModeBHiddenRuntimeProjection(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = synthetic_bench(
            task=synthetic_task(id="v47.modeb.proj@1", dataset="ds_v47"),
            frame=synthetic_frame(days=60, seed=47),
        )
        self.n_hidden = int(self.bench.stage(SCORED_STAGE).size)
        self.assertGreater(self.n_hidden, 100)

    def test_mode_b_judge_active_budget_matches_judge_formula(self) -> None:
        budget_300, ext_300, res_300 = _mode_b_judge_active_budget(Limits(total_seconds=300.0))
        self.assertEqual(ext_300, 300.0)
        self.assertEqual(res_300, min(float(DEFAULT_TSFM_WARMUP_SECONDS), 300.0))
        self.assertEqual(budget_300, 300.0 + ext_300 + res_300)

        budget_1500, ext_1500, res_1500 = _mode_b_judge_active_budget(Limits(total_seconds=1500.0))
        self.assertEqual(ext_1500, 1200.0)
        self.assertEqual(res_1500, 300.0)
        self.assertEqual(budget_1500, 3000.0)

        budget_short, ext_short, res_short = _mode_b_judge_active_budget(Limits(total_seconds=30.0))
        self.assertEqual(ext_short, min(max(30.0, float(DEFAULT_TOOL_CALL_SECONDS)), 1200.0))
        self.assertEqual(res_short, 0.0)
        self.assertEqual(budget_short, 30.0 + ext_short)

    def test_gh1_mode_b_masked_tsfm_with_warmup_wait_not_falsely_blocked(self) -> None:
        # Exact replay of gh1_mode_b masked TSFM report: 634s raw wall time = 240s queue wait +
        # 380s active GPU warmup/inference + 14s pure Python, 3ms/origin steady cost, limits=300s.
        rep = {
            self.bench.task.id: {
                "status": "ok",
                "origins": 100,
                "seconds": 634.0,
                "fit_seconds": 4.0,
                "python_seconds": 14.0,
                "model_tool_seconds": 380.0,
                "warmup_wait_seconds": 240.0,
                "median_ms_per_origin": 3.0,
                "model_cache_hits": 99,
                "model_cache_misses": 1,
            }
        }
        proj = _project_hidden_runtime(
            rep,
            [self.bench],
            limits=Limits(total_seconds=300.0),
            mode_b=True,
        )
        self.assertEqual(proj["blockers"], [], proj)
        self.assertEqual(proj["warnings"], [], proj)
        t_info = proj["tasks"][self.bench.task.id]
        # Pure Python projection stays tiny (~14-16s << 60s warn & 300s hard cap).
        self.assertLess(t_info["projected_hidden_python_seconds"], 30.0)
        self.assertEqual(t_info["projected_hidden_seconds"], t_info["projected_hidden_python_seconds"])
        # Active Mode B projection subtracts 240s warmup_wait -> ~395s << 900s Mode B budget!
        self.assertAlmostEqual(t_info["warmup_wait_seconds"], 240.0, places=2)
        self.assertLess(t_info["projected_hidden_active_seconds"], 450.0)
        self.assertGreater(t_info["projected_hidden_active_seconds"], 380.0)
        self.assertEqual(proj["mode_b_active_budget_seconds"], 900.0)

    def test_mode_b_derives_python_time_when_python_seconds_key_omitted(self) -> None:
        rep = {
            self.bench.task.id: {
                "status": "ok",
                "origins": 100,
                "seconds": 634.0,
                "fit_seconds": 4.0,
                "model_tool_seconds": 380.0,
                "warmup_wait_seconds": 240.0,
                "median_ms_per_origin": 3.0,
            }
        }
        proj = _project_hidden_runtime(
            rep,
            [self.bench],
            limits=Limits(total_seconds=300.0),
            mode_b=True,
        )
        self.assertEqual(proj["blockers"], [], proj)
        self.assertLess(proj["worst_projected_hidden_seconds"], 30.0)

    def test_mode_b_pathological_python_loop_still_hard_blocked(self) -> None:
        # Pathological pure-Python per-origin compute MUST still hit the limits.total_seconds hard block.
        rep = {
            self.bench.task.id: {
                "status": "ok",
                "origins": 100,
                "seconds": 300.0,
                "fit_seconds": 4.0,
                "python_seconds": 290.0,
                "model_tool_seconds": 10.0,
                "warmup_wait_seconds": 0.0,
                "median_ms_per_origin": 500.0,
            }
        }
        proj = _project_hidden_runtime(
            rep,
            [self.bench],
            limits=Limits(total_seconds=300.0),
            mode_b=True,
        )
        self.assertTrue(proj["blockers"], proj)
        self.assertTrue(
            any("隐藏期投影耗时硬拦截" in b and "纯 Python" in b for b in proj["blockers"]),
            proj["blockers"],
        )
        self.assertGreater(proj["worst_projected_hidden_seconds"], 300.0)

    def test_mode_b_uncached_gpu_compute_exceeding_active_budget_hard_blocked(self) -> None:
        # Even when Python is tiny (5s), uncached GPU compute projecting past Mode B active budget
        # (300 + 300 + 300 = 900s) MUST still hard-block!
        rep = {
            self.bench.task.id: {
                "status": "ok",
                "origins": 100,
                "seconds": 405.0,
                "fit_seconds": 2.0,
                "python_seconds": 5.0,
                "model_tool_seconds": 400.0,
                "warmup_wait_seconds": 0.0,
                "median_ms_per_origin": 4000.0,
            }
        }
        proj = _project_hidden_runtime(
            rep,
            [self.bench],
            limits=Limits(total_seconds=300.0),
            mode_b=True,
        )
        self.assertTrue(proj["blockers"], proj)
        self.assertTrue(any("Mode B 活跃计算" in b for b in proj["blockers"]), proj["blockers"])
        self.assertGreater(proj["worst_projected_hidden_active_seconds"], 900.0)

    def test_mode_b_ipc_storm_hard_cap_strictly_preserved(self) -> None:
        # Even with fast Python and healthy active GPU time, >12 calls/origin & >4000 total IPC MUST hard-block.
        rep = {
            self.bench.task.id: {
                "status": "ok",
                "origins": 100,
                "seconds": 634.0,
                "fit_seconds": 4.0,
                "python_seconds": 14.0,
                "model_tool_seconds": 380.0,
                "warmup_wait_seconds": 240.0,
                "median_ms_per_origin": 3.0,
                "ipc_calls": 2000,  # 20 calls/origin -> >4000 hidden IPC calls
            }
        }
        proj = _project_hidden_runtime(
            rep,
            [self.bench],
            limits=Limits(total_seconds=300.0),
            mode_b=True,
        )
        self.assertGreater(proj["worst_ipc_calls_per_origin"], IPC_CALLS_PER_ORIGIN_HARD_CAP)
        self.assertGreater(proj["worst_projected_hidden_ipc"], PROJECTED_HIDDEN_IPC_HARD_CAP)
        self.assertTrue(any("IPC 频次硬拦截" in b for b in proj["blockers"]), proj["blockers"])

    def test_validator_subtracts_warmup_wait_from_slow_no_warmup_and_python_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                artifacts=ArtifactStore(root / "arts"),
            )
            ws = root / "ws"
            fork(inc, ws / "work" / "candidates" / "a")
            tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a",),
                tag="v47_rc8",
                known={},
                smoke=self.bench,
                runtime=_dummy_runtime(root),
                limits=Limits(total_seconds=300.0),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda _k, _p: None,
                generation=2,
                model_context=ctx,
                episode_minutes=35.0,  # slow_no_warmup_cap = 0.15 * 2100 = 315s
            )
            # 500s raw wall = 240s queue wait + 250s active tool + 10s Python -> active 260s <= 315s -> NO block!
            blks_queue, _ = tools._validate_template_runtime_and_quadratic_blockers({
                self.bench.task.id: {
                    "status": "ok",
                    "seconds": 500.0,
                    "warmup_wait_seconds": 240.0,
                    "model_tool_seconds": 250.0,
                    "model_cache_hits": 0,
                }
            })
            self.assertEqual(blks_queue, [], blks_queue)

            # Genuine 500s active uncached tool latency (0s queue wait) -> STILL blocked (> 315s)!
            blks_uncached, _ = tools._validate_template_runtime_and_quadratic_blockers({
                self.bench.task.id: {
                    "status": "ok",
                    "seconds": 500.0,
                    "warmup_wait_seconds": 0.0,
                    "model_tool_seconds": 490.0,
                    "python_seconds": 10.0,
                    "model_cache_hits": 0,
                }
            })
            self.assertTrue(any("密集缓存预热" in b for b in blks_uncached), blks_uncached)

    def test_check_candidate_mode_b_passes_chronos_with_warmup_wait(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                artifacts=ArtifactStore(root / "arts"),
            )
            ws = root / "ws"
            fork(inc, ws / "work" / "candidates" / "a")
            (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "MODE_B_MARK = 1\ndef build(): return MODE_B_MARK\nclass Predictor: pass\n",
                encoding="utf-8",
            )
            (ws / "work" / "proposals" / "a.md").write_text(
                "# Proposal a\n\nAdd masked pretrained covariate blend with dense stage warmup cache.\n" * 3,
                encoding="utf-8",
            )
            tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a",),
                tag="v47_chk",
                known={behavior_digest(inc): "incumbent"},
                smoke=self.bench,
                runtime=_dummy_runtime(root),
                limits=Limits(total_seconds=300.0),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda _k, _p: None,
                generation=2,
                model_context=ctx,
                episode_minutes=35.0,
            )
            inc_rep = {
                self.bench.task.id: {
                    "status": "ok",
                    "score": 0.15,
                    "coverage": 1.0,
                    "origins": 100,
                    "seconds": 2.0,
                    "python_seconds": 2.0,
                    "fit_seconds": 0.2,
                }
            }
            cand_rep = {
                self.bench.task.id: {
                    "status": "ok",
                    "score": 0.46,
                    "coverage": 1.0,
                    "origins": 100,
                    "seconds": 634.0,
                    "fit_seconds": 4.0,
                    "python_seconds": 14.0,
                    "model_tool_seconds": 380.0,
                    "warmup_wait_seconds": 240.0,
                    "median_ms_per_origin": 3.0,
                    "model_cache_hits": 99,
                    "model_cache_misses": 1,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                chk = tools.check_candidate("a")
            self.assertTrue(chk["ok"], chk.get("problems"))
            self.assertFalse(any("隐藏期投影耗时硬拦截" in p for p in chk.get("problems", ())))


# ---------------------------------------------------------------------------
# 2. V47-RC-9: Proactive Short-Panel Structural Steering & Zero-Artifact Advisory
# ---------------------------------------------------------------------------


class TestV47RC9ZeroArtifactAndShortPanelSteering(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = synthetic_bench(frame=synthetic_frame(days=30, seed=91))
        self.short_item = _short_prefix_item(self.bench, seg_len=12)
        self.long_item = _short_prefix_item(self.bench, seg_len=60)

    def _assert_strictly_agnostic(self, text: str) -> None:
        low = text.lower()
        for tok in _FORBIDDEN_AGNOSTIC_TOKENS:
            self.assertNotIn(tok, low, f"Forbidden token {tok!r} leaked into advisory: {text}")

    def test_short_panel_structural_steering_activates_from_data_shape_at_zero_artifacts(self) -> None:
        # Short panel with ZERO artifacts -> structural_active=True, active=False (no hard ban on 1st seq)
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=self.short_item):
            st_zero = _detect_short_panel_sequence_steering(
                benches=[self.bench],
                artifacts=[],
                enabled_tabular_trainers=["builtin_ridge_mlp", "tabm"],
            )
        self.assertFalse(st_zero["active"])
        self.assertTrue(st_zero["structural_active"])
        self.assertTrue(st_zero["is_short_panel"])
        self.assertEqual(st_zero["steering_mode"], "proactive_short_panel")
        self.assertLessEqual(st_zero["max_p90_segment_len"], SHORT_PANEL_MAX_P90_SEGMENT_LEN)
        self.assertEqual(st_zero["recommended_trainer_interfaces"], ["tabular"])
        self.assertIn("tabm", st_zero["recommended_trainers"])
        self.assertIsNone(st_zero["advisory"])
        self.assertTrue(st_zero["structural_advisory"])
        self._assert_strictly_agnostic(str(st_zero["structural_advisory"]))

        # Long panel with ZERO artifacts -> both active and structural_active are False
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=self.long_item):
            st_long = _detect_short_panel_sequence_steering(
                benches=[self.bench],
                artifacts=[],
                enabled_tabular_trainers=["builtin_ridge_mlp", "tabm"],
            )
        self.assertFalse(st_long["active"])
        self.assertFalse(st_long["structural_active"])
        self.assertFalse(st_long["is_short_panel"])
        self.assertEqual(st_long["steering_mode"], "none")
        self.assertIsNone(st_long["structural_advisory"])

    def test_list_model_tools_surfaces_short_panel_and_zero_artifact_advisory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                    model_acquire_enabled=False,
                    model_device="cpu",
                ),
                run_id="evo:v47_rc9",
                generation=2,
                artifacts=art_store,
            )
            inc = resolve("seed")
            ws = root / "ws"
            fork(inc, ws / "work" / "candidates" / "a")
            tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a",),
                tag="v47_rc9",
                known={},
                smoke=self.bench,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda _k, _p: None,
                generation=2,
                model_context=ctx,
            )
            fake_caps = {"model_runtime_ready": True, "hardware": {"effective_device": "cpu"}, "models": {}}

            # 1) Short panel + gen=2 + 0 artifacts -> BOTH short_panel_advisory & zero_artifact_advisory
            with (
                patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=self.short_item),
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
            ):
                listed = tools.list_model_tools()
            self.assertTrue(listed.get("needs_zero_artifact_nudge"))
            self.assertTrue(listed.get("zero_artifact_advisory"))
            self.assertTrue(listed.get("short_panel_advisory"))
            self._assert_strictly_agnostic(str(listed["zero_artifact_advisory"]))
            self._assert_strictly_agnostic(str(listed["short_panel_advisory"]))
            sp_meta = listed.get("short_panel_sequence_steering") or {}
            self.assertTrue(sp_meta.get("structural_active"))
            self.assertFalse(sp_meta.get("active"))
            tab_rows = [t for t in listed["trainers"] if t.get("interface") == "tabular"]
            seq_rows = [t for t in listed["trainers"] if t.get("interface") == "sequence"]
            self.assertTrue(tab_rows)
            self.assertTrue(all(t.get("short_panel_recommended") for t in tab_rows))
            # At 0 falsified seq models, sequence trainers are NOT marked discouraged yet
            self.assertFalse(any(t.get("short_panel_discouraged") for t in seq_rows))

            # 2) Long panel + gen=2 + 0 artifacts (gh1_mode_b case) -> zero_artifact_advisory only
            with (
                patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=self.long_item),
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
            ):
                listed_long = tools.list_model_tools()
            self.assertTrue(listed_long.get("needs_zero_artifact_nudge"))
            self.assertTrue(listed_long.get("zero_artifact_advisory"))
            self._assert_strictly_agnostic(str(listed_long["zero_artifact_advisory"]))
            self.assertNotIn("short_panel_advisory", listed_long)

            # 3) Short panel + gen=1 + 0 artifacts -> short_panel_advisory present, zero_artifact_nudge OFF
            tools.generation = 1
            with (
                patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=self.short_item),
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
            ):
                listed_g1 = tools.list_model_tools()
            self.assertTrue(listed_g1.get("short_panel_advisory"))
            self.assertNotIn("needs_zero_artifact_nudge", listed_g1)
            self.assertNotIn("zero_artifact_advisory", listed_g1)

            # 4) Once >=1 artifact exists at gen=2 -> zero_artifact_nudge clears cleanly!
            tools.generation = 2
            w_p = root / "w0.npz"
            np.savez(w_p, w=np.zeros((2,), dtype=np.float32))
            art_store.save(
                name="tab_first",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights=w_p,
                config={"action_policy": {"*": {"u": "positive"}}},
                feature_schema={},
                train_tasks=[self.bench.task.id],
                metrics={"blend_uq_gain": 0.01},
                created_by_run="evo:v47_rc9",
                created_by_gen=2,
            )
            with (
                patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=self.short_item),
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
            ):
                listed_with_art = tools.list_model_tools()
            self.assertNotIn("needs_zero_artifact_nudge", listed_with_art)
            self.assertNotIn("zero_artifact_advisory", listed_with_art)
            self.assertTrue(listed_with_art.get("short_panel_advisory"))

    def test_brief_surfaces_zero_artifact_and_short_panel_under_10k_budget(self) -> None:
        self.assertTrue(_needs_zero_artifact_nudge(mode_b=True, training_enabled=True, generation=2, artifact_count=0))
        self.assertFalse(_needs_zero_artifact_nudge(mode_b=True, training_enabled=True, generation=1, artifact_count=0))
        self.assertFalse(_needs_zero_artifact_nudge(mode_b=True, training_enabled=True, generation=3, artifact_count=1))
        self.assertFalse(
            _needs_zero_artifact_nudge(mode_b=False, training_enabled=True, generation=3, artifact_count=0)
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            all_b = [synthetic_bench(frame=synthetic_frame(days=30, seed=10 + i)) for i in range(6)]
            tasks = [b.task for b in all_b]
            benches = {b.task.id: b for b in all_b}
            suite = SuiteSpec(
                id="v47.brief@1",
                title="V47 Brief",
                train=tuple(t.id for t in tasks),
                holdout=(),
                gates=SuiteGates(
                    confidence=0.95,
                    min_delta=0.005,
                    task_cap=0.05,
                    require_probes=True,
                    min_probe_pass_rate=0.70,
                ),
            )
            inc = resolve("seed")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                    model_device="cpu",
                ),
                run_id="evo:v47_brief",
                generation=3,
                artifacts=ArtifactStore(root / "arts"),
            )
            common_kw = dict(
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
                model_artifact_count=0,
                has_acquired_resources=True,
                model_acquire_enabled=True,
                stagnant_rounds=2,
                acquired_resource_count=1,
                agent_local_baseline={"suite.t0": 0.22},
                has_sibling_screens=True,
                unused_acquired_packages=["custom_pkg==1.0.0"],
                is_model_family_branch=True,
            )

            # 1) Worst-case Mode B brief with short panel (p90=12) + gen=3 + 0 artifacts:
            #    MUST surface combined advisory AND stay strictly <= 10,000 chars!
            with patch("ecogym.evolution.evolver._compute_benches_max_p90_segment_len", return_value=12.0):
                md_sp_zero = brief(generation=3, **common_kw)
            self.assertIn("短面板零制品提示", md_sp_zero)
            self.assertIn("train_standalone_model", md_sp_zero)
            self.assertLessEqual(len(md_sp_zero), 10_000, f"Mode B brief exceeded 10k chars: {len(md_sp_zero)}")

            # 2) Mode B brief with short panel (p90=12) + gen=1 + 0 artifacts -> proactive short-panel hint only
            with patch("ecogym.evolution.evolver._compute_benches_max_p90_segment_len", return_value=12.0):
                md_sp_g1 = brief(generation=1, **common_kw)
            self.assertIn("短面板提示", md_sp_g1)
            self.assertNotIn("短面板零制品提示", md_sp_g1)
            self.assertLessEqual(len(md_sp_g1), 10_000, f"Mode B G1 brief exceeded 10k chars: {len(md_sp_g1)}")

            # 3) Mode B brief with long panel (p90=60) + gen=3 + 0 artifacts (gh1_mode_b replay)
            with patch("ecogym.evolution.evolver._compute_benches_max_p90_segment_len", return_value=60.0):
                md_lp_zero = brief(generation=3, **common_kw)
            self.assertIn("Mode B 零制品提示", md_lp_zero)
            self.assertNotIn("短面板", md_lp_zero)
            self.assertLessEqual(len(md_lp_zero), 10_000, f"Mode B LP brief exceeded 10k chars: {len(md_lp_zero)}")

            # 4) Mode B brief with artifacts >= 1 on long panel -> NO zero-artifact nudge
            with patch("ecogym.evolution.evolver._compute_benches_max_p90_segment_len", return_value=60.0):
                md_has_art = brief(generation=3, **{**common_kw, "model_artifact_count": 2})
            self.assertNotIn("零制品提示", md_has_art)
            self.assertLessEqual(len(md_has_art), 10_000)


# ---------------------------------------------------------------------------
# 3. V47-RC-13 (V46-ZHI-5): Evolver Warning Parity Fixes
# ---------------------------------------------------------------------------


class TestV47RC13EvolverWarningParity(unittest.TestCase):
    def test_effective_outer_episode_probe_target_caps_with_ratchet_cap(self) -> None:
        gates_cal = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        ep_req, tol, rcap = _effective_outer_episode_probe_target(1.0, suite_gates=gates_cal)
        self.assertEqual(ep_req, CALIBRATED_PROBE_RATCHET_CAP)
        self.assertEqual(ep_req, 0.90)
        self.assertAlmostEqual(tol, 0.02)
        self.assertAlmostEqual(rcap, 0.90)

        # Mid-range incumbent (0.85 - 0.02 = 0.83 < 0.90) uses 0.83
        ep_req_mid, _, _ = _effective_outer_episode_probe_target(0.85, suite_gates=gates_cal)
        self.assertAlmostEqual(ep_req_mid or 0.0, 0.83, places=4)

        # Suite whose explicit min_probe_pass_rate > 0.90 honors max(min_rate, ratchet_cap)
        gates_high = SuiteGates(require_probes=True, min_probe_pass_rate=0.95, probe_regression_tol=0.02)
        ep_req_hi, _, rcap_hi = _effective_outer_episode_probe_target(1.0, suite_gates=gates_high)
        self.assertAlmostEqual(ep_req_hi or 0.0, 0.95, places=4)
        self.assertAlmostEqual(rcap_hi, 0.95, places=4)

        # Missing inc_ep_rate -> None
        ep_req_none, _, _ = _effective_outer_episode_probe_target(None, suite_gates=gates_cal)
        self.assertIsNone(ep_req_none)

    def test_check_candidate_probe_warning_respects_ratchet_cap_gh1_a_replay(self) -> None:
        n = 35 * 24
        rng = np.random.default_rng(131)
        hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
        x_act = rng.uniform(0.0, 2.0, size=n).astype(np.float64)
        y_main = (10.0 - 0.8 * x_act + rng.normal(0.0, 0.2, size=n)).astype(np.float64)
        frame = Frame.build(
            "ds_pr",
            "1h",
            [("A", hours, {"y_main": y_main, "x_act": x_act})],
            {"y_main": ColumnSpec("y_main", "state", "u"), "x_act": ColumnSpec("x_act", "action", "u")},
        )
        task = synthetic_task(
            id="v47.probe@1",
            dataset="ds_pr",
            targets=(Target("y_main", 1.0, lo=0.0, hi=30.0),),
            horizons=(1, 6),
            exogenous_roles=("action",),
            known_future_roles=("action",),
            probes=(
                {
                    "name": "act_lowers_y",
                    "column": "x_act",
                    "target": "y_main",
                    "delta": 1.0,
                    "expected_sign": -1,
                    "horizons": (1,),
                    "min_compliance": 0.75,
                },
            ),
        )
        bench = synthetic_bench(task=task, frame=frame)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        ev_inc = _make_eval_for_stage(bench, gain=0.22)
        ev_cand = _make_eval_for_stage(bench, gain=0.30)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = store(_make_custom_harness(
                root / "inc",
                name="inc",
                summary="non-naive incumbent",
                predictor_src="ALPHA = 1.0\nclass Predictor: pass\n",
            ))
            ws = root / "ws"
            fork(inc, ws / "work" / "candidates" / "a")
            (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "ALPHA = 1.0\ndef helper(x): return x * 0.5\nclass Predictor: pass\n",
                encoding="utf-8",
            )
            (ws / "work" / "proposals" / "a.md").write_text(
                "# Candidate a\n\nAdd nonlinear helper residual with calibrated probe alignment.\n" * 3,
                encoding="utf-8",
            )
            tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a",),
                tag="v47_pr",
                known={behavior_digest(inc): "incumbent"},
                smoke=bench,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda _k, _p: None,
                generation=3,
                suite_gates=gates,
                incumbent_episode_probe_rate=1.0,  # 100% episode probes -> old code falsely warned < 98%!
            )
            inc_rep = {
                bench.task.id: {
                    **report_of(bench, ev_inc, Run(np.empty(0), "ok", [], 0.01, 0.05, "")),
                    "probes": {
                        "passed": True,
                        "probe_pass_rate": 0.90,
                        "total_probes": 40,
                        "passed_probes": 36,
                        "sample_size": 24,
                    },
                }
            }

            # Case 1 (gh1_a #549/#884 replay): cand local probe = 97.5% (>= 90% ratchet cap) -> NO false warning!
            cand_rep_975 = {
                bench.task.id: {
                    **report_of(bench, ev_cand, Run(np.empty(0), "ok", [], 0.01, 0.05, "")),
                    "probes": {
                        "passed": False,
                        "probe_pass_rate": 0.975,
                        "total_probes": 40,
                        "passed_probes": 39,
                        "failed_probes": ["p_edge"],
                        "sample_size": 24,
                    },
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_975),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                chk_975 = tools.check_candidate("a")
            self.assertTrue(chk_975["ok"], chk_975.get("problems"))
            self.assertIsNotNone(chk_975["smoke"].get("probe_gate"))
            self.assertFalse(
                any("反事实探针回合参考提醒" in w for w in chk_975.get("warnings", ())),
                chk_975.get("warnings"),
            )

            # Case 2: cand local probe = 85.0% (< 90% outer ratchet cap, passes screen gate anchored at 85%):
            # MUST emit accurate warning citing 90.0% (capped by CALIBRATED_PROBE_RATCHET_CAP), NOT 98.0%!
            inc_rep_85 = {
                bench.task.id: {
                    **report_of(bench, ev_inc, Run(np.empty(0), "ok", [], 0.01, 0.05, "")),
                    "probes": {
                        "passed": True,
                        "probe_pass_rate": 0.85,
                        "total_probes": 40,
                        "passed_probes": 34,
                        "sample_size": 24,
                    },
                }
            }
            cand_rep_85 = {
                bench.task.id: {
                    **report_of(bench, ev_cand, Run(np.empty(0), "ok", [], 0.01, 0.05, "")),
                    "probes": {
                        "passed": False,
                        "probe_pass_rate": 0.85,
                        "total_probes": 40,
                        "passed_probes": 34,
                        "failed_probes": ["p_edge"],
                        "sample_size": 24,
                    },
                }
            }
            tools._judged.clear()
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep_85),
                patch.object(tools, "_judge_template", return_value=cand_rep_85),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                chk_85 = tools.check_candidate("a")
            self.assertTrue(chk_85["ok"], chk_85.get("problems"))
            ep_warns = [w for w in chk_85.get("warnings", ()) if "反事实探针回合参考提醒" in w]
            self.assertEqual(len(ep_warns), 1, chk_85.get("warnings"))
            self.assertIn("90.0%", ep_warns[0])
            self.assertNotIn("98.0%", ep_warns[0])

    def test_relay_stage2_scalar_only_compares_against_incumbent_not_stage1_base(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=40, seed=139))
        stg = bench.stage(LOCAL_STAGE)

        def _fake_judge(b, program_dir, stage_name, runtime, **kwargs):
            del stage_name, runtime, kwargs
            src = (Path(program_dir) / "predictor.py").read_text(encoding="utf-8")
            if "MAX_DEPTH = 2" in src:
                gain = 0.35
            elif "HGBDT" in src:
                gain = 0.30
            elif "ALPHA = 2.5" in src:
                gain = 0.24
            else:
                gain = 0.20
            pred = stg.baseline + gain * (stg.observed - stg.baseline)
            ev = Evaluation(Genome(f"g{gain}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
            return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev

        inc_src = "ALPHA = 1.0\nclass Predictor:\n    def fit(self, x): return x * ALPHA\n"
        r1_hgbdt_src = (
            "ALPHA = 1.0\nMAX_DEPTH = 4\nLR = 0.08\n"
            "def _hgbdt_residual(x): return x * LR  # HGBDT\n"
            "class Predictor:\n    def fit(self, x): return x * ALPHA + _hgbdt_residual(x)\n"
        )
        r2_hgbdt_reg_src = (
            "ALPHA = 1.0\nMAX_DEPTH = 2\nLR = 0.05\n"
            "def _hgbdt_residual(x): return x * LR  # HGBDT\n"
            "class Predictor:\n    def fit(self, x): return x * ALPHA + _hgbdt_residual(x)\n"
        )
        r1_scalar_src = "ALPHA = 2.0\nclass Predictor:\n    def fit(self, x): return x * ALPHA\n"
        r2_scalar_src = "ALPHA = 2.5\nclass Predictor:\n    def fit(self, x): return x * ALPHA\n"

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(
                _make_custom_harness(root / "inc", name="g2a", summary="pure linear ridge", predictor_src=inc_src)
            )
            r1_hgbdt = store(
                _make_custom_harness(
                    root / "r1c", name="g3r1c", summary="added HGBDT residual", predictor_src=r1_hgbdt_src
                )
            )
            r1_scalar = store(
                _make_custom_harness(root / "r1a", name="g3r1a", summary="scalar tweak r1", predictor_src=r1_scalar_src)
            )

            ws = root / "ws_relay"
            for cname in ("a", "b"):
                fork(inc, ws / "work" / "candidates" / cname)
            (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a", "b"),
                tag="v47_r2",
                known={behavior_digest(inc): "incumbent"},
                smoke=bench,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda _k, _p: None,
                generation=3,
                stage_prefix="r2-b2",
                relay_stage=2,
                archived={"g3r1c": r1_hgbdt, "g3r1a": r1_scalar},
            )

            # 1) gh1_mode_a #884 replay: stage-2 tunes HGBDT scalars on top of stage-1 g3r1c.
            #    Relative to incumbent (pure linear ridge), this added HGBDT -> scalar_only MUST be False!
            tools.reset_candidate("a", "g3r1c")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                r2_hgbdt_reg_src, encoding="utf-8"
            )
            (ws / "work" / "proposals" / "a.md").write_text(
                "# g3r2b\n\nRegularize HGBDT non-action residual stack from g3r1c over linear incumbent.\n" * 2,
                encoding="utf-8",
            )

            # 2) Genuine scalar-only relay: stage-1 only tweaked ALPHA 1.0->2.0, stage-2 tweaked 2.0->2.5.
            #    Relative to incumbent, STILL scalar_only=True!
            tools.reset_candidate("b", "g3r1a")
            (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                r2_scalar_src, encoding="utf-8"
            )
            (ws / "work" / "proposals" / "b.md").write_text(
                "# g3r2a\n\nAdjust ridge regularization scalar ALPHA from 2.0 to 2.5.\n" * 2,
                encoding="utf-8",
            )

            with (
                patch.object(evolver_mod, "judge_program", side_effect=_fake_judge),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                chk_hgbdt = tools.check_candidate("a")
                chk_scalar = tools.check_candidate("b")

            self.assertTrue(chk_hgbdt["ok"], chk_hgbdt.get("problems"))
            self.assertFalse(chk_hgbdt["scalar_only"])
            self.assertFalse(
                any("纯标量常数微调" in w for w in chk_hgbdt.get("warnings", ())),
                chk_hgbdt.get("warnings"),
            )

            self.assertTrue(chk_scalar["ok"], chk_scalar.get("problems"))
            self.assertTrue(chk_scalar["scalar_only"])
            self.assertTrue(
                any("纯标量常数微调" in w for w in chk_scalar.get("warnings", ())),
                chk_scalar.get("warnings"),
            )

            # 3) Non-relay archived stepping stone (relay_stage=None, stage_prefix="", base="old-g1a"):
            #    scalar tweak on prior-gen stepping stone MUST still flag scalar_only=True!
            ws_nonrelay = root / "ws_nonrelay"
            fork(inc, ws_nonrelay / "work" / "candidates" / "a")
            (ws_nonrelay / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            tools_nr = EvolverTools(
                root=ws_nonrelay,
                incumbent=inc,
                names=("a",),
                tag="v47_nr",
                known={behavior_digest(inc): "incumbent"},
                smoke=bench,
                runtime=_dummy_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda _k, _p: None,
                generation=3,
                archived={"old-g1a": r1_hgbdt},
            )
            tools_nr.reset_candidate("a", "old-g1a")
            (ws_nonrelay / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                r2_hgbdt_reg_src, encoding="utf-8"
            )
            (ws_nonrelay / "work" / "proposals" / "a.md").write_text(
                "# nr_a\n\nScalar retune on prior-generation archived stepping stone old-g1a.\n" * 2,
                encoding="utf-8",
            )
            with (
                patch.object(evolver_mod, "judge_program", side_effect=_fake_judge),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                chk_nr = tools_nr.check_candidate("a")
            self.assertTrue(chk_nr["ok"], chk_nr.get("problems"))
            self.assertTrue(chk_nr["scalar_only"])


# ---------------------------------------------------------------------------
# 4. Core Purity Guard (INV-2)
# ---------------------------------------------------------------------------


class TestV47WSECorePurity(unittest.TestCase):
    def test_validate_core_purity_clean(self) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        from scripts.build_colab_release import validate_core_purity

        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
