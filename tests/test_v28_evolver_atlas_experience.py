"""V28 regression & offline-replay tests for evolver, atlas, and experience attribution.

Covers:
1. [P0-3] Empty local stages (n=0 / stage_origins == 0): diagnostic_status='skipped_empty',
   no fail-closed deadlock when incumbent also has stage_origins == 0, strict fail-closed when
   stage_origins > 0, and exclusion of empty stages from suite_score / local_score / screen_templates.
2. [P1-2] Zero-skill cell collapse gate: downgrade 25%-75% zero cells to warning on clearly improving
   tasks over naive/weak incumbents (t_sc >= inc_sc + 0.01, coverage == 1.0, zero errors) while
   retaining hard blocks for >75%, coverage < 1.0, errors, non-improving tasks, or strong incumbents.
3. [P1/P2] Mode B legacy vs current-contract artifact separation & untested Discovery blueprint tracking,
   shrinkage_alert Mode B directive, est_holdout_gain display in screen_templates & prompt, and
   parallel-beam sibling_screens_path JSONL coordination (Contract #3).
4. [P1] Stochastic incumbent-crash TRADE_OFF_SPECIALIST misattribution fix in experience.py
   (including gh1_mode_b Gen 7 DeepGreens offline replay).
5. [P2-2] atlas.py excluding calendar and bounded [-1.01, 1.01] periodic trig basis columns
   (doy_cos, doy_sin, tod_cos, tod_sin, *_cos, *_sin) from _is_monotone_cumulative.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits
from ecogym.evaluation.harness import Bench
from ecogym.evolution import atlas as atlas_mod
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import experience as experience_mod
from ecogym.evolution.atlas import _is_monotone_cumulative, build_data_atlas
from ecogym.evolution.evolver import (
    CURRENT_ARTIFACT_CONTRACT_VERSION,
    EvolverSettings,
    EvolverTools,
    _append_sibling_screen_entries,
    _augment_model_artifacts_md,
    _classify_artifact_contract,
    _estimate_shrinkage_discounted_holdout_gain,
    _read_sibling_screen_entries,
    _zero_skill_cell_collapse_split,
    _zero_skill_cell_collapse_tasks,
    evaluate_program_diagnostics,
    run_evolver,
)
from ecogym.evolution.experience import (
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_TRADE_OFF_SPECIALIST,
    _classify_verdict,
    build_attribution_records,
    build_experience_artifacts,
)
from ecogym.harness import fork, seed, store
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    suite_gates: SuiteGates | None = None,
    sibling_screens_path: Path | None = None,
    branch_id: str = "",
    trailing_shrinkage: float | None = None,
) -> EvolverTools:
    seed_h = seed()
    work = root / "work"
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    (work / "evidence").mkdir(parents=True, exist_ok=True)
    fork(seed_h, work / "candidates" / "a")
    (work / "proposals" / "a.md").write_text(
        "---\nbase: incumbent\nmechanism_tags: [v28_test]\n---\n"
        "# 候选 a\n\n## 起点\nincumbent\n\n## 改了什么\n引入数据驱动特征与收缩。\n\n"
        "## 依据\n实证检验。\n\n## 预期\n提升本地与隐藏期得分。\n\n## 风险\n无。\n",
        encoding="utf-8",
    )

    return EvolverTools(
        root=root,
        incumbent=seed_h,
        names=("a",),
        tag="v28test",
        smoke=benches[0],
        others=tuple(benches[1:]),
        runtime=None,  # type: ignore[arg-type]
        limits=Limits(),
        forbidden=(),
        deadline=9e12,
        usage=lambda: {},
        event=lambda _k, _b: None,
        generation=1,
        suite_gates=suite_gates,
        sibling_screens_path=sibling_screens_path,
        branch_id=branch_id,
        trailing_shrinkage=trailing_shrinkage,
    )


def _patch_template(cand_dir: Path, tag: str) -> None:
    pred = cand_dir / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + f"\n# {tag}\n_V28_MARKER = {tag!r}\n", encoding="utf-8")


def _make_report(
    *,
    score: float,
    coverage: float = 1.0,
    origins: int = 50,
    status: str = "ok",
    cell_skills: list[float] | None = None,
    diagnostics: dict | None = None,
    errors: list[str] | None = None,
    model_tool_error_count: int = 0,
) -> dict:
    skills = cell_skills if cell_skills is not None else [score] * 9
    cells = [
        {
            "cell": f"t{i // 3}@{(i % 3) + 1}",
            "skill": s,
            "eligible": origins,
            "n": origins if coverage > 0 else 0,
        }
        for i, s in enumerate(skills)
    ]
    out = {
        "status": status,
        "score": score,
        "coverage": coverage,
        "origins": origins,
        "fit_seconds": 0.1,
        "seconds": 0.4,
        "errors": list(errors or ()),
        "stderr": "",
        "cells": cells,
        "forecast_digest": f"fd_{score}_{origins}_{len(cells)}",
    }
    if diagnostics is not None:
        out["diagnostics"] = diagnostics
    if model_tool_error_count > 0:
        out["model_tool_error_count"] = model_tool_error_count
        out["model_tool_errors"] = ["mock_rpc_error"]
    return out


# =============================================================================
# 1. [P0-3] Empty-Stage Diagnostics Deadlock & -1.0 Score Pollution
# =============================================================================


class TestEmptyStageDiagnosticsAndScorePollution(unittest.TestCase):
    def test_evaluate_program_diagnostics_empty_stage_stamps_skipped_empty(self) -> None:
        fake_task = SimpleNamespace(id="aquatics.neon.lakes@1:NEON_BLWA", diagnostics={"water_physics": {}})
        called = False

        def _should_not_be_needed(_ev):
            nonlocal called
            called = True
            return {
                "count": 1,
                "diagnostics": {
                    "water_physics": {
                        "passed": True,
                        "pre_clip": {"n": 0, "violation_rate": float("nan"), "passed": True},
                    }
                },
            }

        fake_bench = SimpleNamespace(task=fake_task, evaluate_diagnostics=_should_not_be_needed)

        # Case 1: evaluation.stage.size == 0 -> immediately stamps skipped_empty, never "ok" with NaN
        empty_stage = SimpleNamespace(size=0)
        empty_eval = SimpleNamespace(stage=empty_stage)
        dsum = evaluate_program_diagnostics(fake_bench, empty_eval)  # type: ignore[arg-type]
        assert dsum is not None
        assert dsum["diagnostic_status"] == "skipped_empty"
        assert dsum["passed"] is True
        assert dsum["violation_rate"] is None
        assert dsum["stage_origins"] == 0
        assert dsum["n_checked"] == 0
        assert called is False

        # Case 2: stage size unknown but raw_diag has n=0 and NaN violation_rate -> skipped_empty (never "ok")
        unknown_stage_eval = SimpleNamespace(stage=SimpleNamespace())
        dsum2 = evaluate_program_diagnostics(fake_bench, unknown_stage_eval)  # type: ignore[arg-type]
        assert dsum2 is not None
        assert dsum2["diagnostic_status"] == "skipped_empty"
        assert dsum2["violation_rate"] is None
        assert dsum2["n_checked"] == 0
        assert called is True

        # Case 3: non-empty stage with valid finite violation_rate -> diagnostic_status == "ok"
        ok_bench = SimpleNamespace(
            task=fake_task,
            evaluate_diagnostics=lambda _ev: {
                "count": 1,
                "diagnostics": {
                    "water_physics": {
                        "passed": True,
                        "pre_clip": {"n": 117, "violation_rate": 0.0, "passed": True},
                    }
                },
            },
        )
        ok_eval = SimpleNamespace(stage=SimpleNamespace(size=117))
        dsum_ok = evaluate_program_diagnostics(ok_bench, ok_eval)  # type: ignore[arg-type]
        assert dsum_ok is not None
        assert dsum_ok["diagnostic_status"] == "ok"
        assert dsum_ok["violation_rate"] == 0.0
        assert dsum_ok["stage_origins"] == 117
        assert dsum_ok["n_checked"] == 117

    def test_lake1_mode_b_n0_replay_no_deadlock_and_no_neg1_score_pollution(self) -> None:
        """Offline replay of lake1_mode_b: 4 valid NEON sites + 4 empty (n=0) NEON sites."""

        site_specs = [
            ("aquatics.neon.lakes@1", 117),
            ("aquatics.neon.lakes@1:NEON_FLNT", 45),
            ("aquatics.neon.lakes@1:NEON_PRPO", 7),
            ("aquatics.neon.lakes@1:NEON_SUGG", 118),
            ("aquatics.neon.lakes@1:NEON_BLWA", 0),
            ("aquatics.neon.lakes@1:NEON_CRAM", 0),
            ("aquatics.neon.lakes@1:NEON_LIRO", 0),
            ("aquatics.neon.lakes@1:NEON_TOMB", 0),
        ]
        benches = []
        for idx, (tid, _orig) in enumerate(site_specs):
            t = synthetic_task(id=tid, dataset="neon", diagnostics={"water_physics": {"id": "water_physics"}})
            benches.append(synthetic_bench(task=t, frame=synthetic_frame(days=20, seed=10 + idx)))

        gates = SuiteGates(max_diagnostic_violation_rate=0.05)
        diag_ok = {"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"}
        diag_empty = {
            "count": 1,
            "passed": True,
            "violation_rate": None,
            "diagnostic_status": "skipped_empty",
            "stage_origins": 0,
            "n_checked": 0,
        }

        inc_reports = {}
        cand_reports = {}
        valid_scores = {
            "aquatics.neon.lakes@1": 0.03419,
            "aquatics.neon.lakes@1:NEON_FLNT": 0.056163,
            "aquatics.neon.lakes@1:NEON_PRPO": 0.012158,
            "aquatics.neon.lakes@1:NEON_SUGG": 0.015000,
        }
        for tid, orig in site_specs:
            if orig > 0:
                inc_reports[tid] = _make_report(
                    score=0.0, coverage=1.0, origins=orig, cell_skills=[0.0] * 9, diagnostics=diag_ok
                )
                # 4/9 = 44% zero-skill shrinkage cells on improving tasks -> downgraded to warning (P1-2)
                sc = valid_scores[tid]
                cand_reports[tid] = _make_report(
                    score=sc,
                    coverage=1.0,
                    origins=orig,
                    cell_skills=[sc * 1.8] * 5 + [0.0] * 4,
                    diagnostics=diag_ok,
                )
            else:
                inc_reports[tid] = _make_report(
                    score=-1.0, coverage=0.0, origins=0, cell_skills=[float("nan")] * 9, diagnostics=diag_empty
                )
                cand_reports[tid] = _make_report(
                    score=-1.0, coverage=0.0, origins=0, cell_skills=[float("nan")] * 9, diagnostics=diag_empty
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=benches, suite_gates=gates)
            _patch_template(tools.work / "candidates" / "a", "lake1_valid_fix")

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "_judge_template", return_value=cand_reports),
            ):
                res = tools.check_candidate("a")

            assert res["ok"] is True, res.get("problems")
            smoke = res["smoke"]
            expected_mean = sum(valid_scores.values()) / len(valid_scores)
            assert math.isclose(smoke["suite_score"], expected_mean, abs_tol=1e-5)
            assert smoke["suite_score"] > 0.02  # NOT -0.488115!
            assert math.isclose(smoke["incumbent_suite_score"], 0.0, abs_tol=1e-6)
            assert sorted(smoke["skipped_empty_tasks"]) == [
                "aquatics.neon.lakes@1:NEON_BLWA",
                "aquatics.neon.lakes@1:NEON_CRAM",
                "aquatics.neon.lakes@1:NEON_LIRO",
                "aquatics.neon.lakes@1:NEON_TOMB",
            ]
            assert smoke["diagnostics"]["passed"] is True
            assert sorted(smoke["diagnostics"]["skipped_empty_tasks"]) == smoke["skipped_empty_tasks"]

            # Also verify screen_templates handles empty stages cleanly without marking variant failed
            v_dir = tools.work / "variants" / "v_lake1"
            v_dir.mkdir(parents=True, exist_ok=True)
            for p in (tools.work / "candidates" / "a" / "template").iterdir():
                if p.is_file():
                    (v_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "incumbent_pre_smoke", return_value={}),
                patch.object(tools, "_judge_template", return_value=cand_reports),
                patch.object(tools, "_attach_pre_screen", return_value=None),
            ):
                scr = tools.screen_templates(["v_lake1"], scope="full")
            assert math.isclose(scr["incumbent_mean"], 0.0, abs_tol=1e-6)
            v_out = scr["variants"][0]
            assert v_out["status"] == "ok", v_out
            assert math.isclose(v_out["mean"], expected_mean, abs_tol=1e-5)
            assert sorted(v_out["skipped_empty_tasks"]) == smoke["skipped_empty_tasks"]

            # Also verify _persist_near_miss_draft excludes n=0 sites from draft["local_score"]
            cand_reports_sugg_neg = {
                **cand_reports,
                "aquatics.neon.lakes@1:NEON_SUGG": _make_report(
                    score=-0.007431,
                    coverage=1.0,
                    origins=118,
                    cell_skills=[0.02, 0.02, 0.02, 0.02, -0.10, 0.0, 0.0, 0.0, 0.0],
                    diagnostics=diag_ok,
                ),
            }
            draft = tools._persist_near_miss_draft(
                name="a",
                staging=tools.work / "candidates" / "a",
                result={"ok": False, "status": "invalid", "problems": ["dummy"], "smoke": smoke},
                reports=cand_reports_sugg_neg,
            )
            assert draft is not None
            expected_draft_mean = (0.03419 + 0.056163 + 0.012158 - 0.007431) / 4.0
            assert math.isclose(draft["local_score"], expected_draft_mean, abs_tol=1e-5)
            assert sorted(draft["skipped_empty_tasks"]) == smoke["skipped_empty_tasks"]

    def test_diagnostics_strictly_fail_closed_when_stage_origins_positive(self) -> None:
        """Whenever stage_origins > 0, missing / error / skipped_empty diagnostics MUST fail closed."""

        t1 = synthetic_task(id="aquatics.neon.lakes@1:NEON_BARC", dataset="neon", diagnostics={"wp": {"id": "wp"}})
        b1 = synthetic_bench(task=t1, frame=synthetic_frame(days=20, seed=21))
        gates = SuiteGates(max_diagnostic_violation_rate=0.05)

        diag_ok = {"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok", "stage_origins": 117}
        inc_rep = {t1.id: _make_report(score=0.0, coverage=1.0, origins=117, diagnostics=diag_ok)}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1], suite_gates=gates)
            _patch_template(tools.work / "candidates" / "a", "fail_closed_nonzero")

            # 1) stage_origins == 117 > 0 yet diagnostic_status == "skipped_empty" -> MUST block!
            bad_skipped = {
                t1.id: _make_report(
                    score=0.05,
                    coverage=1.0,
                    origins=117,
                    diagnostics={
                        "count": 1,
                        "passed": True,
                        "violation_rate": None,
                        "diagnostic_status": "skipped_empty",
                        "stage_origins": 117,
                        "n_checked": 0,
                    },
                )
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=bad_skipped),
            ):
                r1 = tools.check_candidate("a")
            assert r1["ok"] is False
            assert any("模板诊断门控未通过" in p for p in r1["problems"]), r1["problems"]

            # 2) stage_origins == 117 > 0 and diagnostic_status == "error" -> MUST block!
            bad_err = {
                t1.id: _make_report(
                    score=0.05,
                    coverage=1.0,
                    origins=117,
                    diagnostics={
                        "count": 1,
                        "passed": False,
                        "violation_rate": None,
                        "diagnostic_status": "error",
                        "error": "diagnostic_error_RuntimeError",
                    },
                )
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=bad_err),
            ):
                r2 = tools.check_candidate("a")
            assert r2["ok"] is False
            assert any("模板诊断门控未通过" in p for p in r2["problems"]), r2["problems"]

            # 3) Candidate claims origins=0 skipped_empty while incumbent has origins=117 > 0 -> MUST block!
            cand_mismatch = {
                t1.id: _make_report(
                    score=-1.0,
                    coverage=0.0,
                    origins=0,
                    diagnostics={
                        "count": 1,
                        "passed": True,
                        "violation_rate": None,
                        "diagnostic_status": "skipped_empty",
                        "stage_origins": 0,
                    },
                )
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_mismatch),
            ):
                r3 = tools.check_candidate("a")
            assert r3["ok"] is False
            assert any("模板诊断门控未通过" in p for p in r3["problems"]), r3["problems"]


# =============================================================================
# 2. [P1-2] Zero-Skill Cell Collapse Gate Warning vs Hard Blocker
# =============================================================================


class TestZeroSkillCellCollapseGate(unittest.TestCase):
    def test_zero_skill_cell_warning_vs_hard_blocker(self) -> None:
        inc_naive = {"t1": _make_report(score=0.0, coverage=1.0, cell_skills=[0.0] * 9)}

        # A) 25%-75% zero cells (6/9 = 67%), improving >= +0.01 over naive, cov=1.0, zero errors -> WARNING only
        rep_improving = {
            "t1": _make_report(
                score=0.056, coverage=1.0, cell_skills=[0.18, 0.16, 0.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            )
        }
        blk, warn = _zero_skill_cell_collapse_split(rep_improving, inc_naive)
        assert blk == []
        assert len(warn) == 1 and "t1" in warn[0]
        assert _zero_skill_cell_collapse_tasks(rep_improving, inc_naive) == []

        # B) > 75% zero cells (7/9 = 78%), even with score=0.056, cov=1.0 -> HARD BLOCKED
        rep_gt75 = {
            "t1": _make_report(
                score=0.056, coverage=1.0, cell_skills=[0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            )
        }
        blk_gt75, warn_gt75 = _zero_skill_cell_collapse_split(rep_gt75, inc_naive)
        assert len(blk_gt75) == 1 and warn_gt75 == []

        # C) coverage < 1.0 even with 44% zero cells and score=0.056 -> HARD BLOCKED
        rep_low_cov = {
            "t1": _make_report(
                score=0.056, coverage=0.90, cell_skills=[0.10] * 5 + [0.0] * 4
            )
        }
        blk_cov, warn_cov = _zero_skill_cell_collapse_split(rep_low_cov, inc_naive)
        assert len(blk_cov) == 1 and warn_cov == []

        # D) runtime exception or model_tool_error_count > 0 -> HARD BLOCKED
        rep_err = {
            "t1": _make_report(
                score=0.056, coverage=1.0, cell_skills=[0.10] * 5 + [0.0] * 4, errors=["ZeroDivisionError"]
            )
        }
        blk_err, warn_err = _zero_skill_cell_collapse_split(rep_err, inc_naive)
        assert len(blk_err) == 1 and warn_err == []

        rep_mterr = {
            "t1": _make_report(
                score=0.056, coverage=1.0, cell_skills=[0.10] * 5 + [0.0] * 4, model_tool_error_count=1
            )
        }
        blk_mt, warn_mt = _zero_skill_cell_collapse_split(rep_mterr, inc_naive)
        assert len(blk_mt) == 1 and warn_mt == []

        # E) Task does NOT improve by >= +0.01 (e.g. NEON_SUGG -0.0074 or +0.004) -> HARD BLOCKED
        rep_no_imp = {
            "t1": _make_report(
                score=0.004, coverage=1.0, cell_skills=[0.02, 0.02, 0.02, 0.02, -0.04, 0.0, 0.0, 0.0, 0.0]
            )
        }
        blk_ni, warn_ni = _zero_skill_cell_collapse_split(rep_no_imp, inc_naive)
        assert len(blk_ni) == 1 and warn_ni == []

        # F) Strong non-naive incumbent (inc=0.20, 0 zero cells) -> candidate introduces 50% zero cells -> HARD BLOCKED
        inc_strong = {"t1": _make_report(score=0.20, coverage=1.0, cell_skills=[0.20] * 4)}
        rep_break_strong = {"t1": _make_report(score=0.22, coverage=1.0, cell_skills=[0.44, 0.44, 0.0, 0.0])}
        blk_st, warn_st = _zero_skill_cell_collapse_split(rep_break_strong, inc_strong)
        assert len(blk_st) == 1 and warn_st == []


# =============================================================================
# 3. [P1/P2] Mode B Blueprint Tracking, sibling_screens_path, & est_holdout_gain
# =============================================================================


class TestModeBBlueprintsSiblingScreensAndShrinkage(unittest.TestCase):
    def test_mode_b_legacy_vs_current_artifact_separation_and_untested_blueprints(self) -> None:
        # Replay gh1_mode_b legacy artifacts (pre-action_policy) + Gen 7 Discovery blueprints (#1138)
        legacy_dlinear = {
            "generation": 2,
            "name": "revin_linear_trend_v1",
            "trainer": "dlinear_revin",
            "artifact_digest": "a" * 64,
            "feature_schema": {"control_blind": False, "channel_independent": True},
            "metrics": {"calibration_uq_mean": -0.115, "blend_uq_gain": -0.002},
        }
        legacy_tabm = {
            "generation": 3,
            "name": "tabm_residual_v1",
            "trainer": "tabm",
            "artifact_digest": "b" * 64,
            "feature_schema": {"control_blind": False},
            "metrics": {"calibration_uq_mean": -0.0297, "blend_uq_gain": -0.001},
        }
        current_tide = {
            "generation": 8,
            "name": "tide_future_action_v1",
            "trainer": "custom_script",
            "contract_version": CURRENT_ARTIFACT_CONTRACT_VERSION,
            "artifact_digest": "c" * 64,
            "acquired_packages": ["neuralforecast==3.4.1"],
            "feature_schema": {"action_policy": {"air_temperature": {"heating": "positive"}}},
            "metrics": {"calibration_uq_mean": 0.225, "blend_uq_gain": 0.011, "blend_weight_curve": [{"w": 0.3}]},
        }
        assert _classify_artifact_contract(legacy_dlinear) == "legacy"
        assert _classify_artifact_contract(legacy_tabm) == "legacy"
        assert _classify_artifact_contract(current_tide) == "current"

        discovery = {
            "generation": 7,
            "records": [
                {
                    "method": "Future-conditioned TiDE/TimeXer forecaster",
                    "family": "deep_ts_future_conditioned (TiDE/TimeXer)",
                    "pypi_packages": ["neuralforecast==3.4.1"],
                    "hf_repo_id": "google/timesfm-2.5-200m-pytorch",
                    "blueprint": "Past L=168 + known future actions & weather via TiDE encoder-decoder",
                },
                {
                    "method": "Grey-box energy/mass-balance OU ODE",
                    "family": "sciml_greybox_ou",
                    "blueprint": "Thermal & humidity ODE with nonneg actuator gains",
                },
            ],
        }
        view_legacy_only = {"model_artifacts": [legacy_dlinear, legacy_tabm], "rounds": []}
        with tempfile.TemporaryDirectory() as tmp:
            ev_dir = Path(tmp) / "evidence"
            untested = _augment_model_artifacts_md(ev_dir, view_legacy_only, discovery=discovery, mode_b=True)
            md = (ev_dir / "model_artifacts.md").read_text(encoding="utf-8")
            assert len(untested) == 2
            assert "当前契约制品" in md
            assert "历史旧契约制品（Legacy" in md
            assert "`revin_linear_trend_v1`" in md and "[legacy_pre_action_policy]" in md
            assert "**[UNTESTED]** `Future-conditioned TiDE/TimeXer forecaster`" in md
            assert "**[UNTESTED]** `Grey-box energy/mass-balance OU ODE`" in md
            assert "严禁" in md  # explicitly forbids using legacy failures to skip Mode B

            # After training a current-contract TiDE/neuralforecast artifact, TiDE moves to [TESTED]
            view_with_current = {"model_artifacts": [legacy_dlinear, legacy_tabm, current_tide], "rounds": []}
            untested_after = _augment_model_artifacts_md(ev_dir, view_with_current, discovery=discovery, mode_b=True)
            md_after = (ev_dir / "model_artifacts.md").read_text(encoding="utf-8")
            assert len(untested_after) == 1
            assert untested_after[0]["method"] == "Grey-box energy/mass-balance OU ODE"
            assert "**[TESTED]** `Future-conditioned TiDE/TimeXer forecaster`" in md_after
            assert "**[UNTESTED]** `Grey-box energy/mass-balance OU ODE`" in md_after

    def test_est_holdout_gain_formula_and_screen_templates_output(self) -> None:
        self.assertAlmostEqual(_estimate_shrinkage_discounted_holdout_gain(0.0108, 0.75), 0.0027, delta=1e-6)
        assert _estimate_shrinkage_discounted_holdout_gain(0.0108, 1.25) == 0.0
        assert _estimate_shrinkage_discounted_holdout_gain(None, 0.75) is None
        assert _estimate_shrinkage_discounted_holdout_gain(0.0108, None) is None

        b1 = synthetic_bench(task=synthetic_task(id="gh.t1@1", dataset="gh"), frame=synthetic_frame(days=20, seed=31))
        inc_rep = {b1.task.id: _make_report(score=0.20, coverage=1.0, origins=40)}
        cand_rep = {b1.task.id: _make_report(score=0.212, coverage=1.0, origins=40)}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1], trailing_shrinkage=0.75)
            v_dir = tools.work / "variants" / "v_tune"
            v_dir.mkdir(parents=True, exist_ok=True)
            src_pred = tools.work / "candidates" / "a" / "template" / "predictor.py"
            (v_dir / "predictor.py").write_text(src_pred.read_text(encoding="utf-8") + "\n# tune\n", encoding="utf-8")

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value={}),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(tools, "_attach_pre_screen", return_value=None),
            ):
                out = tools.screen_templates(["v_tune"], scope="full")

            self.assertAlmostEqual(out["trailing_shrinkage"], 0.75, delta=1e-4)
            v_item = out["variants"][0]
            self.assertAlmostEqual(v_item["gain"], 0.012, delta=1e-6)
            self.assertAlmostEqual(v_item["est_holdout_gain"], 0.003, delta=1e-6)
            assert "est_holdout_gain" in out["note"]

    def test_parallel_beam_sibling_screens_path_cross_branch_visibility_and_dedup(self) -> None:
        # Contract #3 signature check on run_evolver & EvolverTools
        re_sig = inspect.signature(run_evolver)
        assert "sibling_screens_path" in re_sig.parameters
        assert re_sig.parameters["sibling_screens_path"].default is None
        et_sig = inspect.signature(EvolverTools.__init__)
        assert "sibling_screens_path" in et_sig.parameters
        assert et_sig.parameters["sibling_screens_path"].default is None

        b1 = synthetic_bench(task=synthetic_task(id="gh.t1@1", dataset="gh"), frame=synthetic_frame(days=20, seed=41))
        inc_rep = {b1.task.id: _make_report(score=0.210, coverage=1.0, origins=40)}
        cand_rep = {b1.task.id: _make_report(score=0.2208, coverage=1.0, origins=40)}

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sib_jsonl = base / "shared" / "sibling_screens.jsonl"
            t_b1 = _make_tools(
                base / "b1",
                benches=[b1],
                sibling_screens_path=sib_jsonl,
                branch_id="beam-b1",
                trailing_shrinkage=0.70,
            )
            t_b2 = _make_tools(
                base / "b2",
                benches=[b1],
                sibling_screens_path=sib_jsonl,
                branch_id="beam-b2",
                trailing_shrinkage=0.70,
            )
            shared_code = (
                (t_b1.work / "candidates" / "a" / "template" / "predictor.py").read_text(encoding="utf-8")
                + "\n# identical gh1 gen8 v_np6/v_ys tweak\nYSTEP_MODE = True\n"
            )
            for tools_i, vname in ((t_b1, "v_np6"), (t_b2, "v_ys")):
                vd = tools_i.work / "variants" / vname
                vd.mkdir(parents=True, exist_ok=True)
                (vd / "predictor.py").write_text(shared_code, encoding="utf-8")

            # Branch 1 screens v_np6 first -> appends JSONL summary
            with (
                patch.object(t_b1, "incumbent_smoke", return_value=inc_rep),
                patch.object(t_b1, "incumbent_pre_smoke", return_value={}),
                patch.object(t_b1, "_judge_template", return_value=cand_rep),
                patch.object(t_b1, "_attach_pre_screen", return_value=None),
            ):
                out1 = t_b1.screen_templates(["v_np6"], scope="full")
            assert "sibling_screens" not in out1  # no sibling yet
            assert sib_jsonl.is_file()
            rows_after_1 = [json.loads(line) for line in sib_jsonl.read_text(encoding="utf-8").splitlines() if line]
            assert len(rows_after_1) == 1
            assert rows_after_1[0]["branch_id"] == "beam-b1"
            assert rows_after_1[0]["variant"] == "v_np6"
            self.assertAlmostEqual(rows_after_1[0]["local_score"], 0.2208, delta=1e-4)

            # Branch 2 screens bit-for-bit identical v_ys -> sees Branch 1 & gets duplicate warning
            with (
                patch.object(t_b2, "incumbent_smoke", return_value=inc_rep),
                patch.object(t_b2, "incumbent_pre_smoke", return_value={}),
                patch.object(t_b2, "_judge_template", return_value=cand_rep),
                patch.object(t_b2, "_attach_pre_screen", return_value=None),
            ):
                out2 = t_b2.screen_templates(["v_ys"], scope="full")
            assert len(out2.get("sibling_screens") or ()) == 1
            assert out2["sibling_screens"][0]["branch_id"] == "beam-b1"
            assert out2["sibling_screens"][0]["variant"] == "v_np6"
            v_ys = out2["variants"][0]
            assert "sibling_duplicate_warning" in v_ys
            assert "beam-b1" in v_ys["sibling_duplicate_warning"]
            assert "并行束跨分支防重提醒" in out2["note"]
            sib_md = t_b2.work / "evidence" / "sibling_screens.md"
            assert sib_md.is_file()
            assert "v_np6" in sib_md.read_text(encoding="utf-8")

            # Concurrent append stress check (zero corrupt JSONL lines)
            errs: list[Exception] = []

            def _worker(idx: int) -> None:
                try:
                    for k in range(10):
                        _append_sibling_screen_entries(
                            sib_jsonl,
                            [{"branch_id": f"w{idx}", "variant": f"v{k}", "local_score": 0.2 + 0.001 * k}],
                        )
                except Exception as exc:  # pragma: no cover
                    errs.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            assert not errs
            all_parsed = [json.loads(ln) for ln in sib_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(all_parsed) == 2 + 40
            read_back = _read_sibling_screen_entries(sib_jsonl, exclude_branch_id="w0", max_entries=100)
            assert all(e["branch_id"] != "w0" for e in read_back)

    def test_run_evolver_shrinkage_alert_mode_b_directive_and_sibling_screens_wiring(self) -> None:
        """End-to-end run_evolver wiring for shrinkage_alert Mode B directive, est_holdout_gain, & sibling_screens."""

        b1 = synthetic_bench(task=synthetic_task(id="gh.t1@1", dataset="gh"), frame=synthetic_frame(days=40, seed=51))
        captured: dict = {}

        class _FakeGateway:
            token_budget = 500_000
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

        def _fake_run_agent(*, root: Path, prompt: str, **_kw):
            work = root / "work"
            captured["prompt"] = prompt
            captured["evolve_md"] = (work / "EVOLVE.md").read_text(encoding="utf-8")
            captured["model_artifacts_md"] = (
                (work / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
                if (work / "evidence" / "model_artifacts.md").is_file()
                else ""
            )
            captured["sibling_screens_md"] = (
                (work / "evidence" / "sibling_screens.md").read_text(encoding="utf-8")
                if (work / "evidence" / "sibling_screens.md").is_file()
                else ""
            )
            return _FakeSession()

        fake_model_cfg = SimpleNamespace(
            model_training_enabled=True,
            model_pretrained_enabled=False,
            model_acquire_enabled=True,
            model_device="cpu",
            model_train_seconds=120.0,
            model_max_trains_per_gen=2,
        )
        fake_model_ctx = SimpleNamespace(
            enabled=True,
            config=fake_model_cfg,
            allowed_models=None,
            broker=None,
            cache=None,
            artifacts=None,
            run_id="evo:v28mb",
            generation=8,
            train_budget_remaining=2,
            tool_call_seconds=60.0,
            warmup_call_seconds=60.0,
            allowed_train_tasks=(),
            forbidden_tasks=(),
            digest="mctx_v28",
            is_model_allowed=lambda *_a, **_kw: True,
        )
        legacy_art = {
            "generation": 3,
            "name": "tabm_legacy_v1",
            "trainer": "tabm",
            "artifact_digest": "d" * 64,
            "feature_schema": {"control_blind": False},
            "metrics": {"calibration_uq_mean": -0.0297, "blend_uq_gain": -0.001},
        }
        disc_blueprint = {
            "method": "Future-conditioned TiDE/TimeXer forecaster",
            "family": "deep_ts_future_conditioned",
            "pypi_packages": ["neuralforecast==3.4.1"],
            "blueprint": "Past L=168 + known future actions & weather",
        }
        # Trailing 3 candidates with ~77% local-to-holdout shrinkage -> triggers shrinkage_alert!
        shrink_records = [
            {"generation": 5, "label": "g5a", "local_uq_delta": 0.0070, "hidden_delta": 0.0014},
            {"generation": 6, "label": "g6a", "local_uq_delta": 0.0073, "hidden_delta": 0.0012},
            {"generation": 6, "label": "g6b", "local_uq_delta": 0.0084, "hidden_delta": 0.0026},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sib_jsonl = root / "sibling_screens.jsonl"
            _append_sibling_screen_entries(
                sib_jsonl,
                [{
                    "branch_id": "beam-b1",
                    "variant": "v_np6",
                    "template_digest": "abcdef123456",
                    "scope": "full",
                    "local_score": 0.2207,
                    "gain": 0.0108,
                    "mechanism_summary": "ystep_tweak",
                    "key_deltas": {"h=1": 0.0103, "h=6": 0.0197},
                }],
            )
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                store(h_seed)
                ledger_path = root / "ledger.sqlite3"
                with Ledger(ledger_path):
                    pass
                view = {
                    "run_id": "evo:v28mb",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_seed.digest,
                    "model_artifacts": [legacy_art],
                    "rounds": [
                        {
                            "generation": 7,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "candidates": [],
                            "episodes": [],
                            "notes": [],
                            "screens": [],
                            "evolver": {
                                "method_research": {
                                    "discovery": {"records": [disc_blueprint]},
                                }
                            },
                        }
                    ],
                }
                fake_exp = {
                    "records": shrink_records,
                    "playbook": {"ops": [], "entries": [], "coverage": {"blind_spots": []}},
                    "playbook_dead_ends": [],
                    "experience_bank": "",
                    "attribution": "",
                    "lineage_chain": "",
                    "trial_journal": "",
                }
                fake_rt = SimpleNamespace(
                    python=Path("/usr/bin/python3"),
                    available_packages=(),
                    has=lambda _p: False,
                )
                with (
                    patch.object(evolver_mod, "discover_runtime", return_value=fake_rt),
                    patch.object(evolver_mod, "make_gateway", return_value=_FakeGateway()),
                    patch.object(evolver_mod, "run_agent", side_effect=_fake_run_agent),
                    patch.object(evolver_mod, "_warm_incumbent_evals", return_value=({}, {}, False)),
                    patch.object(evolver_mod, "build_experience_artifacts", return_value=fake_exp),
                    patch.object(evolver_mod, "archive_versions", return_value={}),
                    patch.object(evolver_mod, "scratch_root", return_value=root / "scratch"),
                    patch.object(evolver_mod, "ecogym_home", return_value=root / "home"),
                ):
                    run_evolver(
                        run_id="evo:v28mb",
                        generation=8,
                        suite=SuiteSpec(
                            id="v28.mb", title="v28", train=(b1.task.id,), holdout=(), gates=SuiteGates()
                        ),
                        tasks=(b1.task,),
                        benches={b1.task.id: b1},
                        incumbent=h_seed,
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=10.0, candidates=2),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=100_000,
                        model=None,
                        limits=Limits(),
                        method_research="internal",
                        model_context=fake_model_ctx,
                        stage_tag="-b2",
                        sibling_screens_path=sib_jsonl,
                    )

            assert "est_holdout_gain = local_gain * max(0.0, 1.0 - trailing_shrinkage)" in captured["evolve_md"]
            assert "Mode B 待验证调研蓝图强制探索指令" in captured["evolve_md"]
            assert "Future-conditioned TiDE/TimeXer forecaster" in captured["evolve_md"]
            assert "sibling_screens.md" in captured["evolve_md"]
            assert "[UNTESTED]" in captured["prompt"]
            assert "历史旧契约制品（Legacy" in captured["model_artifacts_md"]
            assert "**[UNTESTED]** `Future-conditioned TiDE/TimeXer forecaster`" in captured["model_artifacts_md"]
            assert "v_np6" in captured["sibling_screens_md"]
            assert "beam-b1" in captured["sibling_screens_md"]


# =============================================================================
# 4. [P1] Stochastic Incumbent-Crash TRADE_OFF_SPECIALIST Attribution
# =============================================================================


class TestExperienceDeterministicTradeoffAttribution(unittest.TestCase):
    def test_gh1_mode_b_deepgreens_stochastic_crash_replay(self) -> None:
        """Offline replay of gh1_mode_b Gen 7 (#1703/#1705/#1706): DeepGreens inc_eot=-0.0573."""

        inc_dig = "8f7ef1a368175ac8a918449c561d803be7eb8810988557431d25f9672614ee1f"
        cand_dig = "47474a6391513498dcacf8d297a8cacb1495ef8599f58f4305b55762b521fc31"
        def _trow(tpl: float, ep: float, eot: float) -> dict:
            return {
                "template": {"status": "ok", "score": tpl},
                "episode_mean": ep,
                "episode_over_template": eot,
            }

        tattr_tasks_a = {
            "greenhouse.agc2018.cucumber.control_climate@1": _trow(0.213043, 0.210323, -0.00272),
            "greenhouse.agc2018.cucumber.control_climate@1:Croperators": _trow(0.266952, 0.266952, 0.0),
            "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens": _trow(0.231285, 0.231285, 0.0),
            "greenhouse.agc2018.cucumber.control_climate@1:iGrow": _trow(0.156528, 0.155867, -0.00066),
            "greenhouse.agc2019.tomato.control_climate@1": _trow(0.178342, 0.178342, 0.0),
            "greenhouse.agc2019.tomato.control_climate@1:Digilog": _trow(0.214368, 0.214368, 0.0),
            "greenhouse.agc2019.tomato.control_climate@1:IUACAAS": _trow(0.184227, 0.184227, 0.0),
            "greenhouse.agc2019.tomato.control_climate@1:TheAutomators": _trow(0.316866, 0.325257, 0.00839),
        }
        tattr_tasks_inc = {
            "greenhouse.agc2018.cucumber.control_climate@1": _trow(0.201853, 0.199466, -0.00239),
            "greenhouse.agc2018.cucumber.control_climate@1:Croperators": _trow(0.269369, 0.273464, 0.00409),
            "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens": _trow(0.225733, 0.168466, -0.05727),
            "greenhouse.agc2018.cucumber.control_climate@1:iGrow": _trow(0.143182, 0.142537, -0.00064),
            "greenhouse.agc2019.tomato.control_climate@1": _trow(0.184188, 0.182201, -0.00199),
            "greenhouse.agc2019.tomato.control_climate@1:Digilog": _trow(0.206822, 0.206822, 0.0),
            "greenhouse.agc2019.tomato.control_climate@1:IUACAAS": _trow(0.191265, 0.191265, 0.0),
            "greenhouse.agc2019.tomato.control_climate@1:TheAutomators": _trow(0.313448, 0.329081, 0.01563),
        }
        decision_tasks = [
            {
                "task": tid,
                "candidate": tattr_tasks_a[tid]["episode_mean"],
                "incumbent": tattr_tasks_inc[tid]["episode_mean"],
                "delta": tattr_tasks_a[tid]["episode_mean"] - tattr_tasks_inc[tid]["episode_mean"],
            }
            for tid in tattr_tasks_a
        ]
        mean_ep_delta = sum(t["delta"] for t in decision_tasks) / len(decision_tasks)

        view = {
            "seed": {"digest": "seed0", "name": "seed"},
            "incumbent": inc_dig,
            "config": {"min_delta": 0.005},
            "rounds": [
                {
                    "generation": 7,
                    "finished": True,
                    "incumbent": inc_dig,
                    "template_attribution": {
                        "arms": {
                            "incumbent": {"harness": inc_dig, "tasks": tattr_tasks_inc},
                            "a": {"harness": cand_dig, "tasks": tattr_tasks_a},
                        }
                    },
                    "candidates": [
                        {
                            "name": "a",
                            "digest": cand_dig,
                            "parent": inc_dig,
                            "status": "not_adopted",
                            "proposal": "---\nmechanism_tags: [horizon_gated_regime_dispatch]\n---\nTest.",
                            "changes": [
                                {"path": "template/predictor.py", "status": "modified", "patch": "+x = 1\n"},
                                {"path": "memory/lessons.md", "status": "modified", "patch": "+note\n"},
                            ],
                            "decision": {
                                "adopted": False,
                                "reason": "interval_crosses_zero",
                                "delta": mean_ep_delta,
                                "interval": [-0.0052, 0.0295],
                                "tasks": decision_tasks,
                            },
                        }
                    ],
                }
            ],
        }
        recs = build_attribution_records(view)
        assert len(recs) == 1
        assert recs[0]["verdict"] == VERDICT_INCONCLUSIVE_NOISE
        assert recs[0]["verdict"] != VERDICT_TRADE_OFF_SPECIALIST

        # Playbook must NOT emit a false TRADE_OFF_SPECIALIST / REFINE_CONDITION op
        artifacts = build_experience_artifacts(view)
        pb_ops = artifacts["playbook"].get("ops") or ()
        assert not any(
            op.get("op") == "REFINE_CONDITION" and "0.0628" in str(op.get("condition") or "")
            for op in pb_ops
        )

    def test_template_only_and_real_deterministic_tradeoff_preserved(self) -> None:
        # 1) template_only=True with noisy stochastic episode spread [+0.06, -0.01, ...] but mild template deltas
        v_det_clean, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=0.010,
            win_share=0.50,
            task_deltas=[0.060, -0.010, 0.002, -0.012],
            credible_veto=False,
            horizons={},
            groups={"g1": 0.025, "g2": -0.005},
            local_uq_delta=0.008,
            err_corr=0.98,
            template_task_deltas=[0.006, 0.002, 0.003, -0.001],
            template_groups={"g1": 0.004, "g2": 0.001},
            template_only=True,
        )
        assert v_det_clean != VERDICT_TRADE_OFF_SPECIALIST

        # 2) Real deterministic template trade-off MUST still classify as TRADE_OFF_SPECIALIST
        v_det_real, flags_real = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=0.010,
            win_share=0.50,
            task_deltas=[0.060, -0.010, 0.002, -0.012],
            credible_veto=False,
            horizons={},
            groups={"g1": 0.025, "g2": -0.005},
            local_uq_delta=0.008,
            err_corr=0.95,
            template_task_deltas=[0.030, -0.025, 0.020, -0.005],
            template_groups={"g1": 0.025, "g2": -0.015},
            template_only=True,
        )
        assert v_det_real == VERDICT_TRADE_OFF_SPECIALIST
        assert any("模板直评" in fl for fl in flags_real)

        # 3) Normal full-agent episode comparison (template_only=False, no incumbent crash) preserves original rule
        v_normal, _ = _classify_verdict(
            adopted=False,
            status="not_adopted",
            hidden_delta=0.010,
            win_share=0.50,
            task_deltas=[0.030, -0.010, 0.025, -0.005],
            credible_veto=False,
            horizons={},
            groups={},
            local_uq_delta=0.008,
            err_corr=0.95,
            template_task_deltas=[0.002, 0.001, 0.001, 0.000],
            template_only=False,
            incumbent_stochastic_crash=False,
        )
        assert v_normal == VERDICT_TRADE_OFF_SPECIALIST


# =============================================================================
# 5. [P2-2] atlas.py Periodic Basis Excluded from _is_monotone_cumulative
# =============================================================================


class TestAtlasPeriodicBasisNotMonotoneCumulative(unittest.TestCase):
    def test_periodic_trig_and_calendar_columns_excluded(self) -> None:
        # 180-day window where cos(2*pi*doy/365.25) is strictly increasing from -1 to +1
        doy = np.arange(183, 363, dtype=float)
        cos_mono = np.cos(2.0 * math.pi * doy / 365.25)
        sin_mono = np.sin(2.0 * math.pi * (np.arange(0, 90, dtype=float)) / 365.25)

        assert _is_monotone_cumulative("doy_cos", cos_mono) is False
        assert _is_monotone_cumulative("doy_sin", sin_mono) is False
        assert _is_monotone_cumulative("tod_cos", cos_mono) is False
        assert _is_monotone_cumulative("tod_sin", sin_mono) is False
        assert _is_monotone_cumulative("annual_phase_cos", cos_mono) is False
        assert _is_monotone_cumulative("annual_phase_sin", sin_mono) is False
        assert _is_monotone_cumulative("season_day", np.linspace(0.0, 180.0, 180), role="calendar") is False

        # True unbounded monotone cumulative columns remain detected
        assert _is_monotone_cumulative("cumulative_irradiance", np.linspace(0.0, 500.0, 180)) is True
        assert _is_monotone_cumulative("cum_degree_days", np.linspace(0.0, 10.0, 40)) is True
        assert _is_monotone_cumulative("total_energy_kwh", np.linspace(0.0, 500.0, 180), role="exogenous") is True

    def test_build_data_atlas_does_not_flag_doy_cos_or_doy_sin(self) -> None:
        # Build a realistic 600-day series whose visible fit+uq window (~180d) spans the monotone half-year of doy_cos
        n = 600
        t = np.arange(n, dtype=np.int64)
        doy = (183 + t) % 365
        doy_cos = np.cos(2.0 * math.pi * doy / 365.25)
        doy_sin = np.sin(2.0 * math.pi * doy / 365.25)
        y = 10.0 + 3.0 * doy_cos + 0.2 * np.sin(t / 5.0)
        cum_energy = np.cumsum(np.full(n, 2.5, dtype=float))
        frame = Frame.build(
            "neon_short_window",
            "1d",
            [
                (
                    "site_a",
                    t,
                    {
                        "y": y,
                        "doy_cos": doy_cos,
                        "doy_sin": doy_sin,
                        "cum_energy": cum_energy,
                    },
                )
            ],
            specs={
                "y": ColumnSpec("y", unit="C", role="target"),
                "doy_cos": ColumnSpec("doy_cos", unit="1", role="calendar"),
                "doy_sin": ColumnSpec("doy_sin", unit="1", role="calendar"),
                "cum_energy": ColumnSpec("cum_energy", unit="kWh", role="exogenous"),
            },
        )
        task = synthetic_task(
            id="aquatics.short.test@1",
            title="Short Window Calendar Test",
            dataset="neon_short",
            targets=(Target("y", weight=1.0),),
            exogenous_roles=("calendar", "exogenous"),
            horizons=(1, 3),
            history_steps=3,
            season_steps=7,
            block_steps=7,
            episodes=("site_a",),
        )
        bench = synthetic_bench(task=task, frame=frame)
        # Sanity check: within visible fit+uq, doy_cos spans the monotonic half-year (-1 -> +1)
        atlas = build_data_atlas([task], {task.id: bench})
        assert "doy_cos" not in " ".join(atlas.audit_findings)
        assert "doy_sin" not in " ".join(atlas.audit_findings)
        assert "单调累计" not in next(
            (ln for ln in atlas.markdown.splitlines() if "`doy_cos`" in ln),
            "",
        )
        # Meanwhile genuine cumulative exogenous column IS flagged
        assert any("cum_energy" in f for f in atlas.audit_findings), atlas.audit_findings
        # Avoid unused import warnings
        assert atlas_mod is not None and evolver_mod is not None and experience_mod is not None
