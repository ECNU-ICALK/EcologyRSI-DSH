"""V29 regression & offline-replay tests for evolver.py and loop.py.

Covers all V29 outer-evolver & outer-loop root-cause fixes:
1. [P0-2 Lake] ``_fast_benches()`` skips tiny-n / pre=None sites (``NEON_TOMB`` n=3, ``NEON_BLWA`` n=2,
   ``NEON_CRAM`` n=0, ``NEON_LIRO`` n=0) in favor of ``local_origins >= 15`` AND ``calibration_pre_stage``
   available, falling back cleanly to largest ``local_origins`` when none qualify.
2. [P0-2 Lake] ``check_candidate`` collapse gate: ``cell_n=2`` / ``task_origins=2`` finite skill drops
   (``NEON_BLWA`` ``WT@7=-0.7703``, ``score=-0.0704``) downgrade to non-blocking warning while
   ``cell_n=20`` still hard-blocks, AND NaN/Inf/explosive predictions or runtime errors STILL hard-block
   even when ``cell_n < 10``.
3. [P0-3 Lake] Weather-forced suites (``has_action_cols=False``): default ``eff_control_blind=False``
   and NEVER stamp misleading ``standalone_action_probes_na=True`` for weather probes.
4. [Contract #1 / P0-1 GH] Truthful ``v28_action_policy`` stamping: stamp ``contract_version="v28_action_policy"``
   ONLY when ``action_policy_enforced=True`` (or tabular policy applied); never falsely stamp unenforced
   sequence models.
5. [P0-3 Lake + P1-3 GH] Unused acquired packages surfaced in ``evidence/model_artifacts.md`` (0 ``sandbox_py``
   artifacts), Boot 1+ AND Gen 2+ ``model_family`` Track-2 ``sandbox_py`` handoff directive in ``brief()``,
   and ``action_policy`` + invariance dry-run checks inside ``sandbox_py`` artifact validation.
6. [P2-1 GH] Mode B runtime headroom warning when ``projected_hidden_seconds > 60.0`` (``gh1_mode_b`` 87.9s/90s).
7. [P2-1 Lake] No-op ``screen_templates`` warning when distinct ``template_digest`` variants produce identical
   predictions or identical per-task scores (``lake1_mode_b`` Boot 1 9x 0.015 silent thrashing).
8. [P1-1 Lake] Bootstrap ``below_half_agent_baseline`` mid-climb continuation (``lake1_mode_a`` Step 2
   ``0.0 -> +0.0173``) vs genuine plateau abort (``eff_gains[-1] < BOOTSTRAP_PLATEAU_MIN_GAIN``).
9. [P1-1 GH] Bootstrap graduation targeted incumbent reuse (``gh1_mode_b`` Gen 1: reuse 6 stable ``n=4`` tasks
   and top up ONLY the 2 deficit ``n=3`` tasks instead of rerunning all 8).
10. [P1-2 Lake] ``_gen0_repeats()`` scales to 4 ONLY when ``concurrency >= 2 * n_tasks`` (``<= 2`` waves).
11. [Contract #4] ``loop.py`` telemetry parity for ``uncompensated_excess_slow_wait_seconds`` and
    ``tool_loop_aborted`` (never marking ``tool_loop_aborted=True`` as ``provider_starved``).
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evolution.evolver import (
    CURRENT_ARTIFACT_CONTRACT_VERSION,
    FAST_REP_MIN_ORIGINS,
    LOCAL_COLLAPSE_MIN_CELL_N,
    PROJECTED_HIDDEN_HEADROOM_WARN_SECONDS,
    UNENFORCED_ARTIFACT_CONTRACT_VERSION,
    EvolverTools,
    _augment_model_artifacts_md,
    _classify_artifact_contract,
    _is_action_policy_enforced,
    _project_hidden_runtime,
    _unused_acquired_packages_for_sandbox_py,
    brief,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _episode_health_fields,
    _is_provider_starved,
)
from ecogym.harness import AgentOptions, fork, seed
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    suite_gates: SuiteGates | None = None,
    model_context: ModelToolsContext | None = None,
    agent_local_baseline: dict[str, float] | None = None,
    limits: Limits | None = None,
) -> EvolverTools:
    seed_h = seed()
    work = root / "work"
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    (work / "evidence").mkdir(parents=True, exist_ok=True)
    fork(seed_h, work / "candidates" / "a")
    (work / "proposals" / "a.md").write_text(
        "---\nbase: incumbent\nmechanism_tags: [v29_test]\n---\n"
        "# 候选 a\n\n## 起点\nincumbent\n\n## 改了什么\n数据驱动改进。\n\n"
        "## 依据\n实证检验。\n\n## 预期\n提升本地与隐藏期得分。\n\n## 风险\n无。\n",
        encoding="utf-8",
    )
    return EvolverTools(
        root=root,
        incumbent=seed_h,
        names=("a",),
        tag="v29test",
        smoke=benches[0],
        others=tuple(benches[1:]),
        runtime=None,  # type: ignore[arg-type]
        limits=limits or Limits(),
        forbidden=(),
        deadline=9e12,
        usage=lambda: {},
        event=lambda _k, _b: None,
        generation=1,
        suite_gates=suite_gates,
        model_context=model_context,
        agent_local_baseline=agent_local_baseline,
    )


def _patch_template(cand_dir: Path, tag: str) -> None:
    pred = cand_dir / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + f"\n# {tag}\n_V29_MARKER = {tag!r}\n", encoding="utf-8")


def _make_report(
    *,
    score: float,
    coverage: float = 1.0,
    origins: int = 50,
    status: str = "ok",
    cells: list[dict] | None = None,
    seconds: float = 1.0,
    fit_seconds: float = 0.2,
    errors: list[str] | None = None,
) -> dict:
    if cells is None:
        cells = [
            {
                "cell": f"t{i // 3}@{(i % 3) + 1}",
                "skill": score,
                "eligible": origins,
                "n": origins if coverage > 0 else 0,
                "rmse": 1.0,
                "baseline_rmse": 1.0,
            }
            for i in range(9)
        ]
    out: dict = {
        "status": status,
        "score": score,
        "coverage": coverage,
        "origins": origins,
        "cells": cells,
        "seconds": seconds,
        "fit_seconds": fit_seconds,
        "python_seconds": seconds,
        "model_tool_seconds": 0.0,
        "errors": list(errors or ()),
        "stderr": "",
    }
    return out


def _make_weather_only_bench(task_id: str = "aquatics.v29.lake@1", seed_val: int = 71) -> Bench:
    """Weather-forced aquatics-style bench with known-future weather columns and ZERO action columns."""
    rng = np.random.default_rng(seed_val)
    n_rows = 400
    t = np.arange(n_rows, dtype=np.int64)
    air_temp = 15.0 + 8.0 * np.sin(2.0 * np.pi * t / 365.0) + rng.normal(0, 0.5, size=n_rows)
    solar = np.clip(200.0 + 100.0 * np.sin(2.0 * np.pi * t / 365.0) + rng.normal(0, 10.0, size=n_rows), 0.0, 500.0)
    wt = 0.8 * air_temp + 2.0 + rng.normal(0, 0.3, size=n_rows)
    do = 12.0 - 0.25 * air_temp + rng.normal(0, 0.2, size=n_rows)
    specs = {
        "water_temperature": ColumnSpec("water_temperature", "state", "C"),
        "dissolved_oxygen": ColumnSpec("dissolved_oxygen", "state", "mg/L"),
        "nwp_air_temperature": ColumnSpec("nwp_air_temperature", "weather_forecast", "C"),
        "nwp_solar_radiation": ColumnSpec("nwp_solar_radiation", "weather_forecast", "W/m2"),
    }
    frame = Frame.build(
        "aquatics.v29.lake",
        "1d",
        [
            (
                "lake0",
                t,
                {
                    "water_temperature": wt,
                    "dissolved_oxygen": do,
                    "nwp_air_temperature": air_temp,
                    "nwp_solar_radiation": solar,
                },
            )
        ],
        specs,
    )
    task = synthetic_task(
        id=task_id,
        dataset="aquatics.v29.lake",
        targets=(Target("water_temperature", 1.0), Target("dissolved_oxygen", 1.0)),
        horizons=(1, 3, 7),
        history_steps=28,
        block_steps=7,
        season_steps=7,
        exogenous_roles=("weather_forecast",),
        known_future_roles=("weather_forecast",),
        episodes=("lake0",),
    )
    return Bench(task, frame, optimization=["lake0"])


def _make_action_control_bench(task_id: str = "gh.v29.ctrl@1", seed_val: int = 73) -> Bench:
    """Action-controlled greenhouse-style bench with heating & co2 known-future actions."""
    rng = np.random.default_rng(seed_val)
    n_rows = 800
    t = np.arange(n_rows, dtype=np.int64)
    heating = 20.0 + 3.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0, 0.5, size=n_rows)
    co2_sp = 600.0 + 150.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0, 20.0, size=n_rows)
    air_temp = 0.7 * heating + 6.0 + rng.normal(0, 0.3, size=n_rows)
    co2_conc = 0.8 * co2_sp + 100.0 + rng.normal(0, 10.0, size=n_rows)
    specs = {
        "air_temperature": ColumnSpec("air_temperature", "state", "C"),
        "co2_concentration": ColumnSpec("co2_concentration", "state", "ppm"),
        "heating_setpoint": ColumnSpec("heating_setpoint", "action", "C"),
        "co2_setpoint_effective": ColumnSpec("co2_setpoint_effective", "action", "ppm"),
    }
    frame = Frame.build(
        "gh.v29.ctrl",
        "1h",
        [
            (
                "gh0",
                t,
                {
                    "air_temperature": air_temp,
                    "co2_concentration": co2_conc,
                    "heating_setpoint": heating,
                    "co2_setpoint_effective": co2_sp,
                },
            )
        ],
        specs,
    )
    task = synthetic_task(
        id=task_id,
        dataset="gh.v29.ctrl",
        targets=(Target("air_temperature", 1.0), Target("co2_concentration", 1.0)),
        horizons=(1, 6, 24),
        history_steps=48,
        block_steps=24,
        season_steps=24,
        exogenous_roles=("action",),
        known_future_roles=("action",),
        episodes=("gh0",),
    )
    return Bench(task, frame, optimization=["gh0"])


def _stub_bench(
    task_id: str,
    *,
    dataset: str = "aquatics.neon.lakes",
    local_origins: int,
    has_pre: bool,
    probes: tuple = ("p1", "p2", "p3"),
) -> SimpleNamespace:
    def _stage(name: str) -> SimpleNamespace:
        return SimpleNamespace(size=local_origins if name == "calibration_uq" else 200)

    return SimpleNamespace(
        task=SimpleNamespace(id=task_id, dataset=dataset, probes=probes),
        stage=_stage,
        local_origins=local_origins,
        has_pre_stage=has_pre,
    )


def _fake_harness(digest_str: str, name: str | None = None, *, root: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        digest=digest_str,
        name=name or digest_str,
        summary=f"summary-{digest_str}",
        root=root or Path("/nonexistent"),
        agent=AgentOptions(
            model="test/model",
            reasoning_effort="low",
            web_search=False,
            subagent_depth=1,
            parallel_tool_calls=4,
        ),
    )


def _eval_with_score(stage, target_score: float, *, label: str = "x") -> Evaluation:
    alpha = 1.0 - float(target_score)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"{label}_{target_score:.6f}"), stage, predicted, unscored)


# =============================================================================
# 1. [P0-2 Lake] _fast_benches() Tiny-n Poisoning & Fallback
# =============================================================================


class TestV29FastBenchesAndCollapseGate(unittest.TestCase):
    def test_fast_benches_skips_tiny_n_pre_none_neon_tomb_and_picks_qualifying_site(self) -> None:
        # Replay exact V28 NEON 8-site suite origin counts & pre_stage availability:
        # NEON_TOMB (n=3, pre=None) has worst probe rate (0.0) & worst deficit, yet MUST be skipped!
        sites = [
            _stub_bench("aquatics.neon.lakes@1", local_origins=134, has_pre=True),
            _stub_bench("aquatics.neon.lakes@1:NEON_SUGG", local_origins=139, has_pre=True),
            _stub_bench("aquatics.neon.lakes@1:NEON_FLNT", local_origins=55, has_pre=True),
            _stub_bench("aquatics.neon.lakes@1:NEON_PRPO", local_origins=30, has_pre=True),
            _stub_bench("aquatics.neon.lakes@1:NEON_TOMB", local_origins=3, has_pre=False),
            _stub_bench("aquatics.neon.lakes@1:NEON_BLWA", local_origins=2, has_pre=False),
            _stub_bench("aquatics.neon.lakes@1:NEON_CRAM", local_origins=0, has_pre=False),
            _stub_bench("aquatics.neon.lakes@1:NEON_LIRO", local_origins=0, has_pre=False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(
                Path(tmp),
                benches=sites,  # type: ignore[arg-type]
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                agent_local_baseline={s.task.id: 0.15 for s in sites},
            )
            tools._incumbent_smoke = {
                "aquatics.neon.lakes@1": {"score": 0.12, "origins": 134, "probes": {"probe_pass_rate": 1.0}},
                "aquatics.neon.lakes@1:NEON_SUGG": {"score": 0.08, "origins": 139, "probes": {"probe_pass_rate": 1.0}},
                "aquatics.neon.lakes@1:NEON_FLNT": {"score": 0.05, "origins": 55, "probes": {"probe_pass_rate": 0.67}},
                "aquatics.neon.lakes@1:NEON_PRPO": {"score": 0.09, "origins": 30, "probes": {"probe_pass_rate": 1.0}},
                "aquatics.neon.lakes@1:NEON_TOMB": {"score": -0.10, "origins": 3, "probes": {"probe_pass_rate": 0.0}},
                "aquatics.neon.lakes@1:NEON_BLWA": {"score": -0.06, "origins": 2, "probes": {"probe_pass_rate": 0.33}},
                "aquatics.neon.lakes@1:NEON_CRAM": {"score": -1.0, "origins": 0, "probes": {"probe_pass_rate": 0.0}},
                "aquatics.neon.lakes@1:NEON_LIRO": {"score": -1.0, "origins": 0, "probes": {"probe_pass_rate": 0.0}},
            }

            def _fake_pre(b: SimpleNamespace):
                return (("pre",), SimpleNamespace(size=20)) if b.has_pre_stage else None

            with patch("ecogym.evolution.evolver.calibration_pre_stage", side_effect=_fake_pre):
                picked = tools._fast_benches()

            # V30 _fast_benches selects up to 3 diverse reliable qualifying sites on an 8-site single-dataset suite
            # (never picking tiny-n/pre-None TOMB/BLWA/CRAM/LIRO)!
            self.assertEqual(len(picked), 3)
            for p_bench in picked:
                self.assertGreaterEqual(p_bench.local_origins, FAST_REP_MIN_ORIGINS)
                self.assertTrue(p_bench.has_pre_stage)
                self.assertNotIn(
                    p_bench.task.id,
                    {
                        "aquatics.neon.lakes@1:NEON_TOMB",
                        "aquatics.neon.lakes@1:NEON_BLWA",
                        "aquatics.neon.lakes@1:NEON_CRAM",
                        "aquatics.neon.lakes@1:NEON_LIRO",
                    },
                )
            # Worst qualifying site FLNT (largest deficit & lowest probe rate 0.67) is always included first!
            self.assertEqual(picked[0].task.id, "aquatics.neon.lakes@1:NEON_FLNT")

    def test_fast_benches_falls_back_to_largest_local_origins_when_none_meet_threshold(self) -> None:
        tiny_sites = [
            _stub_bench("tiny.g@1:s0", dataset="tiny", local_origins=0, has_pre=False),
            _stub_bench("tiny.g@1:s1", dataset="tiny", local_origins=2, has_pre=False),
            _stub_bench("tiny.g@1:s2", dataset="tiny", local_origins=3, has_pre=False),
            _stub_bench("tiny.g@1:s3", dataset="tiny", local_origins=9, has_pre=False),
            _stub_bench("tiny.g@1:s4", dataset="tiny", local_origins=1, has_pre=False),
            _stub_bench("tiny.g@1:s5", dataset="tiny", local_origins=4, has_pre=False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=tiny_sites)  # type: ignore[arg-type]
            tools._incumbent_smoke = {
                "tiny.g@1:s1": {"score": -0.20, "origins": 2},
                "tiny.g@1:s3": {"score": 0.10, "origins": 9},
            }
            with patch("ecogym.evolution.evolver.calibration_pre_stage", return_value=None):
                picked = tools._fast_benches()
            self.assertEqual(len(picked), 1)
            self.assertEqual(picked[0].task.id, "tiny.g@1:s3")

    def test_check_candidate_collapse_gate_cell_n_warning_vs_hard_block_and_explosive(self) -> None:
        b_ok = synthetic_bench(
            task=synthetic_task(id="aq.barc@1", dataset="aq"), frame=synthetic_frame(days=20, seed=1)
        )
        b_tiny = synthetic_bench(
            task=synthetic_task(id="aq.blwa@1", dataset="aq"), frame=synthetic_frame(days=20, seed=2)
        )
        inc_reports = {
            b_ok.task.id: _make_report(score=0.05, origins=50),
            b_tiny.task.id: _make_report(score=0.0, origins=2),
        }

        # Case 1: NEON_BLWA replay (cell_n=2 < 10, WT@7=-0.7703, task score=-0.0704, non-explosive rmse)
        # -> MUST downgrade to non-blocking warning (ok=True)!
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[b_ok, b_tiny])
            _patch_template(tools.work / "candidates" / "a", "tiny_n_warn")
            cand_tiny_drop = {
                b_ok.task.id: _make_report(score=0.10, origins=50),
                b_tiny.task.id: _make_report(
                    score=-0.0704,
                    origins=2,
                    cells=[
                        {
                            "cell": "water_temperature@1", "skill": 0.05, "n": 2,
                            "eligible": 2, "rmse": 0.9, "baseline_rmse": 1.0,
                        },
                        {
                            "cell": "water_temperature@7", "skill": -0.7703, "n": 2,
                            "eligible": 2, "rmse": 4.35, "baseline_rmse": 1.0,
                        },
                        {
                            "cell": "dissolved_oxygen@1", "skill": float("nan"), "n": 0,
                            "eligible": 0, "rmse": float("nan"), "baseline_rmse": float("nan"),
                        },
                    ],
                ),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "_judge_template", return_value=cand_tiny_drop),
            ):
                res = tools.check_candidate("a")
            self.assertTrue(res["ok"], f"unexpected hard-block on cell_n=2: {res.get('problems')}")
            self.assertTrue(
                any(
                    (f"n < {LOCAL_COLLAPSE_MIN_CELL_N}" in w and "aq.blwa@1" in w)
                    for w in res.get("warnings", ())
                ),
                f"expected tiny-n collapse warning, got: {res.get('warnings')}",
            )

        # Case 2: cell_n=20 >= 10 with same -0.7703 cell & -0.0704 task drop -> MUST hard-block!
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[b_ok, b_tiny])
            _patch_template(tools.work / "candidates" / "a", "large_n_block")
            cand_large_drop = {
                b_ok.task.id: _make_report(score=0.10, origins=50),
                b_tiny.task.id: _make_report(
                    score=-0.0704,
                    origins=20,
                    cells=[
                        {
                            "cell": "water_temperature@1", "skill": 0.05, "n": 20,
                            "eligible": 20, "rmse": 0.9, "baseline_rmse": 1.0,
                        },
                        {
                            "cell": "water_temperature@7", "skill": -0.7703, "n": 20,
                            "eligible": 20, "rmse": 4.35, "baseline_rmse": 1.0,
                        },
                    ],
                ),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "_judge_template", return_value=cand_large_drop),
            ):
                res_blk = tools.check_candidate("a")
            self.assertFalse(res_blk["ok"])
            self.assertTrue(any("局部塌陷硬拦截" in p for p in res_blk.get("problems", ())))

        # Case 3: cell_n=2 with NaN skill (n=2 > 0) -> MUST STILL hard-block!
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[b_ok, b_tiny])
            _patch_template(tools.work / "candidates" / "a", "tiny_n_nan")
            cand_tiny_nan = {
                b_ok.task.id: _make_report(score=0.10, origins=50),
                b_tiny.task.id: _make_report(
                    score=0.01,
                    origins=2,
                    cells=[
                        {
                            "cell": "water_temperature@7", "skill": float("nan"), "n": 2,
                            "eligible": 2, "rmse": float("nan"), "baseline_rmse": 1.0,
                        },
                    ],
                ),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "_judge_template", return_value=cand_tiny_nan),
            ):
                res_nan = tools.check_candidate("a")
            self.assertFalse(res_nan["ok"])
            self.assertTrue(any("NaN/Inf" in p for p in res_nan.get("problems", ())))

        # Case 4: cell_n=2 with explosive rmse (rmse=50.0 vs baseline_rmse=1.0) -> MUST STILL hard-block!
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[b_ok, b_tiny])
            _patch_template(tools.work / "candidates" / "a", "tiny_n_explosive")
            cand_tiny_exp = {
                b_ok.task.id: _make_report(score=0.10, origins=50),
                b_tiny.task.id: _make_report(
                    score=-0.02,
                    origins=2,
                    cells=[
                        {
                            "cell": "water_temperature@7", "skill": -0.98, "n": 2,
                            "eligible": 2, "rmse": 50.0, "baseline_rmse": 1.0,
                        },
                    ],
                ),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "_judge_template", return_value=cand_tiny_exp),
            ):
                res_exp = tools.check_candidate("a")
            self.assertFalse(res_exp["ok"])
            self.assertTrue(any("局部塌陷硬拦截" in p for p in res_exp.get("problems", ())))


# =============================================================================
# 2. [P0-3 Lake + Contract #1 + P1-3 GH] Mode B control_blind, Contract Stamping,
#    Unused Acquired Packages, Discovery Handoff, & sandbox_py Dry-Run
# =============================================================================


class TestV29ModeBControlBlindContractAndHandoff(unittest.TestCase):
    def test_weather_forced_suite_defaults_control_blind_false_and_no_action_probes_na(self) -> None:
        bench = _make_weather_only_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "artifacts")

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    mf = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"w": np.zeros((2, 2), dtype=np.float32)},
                        config=kwargs["config"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        metrics={"device_used": "cuda"},
                    )
                    return {"artifact_digest": mf["digest"], "manifest": mf, "device_used": "cuda"}

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("dlinear_revin", "patchtst_revin", "realmlp"),
                    model_max_trains_per_gen=8,
                ),
                run_id="evo:v29_wx",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)
            mock_eval = {"status": "ok", "mean": 0.11, "blend_uq_score": 0.14, "blend_probe_pass_rate": 1.0}
            with patch.object(tools, "_evaluate_probe_template", return_value=dict(mock_eval)):
                r_dl = tools.train_standalone_model("dl_wx", "sequence_forecaster", "dlinear_revin")
                r_pt = tools.train_standalone_model("pt_wx", "sequence_forecaster", "patchtst_revin")
                # Even if caller explicitly passes control_blind=True on weather-forced suite,
                # standalone_action_probes_na MUST NOT be stamped because probes are weather probes!
                r_explicit = tools.train_standalone_model(
                    "dl_wx_cb", "sequence_forecaster", "dlinear_revin", control_blind=True
                )

            self.assertFalse(r_dl["control_blind"])
            self.assertFalse(r_pt["control_blind"])
            self.assertNotIn("standalone_action_probes_na", r_dl)
            self.assertNotIn("standalone_action_probes_na", r_pt)
            self.assertNotIn("standalone_action_probes_na", r_explicit)
            md_txt = (tools.work / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertNotIn("standalone_action_probes=`N/A(control_blind)`", md_txt)

    def test_truthful_v28_action_policy_contract_stamping_sequence_vs_tabular(self) -> None:
        bench = _make_action_control_bench()
        policy = {
            "air_temperature": {"heating_setpoint": "positive", "co2_setpoint_effective": "masked"},
            "co2_concentration": {"co2_setpoint_effective": "positive", "heating_setpoint": "masked"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "artifacts")
            enforce_by_name = {"seq_unenforced": False, "seq_enforced": True, "seq_missing_flag": None}

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    nm = kwargs["name"]
                    enf = enforce_by_name.get(nm)
                    extra_metrics: dict = {"device_used": "cuda"}
                    if isinstance(enf, bool):
                        extra_metrics["action_policy_enforced"] = enf
                    mf = art_store.save(
                        name=nm,
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"w": np.zeros((2, 2), dtype=np.float32)},
                        config=kwargs["config"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        metrics=extra_metrics,
                    )
                    out = {"artifact_digest": mf["digest"], "manifest": mf, "device_used": "cuda"}
                    if isinstance(enf, bool):
                        out["action_policy_enforced"] = enf
                    return out

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("dlinear_revin", "realmlp"),
                    model_max_trains_per_gen=8,
                ),
                run_id="evo:v29_contract",
                generation=2,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)
            mock_eval = {"status": "ok", "mean": 0.15, "blend_uq_score": 0.22}
            with patch.object(tools, "_evaluate_probe_template", return_value=dict(mock_eval)):
                r_un = tools.train_standalone_model(
                    "seq_unenforced",
                    "sequence_forecaster",
                    "dlinear_revin",
                    config={"seed": 0},
                    action_policy=policy,
                )
                r_miss = tools.train_standalone_model(
                    "seq_missing_flag",
                    "sequence_forecaster",
                    "dlinear_revin",
                    config={"seed": 1},
                    action_policy=policy,
                )
                r_enf = tools.train_standalone_model(
                    "seq_enforced",
                    "sequence_forecaster",
                    "dlinear_revin",
                    config={"seed": 2},
                    action_policy=policy,
                )
                r_tab = tools.train_standalone_model(
                    "tab_policy",
                    "tabular_regressor",
                    "realmlp",
                    config={"seed": 3},
                    action_policy=policy,
                )

            # Unenforced sequence trainers MUST NOT be stamped "v28_action_policy"!
            self.assertFalse(r_un["action_policy_enforced"])
            self.assertEqual(r_un["contract_version"], UNENFORCED_ARTIFACT_CONTRACT_VERSION)
            self.assertNotEqual(r_un["contract_version"], CURRENT_ARTIFACT_CONTRACT_VERSION)
            self.assertIn("action_policy_warning", r_un)
            self.assertEqual(_classify_artifact_contract(r_un), "legacy")

            self.assertFalse(r_miss["action_policy_enforced"])
            self.assertEqual(r_miss["contract_version"], UNENFORCED_ARTIFACT_CONTRACT_VERSION)
            self.assertEqual(_classify_artifact_contract(r_miss), "legacy")

            # Enforced sequence trainer & tabular trainer with policy applied ARE stamped "v28_action_policy"
            self.assertTrue(r_enf["action_policy_enforced"])
            self.assertEqual(r_enf["contract_version"], CURRENT_ARTIFACT_CONTRACT_VERSION)
            self.assertEqual(_classify_artifact_contract(r_enf), "current")

            self.assertTrue(r_tab["action_policy_enforced"])
            self.assertEqual(r_tab["contract_version"], CURRENT_ARTIFACT_CONTRACT_VERSION)
            self.assertEqual(_classify_artifact_contract(r_tab), "current")
            self.assertFalse(
                _is_action_policy_enforced(
                    {"metrics": {"action_policy_enforced": False}},
                    is_builtin_trainer=True,
                    is_sequence=False,
                )
            )

    def test_unused_acquired_packages_surface_in_model_artifacts_md_and_boot1_gen2_brief(self) -> None:
        acq_snap = {
            "packages": [
                {"name": "neuralforecast", "version": "3.4.1"},
                {"name": "pygam", "version": "0.12.0"},
            ],
            "models": [],
        }
        builtin_only_view = {
            "model_artifacts": [
                {
                    "generation": 2,
                    "name": "seq_linear_revin",
                    "trainer": "dlinear_revin",
                    "inference_track": "builtin",
                    "artifact_digest": "a" * 64,
                    "metrics": {"calibration_uq_mean": -0.0993, "action_policy_enforced": False},
                }
            ],
            "rounds": [],
        }
        unused = _unused_acquired_packages_for_sandbox_py(builtin_only_view, acq_snap)
        self.assertEqual(unused, ["neuralforecast==3.4.1", "pygam==0.12.0"])

        with tempfile.TemporaryDirectory() as tmp:
            ev_dir = Path(tmp) / "evidence"
            _augment_model_artifacts_md(
                ev_dir, builtin_only_view, acquired_snapshot=acq_snap, mode_b=True
            )
            md = (ev_dir / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("[UNUSED_ACQUIRED_PACKAGES]", md)
            self.assertIn("`neuralforecast==3.4.1`", md)
            self.assertIn("`pygam==0.12.0`", md)
            self.assertIn("sandbox_py", md)

            # Once neuralforecast gets a sandbox_py artifact, only pygam remains unused!
            with_nf_sandbox = {
                "model_artifacts": [
                    *builtin_only_view["model_artifacts"],
                    {
                        "generation": 2,
                        "name": "nf_tide_sandbox",
                        "trainer": "custom:train_nf_tide.py",
                        "inference_track": "sandbox_py",
                        "model_def_file": "model_def.py",
                        "acquired_packages": ["neuralforecast==3.4.1"],
                        "artifact_digest": "b" * 64,
                    },
                ],
                "rounds": [],
            }
            unused_after = _unused_acquired_packages_for_sandbox_py(with_nf_sandbox, acq_snap)
            self.assertEqual(unused_after, ["pygam==0.12.0"])

        # Verify brief() injects actionable Track-2 sandbox_py handoff in Boot 1+ AND Gen 2+ model_family!
        bench = _make_weather_only_bench()
        suite = SuiteSpec(
            id="aq.suite@1",
            title="Aquatics",
            train=(bench.task.id,),
            holdout=(),
            gates=SuiteGates(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
                run_id="evo:v29_handoff",
                generation=1,
                artifacts=ArtifactStore(Path(tmp) / "arts"),
            )
            boot1_brief = brief(
                generation=1,
                suite=suite,
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=["b1a"],
                repeats=2,
                episode_minutes=30.0,
                episode_tokens=100_000,
                model="test/model",
                incumbent=seed(),
                limits=Limits(),
                forbidden=(),
                minutes=55.0,
                tokens=200_000,
                deadline=9e12,
                model_context=ctx,
                model_artifact_count=0,
                bootstrap_mode=True,
                unused_acquired_packages=["neuralforecast==3.4.1", "pygam==0.12.0"],
            )
            # V31 Pillar 4: unified Mode B brief surfaces unused packages as concise factual inventory
            # (deleting bullying Track-2 handoff / Discovery->Builder imperative blocks).
            self.assertIn("neuralforecast==3.4.1", boot1_brief)
            self.assertIn("pygam==0.12.0", boot1_brief)
            self.assertIn("未入制品包", boot1_brief)

            gen2_mf_brief = brief(
                generation=2,
                suite=suite,
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=["r1b"],
                repeats=2,
                episode_minutes=30.0,
                episode_tokens=100_000,
                model="test/model",
                incumbent=seed(),
                limits=Limits(),
                forbidden=(),
                minutes=55.0,
                tokens=200_000,
                deadline=9e12,
                model_context=ctx,
                model_artifact_count=1,
                is_model_family_branch=True,
                unused_acquired_packages=["pygam==0.12.0"],
            )
            self.assertIn("未入制品包", gen2_mf_brief)
            self.assertIn("pygam==0.12.0", gen2_mf_brief)

    def test_sandbox_py_dry_run_enforces_action_policy_invariance_and_sign(self) -> None:
        rt = discover_runtime()
        if not rt.python:
            self.skipTest("no runtime python")
        bench = _make_action_control_bench()
        policy = {
            "air_temperature": {"heating_setpoint": "positive", "co2_setpoint_effective": "masked"},
            "co2_concentration": {"co2_setpoint_effective": "positive", "heating_setpoint": "masked"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "artifacts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                run_id="evo:v29_dryrun_pol",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx)
            tools.runtime = rt

            n_rows = 120
            vals = np.column_stack([
                np.linspace(18.0, 24.0, n_rows),
                np.linspace(500.0, 800.0, n_rows),
                np.linspace(19.0, 23.0, n_rows),
                np.linspace(550.0, 750.0, n_rows),
            ])
            fit_future = np.zeros((n_rows, 24, 2), dtype=np.float64)
            fit_future[:, :, 0] = 20.0
            fit_future[:, :, 1] = 600.0
            train_data = [{
                "task_id": bench.task.id,
                "stage": "calibration_fit_prefix",
                "columns": ["air_temperature", "co2_concentration", "heating_setpoint", "co2_setpoint_effective"],
                "future_columns": ["heating_setpoint", "co2_setpoint_effective"],
                "time": np.arange(n_rows, dtype=np.int64),
                "values": vals,
                "fit_future": fit_future,
                "spec": {
                    "targets": ["air_temperature", "co2_concentration"],
                    "horizons": [1, 6, 24],
                    "season_steps": 24,
                    "known_future_columns": ["heating_setpoint", "co2_setpoint_effective"],
                    "columns": [
                        {"name": "air_temperature", "role": "target"},
                        {"name": "co2_concentration", "role": "target"},
                        {"name": "heating_setpoint", "role": "action", "known_future": True},
                        {"name": "co2_setpoint_effective", "role": "action", "known_future": True},
                    ],
                },
            }]

            def _write_trainer(fname: str, w_h_to_t: float, w_c_to_t: float, w_c_to_c: float, w_h_to_c: float) -> None:
                script = (
                    "import argparse, json\n"
                    "from pathlib import Path\n"
                    "import numpy as np\n"
                    "p = argparse.ArgumentParser()\n"
                    "p.add_argument('--data-dir'); p.add_argument('--output-dir'); p.add_argument('--config')\n"
                    "a = p.parse_args()\n"
                    "cfg = json.loads(Path(a.config).read_text())\n"
                    "assert 'action_policy' in cfg, 'action_policy missing from config.json'\n"
                    "out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
                    f"np.savez(out / 'weights.npz', w=np.array([{w_h_to_t}, {w_c_to_t}, {w_c_to_c}, {w_h_to_c}]))\n"
                    "(out / 'model_def.py').write_text(\n"
                    "    'import numpy as np\\n'\n"
                    "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                    "    '    w = np.load(weights_path)[\"w\"]\\n'\n"
                    "    '    vals = np.asarray(arrays[\"values\"], dtype=np.float64)\\n'\n"
                    "    '    fut = np.asarray(arrays[\"future\"], dtype=np.float64)\\n'\n"
                    "    '    h_v = float(np.mean(fut[:, 0]))\\n'\n"
                    "    '    c_v = float(np.mean(fut[:, 1]))\\n'\n"
                    "    '    t0 = float(vals[-1, 0]); c0 = float(vals[-1, 1])\\n'\n"
                    "    '    hs = spec[\"horizons\"]\\n'\n"
                    "    '    return {\\n'\n"
                    "    '        \"air_temperature\": [t0 + w[0]*h_v + w[1]*c_v for _ in hs],\\n'\n"
                    "    '        \"co2_concentration\": [c0 + w[2]*c_v + w[3]*h_v for _ in hs],\\n'\n"
                    "    '    }\\n',\n"
                    "    encoding='utf-8',\n"
                    ")\n"
                    "(out / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}), encoding='utf-8')\n"
                )
                (tools.work / fname).write_text(script, encoding="utf-8")

            # A: Leaks co2 into air_temperature (violates masked invariance!) -> MUST reject
            _write_trainer("train_leak.py", w_h_to_t=0.5, w_c_to_t=0.2, w_c_to_c=0.5, w_h_to_c=0.0)
            with self.assertRaises(Exception) as cm_inv:
                tools._run_custom_trainer_script(
                    script_rel="train_leak.py",
                    name="sbx_leak",
                    kind="custom_sandbox",
                    train_data=train_data,
                    train_task_ids=[bench.task.id],
                    feature_schema={"action_policy": policy, "context_length": 24},
                    config={"seed": 0, "action_policy": policy},
                    timeout=60.0,
                    control_blind=False,
                )
            self.assertIn("action_policy_invariance_violation", str(cm_inv.exception))

            # B: Negative sign on heating -> air_temperature (violates positive sign!) -> MUST reject
            _write_trainer("train_sign.py", w_h_to_t=-0.5, w_c_to_t=0.0, w_c_to_c=0.5, w_h_to_c=0.0)
            with self.assertRaises(Exception) as cm_sgn:
                tools._run_custom_trainer_script(
                    script_rel="train_sign.py",
                    name="sbx_badsign",
                    kind="custom_sandbox",
                    train_data=train_data,
                    train_task_ids=[bench.task.id],
                    feature_schema={"action_policy": policy, "context_length": 24},
                    config={"seed": 0, "action_policy": policy},
                    timeout=60.0,
                    control_blind=False,
                )
            self.assertIn("action_policy_sign_violation", str(cm_sgn.exception))

            # C: Cleanly obeys masked + positive rules -> PASSES with action_policy_checks_passed=True!
            _write_trainer("train_clean.py", w_h_to_t=0.5, w_c_to_t=0.0, w_c_to_c=0.5, w_h_to_c=0.0)
            res_ok = tools._run_custom_trainer_script(
                script_rel="train_clean.py",
                name="sbx_clean",
                kind="custom_sandbox",
                train_data=train_data,
                train_task_ids=[bench.task.id],
                feature_schema={"action_policy": policy, "context_length": 24},
                config={"seed": 0, "action_policy": policy},
                timeout=60.0,
                control_blind=False,
            )
            self.assertTrue(res_ok["contract_dry_run"]["ok"])
            self.assertTrue(res_ok["contract_dry_run"]["action_policy_checks_passed"])
            self.assertEqual(res_ok["contract_dry_run"]["action_policy_rules_checked"], 4)
            self.assertTrue(
                _is_action_policy_enforced(
                    res_ok["manifest"],
                    is_builtin_trainer=False,
                    eff_action_policy=policy,
                    dry_run=res_ok["contract_dry_run"],
                )
            )


# =============================================================================
# 3. [P2-1 GH + P2-1 Lake] Headroom Warning (>60s) & No-Op screen_templates
# =============================================================================


class TestV29HeadroomAndNoOpScreens(unittest.TestCase):
    def test_projected_hidden_seconds_above_60s_emits_headroom_warning(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="gh.cuc@1", dataset="gh"), frame=synthetic_frame(days=60, seed=5)
        )
        n_hidden = int(bench.stage("model_selection").size)
        n_local = int(bench.stage("calibration_uq").size)
        self.assertGreater(n_local, 0)
        self.assertGreater(n_hidden, 0)
        # Replay gh1_mode_b monolith: projected_hidden_seconds = 87.9s vs limits.total_seconds = 180.0 (Mode B)
        # Previously 0.80 * 180 = 144s missed 87.9s completely; V29 warns whenever > 60.0s!
        target_proj = 87.9
        fit_s = 3.0
        local_total_s = fit_s + (target_proj - fit_s) * (n_local / max(1, n_hidden))

        proj_88 = _project_hidden_runtime(
            {bench.task.id: _make_report(score=0.22, origins=n_local, seconds=local_total_s, fit_seconds=fit_s)},
            [bench],
            limits=Limits(total_seconds=180.0),
            mode_b=True,
        )
        self.assertGreater(proj_88["worst_projected_hidden_seconds"], PROJECTED_HIDDEN_HEADROOM_WARN_SECONDS)
        self.assertEqual(proj_88["blockers"], [])
        self.assertTrue(
            any("60s" in w and "余量预警" in w for w in proj_88["warnings"]),
            f"expected >60s headroom warning, got: {proj_88['warnings']}",
        )

        # Safe fast template (~40s projected) emits NO headroom warning
        safe_proj = 40.0
        safe_total_s = fit_s + (safe_proj - fit_s) * (n_local / max(1, n_hidden))
        proj_40 = _project_hidden_runtime(
            {bench.task.id: _make_report(score=0.22, origins=n_local, seconds=safe_total_s, fit_seconds=fit_s)},
            [bench],
            limits=Limits(total_seconds=180.0),
            mode_b=True,
        )
        self.assertLess(proj_40["worst_projected_hidden_seconds"], PROJECTED_HIDDEN_HEADROOM_WARN_SECONDS)
        self.assertEqual(proj_40["warnings"], [])

        # Verify check_candidate surfaces the >60s headroom warning cleanly in warnings
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[bench], limits=Limits(total_seconds=180.0))
            _patch_template(tools.work / "candidates" / "a", "heavy_monolith")
            inc_rep = {bench.task.id: _make_report(score=0.15, origins=n_local, seconds=1.0, fit_seconds=0.2)}
            cand_rep = {
                bench.task.id: _make_report(score=0.22, origins=n_local, seconds=local_total_s, fit_seconds=fit_s)
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                res_chk = tools.check_candidate("a")
            self.assertTrue(res_chk["ok"])
            self.assertGreater(res_chk["smoke"]["projected_hidden_seconds"], 60.0)
            self.assertTrue(any("余量预警" in w for w in res_chk.get("warnings", ())))

    def test_screen_templates_detects_identical_prediction_noop_edits_across_calls_and_within_batch(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="aq.flnt@1", dataset="aq"), frame=synthetic_frame(days=20, seed=11))
        inc_rep = {b1.task.id: _make_report(score=0.0, origins=40)}
        cand_rep_015 = {b1.task.id: _make_report(score=0.015, origins=40)}
        cand_rep_diff = {b1.task.id: _make_report(score=0.125, origins=40)}

        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[b1])
            src_pred = (tools.work / "candidates" / "a" / "template" / "predictor.py").read_text(encoding="utf-8")
            for vname in ("physics1", "gen2", "gen3", "final1"):
                vdir = tools.work / "variants" / vname
                vdir.mkdir(parents=True, exist_ok=True)
                (vdir / "predictor.py").write_text(src_pred + f"\n# distinct edit: {vname}\n", encoding="utf-8")

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value={}),
                patch.object(tools, "_attach_pre_screen", return_value=None),
            ):
                # Call 1: physics1 (first time seeing 0.015 -> NO no-op warning yet)
                with patch.object(tools, "_judge_template", return_value=cand_rep_015):
                    out1 = tools.screen_templates(["physics1"], scope="fast")
                self.assertNotIn("noop_variants", out1)
                self.assertNotIn("noop_edit_warning", out1["variants"][0])

                # Call 2: gen2 (distinct template_digest, identical score 0.015 -> MUST emit no-op warning!)
                with patch.object(tools, "_judge_template", return_value=cand_rep_015):
                    out2 = tools.screen_templates(["gen2"], scope="fast")
                self.assertIn("noop_variants", out2)
                self.assertEqual(out2["noop_variants"][0]["variant"], "gen2")
                self.assertEqual(out2["noop_variants"][0]["matched_variant"], "physics1")
                self.assertIn("noop_edit_warning", out2["variants"][0])
                self.assertIn("静默无操作", out2["note"])

                # Call 3: gen3 (identical 0.015) + final1 (distinct 0.125) in one batch
                def _judge_side(tpl_dir, *_args, **_kwargs):
                    txt = (Path(tpl_dir) / "predictor.py").read_text(encoding="utf-8")
                    return cand_rep_diff if "final1" in txt else cand_rep_015

                with patch.object(tools, "_judge_template", side_effect=_judge_side):
                    out3 = tools.screen_templates(["gen3", "final1"], scope="fast")
                by_name = {v["name"]: v for v in out3["variants"]}
                self.assertIn("noop_edit_warning", by_name["gen3"])
                self.assertNotIn("noop_edit_warning", by_name["final1"])


# =============================================================================
# 4. [P1-1 Lake, P1-1 GH, P1-2 Lake + Contract #4] Outer-Loop loop.py Fixes
# =============================================================================


class TestV29OuterLoopFixes(unittest.TestCase):
    def _make_evo(
        self,
        n_tasks: int,
        *,
        repeats: int = 2,
        concurrency: int = 8,
        gen0_auto: bool = True,
        reuse_incumbent: bool = True,
        tmp: str | None = None,
    ) -> Evolution:
        tasks = [SimpleNamespace(id=f"t{i}", dataset=f"g{i % 2}") for i in range(n_tasks)]
        suite = SimpleNamespace(
            id=f"s{n_tasks}",
            title=f"s{n_tasks}",
            train=[t.id for t in tasks],
            holdout=[],
            digest=f"sd{n_tasks}",
            gates=SuiteGates(),
            tasks=lambda _, _t=tasks: _t,
        )
        root = Path(tmp) if tmp else Path(tempfile.mkdtemp())
        lp = root / "ledger.sqlite3"
        cfg = EvolveConfig(
            suite=suite.id,
            repeats=repeats,
            concurrency=concurrency,
            gen0_auto_repeats=gen0_auto,
            reuse_incumbent=reuse_incumbent,
        )
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            return Evolution(cfg, lp)

    def test_gen0_auto_repeats_scales_only_when_concurrency_ge_2x_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Key V29 fix: C=8 on K=8 MUST stay repeats=2 (2 waves, not 4 waves / 2h!)
            self.assertEqual(self._make_evo(8, repeats=2, concurrency=8, tmp=tmp)._gen0_repeats(), 2)
            self.assertEqual(self._make_evo(8, repeats=2, concurrency=12, tmp=tmp)._gen0_repeats(), 2)
            # V34 wave alignment: C=24 on K=8 fits 3 reps in 1 full wave (24 eps, 0 idle) instead of 32 eps (2 waves).
            self.assertEqual(self._make_evo(8, repeats=2, concurrency=16, tmp=tmp)._gen0_repeats(), 4)
            self.assertEqual(self._make_evo(8, repeats=2, concurrency=24, tmp=tmp)._gen0_repeats(), 3)
            self.assertEqual(self._make_evo(8, repeats=2, concurrency=32, tmp=tmp)._gen0_repeats(), 4)
            self.assertEqual(self._make_evo(4, repeats=2, concurrency=8, tmp=tmp)._gen0_repeats(), 4)
            # Guards preserved
            self.assertEqual(self._make_evo(2, repeats=2, concurrency=4, tmp=tmp)._gen0_repeats(), 2)
            self.assertEqual(self._make_evo(8, repeats=5, concurrency=8, tmp=tmp)._gen0_repeats(), 5)
            self.assertEqual(self._make_evo(8, repeats=2, concurrency=16, gen0_auto=False, tmp=tmp)._gen0_repeats(), 2)
            self.assertEqual(self._make_evo(10, repeats=2, concurrency=30, tmp=tmp)._gen0_repeats(), 3)
            self.assertEqual(self._make_evo(10, repeats=2, concurrency=40, tmp=tmp)._gen0_repeats(), 4)
            self.assertEqual(self._make_evo(0, repeats=2, concurrency=16, tmp=tmp)._gen0_repeats(), 2)

    def _build_cold_start_run(
        self,
        tmp: str,
        *,
        inc_agent_score: float,
        bootstrap_max_steps: int = 3,
    ) -> tuple[Evolution, str, list, object]:
        root = Path(tmp)
        bench = synthetic_bench(task=synthetic_task(id="aq.t0@1", dataset="aq"), frame=synthetic_frame(days=20, seed=9))
        stage = bench.stage("model_selection")
        tasks = [bench.task]
        suite = SimpleNamespace(
            id="aq.boot@1",
            title="Aquatics Boot",
            train=[bench.task.id],
            holdout=[],
            digest="sd_boot",
            gates=SuiteGates(require_probes=False, min_delta=0.003),
            tasks=lambda _: tasks,
        )
        lp = root / "ledger.sqlite3"
        cfg = EvolveConfig(
            suite=suite.id,
            repeats=2,
            concurrency=2,
            generations=1,
            auto_fast_track=True,
            bootstrap_max_steps=bootstrap_max_steps,
        )
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, lp)
        evo._benches = {bench.task.id: bench}
        run_id = "evo:v29_boot"
        evo._log(run_id, "evolve_started", {
            "suite": suite.id,
            "seed": {"digest": "seed", "name": "seed", "behavior": "beh_seed"},
            "config": {"generations": 1, "repeats": 2},
        })
        evo._log(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
        evo._log(run_id, "round_finished", {
            "generation": 0,
            "incumbent": "seed",
            "outcome": "baseline",
            "episodes": [
                {
                    "task": bench.task.id,
                    "harness": "seed",
                    "role": "incumbent",
                    "replicate": r,
                    "episode": f"ep:g0_{r}",
                    "status": "finished",
                    "score": inc_agent_score,
                    "predictions": str(root / f"p_{r}.npz"),
                    "scored_start": False,
                }
                for r in range(2)
            ],
        })
        evo._log(run_id, "template_attribution_checked", {
            "generation": 0,
            "arms": {
                "incumbent": {
                    "harness": "seed",
                    "tasks": {
                        bench.task.id: {
                            "episode_mean": inc_agent_score,
                            "template": {"status": "ok", "score": 0.0},
                        }
                    },
                }
            },
        })
        return evo, run_id, tasks, stage

    def test_bootstrap_below_half_continues_mid_climb_and_aborts_only_when_stalled(self) -> None:
        # Case 1: Replay lake1_mode_a Step 2 (inc_agent=0.0505, Step 1=0.0, Step 2=+0.0173 < 0.02525,
        # step_gain=+0.0173 >= 0.005) -> MUST NOT abort at Step 2; continues to Step 3 and graduates!
        with tempfile.TemporaryDirectory() as tmp:
            evo, run_id, tasks, stage = self._build_cold_start_run(tmp, inc_agent_score=0.0505, bootstrap_max_steps=3)
            base_h_root = Path(tmp) / "h_base"
            fork(seed(), base_h_root)
            harnesses = {k: _fake_harness(k, root=base_h_root) for k in ("seed", "c1", "c2", "c3")}
            agent_dict = asdict(harnesses["seed"].agent)
            score_map = {"seed": 0.0, "c1": 0.0, "c2": 0.0173, "c3": 0.055}
            eval_map = {k: _eval_with_score(stage, v, label=k) for k, v in score_map.items()}
            steps_run: list[int] = []

            def _fake_ev(_rid, _gen, _inc, _view, _snap, **kwargs):
                st = int(kwargs["bootstrap_step"])
                steps_run.append(st)
                dig = f"c{st}"
                return {
                    "session": {
                        "status": "finished", "seconds": 2.0, "tokens": 50, "metered_tokens": 50, "final_text": "",
                    },
                    "candidates": [{
                        "name": "a", "status": "proposed", "ok": True, "digest": dig,
                        "harness": harnesses[dig], "agent": agent_dict,
                        "changes": [{"path": "template/predictor.py", "patch": f"+# {dig}"}],
                        "template_only": True,
                        "summary": dig, "proposal": "", "problems": [], "warnings": [],
                    }],
                }

            def _fake_ft(_rid, _gen, jobs, _snap, _plan_id, *, bootstrap_step=None, **_kw):
                return [
                    {
                        "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                        "task": t.id, "harness": h.digest, "role": role, "candidate": name,
                        "replicate": 0, "status": "finished", "score": score_map[h.digest],
                        "fast_track": True, "scored_start": True, "predictions": "p.npz",
                        "predictions_digest": f"pd_{h.digest}",
                        "probes": {
                            "probe_passed": True,
                            "probe_pass_rate": 0.90,
                            "probe_status": "passed",
                            "failed_probes": [],
                        },
                        "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    }
                    for h, role, name in jobs
                    for t in tasks
                ]

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=_fake_ev),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_evaluation", side_effect=lambda e: eval_map[e["harness"]]),
            ):
                grad = evo._run_bootstrap(
                    run_id, evo.view(run_id), State(incumbent="seed", generation=1, tried=set())
                )

            self.assertEqual(steps_run, [1, 2, 3], "Step 2 jumped +0.0173 and MUST continue to Step 3")
            self.assertIsNotNone(grad)
            self.assertEqual(grad["digest"], "c3")

        # Case 2: Genuinely stalled below-half (inc_agent=0.40, Step 1=0.12, Step 2=0.122 -> gain=0.002 < 0.005)
        # -> MUST abort early at Step 2 with exit_reason="below_half_agent_baseline"!
        with tempfile.TemporaryDirectory() as tmp:
            evo, run_id, tasks, stage = self._build_cold_start_run(tmp, inc_agent_score=0.40, bootstrap_max_steps=3)
            base_h_root2 = Path(tmp) / "h_base2"
            fork(seed(), base_h_root2)
            harnesses = {k: _fake_harness(k, root=base_h_root2) for k in ("seed", "c1", "c2", "c3")}
            agent_dict2 = asdict(harnesses["seed"].agent)
            score_map = {"seed": 0.0, "c1": 0.12, "c2": 0.122, "c3": 0.30}
            eval_map = {k: _eval_with_score(stage, v, label=k) for k, v in score_map.items()}
            steps_run = []

            def _fake_ev2(_rid, _gen, _inc, _view, _snap, **kwargs):
                st = int(kwargs["bootstrap_step"])
                steps_run.append(st)
                dig = f"c{st}"
                return {
                    "session": {
                        "status": "finished", "seconds": 2.0, "tokens": 50, "metered_tokens": 50, "final_text": "",
                    },
                    "candidates": [{
                        "name": "a", "status": "proposed", "ok": True, "digest": dig,
                        "harness": harnesses[dig], "agent": agent_dict2,
                        "changes": [{"path": "template/predictor.py", "patch": f"+# {dig}"}],
                        "template_only": True,
                        "summary": dig, "proposal": "", "problems": [], "warnings": [],
                    }],
                }

            def _fake_ft2(_rid, _gen, jobs, _snap, _plan_id, *, bootstrap_step=None, **_kw):
                return [
                    {
                        "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                        "task": t.id, "harness": h.digest, "role": role, "candidate": name,
                        "replicate": 0, "status": "finished", "score": score_map[h.digest],
                        "fast_track": True, "scored_start": True, "predictions": "p.npz",
                        "predictions_digest": f"pd_{h.digest}",
                        "probes": {
                            "probe_passed": True,
                            "probe_pass_rate": 0.90,
                            "probe_status": "passed",
                            "failed_probes": [],
                        },
                        "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    }
                    for h, role, name in jobs
                    for t in tasks
                ]

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=_fake_ev2),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft2),
                patch.object(evo, "_evaluation", side_effect=lambda e: eval_map[e["harness"]]),
            ):
                grad2 = evo._run_bootstrap(
                    run_id, evo.view(run_id), State(incumbent="seed", generation=1, tried=set())
                )

            self.assertEqual(steps_run, [1, 2], "Stalled below-half run MUST early-abort at Step 2")
            self.assertIsNone(grad2)
            with Ledger(evo.ledger_path) as led:
                boot_evs = [e.body for e in led.events(run_id) if e.kind == "bootstrap_step_finished"]
            self.assertEqual(boot_evs[-1]["exit_reason"], "below_half_agent_baseline")

    def test_bootstrap_graduation_targeted_incumbent_reuse_tops_up_only_deficit_tasks(self) -> None:
        # Replay gh1_mode_b Gen 1 graduation: 8 tasks, 6 have 4 stable Gen 0 episodes,
        # 2 tasks (t0, t5) had 1 Gen 0 timeout -> n=3 (<4).
        # Graduation MUST reuse the 6 stable n=4 tasks and top up ONLY {t0: 1, t5: 1}!
        # V31 Pillar 5: concurrency-aware incumbent pool enforces min_pool_reps=4 when concurrency >= 2*N (16 >= 16).
        with tempfile.TemporaryDirectory() as tmp:
            evo = self._make_evo(8, repeats=2, concurrency=16, tmp=tmp)
            inc = _fake_harness("seed_dig")
            grad_h = _fake_harness("grad_dig")
            snap = Snapshot(0, {t.id: None for t in evo.tasks})
            meas = "meas_v29"
            gen0_eps = []
            for idx, task in enumerate(evo.tasks):
                n_reps = 3 if task.id in ("t0", "t5") else 4
                for rep in range(n_reps):
                    gen0_eps.append({
                        "task": task.id,
                        "harness": inc.digest,
                        "role": "incumbent",
                        "replicate": rep,
                        "episode": f"ep:g0_{idx}_{rep}",
                        "status": "finished",
                        "score": 0.16 + 0.002 * rep,
                        "predictions": f"/tmp/p_{idx}_{rep}.npz",
                        "scored_start": False,
                        "exit_code": 0,
                        "local_evaluations": 2,
                        "submissions": 1,
                        "uncompensated_lost_seconds": 0.0,
                        "kept_start": False,
                        "auto_ratchet": False,
                        "auto_workspace_ratchet": False,
                        "tool_loop_aborted": False,
                        "start_local_score": 0.0,
                        "score_limits_match": True,
                    })
            view = {
                "rounds": [{
                    "generation": 0,
                    "finished": True,
                    "plan": {"measurement": meas},
                    "episodes": gen0_eps,
                }],
            }
            with patch.object(evo, "_evaluation", return_value=SimpleNamespace()):
                targeted = evo._targeted_incumbent_reuse_plan(
                    view, inc, snap, meas, generation=1, min_pool_reps=4
                )
            self.assertIsNotNone(targeted)
            reused_entries, refresh_tasks = targeted
            # Only the 2 deficit tasks are refreshed (1 rep each); all 6 stable n=4 tasks are reused!
            self.assertEqual(refresh_tasks, {"t0": 1, "t5": 1})
            reused_tids = {e["task"] for e in reused_entries}
            self.assertEqual(reused_tids, {"t1", "t2", "t3", "t4", "t6", "t7"})
            self.assertEqual(len(reused_entries), 6 * 2)

            # Verify full _round graduation path logs incumbent_refresh_tasks={"t0": 1, "t5": 1}
            # (and NOT incumbent_refresh_repeats=1 across all 8 tasks!)
            captured_plan: list[dict] = []
            orig_log = evo._log

            def _capture_log(rid, kind, body):
                if kind == "round_planned":
                    captured_plan.append(dict(body))
                return orig_log(rid, kind, body)

            with (
                patch("ecogym.evolution.loop.resolve", side_effect={inc.digest: inc, grad_h.digest: grad_h}.get),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda _h, d: f"beh_{d}"),
                patch("ecogym.evolution.loop._guidance_digest", return_value=None),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_log", side_effect=_capture_log),
                patch.object(evo, "_evaluation", return_value=SimpleNamespace()),
                patch.object(evo, "_measurement", return_value=meas),
                patch.object(evo, "_orchestration_digest", return_value="orch1"),
                patch.object(evo, "_run_episode_pool", side_effect=RuntimeError("stop_after_plan")),
                self.assertRaisesRegex(RuntimeError, "stop_after_plan"),
            ):
                evo._round(
                    "evo:v29_grad",
                    view,
                    State(incumbent=inc.digest, generation=1, tried=set()),
                    graduated_candidate={"name": "boot", "digest": grad_h.digest, "harness": grad_h},
                )
            self.assertEqual(len(captured_plan), 1)
            self.assertEqual(captured_plan[0].get("incumbent_refresh_tasks"), {"t0": 1, "t5": 1})
            self.assertIsNone(captured_plan[0].get("incumbent_refresh_repeats"))

    def test_contract4_telemetry_parity_uncompensated_slow_wait_and_tool_loop_aborted(self) -> None:
        # 1. tool_loop_aborted ALWAYS yields provider_starved=False (even if slow wait or provider_starved set!)
        tla_payload = {
            "status": "timeout",
            "exit_code": 1,
            "tool_loop_aborted": True,
            "termination_reason": "tool_loop_aborted",
            "excess_slow_wait_seconds": 900.0,
            "uncompensated_excess_slow_wait_seconds": 900.0,
            "streaming_tokens_per_sec": 10.0,
            "local_evaluations": 0,
            "submissions": 0,
            "budget_seconds": 1800.0,
        }
        self.assertFalse(_is_provider_starved(tla_payload))
        self.assertFalse(_is_provider_starved({**tla_payload, "provider_starved": True}))
        tla_hf = _episode_health_fields(tla_payload, budget_seconds=1800.0)
        self.assertTrue(tla_hf["tool_loop_aborted"])
        self.assertFalse(tla_hf["provider_starved"])
        self.assertEqual(tla_hf["uncompensated_excess_slow_wait_seconds"], 900.0)

        # Nested stats tool_loop_aborted also propagated cleanly
        tla_nested = _episode_health_fields(
            {"status": "timeout", "stats": {"tool_loop_aborted": True, "uncompensated_excess_slow_wait_seconds": 45.2}}
        )
        self.assertTrue(tla_nested["tool_loop_aborted"])
        self.assertEqual(tla_nested["uncompensated_excess_slow_wait_seconds"], 45.2)

        # 2. Genuine uncompensated slow-throttle timeout (>= 0.30*budget + unknown tps low_progress OR tps < 20)
        #    -> starved=True (matches runner._is_slow_stream_provider_starved Contract #4 parity!)
        slow_starved_low_prog = {
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 1,
            "submissions": 0,
            "budget_seconds": 1800.0,
            "excess_slow_wait_seconds": 700.0,
            "slow_wait_compensated_seconds": 100.0,
            "uncompensated_excess_slow_wait_seconds": 600.0,  # 33.3% >= 30%
        }
        self.assertTrue(_is_provider_starved(slow_starved_low_prog))
        hf_starved = _episode_health_fields(slow_starved_low_prog, budget_seconds=1800.0)
        self.assertTrue(hf_starved["provider_starved"])
        self.assertEqual(hf_starved["uncompensated_excess_slow_wait_seconds"], 600.0)

        # Healthy >= 20 tok/s stream stays provider_starved=False even when low_progress (Contract #4 parity)
        self.assertFalse(_is_provider_starved({**slow_starved_low_prog, "streaming_tokens_per_sec": 35.0}))

        slow_starved_low_tps = {
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 3,
            "submissions": 1,
            "budget_seconds": 1800.0,
            "uncompensated_excess_slow_wait_seconds": 600.0,
            "streaming_tokens_per_sec": 15.0,  # < 0.65 * 40.0 = 26.0 tok/s relative baseline
            "baseline_stream_tps": 40.0,
            "throttle_excess_seconds": 660.0,
            "throttle_compensated_seconds": 60.0,
        }
        self.assertTrue(_is_provider_starved(slow_starved_low_tps))

        # 3. Healthy high-throughput thinking stream (>= 20 tok/s & active progress) -> provider_starved=False!
        healthy_thinking = {
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 4,
            "submissions": 1,
            "budget_seconds": 1800.0,
            "excess_slow_wait_seconds": 700.0,
            "slow_wait_compensated_seconds": 100.0,
            "uncompensated_excess_slow_wait_seconds": 600.0,
            "streaming_tokens_per_sec": 42.5,
        }
        self.assertFalse(_is_provider_starved(healthy_thinking))
        hf_healthy = _episode_health_fields(healthy_thinking, budget_seconds=1800.0)
        self.assertFalse(hf_healthy["provider_starved"])
        self.assertEqual(hf_healthy["uncompensated_excess_slow_wait_seconds"], 600.0)

        # 4. Derived uncompensated_excess_slow_wait_seconds = max(0, excess - slow_comp)
        hf_derived = _episode_health_fields(
            {
                "status": "finished",
                "exit_code": 0,
                "excess_slow_wait_seconds": 520.0,
                "slow_wait_compensated_seconds": 200.0,
            }
        )
        self.assertEqual(hf_derived["uncompensated_excess_slow_wait_seconds"], 320.0)


if __name__ == "__main__":
    unittest.main()
