"""End-to-end cross-workstream integration tests for V29.

Covers every cross-workstream seam across:
1. Contract #1 (`action_policy_enforced` + per-column weather slots + `contract_version` stamping):
   `sequence_features.py` -> `worker_main.py` -> `broker.py` -> `evolver.py`
   (including real PyTorch `dlinear_revin` when `ECOGYM_MODEL_PYTHON` / py310 is available,
   unenforced explicit `channel_independent=True` conflict -> `"v28_unenforced"` + `legacy`,
   tabular policy enforcement -> `"v28_action_policy"`, and dedup-hit `channel_independent` sync).
2. Contract #2 (Per-target sparse eligibility + partial-target scoring + empty-local submit +
   `_fast_benches` & `cell_n` collapse / horizon-aliasing guards):
   `origins.py` -> `partitions.py` -> `scoring.py` -> `harness.py` -> `suite.py` ->
   `gates.py` -> `judge.py` -> `probes.py` -> `tools.py` -> `evolver.py`.
3. Contract #3 & #4 (AIMD 429 + pacing hint budget gate + `uncompensated_excess_slow_wait_seconds` +
   `tool_loop_aborted` parity):
   `agent.py` -> `gateway.py` -> `runner.py` -> `loop.py`.
4. `fit()` OOF batched `predict_artifact_batch` / `predict_artifact_prefix_oof` causal parity & LRU caching.
5. Offline replays against downloaded V28 ledgers in `scratch/v29_audit/`:
   - `lake1_mode_a` bootstrap step 2 continuation (`#309` / `#313`)
   - `gh1_mode_b` graduation 2-task incumbent top-up (real folded Gen 0 view)
   - `gen0_auto_repeats` at `c=8, K=8`
   - `gh1_mode_b #444` simultaneous gate failures (no short-circuit)
   - `gh1_mode_b #523` `pre_horizons[6] = -0.0905` strong-template block
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.request
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.domains import load_domains
from ecogym.domains.aquatics.loader import (
    calendar_doy_features,
    compute_aquatic_event_flag,
    do_saturation_mg_l,
    generate_synoptic_nwp_vintages,
    utc_to_step,
)
from ecogym.episodes.gateway import Gateway, _UpstreamLimiter
from ecogym.episodes.judge import Limits, calibration_pre_stage, judge_program
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import client_shim, worker_main
from ecogym.episodes.models import sequence_features as sf
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.runner import (
    _is_slow_stream_provider_starved,
    _make_budget_hint_callback,
)
from ecogym.episodes.sandbox import discover_runtime
from ecogym.episodes.tools import (
    LOCAL_PROBE_SAMPLE_SIZE,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    apply_probe_non_regression_guard,
    walk_forward_selection,
)
from ecogym.evaluation import gates as gates_mod
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.probes import DEFAULT_LOCAL_PROBE_SAMPLE_SIZE, run_counterfactual_probe
from ecogym.evaluation.suite import SuiteGates, TaskPair, compare_suite
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution.evolver import (
    CURRENT_ARTIFACT_CONTRACT_VERSION,
    FAST_REP_MIN_ORIGINS,
    LOCAL_COLLAPSE_MIN_CELL_N,
    UNENFORCED_ARTIFACT_CONTRACT_VERSION,
    EvolverTools,
    _classify_artifact_contract,
    _horizon_aliasing_findings,
    _is_action_policy_enforced,
)
from ecogym.evolution.fold import fold as fold_evolution
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _episode_health_fields,
    _is_provider_starved,
)
from ecogym.harness import seed as seed_harness
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.protocol.origins import eligible, eligible_cells, eligible_per_target
from ecogym.protocol.partitions import MIN_SPARSE_UQ_ELIGIBLE
from ecogym.protocol.views import open_stage
from ecogym.solvers.base import Genome
from ecogym.task.spec import task_spec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

load_domains()

_AUDIT_DIR = Path(
    "/Users/jiezhou/.gemini/antigravity/brain/2b60f15a-9d35-4472-a6ff-293f2f96dd74/scratch/v29_audit"
)


def _resolve_torch_python() -> Path | None:
    candidates = [
        os.environ.get("ECOGYM_MODEL_PYTHON"),
        os.environ.get("ECOGYM_TEST_TORCH_PYTHON"),
        str(Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python"),
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def _make_multitarget_action_weather_item(task_id: str = "suite.ctrl_wx@1", *, seed: int = 7) -> dict[str, Any]:
    """Synthetic multi-target panel with opposite-sign actions, neutral action, and 3 weather columns."""

    rng = np.random.default_rng(seed)
    n = 110
    t = np.arange(n, dtype=np.float64)
    u_heat = np.sin(t / 5.0) + rng.normal(0.0, 0.15, n)
    u_neutral = np.cos(t / 7.0) + rng.normal(0.0, 0.20, n)
    w_temp = 18.0 + 4.0 * np.sin(t / 12.0) + rng.normal(0.0, 0.2, n)
    w_rad = np.maximum(0.0, 300.0 * np.sin(t / 6.0) + 150.0)
    w_wind = 3.0 + np.abs(rng.normal(0.0, 0.8, n))

    y_pos = np.zeros(n, dtype=np.float64)
    y_neg = np.zeros(n, dtype=np.float64)
    y_pos[0], y_neg[0] = 20.0, 10.0
    for i in range(1, n):
        y_pos[i] = 0.7 * y_pos[i - 1] + 0.3 * w_temp[i] + 1.5 * u_heat[i] + 0.002 * w_rad[i] + rng.normal(0.0, 0.1)
        y_neg[i] = 0.7 * y_neg[i - 1] - 0.15 * w_temp[i] - 1.2 * u_heat[i] + 0.2 * w_wind[i] + rng.normal(0.0, 0.1)

    cols = ["y_pos", "y_neg", "u_heat", "u_neutral", "w_temp", "w_rad", "w_wind"]
    vals = np.column_stack([y_pos, y_neg, u_heat, u_neutral, w_temp, w_rad, w_wind])
    fut_cols = ["u_heat", "u_neutral", "w_temp", "w_rad", "w_wind"]
    horizons = [1, 3]
    max_h = max(horizons)
    fit_fut = np.full((n, max_h, len(fut_cols)), np.nan, dtype=np.float64)
    for i in range(n):
        for h in range(1, max_h + 1):
            if i + h < n:
                fit_fut[i, h - 1, :] = vals[i + h, 2:]
    spec = {
        "task": task_id,
        "step": "1h",
        "targets": ["y_pos", "y_neg"],
        "horizons": horizons,
        "season_steps": 1,
        "columns": [
            {"name": "y_pos", "role": "target"},
            {"name": "y_neg", "role": "target"},
            {"name": "u_heat", "role": "action"},
            {"name": "u_neutral", "role": "action"},
            {"name": "w_temp", "role": "environment"},
            {"name": "w_rad", "role": "environment"},
            {"name": "w_wind", "role": "environment"},
        ],
        "known_future_columns": list(fut_cols),
        "known_future_specs": [
            {"name": "u_heat", "role": "action"},
            {"name": "u_neutral", "role": "action"},
            {"name": "w_temp", "role": "environment"},
            {"name": "w_rad", "role": "environment"},
            {"name": "w_wind", "role": "environment"},
        ],
        "future_pairings": {},
    }
    return {
        "task_id": task_id,
        "stage": "calibration_fit_prefix",
        "step": "1h",
        "columns": cols,
        "values": vals,
        "spec": spec,
        "future_columns": list(fut_cols),
        "fit_future": fit_fut,
    }


def _make_sparse_sensor_bench(
    task_id: str = "aquatics.neon.lakes@1:NEON_CRAM",
    *,
    site: str = "NEON_BARC",
    days: int = 1200,
    do_visible_valid: bool = False,
    seed: int = 13,
) -> Bench:
    """Build a CRAM/LIRO-like sparse-sensor NEON aquatics Bench (min_history_finite set)."""

    dspec = dataset_spec("neon_aquatics_daily")
    specs_1d = {c.name: c for c in dspec.columns if c.max_horizon is None}
    vspecs = {c.name: c for c in dspec.vintage_columns}
    start_step = utc_to_step(datetime(2017, 8, 20, tzinfo=UTC), 1)
    rng = np.random.default_rng(seed)

    steps = np.arange(start_step, start_step + days, dtype=np.int64)
    doy_sin, doy_cos = calendar_doy_features(steps, 1)
    air = 18.0 + 10.0 * doy_sin + rng.normal(0.0, 1.5, days)
    solar = np.clip(210.0 + 100.0 * doy_sin + rng.normal(0.0, 20.0, days), 20.0, 480.0)
    precip = np.where(rng.random(days) < 0.25, rng.exponential(3.0, days), 0.0)
    wind = np.clip(3.0 + rng.normal(0.0, 0.8, days), 0.3, 25.0)
    wt = np.clip(16.0 + 8.0 * doy_sin + 0.25 * (air - 18.0) + rng.normal(0.0, 0.5, days), 1.0, 38.0)
    do = np.clip(0.92 * do_saturation_mg_l(wt) + rng.normal(0.0, 0.3, days), 1.5, 18.0)
    chla = np.clip(12.0 + 4.0 * doy_sin + 0.03 * solar + rng.normal(0.0, 1.2, days), 0.5, 180.0)

    if not do_visible_valid:
        # Mirror CRAM/LIRO: DO offline across the visible calibration_uq window, back online in model_selection.
        vis_end = int(days * 0.32)
        do[:vis_end] = np.nan
        wt[30] = np.nan
        chla[45] = np.nan

    cols = {
        "water_temperature": wt,
        "dissolved_oxygen": do,
        "chlorophyll_a": chla,
        "do_saturation": do_saturation_mg_l(wt),
        "air_temperature": air,
        "precipitation": precip,
        "solar_radiation": solar,
        "wind_speed": wind,
        "doy_sin": doy_sin,
        "doy_cos": doy_cos,
        "aquatic_event_flag": compute_aquatic_event_flag(wt, do, chla, steps=steps),
    }
    vintages = {
        site: generate_synoptic_nwp_vintages(dspec.id, site, steps, cols, max_horizon=7, steps_per_day=1)
    }
    frame = Frame.build(dspec.id, dspec.step, [(site, steps, cols)], specs_1d, vintages=vintages, vintage_specs=vspecs)
    base_task = task_spec("aquatics.neon.lakes@1")
    task = replace(base_task, id=task_id, episodes=(site,))
    return Bench(task, frame, optimization=[site], dataset_digest=f"sparse_{site}_{seed}")


def _make_empty_local_bench(task_id: str = "sparse.empty_local@1") -> Bench:
    """Build a Bench whose calibration_uq stage legitimately has 0 eligible origins."""

    b = synthetic_bench(task=synthetic_task(id=task_id, dataset="empty_ds"), frame=synthetic_frame(days=20, seed=5))
    assert b.stage("calibration_uq").size == 0
    return b


def _make_eval_with_horizon_deltas(
    stage: StageData,
    *,
    cand_rmse_by_h: dict[int, float],
    base_rmse: float = 1.0,
) -> Evaluation:
    """Build an Evaluation whose per-horizon skill equals ``1 - cand_rmse_by_h[h] / base_rmse``."""

    n_cells = len(stage.cells)
    n_obs = stage.size
    rng = np.random.default_rng(123)
    signs = rng.choice([-1.0, 1.0], size=(n_cells, n_obs))
    obs = np.zeros((n_cells, n_obs), dtype=np.float64)
    base = signs * base_rmse
    pred = np.zeros((n_cells, n_obs), dtype=np.float64)
    for ci, cell in enumerate(stage.cells):
        err = float(cand_rmse_by_h[int(cell.horizon)])
        pred[ci] = signs[ci] * err
    st = StageData(
        name=stage.name,
        origins=stage.origins,
        cells=stage.cells,
        observed=obs,
        baseline=base,
        blocks=stage.blocks,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=stage.weights,
        strata=stage.strata,
        cell_eligible=getattr(stage, "cell_eligible", None),
    )
    return Evaluation(
        genome=Genome(solver="mock", params={"h": sorted(cand_rmse_by_h.items())}),
        stage=st,
        predicted=pred,
        clipped=np.zeros(n_cells, dtype=np.int64),
        raw_predicted=pred.copy(),
    )


# ---------------------------------------------------------------------------
# 1. Contract #1 End-to-End: sequence_features -> worker_main -> broker -> evolver
# ---------------------------------------------------------------------------


class TestV29Contract1ActionPolicyAndStamping(unittest.TestCase):
    def test_sequence_enforced_vs_unenforced_and_tabular_contract_stamping(self) -> None:
        item = _make_multitarget_action_weather_item("suite.ctrl_wx@1", seed=17)
        policy = {
            "y_pos": {"u_heat": "positive", "u_neutral": "neutral"},
            "y_neg": {"u_heat": "negative", "u_neutral": "neutral"},
        }

        # 1a) Auto-multivariate (channel_independent omitted) + per-column weather slots + action_policy
        payload_enf, ci_enf, schema_enf = sf.build_sequence_train_payload(
            [item],
            feature_schema={},
            action_policy=policy,
        )
        self.assertFalse(ci_enf)
        self.assertFalse(schema_enf["channel_independent"])
        # Multivariate preserves every individual weather column without collapsing into 1 scalar
        self.assertTrue({"w_temp", "w_rad", "w_wind"}.issubset(set(schema_enf.get("shared_future_columns") or ())))
        self.assertTrue(schema_enf.get("sequence_action_policy_compilable"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=store)
            try:
                art_enf = broker.train_standalone(
                    name="seq_policy_enforced",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data=payload_enf,
                    feature_schema=schema_enf,
                    config={"lookback": 8},
                    action_policy=policy,
                    train_tasks=["suite.ctrl_wx@1"],
                    seed=0,
                )
                self.assertTrue(art_enf["action_policy_enforced"])
                self.assertTrue(art_enf["config"]["action_policy_enforced"])
                self.assertTrue(art_enf["metrics"]["action_policy_enforced"])
                self.assertTrue(
                    _is_action_policy_enforced(
                        art_enf,
                        is_builtin_trainer=True,
                        is_sequence=True,
                        eff_action_policy=policy,
                    )
                )
                self.assertEqual(_classify_artifact_contract(art_enf), "current")

                # Serve-time counterfactual verification: neutral u_neutral -> exact 0.0 delta!
                hist_tail = item["values"][:30]
                fut_base = np.zeros((3, 5), dtype=np.float64)
                fut_base[:, 2:] = [20.0, 250.0, 3.0]
                fut_neut = fut_base.copy()
                fut_neut[:, 1] = 25.0
                fc_base, _ = broker.predict_artifact(
                    art_enf["digest"],
                    hist_tail,
                    future=fut_base,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                fc_neut, _ = broker.predict_artifact(
                    art_enf["digest"],
                    hist_tail,
                    future=fut_neut,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                for tname in ("y_pos", "y_neg"):
                    np.testing.assert_allclose(fc_neut[tname], fc_base[tname], atol=1e-12, rtol=0.0)

                # Positive/negative sign enforcement on u_heat
                fut_heat = fut_base.copy()
                fut_heat[:, 0] = 10.0
                fc_heat, _ = broker.predict_artifact(
                    art_enf["digest"],
                    hist_tail,
                    future=fut_heat,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                self.assertGreaterEqual(fc_heat["y_pos"][0] - fc_base["y_pos"][0], -1e-9)
                self.assertLessEqual(fc_heat["y_neg"][0] - fc_base["y_neg"][0], 1e-9)

                # 1b) Explicit channel_independent=True with conflicting opposite-sign policy -> UNENFORCED!
                payload_ci, ci_flag, schema_ci = sf.build_sequence_train_payload(
                    [item],
                    feature_schema={"channel_independent": True},
                    action_policy=policy,
                )
                self.assertTrue(ci_flag)
                self.assertEqual(int(schema_ci.get("env_future_slots", 0)), 3)
                self.assertFalse(schema_ci.get("sequence_action_policy_compilable"))
                art_un = broker.train_standalone(
                    name="seq_policy_unenforced",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data=payload_ci,
                    feature_schema=schema_ci,
                    config={"lookback": 8},
                    action_policy=policy,
                    train_tasks=["suite.ctrl_wx@1"],
                    seed=0,
                )
                self.assertFalse(art_un["action_policy_enforced"])
                self.assertFalse(art_un["config"]["action_policy_enforced"])
                self.assertFalse(art_un["metrics"]["action_policy_enforced"])
                self.assertIs(art_un["config"].get("sequence_action_policy_compilable"), False)
                self.assertFalse(
                    _is_action_policy_enforced(
                        art_un,
                        is_builtin_trainer=True,
                        is_sequence=True,
                        eff_action_policy=policy,
                    )
                )
                self.assertEqual(_classify_artifact_contract(art_un), "legacy")

                # 1c) Built-in tabular trainers:
                #     - neutral-only policy on builtin_ridge_mlp -> enforced=True -> current contract!
                #     - signed positive/negative policy on builtin_ridge_mlp (no monotone head) -> truthfully False!
                neutral_only = {"y_pos": {"u_neutral": "neutral"}, "y_neg": {"u_neutral": "neutral"}}
                tab_payload_n, _, tab_schema_n = EvolverTools._prepare_standalone_train_data(
                    [item], is_sequence=False, feature_schema={"action_policy": neutral_only}
                )
                art_tab_n = broker.train_standalone(
                    name="tab_neutral_enforced",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data=tab_payload_n,
                    feature_schema=tab_schema_n,
                    config={"alpha": 1.0},
                    action_policy=neutral_only,
                    train_tasks=["suite.ctrl_wx@1"],
                    seed=0,
                )
                self.assertTrue(art_tab_n["action_policy_enforced"])
                self.assertTrue(
                    _is_action_policy_enforced(
                        art_tab_n,
                        is_builtin_trainer=True,
                        is_sequence=False,
                        eff_action_policy=neutral_only,
                    )
                )
                self.assertEqual(_classify_artifact_contract(art_tab_n), "current")

                tab_payload_s, _, tab_schema_s = EvolverTools._prepare_standalone_train_data(
                    [item], is_sequence=False, feature_schema={"action_policy": policy}
                )
                art_tab_s = broker.train_standalone(
                    name="tab_signed_ridge_unenforced",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data=tab_payload_s,
                    feature_schema=tab_schema_s,
                    config={"alpha": 1.0},
                    action_policy=policy,
                    train_tasks=["suite.ctrl_wx@1"],
                    seed=0,
                )
                self.assertFalse(art_tab_s["action_policy_enforced"])
                self.assertFalse(
                    _is_action_policy_enforced(
                        art_tab_s,
                        is_builtin_trainer=True,
                        is_sequence=False,
                        eff_action_policy=policy,
                    )
                )
                self.assertEqual(_classify_artifact_contract(art_tab_s), "legacy")
            finally:
                broker.close()

    def test_evolver_train_standalone_stamps_enforced_vs_unenforced_and_syncs_dedup_ci(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v29.c1@1", dataset="c1"), frame=synthetic_frame(days=40, seed=3)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_pretrained_enabled=False,
                model_acquire_enabled=False,
                model_device="cpu",
            )
            ctx = ModelToolsContext(
                cfg,
                run_id="evo:v29_c1",
                artifacts=ArtifactStore(root / "arts"),
                cache=broker_mod.ModelCache(root / "cache"),
            )
            events_seen: list[tuple[str, dict[str, Any]]] = []
            tools = EvolverTools(
                root=root / "ev",
                incumbent=seed_harness(),
                names=("a",),
                tag="v29_c1",
                smoke=bench,
                runtime=discover_runtime(),
                limits=Limits(fit_seconds=15.0, forecast_seconds=15.0, total_seconds=45.0),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda kind, body: events_seen.append((kind, dict(body))),
                generation=1,
                suite_gates=SuiteGates(),
                model_context=ctx,
            )
            tools.work.mkdir(parents=True, exist_ok=True)
            item = _make_multitarget_action_weather_item(bench.task.id, seed=29)
            multi_policy = {
                "y_pos": {"u_heat": "positive", "u_neutral": "neutral"},
                "y_neg": {"u_heat": "negative", "u_neutral": "neutral"},
            }
            fake_eval_ok = {
                "status": "ok",
                "mean": 0.12,
                "tasks": {bench.task.id: {"status": "ok", "score": 0.12}},
            }
            rendered_ci_flags: list[bool] = []
            orig_render = EvolverTools._render_artifact_probe_template

            def _capture_render(*args: Any, **kwargs: Any) -> None:
                rendered_ci_flags.append(bool(kwargs.get("channel_independent", True)))
                return orig_render(*args, **kwargs)

            try:
                with (
                    mock.patch.object(evolver_mod, "calibration_fit_prefix_data", return_value=item),
                    mock.patch.object(tools, "_evaluate_probe_template", return_value=fake_eval_ok),
                    mock.patch.object(EvolverTools, "_render_artifact_probe_template", side_effect=_capture_render),
                ):
                    r_enf = tools.train_standalone_model(
                        name="seq_enf_e2e",
                        kind="sequence_forecaster",
                        trainer_or_script="builtin_ridge_mlp",
                        config={"lookback": 8, "seed": 0},
                        action_policy=multi_policy,
                    )
                    self.assertEqual(r_enf["contract_version"], CURRENT_ARTIFACT_CONTRACT_VERSION)
                    self.assertTrue(r_enf["action_policy_enforced"])
                    self.assertEqual(rendered_ci_flags[-1], False)

                    # Second identical call hits dedup cache -> MUST STILL render with channel_independent=False!
                    r_dedup = tools.train_standalone_model(
                        name="seq_enf_e2e_dup",
                        kind="sequence_forecaster",
                        trainer_or_script="builtin_ridge_mlp",
                        config={"lookback": 8, "seed": 0},
                        action_policy=multi_policy,
                    )
                    self.assertEqual(r_dedup["artifact_digest"], r_enf["artifact_digest"])
                    self.assertEqual(r_dedup["contract_version"], CURRENT_ARTIFACT_CONTRACT_VERSION)
                    self.assertEqual(rendered_ci_flags[-1], False)

                    # Unenforced call (explicit channel_independent=True with conflicting policy) -> "v28_unenforced"!
                    r_un = tools.train_standalone_model(
                        name="seq_unenforced_e2e",
                        kind="sequence_forecaster",
                        trainer_or_script="builtin_ridge_mlp",
                        feature_schema={"channel_independent": True},
                        config={"lookback": 8, "seed": 1},
                        action_policy=multi_policy,
                    )
                    self.assertEqual(r_un["contract_version"], UNENFORCED_ARTIFACT_CONTRACT_VERSION)
                    self.assertFalse(r_un["action_policy_enforced"])
                    self.assertEqual(_classify_artifact_contract(r_un), "legacy")
                    self.assertTrue(r_un.get("action_policy_warning"))
            finally:
                if ctx.broker is not None:
                    ctx.broker.close()

    def test_real_pytorch_dlinear_revin_contract1_enforced_when_available(self) -> None:
        torch_py = _resolve_torch_python()
        if torch_py is None:
            self.skipTest("PyTorch model-python environment not available")
        item = _make_multitarget_action_weather_item("suite.torch_c1@1", seed=31)
        policy = {
            "y_pos": {"u_heat": "positive", "u_neutral": "neutral"},
            "y_neg": {"u_heat": "negative", "u_neutral": "neutral"},
        }
        payload, ci, fschema = sf.build_sequence_train_payload([item], feature_schema={}, action_policy=policy)
        self.assertFalse(ci)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=store, python_executable=torch_py
            )
            try:
                art = broker.train_standalone(
                    name="dlinear_c1_e2e",
                    kind="sequence_forecaster",
                    trainer="dlinear_revin",
                    train_data=payload,
                    feature_schema=fschema,
                    config={"lookback": 10, "epochs": 4, "patience": 2},
                    action_policy=policy,
                    train_tasks=["suite.torch_c1@1"],
                    seed=0,
                )
                self.assertTrue(art["action_policy_enforced"])
                self.assertTrue(
                    _is_action_policy_enforced(
                        art, is_builtin_trainer=True, is_sequence=True, eff_action_policy=policy
                    )
                )
                self.assertEqual(_classify_artifact_contract(art), "current")

                hist_tail = item["values"][:30]
                fut_base = np.zeros((3, 5), dtype=np.float64)
                fut_base[:, 2:] = [18.0, 200.0, 2.5]
                fut_neut = fut_base.copy()
                fut_neut[:, 1] = 40.0
                fc_b, _ = broker.predict_artifact(
                    art["digest"],
                    hist_tail,
                    future=fut_base,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                fc_n, _ = broker.predict_artifact(
                    art["digest"],
                    hist_tail,
                    future=fut_neut,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                for tname in ("y_pos", "y_neg"):
                    np.testing.assert_allclose(fc_n[tname], fc_b[tname], atol=1e-6, rtol=1e-6)
            finally:
                broker.close()


# ---------------------------------------------------------------------------
# 2. Contract #2 End-to-End: Sparse-Sensor Eligibility -> Scoring/Gates -> Tools -> Evolver
# ---------------------------------------------------------------------------


class TestV29Contract2SparseSensorEndToEnd(unittest.TestCase):
    def test_sparse_cram_like_panel_origins_partitions_scoring_gates_probes_and_evolver(self) -> None:
        bench_sparse = _make_sparse_sensor_bench(
            "aquatics.neon.lakes@1:NEON_CRAM", site="NEON_BARC", days=1200, do_visible_valid=False, seed=13
        )
        bench_healthy = _make_sparse_sensor_bench(
            "aquatics.neon.lakes@1:NEON_BARC", site="NEON_BARC", days=1200, do_visible_valid=True, seed=29
        )
        bench_tiny = synthetic_bench(
            task=synthetic_task(id="sparse.tomb@1", dataset="tomb"), frame=synthetic_frame(days=30, seed=9)
        )
        # Verify probe sample-size alignment across modules (Contract #2 addendum #149)
        self.assertEqual(DEFAULT_LOCAL_PROBE_SAMPLE_SIZE, 24)
        self.assertEqual(LOCAL_PROBE_SAMPLE_SIZE, 24)

        # 2a) Origins + Partitions: DO offline in visible window, yet WT+chla admitted & uq_n >= 10!
        uq_open = open_stage(bench_sparse.frame, bench_sparse.partitions, bench_sparse.task, "calibration_uq")
        pt_elig = eligible_per_target(uq_open, bench_sparse.task)
        self.assertGreaterEqual(int(pt_elig["water_temperature"].sum()), MIN_SPARSE_UQ_ELIGIBLE)
        self.assertGreaterEqual(int(pt_elig["chlorophyll_a"].sum()), MIN_SPARSE_UQ_ELIGIBLE)
        self.assertEqual(int(pt_elig["dissolved_oxygen"].sum()), 0)
        joint_any = eligible(uq_open, bench_sparse.task)
        self.assertGreaterEqual(int(joint_any.sum()), MIN_SPARSE_UQ_ELIGIBLE)
        cmask = eligible_cells(uq_open, bench_sparse.task)
        self.assertEqual(cmask.shape, (len(bench_sparse.task.cells), uq_open.size))

        uq_stage = bench_sparse.stage("calibration_uq")
        self.assertGreaterEqual(uq_stage.size, MIN_SPARSE_UQ_ELIGIBLE)
        self.assertIsNotNone(uq_stage.cell_eligible)
        pre_res = calibration_pre_stage(bench_sparse)
        self.assertIsNotNone(pre_res)

        # 2b) Judge + Scoring + Gates + Suite: clean non-NaN scoring and DO cell marked no_eligible_origins!
        with tempfile.TemporaryDirectory() as tmp:
            prog_dir = Path(tmp) / "prog"
            prog_dir.mkdir()
            (prog_dir / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        return None\n"
                "    def forecast(self, history, future=None):\n"
                "        out = {}\n"
                "        hs = list(self.spec['horizons'])\n"
                "        for t in self.spec['targets']:\n"
                "            vals = history[t].to_numpy(dtype=float)\n"
                "            fin = vals[np.isfinite(vals)]\n"
                "            last = float(fin[-1]) if fin.size else 0.0\n"
                "            out[t] = [last for _ in hs]\n"
                "        return out\n",
                encoding="utf-8",
            )
            rt = discover_runtime()
            rep, ev = judge_program(
                bench_sparse, prog_dir, "calibration_uq", rt, check_runtime_diagnostics=False
            )
            self.assertEqual(rep["status"], "ok")
            self.assertTrue(math.isfinite(float(rep["score"])))
            self.assertAlmostEqual(float(rep["coverage"]), 1.0, places=6)
            by_cell = {row["cell"]: row for row in rep["cells"]}
            self.assertEqual(by_cell["dissolved_oxygen@1"]["eligible"], 0)
            self.assertEqual(by_cell["dissolved_oxygen@1"]["n"], 0)
            self.assertGreaterEqual(by_cell["water_temperature@1"]["n"], MIN_SPARSE_UQ_ELIGIBLE)

            subset = np.ones(uq_stage.size, dtype=bool)
            dec = gates_mod.compare(ev, ev, subset, bench_sparse.task.gates, seed=0)
            do_verdicts = [cv for cv in dec.cells if cv.cell.startswith("dissolved_oxygen@")]
            self.assertTrue(do_verdicts)
            self.assertTrue(all(cv.passed and cv.reason == "no_eligible_origins" for cv in do_verdicts))

            suite_verdict = compare_suite(
                [TaskPair(bench_sparse.task.id, (ev,), (ev,))], SuiteGates(), seed=0
            )
            self.assertTrue(math.isfinite(suite_verdict.delta))

            # Horizon aliasing guard skips offline DO cells (cell_eligible == False) cleanly!
            self.assertEqual(_horizon_aliasing_findings({bench_sparse.task.id: ev}), [])

            # 2c) Probes on sparse task: runs cleanly with sample_size=DEFAULT_LOCAL_PROBE_SAMPLE_SIZE
            wt_probes = [p for p in bench_sparse.task.probes if p.get("target") == "water_temperature"]
            self.assertTrue(wt_probes)
            probe_col = str(wt_probes[0]["column"])

            class _ResponsivePred:
                def predict(self, origins_in: Any, _ctx: Any) -> dict[str, np.ndarray]:
                    out_map: dict[str, np.ndarray] = {}
                    for cell in bench_sparse.task.cells:
                        if cell.target == "water_temperature":
                            out_map[cell.key] = np.asarray(
                                origins_in.future_known(probe_col, cell.horizon), dtype=np.float64
                            )
                        else:
                            out_map[cell.key] = np.zeros(origins_in.size, dtype=np.float64)
                    return out_map

            p_res = run_counterfactual_probe(
                _ResponsivePred(),
                uq_stage.origins,
                bench_sparse.context,
                wt_probes[:1],
                sample_size=DEFAULT_LOCAL_PROBE_SAMPLE_SIZE,
            )
            self.assertEqual(p_res["summary"]["total"], 1)
            self.assertEqual(p_res["summary"]["passed"], 1)
            self.assertEqual(p_res["summary"]["skipped"], 0)

            # 2d) Evolver _fast_benches skips tiny-n (n=7 < 15) in favor of healthy >= 15 + pre != None
            #     within the same dataset group when len(all_benches) >= 6 (mirrors 8-site NEON lake suite)!
            bench_tiny_lake = replace(
                bench_tiny,
                task=replace(bench_tiny.task, id="aquatics.neon.lakes@1:NEON_TOMB", dataset="neon_aquatics_daily"),
            ) if hasattr(bench_tiny, "__dataclass_fields__") else bench_tiny
            if not hasattr(bench_tiny, "__dataclass_fields__"):
                bench_tiny_lake = Bench(
                    replace(bench_tiny.task, id="aquatics.neon.lakes@1:NEON_TOMB", dataset="neon_aquatics_daily"),
                    bench_tiny.frame,
                    optimization=list(bench_tiny.task.episodes),
                    dataset_digest="tiny_lake",
                )
            extra_healthy = [
                _make_sparse_sensor_bench(
                    f"aquatics.neon.lakes@1:NEON_S{k}", site="NEON_BARC", days=1200, do_visible_valid=True, seed=50 + k
                )
                for k in range(4)
            ]
            ev_tools = EvolverTools(
                root=Path(tmp) / "ev",
                incumbent=seed_harness(),
                names=("a",),
                tag="v29_c2",
                smoke=bench_tiny_lake,
                others=[bench_sparse, bench_healthy, *extra_healthy],
                runtime=rt,
                limits=Limits(fit_seconds=15.0, forecast_seconds=15.0, total_seconds=45.0),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                generation=1,
                suite_gates=SuiteGates(),
            )
            fast_ids = [b.task.id for b in ev_tools._fast_benches()]
            self.assertNotIn(bench_tiny_lake.task.id, fast_ids)
            self.assertGreaterEqual(
                min(b.stage("calibration_uq").size for b in ev_tools._fast_benches()),
                FAST_REP_MIN_ORIGINS,
            )

            # 2e) Evolver check_candidate downgrades tiny-n (< 10) finite collapse to warning,
            #     skips n==0 offline cells, and keeps healthy tasks clean!
            cand_dir = ev_tools.work / "candidates" / "a"
            (cand_dir / "template").mkdir(parents=True, exist_ok=True)
            (cand_dir / "instructions.md").write_text("# instructions\n", encoding="utf-8")
            (cand_dir / "harness.toml").write_text(
                'summary = "sparse test"\n[agent]\nmodel = "deepseek-v4-flash"\n',
                encoding="utf-8",
            )
            (cand_dir / "proposal.md").write_text("# p\n", encoding="utf-8")
            (cand_dir / "template" / "predictor.py").write_text(
                (prog_dir / "predictor.py").read_text(encoding="utf-8") + "\n# edit_marker = 1\n",
                encoding="utf-8",
            )
            all_ev_benches = [bench_tiny_lake, bench_sparse, bench_healthy, *extra_healthy]
            inc_smoke = {
                b.task.id: {
                    "status": "ok",
                    "score": 0.0,
                    "coverage": 1.0,
                    "origins": 3 if b is bench_tiny_lake else 25,
                    "cells": [],
                }
                for b in all_ev_benches
            }
            tiny_drop_rep = {
                bench_tiny_lake.task.id: {
                    "status": "ok",
                    "score": -0.0704,
                    "coverage": 1.0,
                    "origins": 3,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [
                        {"cell": "wt@7", "n": 3, "skill": -0.7703, "rmse": 1.5, "baseline_rmse": 0.85}
                    ],
                    "forecast_digest": "fd_t1",
                },
                bench_sparse.task.id: {
                    "status": "ok",
                    "score": 0.14,
                    "coverage": 1.0,
                    "origins": 25,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [
                        {"cell": "water_temperature@1", "n": 25, "skill": 0.15, "rmse": 0.5, "baseline_rmse": 0.6},
                        {
                            "cell": "dissolved_oxygen@1",
                            "n": 0,
                            "eligible": 0,
                            "skill": float("nan"),
                            "rmse": float("nan"),
                        },
                    ],
                    "forecast_digest": "fd_s1",
                },
                **{
                    b.task.id: {
                        "status": "ok",
                        "score": 0.16,
                        "coverage": 1.0,
                        "origins": 25,
                        "fit_seconds": 0.1,
                        "seconds": 0.2,
                        "errors": [],
                        "stderr": "",
                        "cells": [
                            {"cell": "water_temperature@1", "n": 25, "skill": 0.16, "rmse": 0.5, "baseline_rmse": 0.6}
                        ],
                        "forecast_digest": f"fd_{b.task.id}",
                    }
                    for b in [bench_healthy, *extra_healthy]
                },
            }
            with (
                mock.patch.object(ev_tools, "incumbent_smoke", return_value=inc_smoke),
                mock.patch.object(ev_tools, "_judge_template", return_value=tiny_drop_rep),
            ):
                chk = ev_tools.check_candidate("a")
            self.assertTrue(chk["ok"], chk.get("problems"))
            self.assertTrue(
                any(f"n < {LOCAL_COLLAPSE_MIN_CELL_N}" in w for w in chk["warnings"]),
                chk["warnings"],
            )

    def test_empty_local_stage_submit_succeeds_without_deadlock(self) -> None:
        bench_empty = _make_empty_local_bench("sparse.empty_e2e@1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work" / "submission"
            work.mkdir(parents=True, exist_ok=True)
            (work / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        return None\n"
                "    def forecast(self, history, future=None):\n"
                "        hs = list(self.spec['horizons'])\n"
                "        return {t: [0.0 for _ in hs] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            rt = discover_runtime()
            events: list[tuple[str, dict[str, Any]]] = []
            ep_tools = EpisodeTools(
                bench=bench_empty,
                root=root,
                programs=root / "programs",
                runtime=rt,
                limits=Limits(fit_seconds=15.0, forecast_seconds=15.0, total_seconds=30.0),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda kind, body: events.append((kind, dict(body))),
                selection_policy=WALK_FORWARD_SELECTION,
            )
            res = ep_tools.submit("empty local stage submission")
            self.assertTrue(res["accepted"], res)
            self.assertEqual(res["local_selection"]["reason"], "local_stage_empty")
            self.assertTrue(res["local_selection"]["passed"])
            self.assertEqual(len(ep_tools.submissions), 1)


# ---------------------------------------------------------------------------
# 3. Contract #3 & #4 End-to-End: Gateway AIMD + Pacing -> Runner -> Loop Parity
# ---------------------------------------------------------------------------


class TestV29Contract3And4TransportAndTelemetryParity(unittest.TestCase):
    def test_gateway_aimd_429_and_pacing_gate_plus_runner_loop_starvation_parity(self) -> None:
        seen_bodies: list[dict[str, Any]] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                seen_bodies.append(json.loads(raw.decode("utf-8")))
                body = json.dumps({
                    "id": "c1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return None

        upstream = HTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=upstream.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                t0 = 2_000_000.0
                gw = Gateway(
                    key="sk-test",
                    token="tok_v29",
                    log_path=Path(tmp) / "gw.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
                    deadline=t0 + 1800.0,
                ).start()
                try:
                    # 3a) AIMD 429 multiplicative decrease on _UpstreamLimiter
                    lim = _UpstreamLimiter(max_inflight=8, clock_fn=lambda: t0)
                    self.assertTrue(lim.acquire(lambda: False))
                    lim.release(ok=False, now=t0 + 0.1, status_code=429, rate_limited=True, retry_after=0.01)
                    self.assertLess(lim.limit, 8)
                    self.assertGreaterEqual(lim.limit, 1)

                    # Early pacing gate: silent at 28% elapsed (72% rem >= 45%), fires once at 61% elapsed
                    gw._started_at = t0
                    gw.answered = 5
                    gw.llm_wait_seconds = 460.0
                    tools_stub = SimpleNamespace(
                        final=lambda: None, evaluations=0, deadline=t0 + 1800.0, scored_text=lambda: "start"
                    )
                    gw.budget_hint_callback = _make_budget_hint_callback(
                        tools_stub,  # type: ignore[arg-type]
                        base_budget=1800.0,
                        deadline_fn=lambda: t0 + 1800.0,
                        gateway=gw,
                    )
                    payload = {
                        "model": "fake",
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "tool", "tool_call_id": "c1", "content": "done"},
                        ],
                    }

                    def _post_at(ts: float) -> None:
                        req = urllib.request.Request(
                            f"{gw.base_url}/chat/completions",
                            data=json.dumps(payload).encode(),
                            headers={"Authorization": "Bearer tok_v29", "Content-Type": "application/json"},
                        )
                        with (
                            mock.patch.object(clock, "now", return_value=ts),
                            urllib.request.urlopen(req, timeout=5) as r,
                        ):
                            r.read()

                    _post_at(t0 + 500.0)
                    self.assertEqual(gw.pacing_hints_emitted, 0)

                    gw.llm_wait_seconds = 1000.0
                    _post_at(t0 + 1100.0)
                    self.assertEqual(gw.pacing_hints_emitted, 1)

                    # 3b) Runner -> Loop Contract #4 parity across ALL critical edge cases!
                    empty_tools = SimpleNamespace(
                        evaluations=0,
                        submissions=[],
                        kept_start=None,
                        final=lambda: None,
                        best_passing_eval=lambda: None,
                    )
                    prog_tools = SimpleNamespace(
                        evaluations=3,
                        submissions=[{"n": 1}],
                        kept_start=None,
                        final=lambda: {"n": 1},
                        best_passing_eval=lambda: {"n": 1},
                    )
                    eval_only_tools = SimpleNamespace(
                        evaluations=3,
                        submissions=[],
                        kept_start=None,
                        final=lambda: None,
                        best_passing_eval=lambda: None,
                    )
                    cases = [
                        ("tool_loop_aborted", "timeout", True, 12_000, 1200.0, 720.0, 20.0, empty_tools, False),
                        ("status_finished", "finished", False, 15_000, 1200.0, 720.0, 20.0, prog_tools, False),
                        (
                            "healthy_high_tps_low_prog",
                            "timeout",
                            False,
                            60_000,
                            1500.0,
                            780.0,
                            20.0,
                            empty_tools,
                            False,
                        ),
                        # V40 RC-P0-4: passing submission protects real work from false provider_starved;
                        # throttled low-TPS timeout with 0 passing submissions still flags provider_starved!
                        ("throttled_low_tps_passing", "timeout", False, 12_000, 1200.0, 660.0, 60.0, prog_tools, False),
                        (
                            "throttled_low_tps_no_passing",
                            "timeout",
                            False,
                            12_000,
                            1200.0,
                            660.0,
                            60.0,
                            eval_only_tools,
                            True,
                        ),
                        ("unknown_tps_low_prog", "timeout", False, None, 1000.0, 620.0, 40.0, empty_tools, True),
                    ]
                    for label, st, tla, out_tok, lw, ex_s, s_comp, t_obj, exp in cases:
                        with self.subTest(case=label):
                            term_str = (
                                "tool_loop_aborted"
                                if tla
                                else ("finished" if st == "finished" else "wall_timeout")
                            )
                            sess = SimpleNamespace(
                                status=st,
                                exit_code=0 if st == "finished" else 1,
                                tool_loop_aborted=tla,
                                termination_reason=term_str,
                                answered_calls=12,
                                slow_call_count=6,
                                excess_slow_wait_seconds=ex_s,
                                slow_wait_compensated_seconds=s_comp,
                                llm_wait_seconds=lw,
                                ttfb_excess_seconds=0.0,
                                stream_pause_seconds=0.0,
                                **({"output_tokens": out_tok} if out_tok is not None else {}),
                            )
                            r_starved, r_telem = _is_slow_stream_provider_starved(sess, t_obj, 1800.0)
                            self.assertEqual(r_starved, exp, (label, r_telem))
                            # Check loop._is_provider_starved on derived telemetry (no explicit flag)!
                            ep_derived = {
                                "status": st,
                                "exit_code": sess.exit_code,
                                "tool_loop_aborted": tla,
                                "termination_reason": term_str,
                                "local_evaluations": int(t_obj.evaluations),
                                "submissions": len(t_obj.submissions),
                                "accepted_submissions": 1 if t_obj.final() is not None else 0,
                                "budget_seconds": 1800.0,
                                **r_telem,
                            }
                            self.assertEqual(_is_provider_starved(ep_derived), exp, (label, ep_derived))
                            hf = _episode_health_fields(ep_derived, budget_seconds=1800.0)
                            self.assertEqual(hf["tool_loop_aborted"], tla)
                            self.assertAlmostEqual(
                                hf["uncompensated_excess_slow_wait_seconds"],
                                round(max(0.0, ex_s - s_comp), 1),
                                places=1,
                            )
                            self.assertEqual(bool(hf.get("provider_starved")), exp, (label, hf))
                finally:
                    gw.close()
        finally:
            upstream.shutdown()
            upstream.server_close()


# ---------------------------------------------------------------------------
# 4. fit() OOF Batched predict_artifact_batch / fit_prefix_oof Parity & Caching
# ---------------------------------------------------------------------------


class TestV29FitPrefixOofBatchParityAndCaching(unittest.TestCase):
    def test_prefix_oof_batch_parity_causality_and_lru_cache(self) -> None:
        item = _make_multitarget_action_weather_item("suite.oof_batch@1", seed=41)
        policy = {
            "y_pos": {"u_heat": "positive", "u_neutral": "neutral"},
            "y_neg": {"u_heat": "negative", "u_neutral": "neutral"},
        }
        payload, _, fschema = sf.build_sequence_train_payload([item], feature_schema={}, action_policy=policy)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=store)
            try:
                art = broker.train_standalone(
                    name="oof_batch_seq",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data=payload,
                    feature_schema=fschema,
                    config={"lookback": 8},
                    action_policy=policy,
                    train_tasks=["suite.oof_batch@1"],
                    seed=0,
                )
                digest = art["digest"]
                vals = item["values"]
                fit_fut = item["fit_future"]
                origins = [25, 35, 45, 55]

                # 4a) Single-origin reference forecasts
                ref_list = []
                for oi in origins:
                    fc_i, _ = broker.predict_artifact(
                        digest,
                        vals[: oi + 1],
                        future=fit_fut[oi],
                        spec=item["spec"],
                        columns=item["columns"],
                        future_columns=item["future_columns"],
                    )
                    ref_list.append(fc_i)

                # 4b) Batched prefix-OOF RPC matches single-origin bit-for-bit!
                meta1: dict[str, Any] = {}
                batched1, hit1 = broker.predict_artifact_prefix_oof(
                    digest,
                    vals,
                    origins,
                    future=fit_fut,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                    meta_out=meta1,
                )
                self.assertFalse(hit1)
                self.assertEqual(len(batched1), len(origins))
                for ref_i, got_i in zip(ref_list, batched1, strict=True):
                    for tname in ("y_pos", "y_neg"):
                        np.testing.assert_allclose(got_i[tname], ref_i[tname], rtol=1e-9, atol=1e-9)

                # 4c) Second identical call hits LRU cache!
                batched2, hit2 = broker.predict_artifact_prefix_oof(
                    digest,
                    vals,
                    origins,
                    future=fit_fut,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                self.assertTrue(hit2)
                for got1, got2 in zip(batched1, batched2, strict=True):
                    for tname in ("y_pos", "y_neg"):
                        np.testing.assert_allclose(got2[tname], got1[tname], rtol=0.0, atol=0.0)

                # 4d) Strict <= origin_i causality: perturbing rows AFTER origin 35 leaves origins 25 & 35 identical!
                vals_pert = vals.copy()
                vals_pert[36:, :] = 9999.0
                fut_pert = fit_fut.copy()
                fut_pert[36:, :, :] = 9999.0
                batched_pert, _ = broker.predict_artifact_prefix_oof(
                    digest,
                    vals_pert,
                    origins[:2],
                    future=fut_pert,
                    spec=item["spec"],
                    columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                for ref_i, got_p in zip(ref_list[:2], batched_pert, strict=True):
                    for tname in ("y_pos", "y_neg"):
                        np.testing.assert_allclose(got_p[tname], ref_i[tname], rtol=1e-9, atol=1e-9)

                # 4e) Explicit predict_artifact_batch items mode parity
                batch_items = [{"history": vals[: oi + 1], "future": fit_fut[oi]} for oi in origins]
                direct_batch, _ = broker.predict_artifact_batch(
                    digest,
                    batch_items,
                    spec=item["spec"],
                    history_columns=item["columns"],
                    future_columns=item["future_columns"],
                )
                self.assertEqual(len(direct_batch), len(origins))
                for ref_i, got_i in zip(ref_list, direct_batch, strict=True):
                    for tname in ("y_pos", "y_neg"):
                        np.testing.assert_allclose(got_i[tname], ref_i[tname], rtol=1e-9, atol=1e-9)
                self.assertIn("def predict_artifact_batch(", client_shim.generate_client_shim_source())
            finally:
                broker.close()


# ---------------------------------------------------------------------------
# 5. Offline Replays Against Downloaded V28 Ledgers (scratch/v29_audit/)
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    (_AUDIT_DIR / "lake1_mode_a" / "ledger.sqlite3").is_file()
    and (_AUDIT_DIR / "gh1_mode_b" / "ledger.sqlite3").is_file(),
    "requires downloaded V28 audit ledgers in scratch/v29_audit/",
)
class TestV29OfflineV28AuditLedgerReplays(unittest.TestCase):
    def test_lake1_mode_a_bootstrap_step2_continues_to_step3(self) -> None:
        """Replay real lake1_mode_a #309/#313 scores (0.0 -> +0.017331 vs inc=0.050497): MUST continue to Step 3."""

        con = sqlite3.connect(_AUDIT_DIR / "lake1_mode_a" / "ledger.sqlite3")
        try:
            b1 = json.loads(con.execute("SELECT body FROM events WHERE seq=309").fetchone()[0])
            b2 = json.loads(con.execute("SELECT body FROM events WHERE seq=313").fetchone()[0])
        finally:
            con.close()
        inc_agent = float(b2["inc_agent_score"])  # 0.050497
        s1_score = float(b1["best_score"])  # 0.0
        s2_score = float(b2["best_score"])  # 0.017331
        self.assertLess(s2_score, 0.5 * inc_agent)
        self.assertGreaterEqual(s2_score - s1_score, 0.010)

        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [SimpleNamespace(id=f"lake_{i}", dataset="neon") for i in range(8)]
        suite = SimpleNamespace(
            id="neon_lakes",
            title="neon_lakes",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_neon",
            gates=SuiteGates(),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "l.sqlite"
            cfg_lake = EvolveConfig(
                suite="neon_lakes",
                generations=1,
                repeats=2,
                concurrency=8,
                auto_fast_track=True,
                bootstrap_max_steps=3,
                reuse_incumbent=True,
                check_adoptions=False,
            )
            with mock.patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg_lake, lp)
            for t in tasks:
                evo.benches[t.id] = SimpleNamespace(
                    task=SimpleNamespace(id=t.id, dataset=t.dataset, probes=(), diagnostics=())
                )
            run_id = "evo:lake1_replay"
            @dataclass
            class _FakeAgent:
                model: str = "m"
                effort: str = "low"

            agent_dc = _FakeAgent()
            seed_h = SimpleNamespace(
                digest="seed_dig",
                name="seed",
                agent=agent_dc,
                spec=SimpleNamespace(agent=SimpleNamespace(model="m", effort="low", web_search=False)),
            )
            c1_h = SimpleNamespace(digest="c1_dig", name="c1", agent=seed_h.agent, spec=seed_h.spec)
            c2_h = SimpleNamespace(digest="c2_dig", name="c2", agent=seed_h.agent, spec=seed_h.spec)
            c3_h = SimpleNamespace(digest="c3_dig", name="c3", agent=seed_h.agent, spec=seed_h.spec)
            h_map = {"seed_dig": seed_h, "c1_dig": c1_h, "c2_dig": c2_h, "c3_dig": c3_h}
            scores = {"seed_dig": 0.0, "c1_dig": s1_score, "c2_dig": s2_score, "c3_dig": inc_agent + 0.01}

            def _ev_for(sc: float) -> Evaluation:
                rmse = max(0.05, 1.0 - sc)
                return _make_eval_with_horizon_deltas(stage, cand_rmse_by_h={int(c.horizon): rmse for c in stage.cells})

            e_map = {k: _ev_for(v) for k, v in scores.items()}
            guid = {t.id: "g0" for t in tasks}
            g0_eps = [
                {
                    "episode": f"ep:g0:{t.id}:{r}",
                    "task": t.id,
                    "harness": "seed_dig",
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": r,
                    "guidance": "g0",
                    "status": "finished",
                    "score": inc_agent,
                    "scored_start": False,
                    "predictions": "p.npz",
                    "predictions_digest": "pd",
                    "score_stage": "model_selection",
                    "score_status": "ok",
                    "score_limits_match": True,
                    "judge_protocol": evo._judge_protocol(),
                    "submissions": 1,
                    "exit_code": 0,
                }
                for r in range(2)
                for t in tasks
            ]
            tattr_tasks = {
                t.id: {
                    "episode_count": 2,
                    "episode_mean": inc_agent,
                    "episode_over_template": inc_agent,
                    "template": {"status": "ok", "score": 0.0},
                }
                for t in tasks
            }
            evo._log(
                run_id,
                "evolve_started",
                {
                    "seed": {"digest": "seed_dig", "behavior": "beh_seed_dig", "name": "seed"},
                    "suite": {"digest": "sd_neon", "train": [t.id for t in tasks]},
                    "config": cfg_lake.to_dict(),
                },
            )
            evo._log(run_id, "round_started", {"generation": 0, "incumbent": "seed_dig"})
            evo._log(
                run_id,
                "round_planned",
                {
                    "id": "p0",
                    "generation": 0,
                    "incumbent": "seed_dig",
                    "measurement": "m_lake",
                    "expert_until": 0,
                    "guidance": guid,
                    "candidates": [],
                    "fast_track": False,
                },
            )
            evo._log(run_id, "episodes_finished", {"generation": 0, "episodes": g0_eps})
            evo._log(run_id, "round_finished", {"generation": 0, "incumbent": "seed_dig", "outcome": "baseline"})
            evo._log(
                run_id,
                "template_attribution_checked",
                {
                    "generation": 0,
                    "round_plan": "p0",
                    "status": "complete",
                    "arms": {"incumbent": {"harness": "seed_dig", "tasks": tattr_tasks}},
                },
            )
            steps_run: list[int] = []

            def _fake_ev(rid: str, gen: int, inc: Any, view: Any, snap: Any, **kw: Any) -> dict[str, Any]:
                st = int(kw["bootstrap_step"])
                steps_run.append(st)
                dig = {1: "c1_dig", 2: "c2_dig", 3: "c3_dig"}[st]
                return {
                    "session": {
                        "status": "finished",
                        "seconds": 1.0,
                        "tokens": 10,
                        "metered_tokens": 10,
                        "final_text": "",
                    },
                    "candidates": [
                        {
                            "name": "a",
                            "status": "proposed",
                            "ok": True,
                            "digest": dig,
                            "harness": h_map[dig],
                            "agent": {"model": "m", "effort": "low"},
                            "changes": [{"path": "template/model.py", "patch": f"+# {dig}"}],
                            "summary": dig,
                            "proposal": "",
                            "problems": [],
                            "warnings": [],
                        }
                    ],
                }

            def _fake_ft(
                rid: str,
                gen: int,
                jobs: Any,
                snap: Any,
                plan_id: Any,
                *,
                bootstrap_step: int | None = None,
                **kw: Any,
            ) -> list[dict[str, Any]]:
                return [
                    {
                        "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                        "task": t.id,
                        "harness": h.digest,
                        "role": role,
                        "candidate": name,
                        "replicate": 0,
                        "status": "finished",
                        "score": scores[h.digest],
                        "fast_track": True,
                        "scored_start": True,
                        "predictions": "p.npz",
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

            def _fake_round(rid: str, v: Any, st: Any, *, graduated_candidate: Any = None) -> None:
                evo._log(rid, "round_started", {"generation": 1, "incumbent": "seed_dig"})
                evo._log(rid, "round_finished", {"generation": 1, "incumbent": "seed_dig", "outcome": "kept"})

            with (
                mock.patch("ecogym.evolution.loop.resolve", side_effect=h_map.get),
                mock.patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                mock.patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                mock.patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                mock.patch("ecogym.episodes.expert.guidance", return_value=[]),
                mock.patch.object(evo, "_open_benches"),
                mock.patch.object(evo, "_measurement", return_value="m_lake"),
                mock.patch.object(evo, "_run_evolver_session", side_effect=_fake_ev),
                mock.patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                mock.patch.object(evo, "_evaluation", side_effect=lambda e: e_map[e["harness"]]),
                mock.patch.object(evo, "_round", side_effect=_fake_round),
            ):
                evo._rounds(run_id, stop=None)

            # V29 [P1-1]: Step 2 was actively climbing (+0.017331 >= 0.01) -> MUST reach Step 3 and graduate!
            self.assertEqual(steps_run, [1, 2, 3])
            v_end = evo.view(run_id)
            self.assertTrue(v_end["bootstrap_graduated"])

    def test_gh1_mode_b_graduation_2task_topup_and_gen0_auto_repeats_at_c8_k8(self) -> None:
        """Replay real gh1_mode_b Gen 0 view -> reuses 6 stable tasks, tops up ONLY the 2 timeout-deficit tasks."""

        led = Ledger(_AUDIT_DIR / "gh1_mode_b" / "ledger.sqlite3")
        evo_runs = [r for r in led.runs() if str(r).startswith("evo:")]
        self.assertTrue(evo_runs)
        real_view = fold_evolution(led.events(evo_runs[0]))
        g0 = real_view["rounds"][0]
        tids = sorted({str(e["task"]) for e in g0["episodes"]})
        self.assertEqual(len(tids), 8)
        tasks = [SimpleNamespace(id=tid, dataset=tid.split(":")[0]) for tid in tids]
        suite = SimpleNamespace(
            id="gh_real",
            title="gh_real",
            train=tids,
            holdout=[],
            digest="sd_gh",
            gates=SuiteGates(),
            tasks=lambda _: tasks,
        )
        inc = SimpleNamespace(
            digest=g0["incumbent"],
            spec=SimpleNamespace(agent=SimpleNamespace(model="m", effort="low", web_search=False)),
        )
        snap = Snapshot(g0["plan"]["expert_until"], g0["plan"]["guidance"])
        meas = g0["plan"]["measurement"]

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_c8 = Evolution(
                    EvolveConfig(
                        suite="gh_real",
                        repeats=2,
                        concurrency=8,
                        model_tools_enabled=True,
                        reuse_incumbent=True,
                    ),
                    Path(tmp) / "l8.sqlite",
                )
                evo_c16 = Evolution(
                    EvolveConfig(
                        suite="gh_real",
                        repeats=2,
                        concurrency=16,
                        model_tools_enabled=True,
                        reuse_incumbent=True,
                    ),
                    Path(tmp) / "l16.sqlite",
                )
            # V29 [P1-2]: gen0_auto_repeats at c=8, K=8 stays 2; c=16, K=8 scales to 4!
            self.assertEqual(evo_c8._gen0_repeats(), 2)
            self.assertEqual(evo_c16._gen0_repeats(), 4)

            # V29 [P1-1 GH]: Graduation targets ONLY the 2 deficit tasks (cucumber & Digilog)!
            with (
                mock.patch.object(evo_c8, "_base_measurement", return_value=g0["plan"]["base_measurement"]),
                mock.patch.object(evo_c8, "_evaluation", return_value=SimpleNamespace()),
            ):
                plan = evo_c8._targeted_incumbent_reuse_plan(
                    {"rounds": [g0]}, inc, snap, meas, generation=1, min_pool_reps=4
                )
            self.assertIsNotNone(plan)
            assert plan is not None
            reused_entries, refresh_tasks = plan
            self.assertEqual(len(reused_entries), 12)  # 6 stable tasks × 2 reps
            self.assertEqual(
                refresh_tasks,
                {
                    "greenhouse.agc2018.cucumber.control_climate@1": 1,
                    "greenhouse.agc2019.tomato.control_climate@1:Digilog": 1,
                },
            )

    def test_gh1_mode_b_seq444_simultaneous_gate_failures_and_seq523_pre_horizons_block(self) -> None:
        """Replay real gh1_mode_b #444 (pre_fold + probe fail) and #523 (pre_horizons[6]=-0.0905)."""

        con = sqlite3.connect(_AUDIT_DIR / "gh1_mode_b" / "ledger.sqlite3")
        try:
            ev444 = json.loads(con.execute("SELECT body FROM events WHERE seq=444").fetchone()[0])
            ev523 = json.loads(con.execute("SELECT body FROM events WHERE seq=523").fetchone()[0])
        finally:
            con.close()

        # 5a) #444: pre_fold_regression ALREADY failed AND probes regressed 100% -> 80% (AC 100% -> 75%)!
        sel444_raw = dict(ev444["local_selection"])
        self.assertFalse(sel444_raw["passed"])
        self.assertEqual(sel444_raw["reason"], "pre_fold_regression")
        cand_p444 = dict(ev444["probes"])
        start_p444 = {
            "status": "passed",
            "evaluated": 5,
            "passed": 5,
            "failed": 0,
            "skipped": 0,
            "pass_rate": 1.0,
            "all_passed": True,
            "active_control_total": 4,
            "active_control_passed": 4,
            "active_control_pass_rate": 1.0,
            "invariance_total": 1,
            "invariance_passed": 1,
            "invariance_pass_rate": 1.0,
        }
        updated444, warn444 = apply_probe_non_regression_guard(
            sel444_raw, cand_p444, start_p444, require_probes=True
        )
        self.assertFalse(updated444["passed"])
        self.assertIsNotNone(warn444)
        failed_gates = set(updated444.get("failed_gates") or ())
        self.assertIn("pre_fold_regression", failed_gates)
        self.assertTrue(
            bool(failed_gates & {"probe_regression_above_cap", "probe_active_control_regression"}),
            failed_gates,
        )

        # 5b) #523: V30 deleted redundant STRONG_TEMPLATE_PRE_HORIZON_MULT (-0.045) while keeping the unified
        #     catastrophic pre_horizon floor (-PRE_HORIZON_CATASTROPHIC_CAP = -0.10): -0.0905 (with wf_h[6] > -0.03)
        #     now passes cleanly, whereas a genuine catastrophic single-horizon collapse (-0.12 < -0.10) is blocked!
        sel523_raw = dict(ev523["local_selection"])
        self.assertAlmostEqual(float(sel523_raw["pre_horizons"]["6"]), -0.0905, places=4)

        bench = synthetic_bench(
            task=synthetic_task(horizons=(1, 6, 24)),
            frame=synthetic_frame(days=120, seed=7),
        )
        uq_stage = bench.stage("calibration_uq")
        pre_res = calibration_pre_stage(bench)
        assert pre_res is not None
        _, pre_stage = pre_res

        start_uq = _make_eval_with_horizon_deltas(uq_stage, cand_rmse_by_h={1: 0.80, 6: 0.80, 24: 0.82})
        cand_uq = _make_eval_with_horizon_deltas(uq_stage, cand_rmse_by_h={1: 0.7134, 6: 0.7677, 24: 0.7800})
        start_pre = _make_eval_with_horizon_deltas(pre_stage, cand_rmse_by_h={1: 0.90, 6: 0.90, 24: 0.92})
        cand_pre = _make_eval_with_horizon_deltas(
            pre_stage,
            cand_rmse_by_h={
                1: 0.90 - float(sel523_raw["pre_horizons"]["1"]),
                6: 0.90 + 0.120,  # catastrophic pre_h[6] = -0.12 < -0.10!
                24: 0.92 - float(sel523_raw["pre_horizons"]["24"]),
            },
        )
        res523 = walk_forward_selection(
            cand_uq,
            start_uq,
            candidate_pre=cand_pre,
            start_pre=start_pre,
            pre_available=True,
            unique_evals=3,
        )
        self.assertFalse(res523["passed"], res523)
        self.assertIn("horizon_loss_above_cap", res523.get("failed_gates") or ())
        self.assertEqual(res523.get("tripped_horizon"), 6)


# ---------------------------------------------------------------------------
# 6. Critic Adversarial Review Regression Guards (#163 Findings 1-4)
# ---------------------------------------------------------------------------


class TestV29CriticFindingsRegressions(unittest.TestCase):
    def test_finding1_check_candidate_blocks_all_nan_online_cell_on_smoke_task(self) -> None:
        """All-NaN broken candidate on an ONLINE cell (eligible=20, n=0) MUST hard-block even on self.smoke."""

        bench_smoke = _make_sparse_sensor_bench(
            "aquatics.neon.lakes@1:NEON_BARC", site="NEON_BARC", days=1200, do_visible_valid=True, seed=101
        )
        bench_other = _make_sparse_sensor_bench(
            "aquatics.neon.lakes@1:NEON_CRAM", site="NEON_BARC", days=1200, do_visible_valid=False, seed=102
        )
        with tempfile.TemporaryDirectory() as tmp:
            rt = discover_runtime()
            ev_tools = EvolverTools(
                root=Path(tmp) / "ev",
                incumbent=seed_harness(),
                names=("a",),
                tag="critic_f1",
                smoke=bench_smoke,
                others=[bench_other],
                runtime=rt,
                limits=Limits(fit_seconds=15.0, forecast_seconds=15.0, total_seconds=45.0),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                generation=1,
                suite_gates=SuiteGates(),
            )
            cand_dir = ev_tools.work / "candidates" / "a"
            (cand_dir / "template").mkdir(parents=True, exist_ok=True)
            (cand_dir / "instructions.md").write_text("# inst\n", encoding="utf-8")
            (cand_dir / "harness.toml").write_text(
                'summary = "critic f1 test"\n[agent]\nmodel = "deepseek-v4-flash"\n',
                encoding="utf-8",
            )
            (cand_dir / "proposal.md").write_text("# p\n", encoding="utf-8")
            (cand_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            inc_smoke = {
                bench_smoke.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0, "origins": 20, "cells": []},
                bench_other.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0, "origins": 20, "cells": []},
            }
            # Broken all-NaN online cell on self.smoke.task.id (eligible=20, n=0) with coverage == 1.0
            # (partial-target scoring marks origin covered when water_temperature is finite)
            # so it passes top-level coverage + task_floor and MUST be hard-blocked by our per-cell guard!
            broken_rep = {
                bench_smoke.task.id: {
                    "status": "ok",
                    "score": 0.12,
                    "coverage": 1.0,
                    "origins": 20,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [
                        {"cell": "water_temperature@1", "n": 20, "eligible": 20, "skill": 0.20, "rmse": 0.4},
                        {
                            "cell": "dissolved_oxygen@1",
                            "n": 0,
                            "eligible": 20,
                            "skill": float("nan"),
                            "rmse": float("nan"),
                            "objective": -1.0,
                        },
                    ],
                    "forecast_digest": "fd_broken_f1",
                },
                bench_other.task.id: {
                    "status": "ok",
                    "score": 0.14,
                    "coverage": 1.0,
                    "origins": 20,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [
                        {"cell": "water_temperature@1", "n": 20, "eligible": 20, "skill": 0.14, "rmse": 0.5},
                        {
                            "cell": "dissolved_oxygen@1",
                            "n": 0,
                            "eligible": 0,
                            "skill": float("nan"),
                            "rmse": float("nan"),
                            "objective": float("nan"),
                        },
                    ],
                    "forecast_digest": "fd_clean_f1",
                },
            }
            with (
                mock.patch.object(ev_tools, "incumbent_smoke", return_value=inc_smoke),
                mock.patch.object(ev_tools, "_judge_template", return_value=broken_rep),
            ):
                chk_bad = ev_tools.check_candidate("a")
            self.assertFalse(chk_bad["ok"], chk_bad)
            self.assertTrue(
                any("dissolved_oxygen@1=NaN/Inf" in p for p in chk_bad["problems"]),
                chk_bad["problems"],
            )

            # Contrast: when dissolved_oxygen@1 is genuinely offline (eligible=0, n=0) everywhere -> PASSES!
            offline_rep = {
                **broken_rep,
                bench_smoke.task.id: {
                    **broken_rep[bench_smoke.task.id],
                    "coverage": 1.0,
                    "cells": [
                        {"cell": "water_temperature@1", "n": 20, "eligible": 20, "skill": 0.20, "rmse": 0.4},
                        {
                            "cell": "dissolved_oxygen@1",
                            "n": 0,
                            "eligible": 0,
                            "skill": float("nan"),
                            "rmse": float("nan"),
                            "objective": float("nan"),
                        },
                    ],
                },
            }
            with (
                mock.patch.object(ev_tools, "incumbent_smoke", return_value=inc_smoke),
                mock.patch.object(ev_tools, "_judge_template", return_value=offline_rep),
            ):
                chk_ok = ev_tools.check_candidate("a")
            self.assertTrue(chk_ok["ok"], chk_ok.get("problems"))

    def test_finding2_sandbox_py_dry_run_control_mask_allowlist_wildcard_and_mixed_sign(self) -> None:
        """sandbox_py dry-run honors control_mask allowlist, '*' wildcards, and rejects mixed wrong-sign deltas."""

        bench = synthetic_bench(
            task=synthetic_task(id="critic.f2@1", dataset="f2"), frame=synthetic_frame(days=40, seed=11)
        )
        n_rows = 120
        vals = np.column_stack([
            np.linspace(18.0, 24.0, n_rows),
            np.linspace(500.0, 800.0, n_rows),
            np.linspace(19.0, 23.0, n_rows),
            np.linspace(550.0, 750.0, n_rows),
        ])
        fit_future = np.zeros((n_rows, 6, 2), dtype=np.float64)
        fit_future[:, :, 0] = 20.0
        fit_future[:, :, 1] = 600.0
        train_data = [{
            "task_id": bench.task.id,
            "stage": "calibration_fit_prefix",
            "columns": ["y1", "y2", "act_a", "act_b"],
            "future_columns": ["act_a", "act_b"],
            "time": np.arange(n_rows, dtype=np.int64),
            "values": vals,
            "fit_future": fit_future,
            "spec": {
                "targets": ["y1", "y2"],
                "horizons": [1, 6],
                "season_steps": 1,
                "known_future_columns": ["act_a", "act_b"],
                "columns": [
                    {"name": "y1", "role": "target"},
                    {"name": "y2", "role": "target"},
                    {"name": "act_a", "role": "action", "known_future": True},
                    {"name": "act_b", "role": "action", "known_future": True},
                ],
            },
        }]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_pretrained_enabled=False,
                model_acquire_enabled=False,
                model_device="cpu",
            )
            ctx = ModelToolsContext(
                cfg,
                run_id="evo:critic_f2",
                artifacts=ArtifactStore(root / "arts"),
                cache=broker_mod.ModelCache(root / "cache"),
            )
            tools = EvolverTools(
                root=root / "ev",
                incumbent=seed_harness(),
                names=("a",),
                tag="critic_f2",
                smoke=bench,
                runtime=discover_runtime(),
                limits=Limits(fit_seconds=15.0, forecast_seconds=15.0, total_seconds=45.0),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                generation=1,
                suite_gates=SuiteGates(),
                model_context=ctx,
            )
            tools.work.mkdir(parents=True, exist_ok=True)

            def _write_sbx(fname: str, y1_h: tuple[float, float], y1_b: float, y2_a: float, y2_b: float) -> None:
                script = (
                    "import argparse, json\n"
                    "from pathlib import Path\n"
                    "import numpy as np\n"
                    "p = argparse.ArgumentParser()\n"
                    "p.add_argument('--data-dir'); p.add_argument('--output-dir'); p.add_argument('--config')\n"
                    "a = p.parse_args()\n"
                    "out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
                    f"np.savez(out / 'weights.npz', w=np.array([{y1_h[0]}, {y1_h[1]}, {y1_b}, {y2_a}, {y2_b}]))\n"
                    "(out / 'model_def.py').write_text(\n"
                    "    'import numpy as np\\n'\n"
                    "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                    "    '    w = np.load(weights_path)[\"w\"]\\n'\n"
                    "    '    vals = np.asarray(arrays[\"values\"], dtype=np.float64)\\n'\n"
                    "    '    fut = np.asarray(arrays[\"future\"], dtype=np.float64)\\n'\n"
                    "    '    fa = float(np.mean(fut[:, 0])); fb = float(np.mean(fut[:, 1]))\\n'\n"
                    "    '    y1_0 = float(vals[-1, 0]); y2_0 = float(vals[-1, 1])\\n'\n"
                    "    '    return {\\n'\n"
                    "    '        \"y1\": [y1_0 + w[0]*fa + w[2]*fb, y1_0 + w[1]*fa + w[2]*fb],\\n'\n"
                    "    '        \"y2\": [y2_0 + w[3]*fa + w[4]*fb, y2_0 + w[3]*fa + w[4]*fb],\\n'\n"
                    "    '    }\\n',\n"
                    "    encoding='utf-8',\n"
                    ")\n"
                    "(out / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}), encoding='utf-8')\n"
                )
                (tools.work / fname).write_text(script, encoding="utf-8")

            cm_allow = {"y1": ["act_a"], "y2": ["act_b"]}
            try:
                # 2a) Valid allowlist model: y1 sensitive to allowed act_a & invariant to unlisted act_b -> PASSES!
                _write_sbx("train_allow_ok.py", y1_h=(0.5, 0.5), y1_b=0.0, y2_a=0.0, y2_b=0.4)
                res_ok = tools._run_custom_trainer_script(
                    script_rel="train_allow_ok.py",
                    name="sbx_allow_ok",
                    kind="custom_sandbox",
                    train_data=train_data,
                    train_task_ids=[bench.task.id],
                    feature_schema={"control_mask": cm_allow, "context_length": 24},
                    config={"seed": 0, "control_mask": cm_allow},
                    timeout=60.0,
                    control_blind=False,
                )
                self.assertTrue(res_ok["contract_dry_run"]["ok"])
                self.assertTrue(res_ok["contract_dry_run"]["action_policy_checks_passed"])

                # 2b) Leaky model: y1 responds to DISALLOWED act_b -> MUST FAIL action_policy_invariance_violation!
                _write_sbx("train_allow_leak.py", y1_h=(0.5, 0.5), y1_b=0.3, y2_a=0.0, y2_b=0.4)
                with self.assertRaises(Exception) as cm_leak:
                    tools._run_custom_trainer_script(
                        script_rel="train_allow_leak.py",
                        name="sbx_allow_leak",
                        kind="custom_sandbox",
                        train_data=train_data,
                        train_task_ids=[bench.task.id],
                        feature_schema={"control_mask": cm_allow, "context_length": 24},
                        config={"seed": 0, "control_mask": cm_allow},
                        timeout=60.0,
                        control_blind=False,
                    )
                self.assertIn("action_policy_invariance_violation", str(cm_leak.exception))

                # 2c) Wildcard '*' policy with mixed wrong-sign deltas [-0.5, +0.01] -> MUST FAIL sign check!
                wild_pol = {"*": {"act_a": "positive", "act_b": "neutral"}}
                _write_sbx("train_mixed_sign.py", y1_h=(-0.5, 0.01), y1_b=0.0, y2_a=0.5, y2_b=0.0)
                with self.assertRaises(Exception) as cm_mix:
                    tools._run_custom_trainer_script(
                        script_rel="train_mixed_sign.py",
                        name="sbx_mixed_sign",
                        kind="custom_sandbox",
                        train_data=train_data,
                        train_task_ids=[bench.task.id],
                        feature_schema={"action_policy": wild_pol, "context_length": 24},
                        config={"seed": 0, "action_policy": wild_pol},
                        timeout=60.0,
                        control_blind=False,
                    )
                self.assertIn("action_policy_sign_violation", str(cm_mix.exception))
            finally:
                if ctx.broker is not None:
                    ctx.broker.close()

    def test_finding3_gbdt_signed_action_policy_emits_action_policy_enforced_true(self) -> None:
        """Single-target GBDT with signed action_policy applies monotone constraints & emits enforced=True."""

        seen_mono: list[Any] = []

        class _FakeBooster:
            def save_model(self, path: str) -> None:
                Path(path).write_text("fake_lgb_model\n", encoding="utf-8")

        class _FakeLGBMRegressor:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = dict(kwargs)
                self.booster_ = _FakeBooster()

            def fit(self, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> _FakeLGBMRegressor:
                seen_mono.append(self.kwargs.get("monotone_constraints"))
                return self

        fake_lgb = SimpleNamespace(
            LGBMRegressor=_FakeLGBMRegressor,
            early_stopping=lambda *_a, **_kw: None,
        )
        rng = np.random.default_rng(7)
        x_tr = rng.normal(0.0, 1.0, (80, 5))
        y_tr = 2.0 * x_tr[:, 1] + rng.normal(0.0, 0.1, 80)
        pol = {"y1": {"u_pos": "positive", "u_neut": "neutral"}}
        cfg = {
            "action_policy": pol,
            "per_target_masked_indices": {"y1": [2]},
            "per_target_monotone_signs": {"y1": {"1": 1}},
            "early_stopping": False,
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"lightgbm": fake_lgb}):
            res = worker_main._save_standalone_artifact(
                "lightgbm",
                "tabular_regressor",
                {"X_train": x_tr, "y_train": y_tr},
                Path(tmp),
                device="cpu",
                config=cfg,
                seed=0,
            )
        # Col 2 dropped (neutral), col 1 mapped to +1 in monotone_constraints!
        self.assertTrue(seen_mono)
        self.assertEqual(seen_mono[-1], [0, 1, 0, 0])
        self.assertEqual(res["metrics"].get("action_monotonicity_applied"), 1.0)
        self.assertTrue(res["action_policy_enforced"])
        self.assertTrue(res["config"]["action_policy_enforced"])
        self.assertTrue(res["metrics"]["action_policy_enforced"])
        self.assertTrue(
            _is_action_policy_enforced(
                res, is_builtin_trainer=True, is_sequence=False, eff_action_policy=pol
            )
        )
        self.assertEqual(_classify_artifact_contract(res), "current")

    def test_finding4_onnx_artifact_with_action_policy_avoids_nan_padded_items_dense(self) -> None:
        """Track-1 ONNX artifacts carrying action_policy never receive 3D left-NaN-padded tensors."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            onnx_file = root / "dummy.onnx"
            onnx_file.write_bytes(b"ONNX_DUMMY_BYTES")
            manifest = store.save(
                name="onnx_with_policy",
                kind="sequence_forecaster",
                trainer="custom:train_onnx.py",
                weights=onnx_file,
                weights_filename="model.onnx",
                config={"action_policy": {"y1": {"u1": "positive"}}},
                train_tasks=["t1"],
                max_stage="calibration_fit_prefix",
                feature_schema={"action_policy": {"y1": {"u1": "positive"}}, "context_length": 8},
                code_digest="onnx_code_dig",
                metrics={"device_used": "cpu"},
                inference_track="onnx",
            )
            digest = manifest["digest"]

            # 4a) broker.predict_artifact_batch MUST NOT route ONNX to mode="items_dense"
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=store)
            seen_modes: list[str] = []

            def _fake_worker_call(op: str, payload: dict[str, Any], arrays: dict[str, np.ndarray], **_kw: Any) -> Any:
                seen_modes.append(str(payload.get("mode") or "items"))
                return (
                    {"output_kind": "forecasts", "count": 2, "targets": ["y1"], "horizons": [1], "device_used": "cpu"},
                    {"pred_0": np.array([[1.0]]), "pred_1": np.array([[2.0]])},
                )

            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_call):
                    outs, _ = broker.predict_artifact_batch(
                        digest,
                        [
                            {"history": np.ones((5, 2), dtype=np.float64)},
                            {"history": np.ones((9, 2), dtype=np.float64)},
                        ],
                        spec={"targets": ["y1"], "horizons": [1]},
                    )
                self.assertEqual(len(outs), 2)
                self.assertEqual(seen_modes, ["items"])
                self.assertNotIn("items_dense", seen_modes)

                # Legacy/stub manifest omitting weights_file & inference_track where weights_path is str
                seen_modes.clear()
                legacy_manifest = {
                    k: v
                    for k, v in manifest.items()
                    if k not in ("weights_file", "weights_filename", "inference_track")
                }
                with (
                    mock.patch.object(
                        store,
                        "verify",
                        return_value={"digest": digest, "manifest": legacy_manifest, "weights_path": str(onnx_file)},
                    ),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_call),
                ):
                    outs_legacy, _ = broker.predict_artifact_batch(
                        digest,
                        [
                            {"history": np.full((5, 2), 2.0, dtype=np.float64)},
                            {"history": np.full((9, 2), 2.0, dtype=np.float64)},
                        ],
                        spec={"targets": ["y1"], "horizons": [1]},
                    )
                self.assertEqual(len(outs_legacy), 2)
                self.assertEqual(seen_modes, ["items"])
            finally:
                broker.close()

            # 4b) Defense-in-depth in worker_main: even if mode="items_dense" arrives for an ONNX kind,
            #     worker slices each item to its exact unpadded origin_valid_lengths (zero NaN padding!).
            hist_3d = np.full((2, 9, 2), np.nan, dtype=np.float64)
            hist_3d[0, -5:, :] = 3.0
            hist_3d[1, -9:, :] = 7.0
            req_ipc = root / "req.npz"
            resp_ipc = root / "resp.npz"
            np.savez(req_ipc, history_tail=hist_3d, origin_valid_lengths=np.array([5, 9], dtype=np.int64))
            seen_shapes_and_finite: list[tuple[tuple[int, ...], bool]] = []

            def _fake_predict_from_artifact(
                _wp: Any, _man: Any, sub_arrs: dict[str, np.ndarray], **_kw: Any
            ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
                h_in = np.asarray(sub_arrs["history_tail"], dtype=np.float64)
                seen_shapes_and_finite.append((tuple(h_in.shape), bool(np.all(np.isfinite(h_in)))))
                return (
                    {"forecasts": np.array([[float(np.mean(h_in))]], dtype=np.float64)},
                    {"output_kind": "forecasts", "targets": ["y1"], "horizons": [1], "device_used": "cpu"},
                )

            with (
                mock.patch.object(worker_main, "_load_artifact_model_cached", return_value={"kind": "onnx"}),
                mock.patch.object(worker_main, "_predict_from_artifact", side_effect=_fake_predict_from_artifact),
            ):
                resp_meta = worker_main._handle_request(
                    {
                        "op": "predict_artifact_batch",
                        "mode": "items_dense",
                        "weights_path": str(onnx_file),
                        "manifest": manifest,
                        "req_ipc": str(req_ipc),
                        "resp_ipc": str(resp_ipc),
                        "spec": {"targets": ["y1"], "horizons": [1]},
                        "device": "cpu",
                    },
                    "cpu",
                )
            self.assertEqual(resp_meta["count"], 2)
            self.assertEqual(seen_shapes_and_finite, [((5, 2), True), ((9, 2), True)])
            with np.load(resp_ipc) as out_z:
                self.assertAlmostEqual(float(out_z["pred_0"][0, 0]), 3.0, places=6)
                self.assertAlmostEqual(float(out_z["pred_1"][0, 0]), 7.0, places=6)


if __name__ == "__main__":
    unittest.main()
