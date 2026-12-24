"""V29 Mode B sequence causal action_policy, per-column weather forcing, and fit() OOF batch tests.

Covers every V29 root-cause fix across ``sequence_features.py``, ``worker_main.py``,
``broker.py``, and ``client_shim.py``:
1. Per-column ``environment`` future forcing slots in ``sequence_features.py`` (no collapse
   of 4 weather forecast variables into 1 scalar; bounded safely; V1 legacy manifest compat).
2. Auto-multivariate ``channel_independent=False`` on homogeneous multi-target suites with
   ``action_policy`` or future forcings (with explicit user override respected).
3. Known-future action stripping from unconstrained ``exog`` whenever ``action_policy`` or
   ``control_blind=True`` is active.
4. Compiled per-target ``action_policy`` enforcement (``+1`` / ``-1`` / ``0`` exact neutral
   masking) in ``dlinear_revin`` (real PyTorch) and ``builtin_ridge_mlp`` sequence trainers,
   plus truthful ``action_policy_enforced: bool`` manifest emission (Contract #1).
5. Cached ``fit()`` OOF batched prediction (``predict_artifact_batch`` prefix-OOF & items modes,
   plus automatic ``fit()`` ``position=None`` ``fit_prefix_oof`` ``stage_dense`` acceleration)
   for built-in sequence, built-in tabular, and ``sandbox_py`` artifacts: 1 RPC call per task,
   cache hit on repeat, exact numerical parity with single-origin ``predict_artifact``, and
   strict zero future leakage.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import config as config_mod
from ecogym.episodes.models import sequence_features as sf
from ecogym.episodes.models import tabular_features as tf


def _find_torch_python() -> Path | None:
    candidates: list[Path] = []
    env_py = os.environ.get("ECOGYM_TEST_TORCH_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py).expanduser())
    candidates.append(Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python")
    candidates.append(Path(sys.executable))
    for cand in candidates:
        try:
            if not cand.is_file():
                continue
        except OSError:
            continue
        if cand == Path(sys.executable):
            try:
                import torch  # type: ignore[import-not-found]  # noqa: F401

                return cand
            except Exception:
                continue
        return cand
    return None


def _load_installed_shim(ws_dir: Path, module_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(ws_dir)
    spec = importlib.util.spec_from_file_location(module_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_aquatics_prefix_items(
    *,
    n_rows: int = 120,
    seed: int = 11,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build two synthetic NEON lake prefix items with 3 targets and 4 weather forecast forcings.

    Physical drivers:
    - ``nwp_air_temperature`` -> ``water_temperature`` (+), ``dissolved_oxygen`` (-)
    - ``nwp_solar_radiation`` -> ``chlorophyll_a`` (+)
    - ``nwp_wind_speed`` & ``nwp_precipitation`` distinct physical weather channels.
    """

    rng = np.random.default_rng(seed)
    horizons = [1, 3, 7]
    max_h = max(horizons)
    targets = ["water_temperature", "dissolved_oxygen", "chlorophyll_a"]
    past_weather = ["air_temperature", "precipitation", "solar_radiation", "wind_speed"]
    fut_weather = [
        "nwp_air_temperature",
        "nwp_precipitation",
        "nwp_solar_radiation",
        "nwp_wind_speed",
    ]
    cols = [*targets, *past_weather]
    spec: dict[str, Any] = {
        "task": "NEON_BARC",
        "step": "1d",
        "targets": list(targets),
        "horizons": list(horizons),
        "season_steps": 1,
        "columns": [
            {"name": "water_temperature", "role": "target"},
            {"name": "dissolved_oxygen", "role": "target"},
            {"name": "chlorophyll_a", "role": "target"},
            {"name": "air_temperature", "role": "weather"},
            {"name": "precipitation", "role": "weather"},
            {"name": "solar_radiation", "role": "weather"},
            {"name": "wind_speed", "role": "weather"},
        ],
        "known_future_columns": list(fut_weather),
        "known_future_specs": [{"name": c, "role": "weather_forecast"} for c in fut_weather],
        "future_pairings": {
            "nwp_air_temperature": "air_temperature",
            "nwp_precipitation": "precipitation",
            "nwp_solar_radiation": "solar_radiation",
            "nwp_wind_speed": "wind_speed",
        },
    }

    items: list[dict[str, Any]] = []
    for site_idx, tid in enumerate(("NEON_BARC", "NEON_SUGG")):
        t = np.arange(n_rows + max_h, dtype=np.float64)
        air_t = 18.0 + 6.0 * np.sin(2.0 * math.pi * t / 40.0 + 0.4 * site_idx) + rng.normal(0.0, 1.0, size=t.size)
        precip = np.maximum(0.0, rng.normal(1.5, 2.0, size=t.size))
        solar = 180.0 + 70.0 * np.cos(2.0 * math.pi * t / 30.0) + rng.normal(0.0, 15.0, size=t.size)
        wind = 3.5 + 1.2 * np.sin(2.0 * math.pi * t / 13.0) + rng.normal(0.0, 0.4, size=t.size)

        wt = np.zeros(t.size, dtype=np.float64)
        do = np.zeros(t.size, dtype=np.float64)
        chla = np.zeros(t.size, dtype=np.float64)
        wt[0] = 18.0
        do[0] = 9.0
        chla[0] = 6.0
        for i in range(1, t.size):
            wt[i] = 0.65 * wt[i - 1] + 0.35 * air_t[i] - 0.10 * wind[i] + rng.normal(0.0, 0.15)
            do[i] = 0.65 * do[i - 1] + 0.35 * (14.0 - 0.30 * air_t[i] + 0.15 * wind[i]) + rng.normal(0.0, 0.08)
            chla[i] = np.clip(
                0.70 * chla[i - 1] + 0.025 * solar[i] - 0.08 * precip[i] + rng.normal(0.0, 0.15),
                0.2,
                50.0,
            )

        vals = np.column_stack([
            wt[:n_rows],
            do[:n_rows],
            chla[:n_rows],
            air_t[:n_rows],
            precip[:n_rows],
            solar[:n_rows],
            wind[:n_rows],
        ])
        fut_3d = np.zeros((n_rows, max_h, len(fut_weather)), dtype=np.float64)
        for r in range(n_rows):
            for k in range(max_h):
                fut_3d[r, k, 0] = air_t[r + 1 + k]
                fut_3d[r, k, 1] = precip[r + 1 + k]
                fut_3d[r, k, 2] = solar[r + 1 + k]
                fut_3d[r, k, 3] = wind[r + 1 + k]
        items.append({
            "task_id": tid,
            "stage": "calibration_fit_prefix",
            "step": "1d",
            "columns": list(cols),
            "values": vals,
            "future_columns": list(fut_weather),
            "fit_future": fut_3d,
            "spec": {**spec, "task": tid},
        })
    return items, spec


def _make_greenhouse_prefix_items(
    *,
    n_rows: int = 120,
    seed: int = 23,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, str]]]:
    """Build synthetic greenhouse prefix items mirroring ``gh1_mode_b #545``."""

    rng = np.random.default_rng(seed)
    horizons = [1, 6, 24]
    max_h = max(horizons)
    targets = ["air_temperature", "vpd_kpa", "co2_concentration"]
    action_cols = [
        "heating_setpoint",
        "ventilation_setpoint",
        "co2_setpoint_effective",
        "humidity_deficit_setpoint",
    ]
    env_cols = ["outside_temp_forecast", "outside_rad_forecast"]
    fut_cols = [*action_cols, *env_cols]
    cols = [*targets, *action_cols, *env_cols]

    policy: dict[str, dict[str, str]] = {
        "air_temperature": {
            "heating_setpoint": "positive",
            "ventilation_setpoint": "free",
            "co2_setpoint_effective": "masked",
            "humidity_deficit_setpoint": "masked",
        },
        "vpd_kpa": {
            "heating_setpoint": "positive",
            "ventilation_setpoint": "free",
            "co2_setpoint_effective": "masked",
            "humidity_deficit_setpoint": "positive",
        },
        "co2_concentration": {
            "co2_setpoint_effective": "positive",
            "heating_setpoint": "masked",
            "ventilation_setpoint": "masked",
            "humidity_deficit_setpoint": "masked",
        },
    }

    spec: dict[str, Any] = {
        "task": "agc2018.cucumber",
        "step": "1h",
        "targets": list(targets),
        "horizons": list(horizons),
        "season_steps": 24,
        "columns": [
            *[{"name": t, "role": "target"} for t in targets],
            *[{"name": a, "role": "action"} for a in action_cols],
            *[{"name": e, "role": "weather_forecast"} for e in env_cols],
        ],
        "known_future_columns": list(fut_cols),
        "known_future_specs": [
            *[{"name": a, "role": "action"} for a in action_cols],
            *[{"name": e, "role": "weather_forecast"} for e in env_cols],
        ],
        "future_pairings": {c: c for c in fut_cols},
    }

    items: list[dict[str, Any]] = []
    for idx_t, tid in enumerate(("agc2018.cucumber", "agc2019.tomato")):
        total = n_rows + max_h
        t = np.arange(total, dtype=np.float64)
        heat = 20.0 + 2.5 * np.sin(2.0 * math.pi * t / 24.0 + 0.3 * idx_t) + rng.normal(0.0, 0.6, size=total)
        vent = 23.0 + 2.0 * np.sin(2.0 * math.pi * t / 24.0) + rng.normal(0.0, 0.5, size=total)
        co2_sp = 650.0 + 180.0 * np.sin(2.0 * math.pi * t / 24.0) + rng.normal(0.0, 40.0, size=total)
        hd_sp = 4.5 + 1.0 * np.cos(2.0 * math.pi * t / 24.0) + rng.normal(0.0, 0.3, size=total)
        out_t = 14.0 + 4.0 * np.sin(2.0 * math.pi * t / 24.0) + rng.normal(0.0, 0.5, size=total)
        out_rad = np.maximum(0.0, 250.0 * np.sin(2.0 * math.pi * t / 24.0)) + rng.normal(0.0, 10.0, size=total)

        temp = np.zeros(total, dtype=np.float64)
        vpd = np.zeros(total, dtype=np.float64)
        co2 = np.zeros(total, dtype=np.float64)
        temp[0] = 20.5
        vpd[0] = 0.85
        co2[0] = 650.0
        for i in range(1, total):
            temp[i] = 0.55 * temp[i - 1] + 0.38 * heat[i] - 0.08 * vent[i] + 0.15 * out_t[i] + rng.normal(0.0, 0.1)
            vpd[i] = np.clip(
                0.55 * vpd[i - 1] + 0.04 * (heat[i] - 18.0) + 0.08 * hd_sp[i] + rng.normal(0.0, 0.02),
                0.1,
                4.0,
            )
            co2[i] = np.clip(0.50 * co2[i - 1] + 0.50 * co2_sp[i] + rng.normal(0.0, 10.0), 300.0, 1800.0)

        vals = np.column_stack([
            temp[:n_rows],
            vpd[:n_rows],
            co2[:n_rows],
            heat[:n_rows],
            vent[:n_rows],
            co2_sp[:n_rows],
            hd_sp[:n_rows],
            out_t[:n_rows],
            out_rad[:n_rows],
        ])
        fut_3d = np.zeros((n_rows, max_h, len(fut_cols)), dtype=np.float64)
        fut_src = [heat, vent, co2_sp, hd_sp, out_t, out_rad]
        for r in range(n_rows):
            for k in range(max_h):
                for fi, arr_f in enumerate(fut_src):
                    fut_3d[r, k, fi] = arr_f[r + 1 + k]
        items.append({
            "task_id": tid,
            "stage": "calibration_fit_prefix",
            "step": "1h",
            "columns": list(cols),
            "values": vals,
            "future_columns": list(fut_cols),
            "fit_future": fut_3d,
            "spec": {**spec, "task": tid},
        })
    return items, spec, policy


class V29ModeBSequenceAndBatchTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Per-column environment future forcing slots (no scalar collapse)
    # ------------------------------------------------------------------
    def test_01_per_column_environment_future_slots_no_collapse_and_legacy_compat(self) -> None:
        t_len = 24
        vals = np.zeros((t_len, 5), dtype=np.float64)
        # 4 weather/environment drivers: col 0 = +2.0, col 1 = -2.0, col 2 = +3.5, col 3 = -1.5.
        # Under V28, averaging col 0 (+2.0) and col 1 (-2.0) cancelled them to 0.0!
        fit_future = np.zeros((t_len, 3, 4), dtype=np.float64)
        fit_future[:, :, 0] = 2.0
        fit_future[:, :, 1] = -2.0
        fit_future[:, :, 2] = 3.5
        fit_future[:, :, 3] = -1.5
        fut_buckets = {
            "action": [],
            "environment": [
                (0, "nwp_air_temperature", 1, 0.0, 1.0),
                (1, "nwp_precipitation", 2, 0.0, 1.0),
                (2, "nwp_solar_radiation", 3, 0.0, 1.0),
                (3, "nwp_wind_speed", 4, 0.0, 1.0),
            ],
            "state": [],
            "other": [],
        }

        act_slots, groups = sf.role_future_slot_groups(fut_buckets)
        self.assertEqual(act_slots, 1)
        # 1 action + 4 distinct environment + 1 state + 1 other = 7 slots!
        self.assertEqual(len(groups), 7)
        self.assertEqual([len(g) for g in groups[1:5]], [1, 1, 1, 1])

        # role_future_series: 7 * 3 = 21 cols with zero cancellation across weather drivers.
        mat_s = sf.role_future_series(vals, fit_future, fut_buckets)
        self.assertEqual(mat_s.shape, (t_len, 21))
        np.testing.assert_allclose(mat_s[:, 3:6], 2.0)
        np.testing.assert_allclose(mat_s[:, 6:9], -2.0)
        np.testing.assert_allclose(mat_s[:, 9:12], 3.5)
        np.testing.assert_allclose(mat_s[:, 12:15], -1.5)

        # role_future_tensor_3d & step_role_future_matrix: 7 * 2 = 14 cols, exact parity.
        t3d = sf.role_future_tensor_3d(vals, fit_future, fut_buckets, action_slots=1, env_slots=4, min_horizons=3)
        assert t3d is not None
        self.assertEqual(t3d.shape, (t_len, 3, 14))
        np.testing.assert_allclose(t3d[:, :, 2:4], 2.0)
        np.testing.assert_allclose(t3d[:, :, 4:6], -2.0)
        np.testing.assert_allclose(t3d[:, :, 6:8], 3.5)
        np.testing.assert_allclose(t3d[:, :, 8:10], -1.5)

        step_m = sf.step_role_future_matrix(
            vals, fit_future[-1], fut_buckets, action_slots=1, env_slots=4, max_horizon=3
        )
        np.testing.assert_allclose(step_m, t3d[-1], atol=1e-12)

        cols_spec, fspecs = sf.role_future_tensor_specs(action_slots=1, env_slots=4)
        self.assertEqual(len(cols_spec), 14)
        self.assertEqual([s["role"] for s in fspecs[2:10]], ["environment"] * 8)
        self.assertEqual(cols_spec[2], "role_environment_0_step_dz")
        self.assertEqual(cols_spec[8], "role_environment_3_step_dz")

        # Overflow (> MAX_ENV_FUTURE_SLOTS) safely bounded while preserving early dedicated channels.
        n_many_env = sf.MAX_ENV_FUTURE_SLOTS + 3
        many_env_buckets = {
            "action": [],
            "environment": [(i, f"env_{i}", None, 0.0, 1.0) for i in range(n_many_env)],
            "state": [],
            "other": [],
        }
        _, many_groups = sf.role_future_slot_groups(many_env_buckets)
        self.assertEqual(len(many_groups), 1 + sf.MAX_ENV_FUTURE_SLOTS + 2)

        # Explicit channel_independent=True on aquatics preserves all 4 weather slots & train/serve parity.
        aq_items, aq_spec = _make_aquatics_prefix_items(n_rows=60, seed=5)
        ci_payload, ci_flag, ci_schema = sf.build_sequence_train_payload(
            aq_items, feature_schema={"channel_independent": True}
        )
        self.assertTrue(ci_flag)
        self.assertEqual(ci_schema["env_future_slots"], 4)
        self.assertEqual(len(ci_schema["future_columns"]), 14)
        self.assertEqual(ci_payload["futures"][0].shape[2], 14)

        prep = sf.featurize_sequence_inference(
            aq_items[0]["values"],
            future=aq_items[0]["fit_future"][-1],
            spec=aq_spec,
            feature_schema=ci_schema,
            history_columns=aq_items[0]["columns"],
            future_columns=aq_items[0]["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 3, 7],
            trained_future_columns=ci_schema["future_columns"],
            expected_input_cols=ci_schema["expected_input_cols"],
            expected_n_fut=14,
            lookback=16,
        )
        self.assertEqual(prep["model_futures"][0].shape, (7, 14))
        np.testing.assert_allclose(prep["model_futures"][0], ci_payload["futures"][0][-1], atol=1e-10)

        # Legacy V1 manifest (no env_future_slots key) still defaults to env_slots=1 cleanly.
        v1_schema = {
            "sequence_feature_version": 1,
            "channel_independent": True,
            "shared_exog": list(aq_items[0]["columns"][3:]),
            "role_semantic_future": True,
            "action_future_slots": 1,
            "future_tensor_mode": "horizon_3d",
            "trained_horizons": [1, 3, 7],
            "trained_max_horizon": 7,
        }
        prep_v1 = sf.featurize_sequence_inference(
            aq_items[0]["values"],
            future=aq_items[0]["fit_future"][-1],
            spec=aq_spec,
            feature_schema=v1_schema,
            history_columns=aq_items[0]["columns"],
            future_columns=aq_items[0]["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 3, 7],
            expected_n_fut=8,
            lookback=16,
        )
        self.assertEqual(prep_v1["model_futures"][0].shape, (7, 8))

    # ------------------------------------------------------------------
    # 2. Auto-multivariate & stripping known future actions from exog
    # ------------------------------------------------------------------
    def test_02_auto_multivariate_and_strip_future_actions_from_exog(self) -> None:
        aq_items, _ = _make_aquatics_prefix_items(n_rows=60, seed=7)
        gh_items, gh_spec, gh_policy = _make_greenhouse_prefix_items(n_rows=60, seed=8)

        # (a) Aquatics multi-target + weather forcings auto-selects channel_independent=False!
        _aq_payload, aq_ci, aq_schema = sf.build_sequence_train_payload(aq_items)
        self.assertFalse(aq_ci)
        self.assertFalse(aq_schema["channel_independent"])
        self.assertEqual(aq_schema["shared_targets"], ["water_temperature", "dissolved_oxygen", "chlorophyll_a"])
        self.assertEqual(
            aq_schema["shared_future_columns"],
            ["nwp_air_temperature", "nwp_precipitation", "nwp_solar_radiation", "nwp_wind_speed"],
        )

        # (b) Greenhouse with action_policy auto-selects channel_independent=False & compiles monotonicity!
        _gh_payload, gh_ci, gh_schema = sf.build_sequence_train_payload(gh_items, action_policy=gh_policy)
        self.assertFalse(gh_ci)
        self.assertTrue(gh_schema["sequence_action_policy_compilable"])
        mono = gh_schema["sequence_action_monotonicity"]
        # Columns: [heating, vent, co2, hd, out_t, out_rad], Targets: [temp, vpd, co2]
        self.assertEqual(mono[0], [1, 1, 0])  # heating -> (+, +, 0)
        self.assertEqual(mono[1], [None, None, 0])  # vent -> (free, free, 0)
        self.assertEqual(mono[2], [0, 0, 1])  # co2 -> (0, 0, +)
        self.assertEqual(mono[3], [0, 1, 0])  # hd -> (0, +, 0)
        self.assertEqual(mono[4], [None, None, None])  # outside weather unconstrained
        self.assertEqual(mono[5], [None, None, None])

        # (c) Explicit channel_independent=True override respected + strips future actions from exog!
        _ci_pol_payload, ci_pol_flag, ci_pol_schema = sf.build_sequence_train_payload(
            gh_items,
            feature_schema={"channel_independent": True},
            action_policy=gh_policy,
        )
        self.assertTrue(ci_pol_flag)
        self.assertTrue(ci_pol_schema["strip_action_from_exog"])
        # Target-varying policy on single-head ["y"] CANNOT be faithfully enforced -> compilable=False!
        self.assertFalse(ci_pol_schema["sequence_action_policy_compilable"])

        # Verify perturbing future action columns produces EXACT 0.0 change in unconstrained exog (model_histories)!
        hist_in = gh_items[0]["values"]
        fut_base = gh_items[0]["fit_future"][-1].copy()
        fut_pert = fut_base.copy()
        fut_pert[:, 0] += 15.0  # heating_setpoint
        fut_pert[:, 2] += 500.0  # co2_setpoint_effective

        prep_base = sf.featurize_sequence_inference(
            hist_in,
            future=fut_base,
            spec=gh_spec,
            feature_schema=ci_pol_schema,
            history_columns=gh_items[0]["columns"],
            future_columns=gh_items[0]["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 6, 24],
            trained_future_columns=ci_pol_schema["future_columns"],
            expected_input_cols=ci_pol_schema["expected_input_cols"],
            expected_n_fut=len(ci_pol_schema["future_columns"]),
            lookback=16,
        )
        prep_pert = sf.featurize_sequence_inference(
            hist_in,
            future=fut_pert,
            spec=gh_spec,
            feature_schema=ci_pol_schema,
            history_columns=gh_items[0]["columns"],
            future_columns=gh_items[0]["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 6, 24],
            trained_future_columns=ci_pol_schema["future_columns"],
            expected_input_cols=ci_pol_schema["expected_input_cols"],
            expected_n_fut=len(ci_pol_schema["future_columns"]),
            lookback=16,
        )
        # Unconstrained exog (model_histories) MUST be bit-for-bit invariant to future action perturbations!
        for ti in range(len(gh_spec["targets"])):
            np.testing.assert_array_equal(prep_base["model_histories"][0][ti], prep_pert["model_histories"][0][ti])
        # While model_futures (routed to _FutureConditionedSeqNet) still receives the future action signal!
        self.assertGreater(float(np.max(np.abs(prep_pert["model_futures"][0] - prep_base["model_futures"][0]))), 0.1)

        # (d) control_blind=True strips future actions from BOTH exog AND model_futures!
        _ci_cb_payload, ci_cb_flag, ci_cb_schema = sf.build_sequence_train_payload(
            gh_items, feature_schema={"channel_independent": True, "control_blind": True}
        )
        self.assertTrue(ci_cb_flag)
        self.assertTrue(ci_cb_schema["strip_action_from_exog"])
        prep_cb0 = sf.featurize_sequence_inference(
            hist_in,
            future=fut_base,
            spec=gh_spec,
            feature_schema=ci_cb_schema,
            history_columns=gh_items[0]["columns"],
            future_columns=gh_items[0]["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 6, 24],
            trained_future_columns=ci_cb_schema["future_columns"],
            expected_input_cols=ci_cb_schema["expected_input_cols"],
            expected_n_fut=len(ci_cb_schema["future_columns"]),
            lookback=16,
        )
        prep_cb1 = sf.featurize_sequence_inference(
            hist_in,
            future=fut_pert,
            spec=gh_spec,
            feature_schema=ci_cb_schema,
            history_columns=gh_items[0]["columns"],
            future_columns=gh_items[0]["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 6, 24],
            trained_future_columns=ci_cb_schema["future_columns"],
            expected_input_cols=ci_cb_schema["expected_input_cols"],
            expected_n_fut=len(ci_cb_schema["future_columns"]),
            lookback=16,
        )
        for ti in range(len(gh_spec["targets"])):
            np.testing.assert_array_equal(prep_cb0["model_histories"][0][ti], prep_cb1["model_histories"][0][ti])
        np.testing.assert_array_equal(prep_cb0["model_futures"][0], prep_cb1["model_futures"][0])

    # ------------------------------------------------------------------
    # 3. Real PyTorch dlinear_revin + builtin_ridge_mlp policy enforcement
    #    on Greenhouse (exact 0.0 neutral + signs) & Aquatics (opposite signs)
    # ------------------------------------------------------------------
    def test_03_sequence_trainers_enforce_greenhouse_and_aquatics_action_policy(self) -> None:
        torch_py = _find_torch_python()
        trainers_to_test: list[tuple[str, Path]] = [("builtin_ridge_mlp", Path(sys.executable))]
        if torch_py is not None:
            trainers_to_test.append(("dlinear_revin", torch_py))

        gh_items, gh_spec, gh_policy = _make_greenhouse_prefix_items(n_rows=100, seed=31)
        aq_items, aq_spec = _make_aquatics_prefix_items(n_rows=100, seed=32)
        aq_policy = {
            "water_temperature": {"nwp_air_temperature": "positive"},
            "dissolved_oxygen": {"nwp_air_temperature": "negative"},
            "chlorophyll_a": {"nwp_solar_radiation": "positive"},
        }

        for trainer_name, py_exe in trainers_to_test:
            with self.subTest(trainer=trainer_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                arts = artifacts_mod.ArtifactStore(root / "arts")
                cache = cache_mod.ModelCache(root / "cache")
                broker = broker_mod.ModelBroker(
                    device="cpu", cache=cache, artifacts=arts, python_executable=py_exe
                )
                try:
                    # (A) Greenhouse action_policy: heating -> T/VPD (+), co2 -> T/VPD (0 neutral), co2 -> CO2 (+)
                    gh_payload, gh_ci, gh_schema = sf.build_sequence_train_payload(gh_items, action_policy=gh_policy)
                    self.assertFalse(gh_ci)
                    art_gh = broker.train_standalone(
                        name=f"gh_{trainer_name}",
                        kind="sequence_forecaster",
                        trainer=trainer_name,
                        train_data=gh_payload,
                        feature_schema=gh_schema,
                        config={"lookback": 12, "epochs": 8, "patience": 4},
                        action_policy=gh_policy,
                        train_tasks=["agc2018.cucumber", "agc2019.tomato"],
                        seed=0,
                    )
                    # Contract #1: action_policy_enforced MUST be True in returned manifest AND persisted manifest!
                    self.assertIs(art_gh["action_policy_enforced"], True)
                    self.assertIs(art_gh["metrics"]["action_policy_enforced"], True)
                    self.assertIs(art_gh["config"]["action_policy_enforced"], True)
                    reloaded_gh = arts.get(art_gh["digest"])
                    assert reloaded_gh is not None
                    self.assertIs(reloaded_gh["metrics"]["action_policy_enforced"], True)
                    self.assertIs(reloaded_gh["config"]["action_policy_enforced"], True)

                    hist_gh = gh_items[0]["values"]
                    fut_gh0 = gh_items[0]["fit_future"][-1].copy()
                    fut_co2_up = fut_gh0.copy()
                    fut_co2_up[:, 2] += 400.0  # co2_setpoint_effective
                    fut_heat_up = fut_gh0.copy()
                    fut_heat_up[:, 0] += 6.0  # heating_setpoint

                    fc0, _ = broker.predict_artifact(
                        art_gh["digest"], hist_gh, future=fut_gh0, spec=gh_spec,
                        columns=gh_items[0]["columns"], future_columns=gh_items[0]["future_columns"],
                    )
                    fc_co2, _ = broker.predict_artifact(
                        art_gh["digest"], hist_gh, future=fut_co2_up, spec=gh_spec,
                        columns=gh_items[0]["columns"], future_columns=gh_items[0]["future_columns"],
                    )
                    fc_heat, _ = broker.predict_artifact(
                        art_gh["digest"], hist_gh, future=fut_heat_up, spec=gh_spec,
                        columns=gh_items[0]["columns"], future_columns=gh_items[0]["future_columns"],
                    )

                    # Exact 0.0 neutral sensitivity!
                    np.testing.assert_array_equal(fc0["air_temperature"], fc_co2["air_temperature"])
                    np.testing.assert_array_equal(fc0["vpd_kpa"], fc_co2["vpd_kpa"])
                    np.testing.assert_array_equal(fc0["co2_concentration"], fc_heat["co2_concentration"])

                    # Strictly correct causal signs across all horizons [1, 6, 24]!
                    d_temp_heat = np.asarray(fc_heat["air_temperature"]) - np.asarray(fc0["air_temperature"])
                    d_vpd_heat = np.asarray(fc_heat["vpd_kpa"]) - np.asarray(fc0["vpd_kpa"])
                    d_co2_co2 = np.asarray(fc_co2["co2_concentration"]) - np.asarray(fc0["co2_concentration"])
                    self.assertTrue(np.all(d_temp_heat > 0.0), f"heating->T failed: {d_temp_heat}")
                    self.assertTrue(np.all(d_vpd_heat > 0.0), f"heating->VPD failed: {d_vpd_heat}")
                    self.assertTrue(np.all(d_co2_co2 > 0.0), f"co2->CO2 failed: {d_co2_co2}")

                    # (B) Aquatics opposite-sign target probes: air_temp -> WT (+) AND air_temp -> DO (-)!
                    aq_payload, aq_ci, aq_schema = sf.build_sequence_train_payload(aq_items, action_policy=aq_policy)
                    self.assertFalse(aq_ci)
                    art_aq = broker.train_standalone(
                        name=f"aq_{trainer_name}",
                        kind="sequence_forecaster",
                        trainer=trainer_name,
                        train_data=aq_payload,
                        feature_schema=aq_schema,
                        config={"lookback": 12, "epochs": 8, "patience": 4},
                        action_policy=aq_policy,
                        train_tasks=["NEON_BARC", "NEON_SUGG"],
                        seed=0,
                    )
                    self.assertIs(art_aq["action_policy_enforced"], True)
                    self.assertIs(art_aq["metrics"]["action_policy_enforced"], True)

                    hist_aq = aq_items[0]["values"]
                    fut_aq0 = aq_items[0]["fit_future"][-1].copy()
                    fut_air_up = fut_aq0.copy()
                    fut_air_up[:, 0] += 8.0  # nwp_air_temperature
                    fut_sol_up = fut_aq0.copy()
                    fut_sol_up[:, 2] += 120.0  # nwp_solar_radiation

                    fc_aq0, _ = broker.predict_artifact(
                        art_aq["digest"], hist_aq, future=fut_aq0, spec=aq_spec,
                        columns=aq_items[0]["columns"], future_columns=aq_items[0]["future_columns"],
                    )
                    fc_air, _ = broker.predict_artifact(
                        art_aq["digest"], hist_aq, future=fut_air_up, spec=aq_spec,
                        columns=aq_items[0]["columns"], future_columns=aq_items[0]["future_columns"],
                    )
                    fc_sol, _ = broker.predict_artifact(
                        art_aq["digest"], hist_aq, future=fut_sol_up, spec=aq_spec,
                        columns=aq_items[0]["columns"], future_columns=aq_items[0]["future_columns"],
                    )
                    d_wt = np.asarray(fc_air["water_temperature"]) - np.asarray(fc_aq0["water_temperature"])
                    d_do = np.asarray(fc_air["dissolved_oxygen"]) - np.asarray(fc_aq0["dissolved_oxygen"])
                    d_chla = np.asarray(fc_sol["chlorophyll_a"]) - np.asarray(fc_aq0["chlorophyll_a"])
                    self.assertTrue(np.all(d_wt > 0.0), f"air_temp->WT (+) failed: {d_wt}")
                    self.assertTrue(np.all(d_do < 0.0), f"air_temp->DO (-) failed: {d_do}")
                    self.assertTrue(np.all(d_chla > 0.0), f"solar->chla (+) failed: {d_chla}")

                    # (C) Contract #1 truthful False cases + data-driven opposite-sign weather forcing!
                    #     1) No action_policy supplied -> action_policy_enforced == False, YET auto
                    #        channel_independent=False + distinct per-column weather slots STILL learns
                    #        opposite-sign air_temp -> WT (+) and air_temp -> DO (-) purely from data!
                    aq_nopol_payload, aq_nopol_ci, aq_nopol_schema = sf.build_sequence_train_payload(aq_items)
                    self.assertFalse(aq_nopol_ci)
                    art_nopol = broker.train_standalone(
                        name=f"aq_nopol_{trainer_name}",
                        kind="sequence_forecaster",
                        trainer=trainer_name,
                        train_data=aq_nopol_payload,
                        feature_schema=aq_nopol_schema,
                        config={"lookback": 12, "epochs": 12, "patience": 5},
                        train_tasks=["NEON_BARC", "NEON_SUGG"],
                        seed=0,
                    )
                    self.assertIs(art_nopol["action_policy_enforced"], False)
                    self.assertIs(art_nopol["metrics"]["action_policy_enforced"], False)
                    fc_np0, _ = broker.predict_artifact(
                        art_nopol["digest"], hist_aq, future=fut_aq0, spec=aq_spec,
                        columns=aq_items[0]["columns"], future_columns=aq_items[0]["future_columns"],
                    )
                    fc_np_air, _ = broker.predict_artifact(
                        art_nopol["digest"], hist_aq, future=fut_air_up, spec=aq_spec,
                        columns=aq_items[0]["columns"], future_columns=aq_items[0]["future_columns"],
                    )
                    d_wt_np = np.asarray(fc_np_air["water_temperature"]) - np.asarray(fc_np0["water_temperature"])
                    d_do_np = np.asarray(fc_np_air["dissolved_oxygen"]) - np.asarray(fc_np0["dissolved_oxygen"])
                    self.assertTrue(np.all(d_wt_np > 0.0), f"unforced air_temp->WT (+) failed: {d_wt_np}")
                    self.assertTrue(np.all(d_do_np < 0.0), f"unforced air_temp->DO (-) failed: {d_do_np}")

                    #     2) Explicit channel_independent=True with conflicting per-target policy -> False!
                    ci_bad_payload, ci_bad_flag, ci_bad_schema = sf.build_sequence_train_payload(
                        gh_items, feature_schema={"channel_independent": True}, action_policy=gh_policy
                    )
                    self.assertTrue(ci_bad_flag)
                    art_ci_bad = broker.train_standalone(
                        name=f"gh_ci_unenforced_{trainer_name}",
                        kind="sequence_forecaster",
                        trainer=trainer_name,
                        train_data=ci_bad_payload,
                        feature_schema=ci_bad_schema,
                        config={"lookback": 12, "epochs": 4, "patience": 2},
                        action_policy=gh_policy,
                        train_tasks=["agc2018.cucumber", "agc2019.tomato"],
                        seed=0,
                    )
                    self.assertIs(art_ci_bad["action_policy_enforced"], False)
                    self.assertIs(art_ci_bad["metrics"]["action_policy_enforced"], False)
                finally:
                    broker.close()

    # ------------------------------------------------------------------
    # 4. fit() OOF batched predict_artifact_batch (builtin seq + tabular):
    #    1 RPC per task, cache hit on repeat, exact parity, zero leakage!
    # ------------------------------------------------------------------
    def test_04_fit_oof_predict_artifact_batch_builtin_seq_and_tabular(self) -> None:
        gh_items, gh_spec, gh_policy = _make_greenhouse_prefix_items(n_rows=85, seed=41)
        item0 = gh_items[0]
        hist_full = item0["values"]
        fut_full = item0["fit_future"]
        cols = item0["columns"]
        fcols = item0["future_columns"]
        cal_origins = [40, 45, 52, 60, 68, 72]

        seq_payload, _, seq_schema = sf.build_sequence_train_payload(gh_items, action_policy=gh_policy)
        x_tab, y_tab, tab_schema = tf.build_tabular_train_dataset(gh_items, action_policy=gh_policy)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                art_seq = broker.train_standalone(
                    name="oof_seq",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data=seq_payload,
                    feature_schema=seq_schema,
                    config={"lookback": 12},
                    action_policy=gh_policy,
                    train_tasks=["agc2018.cucumber", "agc2019.tomato"],
                    seed=0,
                )
                art_tab = broker.train_standalone(
                    name="oof_tab",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tab, "y_train": y_tab},
                    feature_schema=tab_schema,
                    action_policy=gh_policy,
                    train_tasks=["agc2018.cucumber", "agc2019.tomato"],
                    seed=0,
                )

                ctx = config_mod.ModelToolsContext.from_config(
                    config_mod.ModelToolsConfig(model_tools_enabled=True),
                    cache=cache,
                    artifacts=arts,
                    broker=broker,
                )
                sess = broker.register_http_session(context=ctx)
                shim_inst = _load_installed_shim(root / "ws_oof", "_test_v29_shim_oof")

                for label, art in (("builtin_seq", art_seq), ("builtin_tab", art_tab)):
                    with self.subTest(artifact=label):
                        dig = art["digest"]
                        # Reference single-origin predictions
                        ref_fcs = []
                        for o in cal_origins:
                            fc_o, _ = broker.predict_artifact(
                                dig,
                                hist_full[: o + 1],
                                future=fut_full[o],
                                spec=gh_spec,
                                columns=cols,
                                future_columns=fcols,
                            )
                            ref_fcs.append(fc_o)

                        # Spy on worker calls
                        worker_calls: list[dict[str, Any]] = []
                        orig_wcall = broker._worker_call_with_arrays

                        def _spy_wcall(
                            op: str,
                            payload: dict[str, Any],
                            *a: Any,
                            _calls: list[dict[str, Any]] = worker_calls,
                            _orig: Any = orig_wcall,
                            **kw: Any,
                        ) -> Any:
                            _calls.append({"op": op, "mode": payload.get("mode")})
                            return _orig(op, payload, *a, **kw)

                        with (
                            mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_spy_wcall),
                            mock.patch.dict(
                                os.environ,
                                {
                                    broker_mod.BROKER_URL_ENV: sess["url"],
                                    broker_mod.BROKER_TOKEN_ENV: sess["token"],
                                    shim_mod.JUDGE_RPC_ENV: "0",
                                },
                                clear=False,
                            ),
                        ):
                            # 1) Compact prefix-OOF mode via client_shim: ONE worker RPC for all 6 origins!
                            batch_1 = shim_inst.predict_artifact_batch(
                                dig,
                                hist_full,
                                origins=cal_origins,
                                future=fut_full,
                                history_columns=cols,
                                future_columns=fcols,
                                spec=gh_spec,
                            )
                            self.assertEqual(len(batch_1), len(cal_origins))
                            self.assertEqual(len(worker_calls), 1)
                            self.assertEqual(worker_calls[0], {"op": "predict_artifact_batch", "mode": "stage_dense"})
                            for i, o in enumerate(cal_origins):
                                for tname in gh_spec["targets"]:
                                    np.testing.assert_allclose(
                                        batch_1[i][tname], ref_fcs[i][tname], rtol=1e-9, atol=1e-9,
                                        err_msg=f"{label} prefix_oof parity mismatch at origin {o} target {tname}",
                                    )

                            # 2) Repeat call -> exact cache HIT with 0 additional worker RPCs!
                            batch_2 = shim_inst.predict_artifact_batch(
                                dig,
                                hist_full,
                                origins=cal_origins,
                                future=fut_full,
                                history_columns=cols,
                                future_columns=fcols,
                                spec=gh_spec,
                            )
                            self.assertEqual(len(worker_calls), 1)
                            for i in range(len(cal_origins)):
                                for tname in gh_spec["targets"]:
                                    np.testing.assert_allclose(batch_2[i][tname], batch_1[i][tname], atol=0.0)

                            # 3) Zero future leakage check: massively corrupt all rows > origin[2] (52)!
                            hist_mut = hist_full.copy()
                            hist_mut[cal_origins[2] + 1 :] = 999999.0
                            fut_mut = fut_full.copy()
                            fut_mut[cal_origins[2] + 1 :] = 999999.0
                            batch_mut = shim_inst.predict_artifact_batch(
                                dig,
                                hist_mut,
                                origins=cal_origins,
                                future=fut_mut,
                                history_columns=cols,
                                future_columns=fcols,
                                spec=gh_spec,
                            )
                            # Origins <= 52 MUST be bit-for-bit invariant to future mutations!
                            for i in range(3):
                                for tname in gh_spec["targets"]:
                                    np.testing.assert_array_equal(batch_mut[i][tname], batch_1[i][tname])

                            # 4) Explicit items mode: ONE dense batched worker RPC + cache hit on repeat!
                            worker_calls.clear()
                            items_req = [
                                {"payload": hist_full[: o + 1], "future": fut_full[o]} for o in cal_origins
                            ]
                            items_out_1 = shim_inst.predict_artifact_batch(
                                dig,
                                items_req,
                                history_columns=cols,
                                future_columns=fcols,
                                spec=gh_spec,
                            )
                            self.assertEqual(len(worker_calls), 1)
                            self.assertEqual(worker_calls[0], {"op": "predict_artifact_batch", "mode": "items_dense"})
                            for i in range(len(cal_origins)):
                                for tname in gh_spec["targets"]:
                                    np.testing.assert_allclose(items_out_1[i][tname], ref_fcs[i][tname], atol=1e-9)
                            # Repeat items call -> cache hit (0 worker calls)!
                            items_out_2 = shim_inst.predict_artifact_batch(
                                dig,
                                items_req,
                                history_columns=cols,
                                future_columns=fcols,
                                spec=gh_spec,
                            )
                            self.assertEqual(len(worker_calls), 1)
                            for i in range(len(cal_origins)):
                                for tname in gh_spec["targets"]:
                                    np.testing.assert_allclose(items_out_2[i][tname], items_out_1[i][tname], atol=0.0)

                            # 5) Different mask_future_columns cleanly busts cache (mask_sig separation)!
                            items_masked = shim_inst.predict_artifact_batch(
                                dig,
                                hist_full,
                                origins=cal_origins,
                                future=fut_full,
                                history_columns=cols,
                                future_columns=fcols,
                                spec=gh_spec,
                                mask_future_columns=["heating_setpoint"],
                            )
                            self.assertEqual(len(worker_calls), 2)
                            self.assertEqual(len(items_masked), len(cal_origins))
            finally:
                broker.close()

    # ------------------------------------------------------------------
    # 5. sandbox_py fit() OOF batched prediction (predict_batch + loop fallback)
    #    AND automatic fit() position=None fit_prefix_oof stage_dense cache!
    # ------------------------------------------------------------------
    def test_05_sandbox_py_oof_batch_and_auto_fit_prefix_stage_dense(self) -> None:
        rng = np.random.default_rng(55)
        n_fit = 60
        n_stage = 10
        cols = ["y", "u_act"]
        fcols = ["u_act"]
        fit_vals = np.column_stack([
            np.linspace(10.0, 22.0, n_fit) + rng.normal(0.0, 0.2, size=n_fit),
            rng.normal(0.0, 1.0, size=n_fit),
        ])
        stg_vals = np.column_stack([
            np.linspace(22.5, 25.0, n_stage),
            rng.normal(0.0, 1.0, size=n_stage),
        ])
        fit_fut = rng.normal(0.0, 1.0, size=(n_fit, 2, 1))
        spec = {
            "task": "sb_oof_demo",
            "step": "1h",
            "targets": ["y"],
            "horizons": [1, 2],
            "season_steps": 1,
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "u_act", "role": "action"},
            ],
            "known_future_columns": ["u_act"],
            "known_future_specs": [{"name": "u_act", "role": "action"}],
            "bounds": {"y": [0.0, 100.0]},
        }
        cal_origins = [30, 35, 42, 48, 54]

        # Track-2 sandbox_py WITHOUT predict_batch (tests worker-side causal loop in ONE RPC!)
        model_def_loop = """
import numpy as np

def predict(weights_path, arrays, manifest, spec):
    hist = np.asarray(arrays["history_tail"], dtype=np.float64)
    fut = arrays.get("future")
    last_y = float(hist[-1, 0])
    mean_y = float(np.mean(hist[:, 0]))
    f0 = float(fut[0, 0]) if (fut is not None and fut.size >= 1) else 0.0
    f1 = float(fut[1, 0]) if (fut is not None and fut.size >= 2) else f0
    return {"y": [0.7 * last_y + 0.3 * mean_y + 0.5 * f0, 0.6 * last_y + 0.4 * mean_y + 0.8 * f1]}
"""
        # Track-2 sandbox_py WITH predict_batch
        model_def_batched = (
            model_def_loop
            + """
def predict_batch(weights_path, items, manifest, spec):
    return [predict(weights_path, it, manifest, spec) for it in items]
"""
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                for variant_name, md_src in (
                    ("loop_fallback", model_def_loop),
                    ("predict_batch", model_def_batched),
                ):
                    with self.subTest(sandbox_py_variant=variant_name):
                        art_sb = arts.save(
                            name=f"sb_oof_{variant_name}",
                            kind="sequence_forecaster",
                            trainer="custom:sb_oof.py",
                            weights={"scale": np.array([1.0], dtype=np.float64)},
                            weights_filename="weights.safetensors",
                            model_def=md_src,
                            inference_track="sandbox_py",
                            config={"targets": ["y"], "horizons": [1, 2]},
                            train_tasks=["sb_oof_demo"],
                            feature_schema={},
                        )
                        dig = art_sb["digest"]

                        # Reference single-origin outputs
                        refs = [
                            broker.predict_artifact(
                                dig,
                                fit_vals[: o + 1],
                                future=fit_fut[o],
                                spec=spec,
                                columns=cols,
                                future_columns=fcols,
                            )[0]
                            for o in cal_origins
                        ]

                        sd_calls: list[int] = []
                        ib_calls: list[int] = []
                        orig_sd = broker_mod._SandboxedInferenceWorker.predict_stage_dense
                        orig_ib = broker_mod._SandboxedInferenceWorker.predict_items_batch

                        def _spy_sd(
                            self_w: Any,
                            *a: Any,
                            _calls: list[int] = sd_calls,
                            _orig: Any = orig_sd,
                            **kw: Any,
                        ) -> Any:
                            _calls.append(1)
                            return _orig(self_w, *a, **kw)

                        def _spy_ib(
                            self_w: Any,
                            *a: Any,
                            _calls: list[int] = ib_calls,
                            _orig: Any = orig_ib,
                            **kw: Any,
                        ) -> Any:
                            _calls.append(1)
                            return _orig(self_w, *a, **kw)

                        with (
                            mock.patch.object(
                                broker_mod._SandboxedInferenceWorker,
                                "predict_stage_dense",
                                autospec=True,
                                side_effect=_spy_sd,
                            ),
                            mock.patch.object(
                                broker_mod._SandboxedInferenceWorker,
                                "predict_items_batch",
                                autospec=True,
                                side_effect=_spy_ib,
                            ),
                        ):
                            # 1) prefix_oof mode -> 1 sandbox worker RPC, exact parity, cache hit on repeat!
                            out_p1, hit_p1 = broker.predict_artifact_prefix_oof(
                                dig,
                                fit_vals,
                                cal_origins,
                                future=fit_fut,
                                spec=spec,
                                columns=cols,
                                future_columns=fcols,
                            )
                            self.assertFalse(hit_p1)
                            self.assertEqual(len(sd_calls), 1)
                            for i in range(len(cal_origins)):
                                np.testing.assert_allclose(out_p1[i]["y"], refs[i]["y"], atol=1e-12)

                            out_p2, hit_p2 = broker.predict_artifact_prefix_oof(
                                dig,
                                fit_vals,
                                cal_origins,
                                future=fit_fut,
                                spec=spec,
                                columns=cols,
                                future_columns=fcols,
                            )
                            self.assertTrue(hit_p2)
                            self.assertEqual(len(sd_calls), 1)
                            for i in range(len(cal_origins)):
                                np.testing.assert_array_equal(out_p2[i]["y"], out_p1[i]["y"])

                            # Zero future leakage for sandbox_py: mutate rows > origin[1] (35)!
                            fit_mut = fit_vals.copy()
                            fit_mut[cal_origins[1] + 1 :] = 123456.0
                            fut_mut = fit_fut.copy()
                            fut_mut[cal_origins[1] + 1 :] = 123456.0
                            out_mut, _ = broker.predict_artifact_prefix_oof(
                                dig, fit_mut, cal_origins, future=fut_mut, spec=spec, columns=cols, future_columns=fcols
                            )
                            np.testing.assert_array_equal(out_mut[0]["y"], out_p1[0]["y"])
                            np.testing.assert_array_equal(out_mut[1]["y"], out_p1[1]["y"])

                            # 2) items batch mode -> 1 sandbox worker RPC (NOT N sequential RPCs!) + cache hit!
                            batch_items = [
                                {"arrays": {"history_tail": fit_vals[: o + 1], "future": fit_fut[o]}}
                                for o in cal_origins
                            ]
                            out_b1, hit_b1 = broker.predict_artifact_batch(
                                dig, batch_items, spec=spec, history_columns=cols, future_columns=fcols
                            )
                            self.assertFalse(hit_b1)
                            self.assertEqual(len(ib_calls), 1)
                            for i in range(len(cal_origins)):
                                np.testing.assert_allclose(out_b1[i]["y"], refs[i]["y"], atol=1e-12)

                            out_b2, hit_b2 = broker.predict_artifact_batch(
                                dig, batch_items, spec=spec, history_columns=cols, future_columns=fcols
                            )
                            self.assertTrue(hit_b2)
                            self.assertEqual(len(ib_calls), 1)
                            for i in range(len(cal_origins)):
                                np.testing.assert_array_equal(out_b2[i]["y"], out_b1[i]["y"])

                        # 3) Automatic fit() position=None fit_prefix_oof stage_dense acceleration + O(1) shim cache!
                        ipc_dir = root / f"ipc_{variant_name}"
                        ipc_dir.mkdir(parents=True, exist_ok=True)
                        shim_judge = _load_installed_shim(
                            root / f"ws_{variant_name}", f"_test_v29_jshim_{variant_name}"
                        )
                        shim_judge._clear_stage_dense_cache()
                        rpc_count = 0

                        class _FitJudgeRpc:
                            def __init__(self, sess_id: str, ipc_path: Path) -> None:
                                self._sess_id = sess_id
                                self._ipc_path = ipc_path

                            def call(self, method: str, wire_payload: dict[str, Any]) -> dict[str, Any]:
                                nonlocal rpc_count
                                rpc_count += 1
                                return broker.handle_judge_call(
                                    method,
                                    wire_payload,
                                    session_id=self._sess_id,
                                    ipc_dir=self._ipc_path,
                                    stage="calibration_uq",
                                    columns=cols,
                                    fit_time=np.arange(n_fit, dtype=np.int64),
                                    fit_values=fit_vals,
                                    stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                                    stage_values=stg_vals,
                                    step="1h",
                                    spec=spec,
                                    position=None,  # Inside fit()!
                                    fit_future=fit_fut,
                                    future_columns=fcols,
                                )

                        with (
                            mock.patch.dict(
                                sys.modules,
                                {"_ecogym_judge_rpc": _FitJudgeRpc(f"fit_sess_{variant_name}", ipc_dir)},
                            ),
                            mock.patch.dict(
                                os.environ,
                                {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)},
                                clear=False,
                            ),
                        ):
                            fit_loop_outs = [
                                shim_judge.predict_artifact(
                                    dig,
                                    fit_vals[: o + 1],
                                    future=fit_fut[o],
                                    history_columns=cols,
                                    future_columns=fcols,
                                    spec=spec,
                                )
                                for o in cal_origins
                            ]
                            # 5 sequential predict_artifact() calls inside fit() MUST execute in ONLY 1 RPC!
                            self.assertEqual(rpc_count, 1)
                            stats = shim_judge._stage_dense_cache_stats()
                            self.assertEqual(stats["tables_loaded"], 1)
                            self.assertEqual(stats["hits"], len(cal_origins) - 1)
                            for i in range(len(cal_origins)):
                                np.testing.assert_allclose(fit_loop_outs[i]["y"], refs[i]["y"], atol=1e-12)

                            # Counterfactual perturbed future inside fit() cleanly misses O(1) cache & runs fresh RPC!
                            pert_out = shim_judge.predict_artifact(
                                dig,
                                fit_vals[: cal_origins[0] + 1],
                                future=fit_fut[cal_origins[0]] + 10.0,
                                history_columns=cols,
                                future_columns=fcols,
                                spec=spec,
                            )
                            self.assertEqual(rpc_count, 2)
                            self.assertGreater(abs(pert_out["y"][0] - refs[0]["y"][0]), 1.0)
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
