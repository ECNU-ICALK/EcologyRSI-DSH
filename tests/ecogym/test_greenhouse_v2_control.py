"""Comprehensive verification suite for the Greenhouse v2 Control World Model.

Covers:
1. Zero-regression v1 parity (Frame digest/cache format, TaskSpec identity, layer integrity).
2. 3D ``Frame.vintages`` build/select/immutability/digest/``ecogym.frame/2`` cache round-trip.
3. Strict zero-leakage ``Origins.future_known``, ``Origins.audit``, ``Stream``, and ``export_visible``.
4. Greenhouse v2 5-minute pre-aggregation cleaning on synthetic 2018 & 2019 CSV fixtures.
5. Wageningen NWP generator physical bounds, DST geometry, monotonicity, and 6h synoptic coherence.
6. Conditioned expert solver (``greenhouse.control_profile@1``), Routine/Override strata,
   Stale-Future stress test, Counterfactual Monotonicity Probe (pass + adversarial wrong-sign),
   Thermodynamic/RH/AH psychrometrics diagnostic, sparse-action survival, and streaming judge/backtest.
7. TSFM ``worker_main`` / ``broker`` / ``client_shim`` future-covariate key alignment & fit-only filtering.
8. Real cached AGC development-split smoke check (strictly dev splits, never sealed; skips if absent).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ecogym.data import catalog as catalog_mod
from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame, _frame_digest
from ecogym.data.spec import ColumnSpec, DatasetSpec
from ecogym.domains import load_domains
from ecogym.domains.greenhouse.loader import (
    GAS_CONST_WATER,
    KWH_TO_MJ,
    absolute_humidity_from_t_rh,
    air_density_kg_m3,
    dew_point_from_t_rh,
    load_greenhouse_tables,
    reconstruct_ah_from_t_vpd,
    reconstruct_rh_from_t_vpd,
    upgrade_v1_frame_to_v2,
    vpd_from_t_rh,
)
from ecogym.domains.greenhouse.nwp import (
    clear_sky_radiation_wageningen,
    generate_nwp_vintages,
)
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import (
    Limits,
    Run,
    calibration_fit_prefix_data,
    future_columns,
    judge_program,
    predictor_spec,
    score,
    stage_stream,
    visible_columns,
)
from ecogym.episodes.models import (
    ArtifactStore,
    ModelBroker,
    ModelCache,
    generate_client_shim_source,
    worker_main,
)
from ecogym.episodes.workspace import export_visible
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.probes import (
    evaluate_diagnostics,
    run_counterfactual_probe,
)
from ecogym.evolution.evolver import forbidden_terms
from ecogym.protocol.partitions import four_stage
from ecogym.protocol.views import LeakageError, open_stage
from ecogym.solvers.base import SolverSpec
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec, check_task, task_spec
from ecogym.task.suite import check_suite, signed_rank_reachable, suite_spec

from .helpers import synthetic_bench, synthetic_frame

load_domains()

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None

_CACHE_ROOT = Path.home() / ".cache" / "ecogym"
_EPOCH = datetime(1899, 12, 30)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")


def _load_shim_module(env_overrides: dict[str, str]):
    ns: dict[str, object] = {}
    src = generate_client_shim_source()
    with mock.patch.dict(os.environ, env_overrides, clear=False):
        exec(compile(src, "ecogym_models.py", "exec"), ns)
    return SimpleNamespace(**ns)


def _synthetic_control_frame(
    days: int = 45,
    *,
    seed: int = 11,
    sparse_vent_in_fit: bool = True,
) -> tuple[Frame, TaskSpec]:
    """Build a realistic multi-episode synthetic greenhouse v2 Frame + TaskSpec.

    Includes diurnal solar/weather forcing, atomic setpoints with realistic schedule overrides
    (driving ``override_flag``), 3D synoptic NWP vintages, psychrometrics, an ``outcome`` column,
    and optionally a regime-shifting ``ventilation_setpoint`` (92% missing in first 60% of episode,
    0% missing + +11.6 degC level jump in the tail — replicating AGC 2019 ``Automatoes``).
    """

    rng = np.random.default_rng(seed)
    n = days * 24
    # Start in April 2020 (hourly steps since 1899-12-30)
    t_start = int((datetime(2020, 4, 1) - _EPOCH).total_seconds() // 3600)
    steps = np.arange(t_start, t_start + n, dtype=np.int64)
    iclear = clear_sky_radiation_wageningen(steps)

    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    vintages_by_ep: dict[str, dict[str, np.ndarray]] = {}

    for ep_name, shift in (("TeamA", 0.0), ("TeamB", 0.7)):
        hour = steps % 24
        phase = 2.0 * np.pi * hour / 24.0
        # Outside weather
        cloud = np.clip(0.60 + 0.25 * np.sin(2.0 * np.pi * np.arange(n) / 140.0) + rng.normal(0, 0.08, n), 0.12, 0.95)
        iglob = np.where(iclear > 1e-3, iclear * cloud, 0.0)
        tout = 12.0 + 4.5 * np.sin(phase - 1.6) + 2.0 * np.sin(2.0 * np.pi * np.arange(n) / 240.0)
        tout = tout + rng.normal(0, 0.4, n)
        rhout = np.clip(76.0 - 15.0 * np.sin(phase - 1.6) + rng.normal(0, 3.0, n), 25.0, 99.0)
        wind = np.clip(2.8 + 1.0 * np.sin(2.0 * np.pi * np.arange(n) / 96.0) + rng.normal(0, 0.4, n), 0.2, 15.0)

        # Routine diurnal setpoints + multi-day schedule overrides (so override_flag has both 0 and 1!)
        heat_base = 17.5 + 3.0 * ((hour >= 7) & (hour <= 19)).astype(float) + shift
        vent_base = heat_base + 3.0
        co2_base = np.where((hour >= 7) & (hour <= 18), 720.0, 400.0)
        hd_base = np.full(n, 4.5, dtype=np.float64)

        # Inject deterministic block overrides every 4th day (12h-24h windows)
        heat_ov = np.zeros(n, dtype=np.float64)
        co2_ov = np.zeros(n, dtype=np.float64)
        for day_i in range(2, days):
            if day_i % 4 == 0:
                s0 = day_i * 24 + 6
                s1 = min(n, s0 + 14)
                sign = 1.0 if (day_i // 4) % 2 == 0 else -1.0
                heat_ov[s0:s1] = 2.5 * sign
                co2_ov[s0:s1] = 220.0 * sign

        heat_sp = np.clip(heat_base + heat_ov, 10.0, 32.0)
        vent_sp = np.clip(vent_base + 0.5 * heat_ov, 12.0, 38.0)
        co2_sp = np.clip(co2_base + co2_ov, 400.0, 1500.0)
        hd_sp = np.clip(hd_base + 0.2 * heat_ov, 1.0, 12.0)

        # Physical indoor climate driven causally by setpoints + weather
        tair = np.empty(n, dtype=np.float64)
        rh = np.empty(n, dtype=np.float64)
        co2 = np.empty(n, dtype=np.float64)
        tair[0] = heat_sp[0] + 0.5
        rh[0] = 72.0
        co2[0] = co2_sp[0]
        for i in range(1, n):
            t_eq = 0.65 * heat_sp[i] + 0.15 * vent_sp[i] + 0.18 * tout[i] + 0.0045 * iglob[i] + 0.8
            tair[i] = 0.45 * tair[i - 1] + 0.55 * t_eq + float(rng.normal(0, 0.18))
            rh_eq = np.clip(
                84.0 - 2.4 * (tair[i] - 18.0) - 0.012 * iglob[i] + 0.20 * (rhout[i] - 70.0) - 0.8 * hd_sp[i],
                30.0,
                96.0,
            )
            rh[i] = np.clip(0.50 * rh[i - 1] + 0.50 * rh_eq + float(rng.normal(0, 1.0)), 25.0, 98.0)
            co2_eq = np.clip(
                0.78 * co2_sp[i] + 0.22 * 410.0 - 0.12 * iglob[i],
                360.0,
                2200.0,
            )
            co2[i] = np.clip(0.45 * co2[i - 1] + 0.55 * co2_eq + float(rng.normal(0, 12.0)), 320.0, 2500.0)

        vpd = vpd_from_t_rh(tair, rh)
        ah = absolute_humidity_from_t_rh(tair, rh)
        td = dew_point_from_t_rh(tair, rh)

        vent_sp_obs = vent_sp.copy()
        if sparse_vent_in_fit:
            # Replicate Automatoes: 92% missing in first 60% (fit), 0% missing + +11.6 degC jump in later stages!
            fit_cut = int(0.60 * n)
            miss_mask = np.ones(fit_cut, dtype=bool)
            miss_mask[::13] = False  # ~7.7% present in fit (< 20% min_coverage!)
            vent_sp_obs[:fit_cut][miss_mask] = np.nan
            vent_sp_obs[fit_cut:] = np.clip(vent_sp[fit_cut:] + 11.6, 12.0, 44.0)

        # Target-time override_flag: |Δ24 heat| >= 1.0 OR |Δ24 vent| >= 1.0 OR |Δ24 co2| >= 100
        override = np.zeros(n, dtype=np.float64)
        for col_arr, thr in ((heat_sp, 1.0), (vent_sp_obs, 1.0), (co2_sp, 100.0)):
            diff = np.abs(col_arr[24:] - col_arr[:-24])
            hit = np.isfinite(diff) & (diff >= thr)
            override[24:] = np.where(hit, 1.0, override[24:])

        cols_ep = {
            "air_temperature": tair,
            "relative_humidity": rh,
            "vpd_kpa": vpd,
            "absolute_humidity": ah,
            "dew_point": td,
            "co2_concentration": co2,
            "heating_setpoint": heat_sp,
            "ventilation_setpoint": vent_sp_obs,
            "humidity_deficit_setpoint": hd_sp,
            "co2_setpoint_effective": co2_sp,
            "ventilation_leeward": np.clip(2.0 * np.maximum(0.0, tair - vent_base), 0.0, 100.0),
            "ventilation_windward": np.clip(1.0 * np.maximum(0.0, tair - vent_base), 0.0, 100.0),
            "supplemental_light": np.where((hour >= 6) & (hour <= 20) & (iglob < 200.0), 50.0, 0.0),
            "outside_temperature": tout,
            "outside_relative_humidity": rhout,
            "outside_radiation": iglob,
            "outside_wind_speed": wind,
            "electricity_peak_use": np.full(n, 1.5, dtype=np.float64),
            "override_flag": override,
        }
        vint_ep = generate_nwp_vintages("syn_gh_v2", steps, cols_ep, max_horizon=24)
        episodes.append((ep_name, steps, cols_ep))
        vintages_by_ep[ep_name] = vint_ep

    specs_1d = {
        "air_temperature": ColumnSpec("air_temperature", "state", "degC", valid_min=-10.0, valid_max=60.0),
        "relative_humidity": ColumnSpec("relative_humidity", "state", "percent", valid_min=0.0, valid_max=100.0),
        "vpd_kpa": ColumnSpec("vpd_kpa", "state", "kPa", valid_min=0.0, valid_max=6.0),
        "absolute_humidity": ColumnSpec("absolute_humidity", "state", "g_m3", valid_min=0.0, valid_max=80.0),
        "dew_point": ColumnSpec("dew_point", "state", "degC", valid_min=-40.0, valid_max=60.0),
        "co2_concentration": ColumnSpec("co2_concentration", "state", "ppm", valid_min=0.0, valid_max=5000.0),
        "heating_setpoint": ColumnSpec("heating_setpoint", "action", "degC", valid_min=5.0, valid_max=40.0),
        "ventilation_setpoint": ColumnSpec("ventilation_setpoint", "action", "degC", valid_min=5.0, valid_max=45.0),
        "humidity_deficit_setpoint": ColumnSpec(
            "humidity_deficit_setpoint", "action", "g_m3", valid_min=0.0, valid_max=30.0
        ),
        "co2_setpoint_effective": ColumnSpec(
            "co2_setpoint_effective", "action", "ppm", valid_min=400.0, valid_max=5000.0
        ),
        "ventilation_leeward": ColumnSpec("ventilation_leeward", "actuator", "percent", valid_min=0.0, valid_max=100.0),
        "ventilation_windward": ColumnSpec(
            "ventilation_windward", "actuator", "percent", valid_min=0.0, valid_max=100.0
        ),
        "supplemental_light": ColumnSpec("supplemental_light", "actuator", "percent", valid_min=0.0, valid_max=100.0),
        "outside_temperature": ColumnSpec("outside_temperature", "outside_weather", "degC"),
        "outside_relative_humidity": ColumnSpec(
            "outside_relative_humidity", "outside_weather", "percent", valid_min=0.0, valid_max=100.0
        ),
        "outside_radiation": ColumnSpec(
            "outside_radiation", "outside_weather", "W_m2", valid_min=0.0, valid_max=1500.0
        ),
        "outside_wind_speed": ColumnSpec("outside_wind_speed", "outside_weather", "m_s", valid_min=0.0, valid_max=60.0),
        "electricity_peak_use": ColumnSpec("electricity_peak_use", "outcome", "kWh_m2_day"),
        "override_flag": ColumnSpec("override_flag", "audit", "flag", valid_min=0.0, valid_max=1.0),
    }
    vspecs = {
        "nwp_outside_temperature": ColumnSpec("nwp_outside_temperature", "weather_forecast", "degC", max_horizon=24),
        "nwp_outside_relative_humidity": ColumnSpec(
            "nwp_outside_relative_humidity",
            "weather_forecast",
            "percent",
            valid_min=0.0,
            valid_max=100.0,
            max_horizon=24,
        ),
        "nwp_outside_radiation": ColumnSpec(
            "nwp_outside_radiation", "weather_forecast", "W_m2", valid_min=0.0, valid_max=1500.0, max_horizon=24
        ),
        "nwp_outside_wind_speed": ColumnSpec(
            "nwp_outside_wind_speed", "weather_forecast", "m_s", valid_min=0.0, valid_max=60.0, max_horizon=24
        ),
    }
    frame = Frame.build("syn_gh_v2", "1h", episodes, specs_1d, vintages=vintages_by_ep, vintage_specs=vspecs)
    card = task_spec("greenhouse.agc2018.cucumber.control_climate@1")
    task = TaskSpec(
        id="syn.greenhouse.control@1",
        title="Synthetic Greenhouse v2 Control",
        dataset="syn_gh_v2",
        episodes=("TeamA",),
        targets=(
            Target("air_temperature", 1.0 / 3.0, -10.0, 60.0),
            Target("vpd_kpa", 1.0 / 3.0, 0.0, 6.0),
            Target("co2_concentration", 1.0 / 3.0, 0.0, 5000.0),
        ),
        horizons=(1, 6, 24),
        history_steps=48,
        history_scope="partition",
        exogenous_roles=("state", "action", "actuator", "outside_weather"),
        fill_age={"state": 6, "action": 6, "actuator": 6, "outside_weather": 6},
        min_coverage=0.2,
        block_steps=24,
        season_steps=24,
        periods=(24,),
        baselines=("persistence", "seasonal"),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(min_fit_origins=20, min_fit_blocks=4, min_uq_rows=10, min_uq_blocks=2),
        gates=GateSpec(resamples=200),
        presets=dict(card.presets),
        known_future_roles=("action", "weather_forecast"),
        future_pairings=dict(card.future_pairings),
        strata_column="override_flag",
        diagnostics=dict(card.diagnostics),
        probes=tuple(card.probes),
    )
    return frame, task


class V1ParityAndLayerIntegrityTests(unittest.TestCase):
    def test_v1_frame_digest_and_cache_format_unchanged_when_vintages_empty(self) -> None:
        frame = synthetic_frame(days=4, seed=3)
        self.assertEqual(frame.vintages, {})
        self.assertEqual(frame.vintage_specs, {})
        # Independent recomputation of exact ecogym.frame/1 digest
        sha = hashlib.sha256()
        header = {
            "schema": "ecogym.frame/1",
            "dataset_id": frame.dataset_id,
            "step": frame.step,
            "episodes": list(frame.episode_ids),
            "columns": {name: [frame.specs[name].role, frame.specs[name].unit] for name in sorted(frame.columns)},
        }
        from ecogym.data.frame import _canonical_float_bytes
        from ecogym.kernel.canonical import canonical_json

        sha.update(canonical_json(header).encode("utf-8"))
        sha.update(frame.time.astype("<i8").tobytes())
        sha.update(frame.episode.astype("<i4").tobytes())
        sha.update(frame.present.astype("u1").tobytes())
        for name in sorted(frame.columns):
            sha.update(name.encode("utf-8"))
            sha.update(_canonical_float_bytes(frame.columns[name]))
        self.assertEqual(frame.digest, sha.hexdigest())

        # Empty-vintages cache file keeps exact 7 v1 keys (no format / vintage_names)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v1.npz"
            catalog_mod._save(frame, path)
            with np.load(path, allow_pickle=False) as stored:
                self.assertEqual(
                    set(stored.files),
                    {"time", "episode", "present", "episode_ids", "names", "values", "digest"},
                )

    def test_v1_task_spec_identity_and_predictor_spec_unchanged(self) -> None:
        v1_cards = (
            task_spec("greenhouse.agc2018.cucumber.climate@1"),
            task_spec("greenhouse.agc2019.tomato.climate@1"),
        )
        for card in v1_cards:
            ident = card.identity()
            self.assertEqual(ident["schema"], "ecogym.task/1")
            for v2_key in ("known_future_roles", "future_pairings", "strata_column", "diagnostics", "probes"):
                self.assertNotIn(v2_key, ident)
            self.assertEqual(card.known_future_roles, ())
            self.assertEqual(card.future_pairings, {})
            self.assertEqual(card.strata_column, "")

        # v1 synthetic bench predictor_spec omits known_future_* keys
        bench = synthetic_bench()
        pspec = predictor_spec(bench)
        self.assertNotIn("known_future_columns", pspec)
        self.assertNotIn("known_future_specs", pspec)
        self.assertNotIn("future_pairings", pspec)

    def test_v2_greenhouse_cards_and_suite_register_and_validate(self) -> None:
        for ds_id in ("agc_cucumber_2018_v2", "agc_tomato_2019_v2"):
            ds = dataset_spec(ds_id)
            self.assertEqual(ds.loader, "greenhouse_tables")
            self.assertEqual(
                {c.name for c in ds.vintage_columns},
                {
                    "nwp_outside_temperature",
                    "nwp_outside_relative_humidity",
                    "nwp_outside_radiation",
                    "nwp_outside_wind_speed",
                },
            )
            # Atomic 4-column action role only (#9 Fix 1A)
            action_cols = {c.name for c in ds.columns if c.role == "action"}
            self.assertEqual(
                action_cols,
                {"heating_setpoint", "ventilation_setpoint", "humidity_deficit_setpoint", "co2_setpoint_effective"},
            )
            # Audit override_flag isolated
            self.assertEqual(ds.column("override_flag").role, "audit")

        for tid in (
            "greenhouse.agc2018.cucumber.control_climate@1",
            "greenhouse.agc2019.tomato.control_climate@1",
        ):
            card = task_spec(tid)
            check_task(card, dataset_spec(card.dataset))
            self.assertEqual(card.target_names, ("air_temperature", "vpd_kpa", "co2_concentration"))
            self.assertEqual(card.horizons, (1, 6, 24))
            self.assertEqual(card.known_future_roles, ("action", "weather_forecast"))
            self.assertEqual(card.strata_column, "override_flag")
            self.assertIn("expert", card.presets)
            self.assertIn("past_only_expert", card.presets)
            self.assertGreaterEqual(len(card.probes), 5)

        suite = suite_spec("greenhouse.control.climate@1")
        check_suite(suite)
        self.assertEqual(len(suite.train), 8)
        self.assertEqual(len(suite.holdout), 2)
        self.assertEqual(suite.gates.test, "signed_rank")
        self.assertTrue(signed_rank_reachable(len(suite.train), suite.gates.confidence, candidates=2))

        # Forbidden terms do not collide with v2 domain column names
        tasks = suite.tasks("train")
        forb = {term.lower() for term in forbidden_terms(tasks)}
        for task in tasks:
            ds = dataset_spec(task.dataset)
            for col in ds.columns:
                self.assertNotIn(col.name.lower(), forb, f"column {col.name} collided with forbidden_terms")

    def test_layer_rules_and_zero_domain_terms_in_framework(self) -> None:
        from .test_layers import LayerTests

        layer_suite = LayerTests()
        layer_suite.test_no_upward_imports()
        layer_suite.test_framework_code_names_no_domain()


class FrameVintagesAndCacheTests(unittest.TestCase):
    def _build_v2_frame(self, *, offset: float = 0.0, gap_at: int | None = 10) -> tuple[Frame, DatasetSpec]:
        rng = np.random.default_rng(42)
        episodes = []
        vintages = {}
        for name, shift in (("A", 0.0), ("B", 2.0)):
            hours = np.arange(1_000_000, 1_000_000 + 72, dtype=np.int64)
            y = 20.0 + shift + rng.normal(0, 0.5, hours.size)
            x = 15.0 + rng.normal(0, 1.0, hours.size)
            v = np.arange(hours.size * 6, dtype=np.float64).reshape(hours.size, 6) * 0.1 + shift + offset
            if gap_at is not None:
                keep = np.ones(hours.size, dtype=bool)
                keep[gap_at : gap_at + 3] = False
                hours, y, x, v = hours[keep], y[keep], x[keep], v[keep]
            episodes.append((name, hours, {"y": y, "x": x}))
            vintages[name] = {"vx": v}

        specs = {
            "y": ColumnSpec("y", "state", "u"),
            "x": ColumnSpec("x", "outside_weather", "u"),
        }
        vspecs = {"vx": ColumnSpec("vx", "weather_forecast", "u", max_horizon=6)}
        frame = Frame.build("syn_vint", "1h", episodes, specs, vintages=vintages, vintage_specs=vspecs)
        ds = DatasetSpec(
            id="syn_vint",
            title="syn_vint",
            source="",
            path="syn_vint",
            loader="csv_tables",
            step="1h",
            episodes="*.csv",
            external_episodes=(),
            columns=(specs["y"], specs["x"], vspecs["vx"]),
            tables=(),
            derived=(),
            digest="syn-vint-spec",
        )
        return frame, ds

    def test_vintages_readonly_gaps_select_digest_and_cache_roundtrip(self) -> None:
        frame, ds = self._build_v2_frame(offset=0.0, gap_at=10)
        v_arr = frame.vintages["vx"]
        self.assertEqual(v_arr.shape, (len(frame), 6))
        self.assertEqual(v_arr.dtype, np.float64)
        self.assertFalse(v_arr.flags.writeable)
        with self.assertRaises(ValueError):
            v_arr[0, 0] = 999.0

        # Gap rows are strictly NaN in vintages
        rows_a = frame.episode_rows("A")
        self.assertTrue(np.all(np.isnan(v_arr[rows_a][~frame.present[rows_a]])))
        self.assertTrue(np.all(np.isfinite(v_arr[rows_a][frame.present[rows_a]])))

        # Frame.select preserves vintages and vintage_specs
        sub = frame.select(["B"])
        self.assertEqual(sub.episode_ids, ("B",))
        self.assertIn("vx", sub.vintages)
        self.assertIn("vx", sub.vintage_specs)
        np.testing.assert_array_equal(sub.vintages["vx"], frame.vintages["vx"][frame.episode_rows("B")])

        # Digest sensitivity to vintage changes & distinction from empty-vintage v1 digest
        frame_perturbed, _ = self._build_v2_frame(offset=1e-4, gap_at=10)
        self.assertNotEqual(frame.digest, frame_perturbed.digest)
        v1_digest = _frame_digest(
            frame.dataset_id,
            frame.step,
            frame.episode_ids,
            frame.time,
            frame.episode,
            frame.present,
            frame.columns,
            frame.specs,
        )
        self.assertNotEqual(frame.digest, v1_digest)

        # ecogym.frame/2 cache save & load round-trip
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.npz"
            catalog_mod._save(frame, path)
            with np.load(path, allow_pickle=False) as stored:
                self.assertEqual(str(stored["format"]), "ecogym.frame/2")
                self.assertEqual([str(s) for s in stored["vintage_names"]], ["vx"])
                self.assertIn("vintage_0", stored.files)
            loaded = catalog_mod._load(path, ds)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.digest, frame.digest)
            self.assertFalse(loaded.vintages["vx"].flags.writeable)
            np.testing.assert_array_equal(loaded.vintages["vx"], frame.vintages["vx"])

            # Tampering vintage array invalidates cache load
            with np.load(path, allow_pickle=False) as stored:
                tampered = {k: stored[k].copy() for k in stored.files}
            tampered["vintage_0"][0, 0] += 1.0
            tampered_path = Path(tmp) / "v2_tampered.npz"
            np.savez_compressed(tampered_path, **tampered)
            self.assertIsNone(catalog_mod._load(tampered_path, ds))

    def test_overlap_between_columns_and_vintages_rejected(self) -> None:
        hours = np.arange(100, 110, dtype=np.int64)
        specs = {"x": ColumnSpec("x", "action", "u", max_horizon=3)}
        with self.assertRaises(ValueError):
            Frame.build(
                "dup",
                "1h",
                [("A", hours, {"x": np.ones(10)})],
                specs,
                vintages={"A": {"x": np.ones((10, 3))}},
                vintage_specs=specs,
            )


class ZeroLeakageFutureKnownAndStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame, self.task = _synthetic_control_frame(days=36, seed=7, sparse_vent_in_fit=False)
        self.bench = Bench(self.task, self.frame, optimization=list(self.frame.episode_ids))

    def test_future_known_role_target_horizon_audit_and_stage_boundary_guards(self) -> None:
        for scope in ("partition", "causal"):
            task_s = replace(self.task, history_scope=scope)
            parts = four_stage(self.frame, task_s, list(self.frame.episode_ids))
            sel = open_stage(self.frame, parts, task_s, "model_selection")
            forecast_origins = sel.without_labels()

            # Reject h < 1, targets, non-known_future_roles, audit/strata_column, outcome
            with self.assertRaises(LeakageError):
                forecast_origins.future_known("heating_setpoint", 0)
            with self.assertRaises(LeakageError):
                forecast_origins.future_known("heating_setpoint", -2)
            with self.assertRaises(LeakageError):
                forecast_origins.future_known("air_temperature", 1)
            with self.assertRaises(LeakageError):
                forecast_origins.future_known("outside_temperature", 1)
            with self.assertRaises(LeakageError):
                forecast_origins.future_known("ventilation_leeward", 1)
            with self.assertRaises(LeakageError):
                forecast_origins.future_known("override_flag", 1)
            with self.assertRaises(LeakageError):
                forecast_origins.future_known("electricity_peak_use", 1)

            # Audit / strata_column hidden from columns, past, past_filled; readable ONLY via audit() on labeled
            self.assertNotIn("override_flag", forecast_origins.columns)
            with self.assertRaises(LeakageError):
                forecast_origins.past("override_flag", 0)
            with self.assertRaises(LeakageError):
                forecast_origins.past_filled("override_flag", 0, 6)
            with self.assertRaises(LeakageError):
                forecast_origins.audit("override_flag", 0)
            labeled_audit_h6 = sel.audit("override_flag", h=6)
            self.assertEqual(labeled_audit_h6.shape, (sel.size,))

            # CRITICAL BOUNDARY MASK: t + h >= stage_end MUST be NaN for BOTH 1D actions AND 3D vintages!
            ep = self.task.episodes[0]
            _st_start, st_end = parts.intervals["model_selection"][ep]
            sel_ep = forecast_origins.take(forecast_origins.episode == self.frame.episode_code(ep))
            for col in ("heating_setpoint", "nwp_outside_temperature"):
                for h in (1, 6, 24):
                    vals = sel_ep.future_known(col, h)
                    past_end = (sel_ep.time + h) >= st_end
                    inside = (sel_ep.time + h) < st_end
                    self.assertTrue(np.any(past_end), f"expected tail origins for h={h}")
                    self.assertTrue(np.all(np.isnan(vals[past_end])), f"{scope} leaked {col}@{h} past stage_end!")
                    self.assertTrue(np.all(np.isfinite(vals[inside])), f"{scope} missing valid {col}@{h}")

            # Overrides and stale_future preserve immutability, stage_end mask, and survive take()/without_labels()
            frame_copy = self.frame.columns["heating_setpoint"].copy()
            forced = sel_ep.with_future_override(lambda c, h, base: np.full_like(base, 99.0))
            forced_sub = forced.take(np.arange(forced.size)).without_labels()
            for h in (1, 24):
                vals = forced_sub.future_known("heating_setpoint", h)
                past_end = (forced_sub.time + h) >= st_end
                self.assertTrue(np.all(np.isnan(vals[past_end])), "override bypassed stage_end NaN mask!")
            np.testing.assert_array_equal(self.frame.columns["heating_setpoint"], frame_copy)

            stale = sel_ep.with_stale_future(24, roles=("action",))
            stale_sub = stale.take(np.arange(stale.size)).without_labels()
            # At h=6, stale action equals past(col, 24-6=18) inside stage; NWP stays untouched;
            # at h=25 (> period), stale action wraps modulo 24 -> past(col, 23) inside stage.
            h6_stale = stale_sub.future_known("heating_setpoint", 6)
            h6_expected = stale_sub.past("heating_setpoint", 18)
            valid6 = (stale_sub.time + 6) < st_end
            np.testing.assert_array_equal(h6_stale[valid6], h6_expected[valid6])
            self.assertTrue(np.all(np.isnan(h6_stale[~valid6])))
            np.testing.assert_array_equal(
                stale_sub.future_known("nwp_outside_temperature", 6),
                sel_ep.future_known("nwp_outside_temperature", 6),
            )
            h25_stale = stale_sub.future_known("heating_setpoint", 25)
            h25_expected = stale_sub.past("heating_setpoint", 23)
            valid25 = (stale_sub.time + 25) < st_end
            np.testing.assert_array_equal(h25_stale[valid25], h25_expected[valid25])
            self.assertTrue(np.all(np.isnan(h25_stale[~valid25])))

    def test_stream_and_export_visible_zero_leakage_and_column_filtering(self) -> None:
        vcols = visible_columns(self.bench)
        self.assertNotIn("override_flag", vcols)
        self.assertNotIn("electricity_peak_use", vcols)
        fcols = future_columns(self.bench)
        self.assertIn("heating_setpoint", fcols)
        self.assertIn("nwp_outside_temperature", fcols)
        self.assertNotIn("air_temperature", fcols)
        self.assertNotIn("override_flag", fcols)
        self.assertNotIn("electricity_peak_use", fcols)
        self.assertNotIn("ventilation_leeward", fcols)

        # Stream fit_future and stage_future strict boundary masking
        stream, _data = stage_stream(self.bench, "model_selection")
        self.assertEqual(stream.future_columns, fcols)
        assert stream.fit_future is not None and stream.stage_future is not None
        st_start, st_end = self.bench.partitions.intervals["model_selection"][self.task.episodes[0]]
        for h in range(1, self.task.max_horizon + 1):
            fit_over = (stream.fit_time + h) >= st_start
            self.assertTrue(np.all(np.isnan(stream.fit_future[fit_over, h - 1, :])), f"fit_future leaked at h={h}")
            st_over = (stream.time + h) >= st_end
            self.assertTrue(np.all(np.isnan(stream.stage_future[st_over, h - 1, :])), f"stage_future leaked at h={h}")

        # calibration_fit_prefix_data also masks fit_future strictly within prefix
        prefix = calibration_fit_prefix_data(self.bench)
        if prefix["rows"] > 0 and "fit_future" in prefix:
            p_end = int(prefix["time"][-1]) + 1
            for h in range(1, self.task.max_horizon + 1):
                over = (prefix["time"] + h) >= p_end
                self.assertTrue(np.all(np.isnan(prefix["fit_future"][over, h - 1, :])))

        # export_visible writes data/future_known.npz strictly masked at visible_end_step (never peeks into ms!)
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            info = export_visible(self.bench, data_dir)
            self.assertNotIn("override_flag", info["columns"])
            self.assertNotIn("electricity_peak_use", info["columns"])
            npz_path = data_dir / "future_known.npz"
            self.assertTrue(npz_path.is_file())
            vis_end = int(info["boundaries"]["visible_end_step"])
            with np.load(npz_path, allow_pickle=False) as loaded:
                step_time = loaded["step_time"]
                vals = loaded["values"]
                horizons = loaded["horizons"]
                self.assertEqual(vals.shape, (step_time.size, self.task.max_horizon, len(fcols)))
                for hi, h in enumerate(horizons.tolist()):
                    over = (step_time + int(h)) >= vis_end
                    self.assertTrue(np.any(over))
                    self.assertTrue(np.all(np.isnan(vals[over, hi, :])), f"future_known.npz leaked at h={h}")

            # history.csv and spec.json never leak audit/outcome
            header = (data_dir / "history.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertNotIn("override_flag", header)
            self.assertNotIn("electricity_peak_use", header)
            spec_json = json.loads((data_dir / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec_json["known_future_columns"], list(fcols))
            self.assertEqual(spec_json["future_pairings"], dict(self.task.future_pairings))


class GreenhouseV2PreAggregationCleaningTests(unittest.TestCase):
    def test_2018_five_minute_cleaning_units_psychrometrics_and_roles(self) -> None:
        spec = dataset_spec("agc_cucumber_2018_v2")
        day = 43320  # 2018-08-08 serial day
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "agc2018"
            ep = root / "TeamX"

            # Build 48 hours of 5-minute rows (576 rows)
            climate_rows = ["GHtime,Tair,RHair,CO2air,HumDef,AssimLight,PipeLow,VentLee,Ventwind"]
            vip_rows = ["time,CO2_Vip,HeatTemp_Vip,HumDef_Vip,VentLeew_Vip,VentWind_Vip,WaterSupInt_Vip"]
            meteo_rows = ["time,Tout,Rhout,Iglob,Windsp"]

            for h in range(48):
                for m_idx in range(12):
                    serial = day + (h * 60 + m_idx * 5) / 1440.0
                    tair = 20.0
                    rh = 70.0
                    # Hour 0: 6 steps PipeLow=0 (off-sentinel) + 6 steps PipeLow=40 -> duty=0.5, excess=10, eff=30
                    pipe = 0.0 if (h == 0 and m_idx < 6) else (40.0 if h == 0 else 25.0)
                    # Hour 0: 6 steps CO2=0 (or 300 in hour 1) off-sentinel + 6 steps CO2=800
                    if h == 0:
                        co2_sp = 0.0 if m_idx < 6 else 800.0
                    elif h == 1:
                        co2_sp = 300.0 if m_idx < 6 else 800.0
                    elif h == 26:
                        # Trigger physical override (>= 100 ppm vs hour 2)
                        co2_sp = 950.0
                    else:
                        co2_sp = 600.0
                    # Inject invalid heating_setpoint=0 on one 5-min step in hour 2 (must be dropped before mean!)
                    heat_sp = 0.0 if (h == 2 and m_idx == 0) else (22.0 if h == 26 else 20.0)
                    vent1 = 24.0 if h != 2 else (99.0 if m_idx == 0 else 24.0)
                    vent2 = 26.0
                    hd_g_kg = 5.0

                    climate_rows.append(f"{serial:.10f},{tair},{rh},650.0,5.2,0.0,{pipe},10.0,5.0")
                    vip_rows.append(f"{serial:.10f},{co2_sp},{heat_sp},{hd_g_kg},{vent1},{vent2},30.0")
                    iglob = 400.0 if 8 <= (h % 24) <= 16 else 0.0
                    meteo_rows.append(f"{serial:.10f},18.0,65.0,{iglob},3.0")

            _write(ep / "Greenhouse_climate.csv", "\n".join(climate_rows))
            _write(ep / "vip.csv", "\n".join(vip_rows))
            _write(root / "meteo.csv", "\n".join(meteo_rows))
            # 2018 typo aliases: Heating_Eenrgy (kWh -> MJ * 3.6), Electricity_Lamps
            _write(
                ep / "ResourceCalculations.csv",
                f"time,net_water,CO2_dosage,Heating_Eenrgy,Electricity_Lamps,Labour\n{day},2.0,0.5,10.0,4.0,1.0\n",
            )
            # CropManagement.csv weekly iso_week (check crop_state isolation)
            week_num = (_EPOCH + timedelta(days=day)).isocalendar().week
            _write(
                ep / "CropManagement.csv",
                f"weeks,FruitGrw,LeafFormRate,N_leaves,Pruning,Stem_elong\n{week_num},14.0,3.2,25.0,10.0,45.0\n",
            )

            frame = load_greenhouse_tables(spec, root)

        rows = frame.episode_rows("TeamX")
        # 1. CO2 off-sentinels (0 and 300 ppm) cleaned at 5-min level BEFORE averaging
        self.assertAlmostEqual(float(frame.columns["co2_dosing_duty_cycle"][rows][0]), 0.5, places=9)
        self.assertAlmostEqual(float(frame.columns["co2_setpoint_effective"][rows][0]), 600.0, places=9)
        self.assertAlmostEqual(float(frame.columns["co2_dosing_duty_cycle"][rows][1]), 0.5, places=9)
        self.assertAlmostEqual(float(frame.columns["co2_setpoint_effective"][rows][1]), 600.0, places=9)

        # 2. Heating pipe off-sentinel (0 degC) cleaned at 5-min level BEFORE averaging
        self.assertAlmostEqual(float(frame.columns["heating_pipe_duty_cycle"][rows][0]), 0.5, places=9)
        self.assertAlmostEqual(float(frame.columns["heating_pipe_excess"][rows][0]), 10.0, places=9)
        self.assertAlmostEqual(float(frame.columns["heating_pipe_temperature_effective"][rows][0]), 30.0, places=9)

        # 3. Valid bounds filter invalid 5-min setpoints (0 degC / 99 degC) BEFORE averaging
        self.assertAlmostEqual(float(frame.columns["heating_setpoint"][rows][2]), 20.0, places=9)
        # Hour 2 step 0 had vent1=99 (dropped), vent2=26 -> mean=26; steps 1..11 had mean(24,26)=25 -> hourly mean
        expected_vent_h2 = (26.0 + 11 * 25.0) / 12.0
        self.assertAlmostEqual(float(frame.columns["ventilation_setpoint"][rows][2]), expected_vent_h2, places=9)

        # 4. Unit conversions: HumDef_Vip (g/kg -> g/m3 via air density at heat_sp=20C), Heating_Eenrgy (kWh -> MJ)
        expected_hd = 5.0 * air_density_kg_m3(20.0)
        self.assertAlmostEqual(float(frame.columns["humidity_deficit_setpoint"][rows][0]), expected_hd, places=6)
        # Delay=24 puts day's daily record at hour 24
        self.assertAlmostEqual(float(frame.columns["heating_energy_use"][rows][24]), 10.0 * KWH_TO_MJ, places=9)
        self.assertEqual(frame.specs["heating_energy_use"].role, "outcome")

        # 5. Psychrometric accuracy & round-trip identities
        t0, rh0 = 20.0, 70.0
        vpd0 = float(frame.columns["vpd_kpa"][rows][0])
        ah0 = float(frame.columns["absolute_humidity"][rows][0])
        td0 = float(frame.columns["dew_point"][rows][0])
        es0 = 0.61078 * math.exp((17.27 * t0) / (t0 + 237.3))
        self.assertAlmostEqual(vpd0, es0 * (1.0 - rh0 / 100.0), places=9)
        self.assertAlmostEqual(ah0, GAS_CONST_WATER * (es0 * rh0 / 100.0) / (t0 + 273.15), places=9)
        self.assertAlmostEqual(td0, float(dew_point_from_t_rh(np.array([t0]), np.array([rh0]))[0]), places=9)
        self.assertAlmostEqual(float(reconstruct_rh_from_t_vpd(np.array([t0]), np.array([vpd0]))[0]), rh0, places=9)
        self.assertAlmostEqual(float(reconstruct_ah_from_t_vpd(np.array([t0]), np.array([vpd0]))[0]), ah0, places=9)

        # 6. override_flag marks physical >=1.0C / >=100ppm override at hour 26 vs hour 2, and stays 0 on routine hours
        self.assertEqual(float(frame.columns["override_flag"][rows][26]), 1.0)
        self.assertEqual(float(frame.columns["override_flag"][rows][27]), 0.0)
        self.assertEqual(frame.specs["override_flag"].role, "audit")

        # 7. Derived deadband/midpoint/duty_cycle isolated in reactive_action; NWP vintages attached
        self.assertEqual(frame.specs["temp_deadband"].role, "reactive_action")
        self.assertEqual(frame.specs["temp_target_mid"].role, "reactive_action")
        self.assertEqual(frame.specs["co2_dosing_duty_cycle"].role, "reactive_action")
        self.assertIn("nwp_outside_radiation", frame.vintages)

    def test_2019_sp_vs_vip_separation_irrigation_midnight_reset_and_role_isolation(self) -> None:
        spec = dataset_spec("agc_tomato_2019_v2")
        day = 43900  # 2020-03-10
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "agc2019"
            ep = root / "TeamY"
            cols_hdr = (
                "%time,Tair,Rhair,CO2air,HumDef,AssimLight,PipeLow,VentLee,Ventwind,Cum_irr,"
                "co2_sp,t_heat_sp,t_vent_sp,dx_sp,assim_sp,water_sup_intervals_sp_min,"
                "co2_vip,t_heat_vip,dx_vip,assim_vip,water_sup_intervals_vip_min"
            )
            gh_rows = [cols_hdr]
            w_rows = ["%time,Tout,Rhout,Iglob,Windsp"]

            # 26 hours spanning midnight between hour 23 and hour 24 to test Cum_irr midnight sawtooth reset!
            for h in range(26):
                for m_idx in range(12):
                    serial = day + (h * 60 + m_idx * 5) / 1440.0
                    if h < 23:
                        cum_irr = 0.0
                    elif h == 23:
                        # Ramps from 0.0 -> 1.1 across hour 23 (0.1 per 5-min step after m_idx=0)
                        cum_irr = 0.1 * m_idx
                    elif h == 24:
                        # Midnight reset: Cum_irr drops 1.1 -> 0.0 at 00:00, then ramps 0.05/step (total 0.55)
                        cum_irr = 0.05 * m_idx
                    else:
                        cum_irr = 0.55

                    # Distinct *_sp vs *_vip values to verify they are NEVER averaged together!
                    gh_rows.append(
                        f"{serial:.10f},21.0,68.0,700.0,5.5,40.0,32.0,5.0,2.0,{cum_irr:.4f},"
                        f"800.0,19.0,23.0,4.0,100.0,45.0,"
                        f"620.0,21.5,6.5,50.0,90.0"
                    )
                    iglob = 300.0 if 9 <= (h % 24) <= 15 else 0.0
                    w_rows.append(f"{serial:.10f},10.0,80.0,{iglob},2.5")

            _write(ep / "GreenhouseClimate.csv", "\n".join(gh_rows))
            _write(root / "Weather" / "Weather.csv", "\n".join(w_rows))
            _write(
                ep / "Resources.csv",
                f"%time,Heat_cons,ElecHigh,ElecLow,CO2_cons,Irr,Drain\n{day},12.5,2.2,1.3,0.4,3.0,0.8\n",
            )
            _write(
                ep / "CropParameters.csv",
                f"%time,Stem_elong,Stem_thick,Cum_trusses,stem_dens,plant_dens\n{day},22.0,11.0,5.0,3.5,2.5\n",
            )
            _write(
                ep / "Production.csv",
                f"%time,ProdA,ProdB,avg_nr_harvested_trusses,Truss development time\n{day},0.5,0.1,2.0,50.0\n",
            )

            frame = load_greenhouse_tables(spec, root)

        rows = frame.episode_rows("TeamY")
        # 1. Midnight Cum_irr reset sawtooth completely eliminated
        self.assertAlmostEqual(float(frame.columns["hourly_irrigation"][rows][23]), 1.1, places=6)
        self.assertAlmostEqual(float(frame.columns["hourly_irrigation"][rows][24]), 0.55, places=6)
        self.assertTrue(np.all(frame.columns["hourly_irrigation"][rows] >= 0.0))

        # 2. Strict *_sp vs *_vip separation (zero fmean mixing!)
        self.assertAlmostEqual(float(frame.columns["heating_setpoint"][rows][0]), 19.0, places=9)
        self.assertAlmostEqual(float(frame.columns["heating_vip"][rows][0]), 21.5, places=9)
        self.assertAlmostEqual(float(frame.columns["co2_setpoint_effective"][rows][0]), 800.0, places=9)
        self.assertAlmostEqual(float(frame.columns["co2_vip"][rows][0]), 620.0, places=9)
        self.assertAlmostEqual(float(frame.columns["humidity_deficit_setpoint"][rows][0]), 4.0, places=9)
        self.assertAlmostEqual(float(frame.columns["humidity_deficit_vip"][rows][0]), 6.5, places=9)
        self.assertAlmostEqual(float(frame.columns["lighting_setpoint"][rows][0]), 100.0, places=9)
        self.assertAlmostEqual(float(frame.columns["lighting_vip"][rows][0]), 50.0, places=9)
        self.assertEqual(frame.specs["heating_vip"].role, "controller_vip")
        self.assertEqual(frame.specs["lighting_setpoint"].role, "reactive_action")

        # 3. crop_state and outcome isolation
        for cs_col in ("cumulative_trusses", "stem_density", "stem_elongation", "harvested_trusses"):
            self.assertEqual(frame.specs[cs_col].role, "crop_state")
        self.assertEqual(frame.specs["electricity_peak_use"].role, "outcome")
        self.assertEqual(frame.specs["electricity_offpeak_use"].role, "outcome")
        self.assertAlmostEqual(float(frame.columns["electricity_use"][rows][24]), 3.5, places=9)

        # Ensure task card excludes crop_state and outcome from exogenous_roles
        card19 = task_spec("greenhouse.agc2019.tomato.control_climate@1")
        self.assertNotIn("crop_state", card19.exogenous_roles)
        self.assertNotIn("outcome", card19.exogenous_roles)
        self.assertNotIn("audit", card19.exogenous_roles)
        self.assertNotIn("controller_vip", card19.known_future_roles)
        self.assertNotIn("reactive_action", card19.known_future_roles)


class NwpGeneratorPhysicalAndCoherenceTests(unittest.TestCase):
    def test_physical_bounds_monotonic_rmse_determinism_synoptic_coherence_and_dst_gap(self) -> None:
        # 40 days spanning EU spring DST transition (2020-03-29 02:00 missing hour!)
        t0 = int((datetime(2020, 3, 15, 0) - _EPOCH).total_seconds() // 3600)
        n = 40 * 24
        full_steps = np.arange(t0, t0 + n, dtype=np.int64)
        dst_gap_step = int((datetime(2020, 3, 29, 2) - _EPOCH).total_seconds() // 3600)
        steps = full_steps[full_steps != dst_gap_step]

        iclear = clear_sky_radiation_wageningen(steps)
        rng = np.random.default_rng(123)
        phase = 2.0 * np.pi * (steps % 24) / 24.0
        rh_raw = 75.0 - 15.0 * np.sin(phase - 1.5) + rng.normal(0, 3.0, steps.size)
        kt_raw = np.clip(0.55 + rng.normal(0, 0.15, steps.size), 0.05, 0.95)
        weather = {
            "outside_temperature": 10.0 + 5.0 * np.sin(phase - 1.5) + rng.normal(0, 0.5, steps.size),
            "outside_relative_humidity": np.clip(rh_raw, 15.0, 99.0),
            "outside_radiation": np.where(iclear > 1e-3, iclear * kt_raw, 0.0),
            "outside_wind_speed": np.clip(3.5 + rng.normal(0, 1.0, steps.size), 0.1, 20.0),
        }

        vint = generate_nwp_vintages("test_nwp_ds", steps, weather, max_horizon=24)
        vint_again = generate_nwp_vintages("test_nwp_ds", steps, weather, max_horizon=24)
        for name, arr in vint.items():
            self.assertEqual(arr.shape, (steps.size, 24))
            np.testing.assert_array_equal(arr, vint_again[name], err_msg=f"non-deterministic {name}")

        # Slice invariance: generating a sub-window produces bit-identical vintages where targets exist
        sub_slice = slice(120, 480)
        vint_sub = generate_nwp_vintages(
            "test_nwp_ds",
            steps[sub_slice],
            {k: v[sub_slice] for k, v in weather.items()},
            max_horizon=24,
        )
        # Interior of sub-slice (away from last 24h boundary) matches full array bit-for-bit
        for name in vint:
            np.testing.assert_array_equal(vint[name][120:450], vint_sub[name][:330], err_msg=f"slice shift in {name}")

        # Exact target clear-sky envelope & physical bounds
        t_targets = steps[:, None] + np.arange(1, 25, dtype=np.int64)[None, :]
        grid_t0 = int(t_targets.min())
        grid_iclear = clear_sky_radiation_wageningen(np.arange(grid_t0, int(t_targets.max()) + 1, dtype=np.int64))
        target_iclear = grid_iclear[t_targets - grid_t0]

        nwp_rad = vint["nwp_outside_radiation"]
        fin_rad = np.isfinite(nwp_rad)
        night = fin_rad & (target_iclear <= 1e-3)
        day = fin_rad & (target_iclear > 1e-3)
        self.assertTrue(np.any(night) and np.any(day))
        self.assertTrue(np.all(nwp_rad[night] == 0.0), "nighttime NWP radiation must be strictly 0")
        self.assertTrue(np.all(nwp_rad[day] >= 0.0))
        self.assertTrue(np.all(nwp_rad[day] <= target_iclear[day] + 1e-9), "daytime NWP radiation exceeded I_clear")

        nwp_rh = vint["nwp_outside_relative_humidity"]
        fin_rh = np.isfinite(nwp_rh)
        self.assertTrue(np.all((nwp_rh[fin_rh] >= 0.0) & (nwp_rh[fin_rh] <= 100.0)))

        nwp_wind = vint["nwp_outside_wind_speed"]
        self.assertTrue(np.all(nwp_wind[np.isfinite(nwp_wind)] >= 0.0))

        # DST gap safety: origin right before dst_gap_step at h=1 targets dst_gap_step -> NaN (NOT shifted!)
        pos_before_gap = int(np.flatnonzero(steps == dst_gap_step - 1)[0])
        self.assertTrue(np.isnan(vint["nwp_outside_temperature"][pos_before_gap, 0]))
        self.assertTrue(np.isfinite(vint["nwp_outside_temperature"][pos_before_gap, 1]))

        # Lead-time RMSE degrades monotonically 1h < 6h < 24h for all 4 weather variables
        step_to_idx = {int(s): idx for idx, s in enumerate(steps)}
        for past_col, nwp_col in (
            ("outside_temperature", "nwp_outside_temperature"),
            ("outside_relative_humidity", "nwp_outside_relative_humidity"),
            ("outside_radiation", "nwp_outside_radiation"),
            ("outside_wind_speed", "nwp_outside_wind_speed"),
        ):
            rmses: dict[int, float] = {}
            for h in (1, 6, 24):
                errs = []
                for idx, s in enumerate(steps):
                    ti = step_to_idx.get(int(s) + h)
                    if ti is None:
                        continue
                    pred = vint[nwp_col][idx, h - 1]
                    obs = weather[past_col][ti]
                    if math.isfinite(pred) and math.isfinite(obs):
                        errs.append(pred - obs)
                rmses[h] = float(np.sqrt(np.mean(np.square(errs))))
            self.assertLess(rmses[1], rmses[6], f"{nwp_col} RMSE(1h) >= RMSE(6h): {rmses}")
            self.assertLess(rmses[6], rmses[24], f"{nwp_col} RMSE(6h) >= RMSE(24h): {rmses}")

        # Anti-cheat synoptic-cycle coherence: adjacent origins t, t+1 in same 6h cycle give IDENTICAL forecast for T!
        same_cycle_diffs = []
        cross_cycle_pairs_a = []
        cross_cycle_pairs_b = []
        for idx in range(steps.size - 1):
            t_cur = int(steps[idx])
            t_nxt = int(steps[idx + 1])
            if t_nxt != t_cur + 1:
                continue
            if (t_cur // 6) == (t_nxt // 6):
                # Same target T = t_cur + 6 = t_nxt + 5 -> MUST be bit-for-bit identical!
                a = vint["nwp_outside_temperature"][idx, 5]
                b = vint["nwp_outside_temperature"][idx + 1, 4]
                if math.isfinite(a) and math.isfinite(b):
                    same_cycle_diffs.append(abs(a - b))
            else:
                # Cycle boundary: t_cur in cycle c, t_nxt in cycle c+6 predicting same T = t_cur + 12 = t_nxt + 11
                ti = step_to_idx.get(t_cur + 12)
                if ti is not None:
                    ea = vint["nwp_outside_temperature"][idx, 11] - weather["outside_temperature"][ti]
                    eb = vint["nwp_outside_temperature"][idx + 1, 10] - weather["outside_temperature"][ti]
                    if math.isfinite(ea) and math.isfinite(eb):
                        cross_cycle_pairs_a.append(ea)
                        cross_cycle_pairs_b.append(eb)
        self.assertGreater(len(same_cycle_diffs), 100)
        self.assertEqual(
            max(same_cycle_diffs),
            0.0,
            "same-6h-cycle forecasts must be bit-identical (no averaging cheat)",
        )
        cross_corr = float(np.corrcoef(cross_cycle_pairs_a, cross_cycle_pairs_b)[0, 1])
        self.assertGreater(
            cross_corr,
            0.35,
            f"expected positive cross-cycle synoptic correlation, got {cross_corr:.3f}",
        )


class ControlExpertProbesStrataAndJudgeE2ETests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame, self.task = _synthetic_control_frame(days=45, seed=19, sparse_vent_in_fit=True)
        self.bench = Bench(self.task, self.frame, optimization=list(self.frame.episode_ids))

    def test_control_expert_sparse_survival_strata_stale_probes_and_psychrometrics(self) -> None:
        expert_g = self.bench.preset("expert")
        past_g = self.bench.preset("past_only_expert")

        ev_expert = self.bench.evaluate(expert_g, "model_selection")
        ev_past = self.bench.evaluate(past_g, "model_selection")

        # Finite predictions despite 92%-missing -> 0%-missing (+11.6 degC cliff) ventilation_setpoint!
        self.assertTrue(np.all(np.isfinite(ev_expert.predicted)))
        self.assertIsNotNone(ev_expert.raw_predicted)
        self.assertGreater(ev_expert.score(), 0.0)
        self.assertGreater(ev_expert.score(), ev_past.score())

        # Describe_fit records skipped sparse ventilation_setpoint cleanly
        t_audit = ev_expert.fit["air_temperature@6"]["audit"]
        skipped_cols = {item["col"] for item in t_audit["skipped_terms"]}
        self.assertIn("ventilation_setpoint", skipped_cols)

        # 1. Target-time aligned 2D StageData.strata (n_cells, n_origins) & Routine/Override stratification
        stage = self.bench.stage("model_selection")
        self.assertIsNotNone(stage.strata)
        assert stage.strata is not None
        self.assertEqual(stage.strata.shape, (len(stage.cells), stage.size))
        # Verify target-time (t + h) alignment differs across horizons (h=1 vs h=24)
        h1_idx = next(i for i, c in enumerate(stage.cells) if c.horizon == 1)
        h24_idx = next(i for i, c in enumerate(stage.cells) if c.horizon == 24)
        self.assertFalse(np.array_equal(stage.strata[h1_idx], stage.strata[h24_idx]))
        # Exact equality with origins.audit("override_flag", h=cell.horizon)
        np.testing.assert_array_equal(
            stage.strata[h24_idx],
            stage.origins.audit("override_flag", h=24),
        )

        strata_rep = self.bench.evaluate_strata(ev_expert)
        self.assertTrue(strata_rep["has_strata"])
        self.assertIn("routine", strata_rep["strata"])
        self.assertIn("override", strata_rep["strata"])
        self.assertGreater(strata_rep["strata"]["routine"]["n"], 0)
        self.assertGreater(strata_rep["strata"]["override"]["n"], 0)

        # 2. Stale-Future stress test: degrades on override stratum, stays flat on routine
        stale_rep = self.bench.evaluate_stale_future(
            expert_g,
            "model_selection",
            full_evaluation=ev_expert,
            baseline_evaluation=ev_past,
        )
        self.assertTrue(stale_rep["has_strata"])
        ov_drop = stale_rep["strata"]["override"]["score_drop"]
        rt_drop = stale_rep["strata"]["routine"]["score_drop"]
        self.assertGreater(ov_drop, 0.01, f"expected meaningful override stale-future drop, got {ov_drop:.4f}")
        self.assertGreater(ov_drop, rt_drop, f"override drop ({ov_drop:.4f}) should exceed routine ({rt_drop:.4f})")

        # 3. Counterfactual Monotonicity Probe: passes on control_profile@1, marks sparse vent skipped_inactive
        probe_rep = self.bench.run_counterfactual_probe(expert_g, "model_selection", sample_size=48)
        self.assertTrue(probe_rep["summary"]["all_passed"], probe_rep)
        by_name = {p["name"]: p for p in probe_rep["probes"]}
        self.assertEqual(by_name["heating_to_temp"]["status"], "passed")
        self.assertGreater(by_name["heating_to_temp"]["mean_delta"], 0.0)
        self.assertEqual(by_name["heating_to_vpd"]["status"], "passed")
        self.assertGreater(by_name["heating_to_vpd"]["mean_delta"], 0.0)
        self.assertEqual(by_name["co2_to_co2"]["status"], "passed")
        self.assertGreater(by_name["co2_to_co2"]["mean_delta"], 0.0)
        self.assertEqual(by_name["co2_to_temp_neutral"]["status"], "passed")
        self.assertLessEqual(by_name["co2_to_temp_neutral"]["mean_abs_delta"], 0.25)
        self.assertEqual(by_name["ventilation_to_temp"]["status"], "skipped_inactive")

        # 4. Adversarial probe test: catches a deliberately wrong-signed dummy model!
        def _wrong_signed_predict(_state, origins, ctx):
            out = {}
            for cell in ctx.task.cells:
                base = ctx.baseline(origins, cell.key).copy()
                if cell.target == "air_temperature":
                    # Deliberately WRONG negative sign on heating AND huge cross-effect from CO2 -> T!
                    h_diff = (
                        origins.future_known("heating_setpoint", cell.horizon)
                        - origins.past("heating_setpoint", 0)
                    )
                    c_diff = (
                        origins.future_known("co2_setpoint_effective", cell.horizon)
                        - origins.past("co2_setpoint_effective", 0)
                    )
                    h_step = np.nan_to_num(h_diff, nan=0.0)
                    c_step = np.nan_to_num(c_diff, nan=0.0)
                    base = base - 0.6 * h_step + 0.01 * c_step
                out[cell.key] = base
            return out

        bad_solver = SolverSpec(
            id="test.wrong_signed",
            version=1,
            title="bad",
            doc="bad",
            params=(),
            fit=lambda _o, _c, _p: {},
            predict=_wrong_signed_predict,
        )
        bad_rep = run_counterfactual_probe(
            (bad_solver, {}),
            stage.origins.without_labels(),
            self.bench.context,
            fit_origins=self.bench.fit_data,
            sample_size=32,
        )
        self.assertFalse(bad_rep["summary"]["all_passed"])
        self.assertIn("heating_to_temp", bad_rep["summary"]["failed_probes"])
        self.assertIn("co2_to_temp_neutral", bad_rep["summary"]["failed_probes"])

        # 5. Probe also works on in-process streaming Predictor objects (with future arg)
        class _StreamingOkPredictor:
            def __init__(self, spec):
                self.targets = spec["targets"]
                self.horizons = spec["horizons"]

            @staticmethod
            def _pick(obj, key, idx):
                return float(obj[key][idx]) if isinstance(obj, dict) else float(obj[key].iloc[idx])

            def forecast(self, history, future=None):
                last_t = self._pick(history, "air_temperature", -1)
                last_v = self._pick(history, "vpd_kpa", -1)
                last_c = self._pick(history, "co2_concentration", -1)
                cur_h = self._pick(history, "heating_setpoint", -1)
                cur_c = self._pick(history, "co2_setpoint_effective", -1)
                out_t, out_v, out_c = [], [], []
                for h in self.horizons:
                    if future is not None:
                        fh = self._pick(future, "heating_setpoint", h - 1)
                        fc = self._pick(future, "co2_setpoint_effective", h - 1)
                    else:
                        fh, fc = cur_h, cur_c
                    dh = 0.0 if (math.isnan(fh) or math.isnan(cur_h)) else (fh - cur_h)
                    dc = 0.0 if (math.isnan(fc) or math.isnan(cur_c)) else (fc - cur_c)
                    out_t.append(last_t + 0.4 * dh)
                    out_v.append(max(0.0, last_v + 0.05 * dh))
                    out_c.append(last_c + 0.5 * dc)
                return {"air_temperature": out_t, "vpd_kpa": out_v, "co2_concentration": out_c}

        stream_probe = self.bench.run_counterfactual_probe(
            _StreamingOkPredictor(predictor_spec(self.bench)),
            "model_selection",
            sample_size=16,
        )
        self.assertTrue(stream_probe["summary"]["all_passed"], stream_probe)

        # 6. Psychrometrics diagnostic: 0% violations on control_profile@1, catches unphysical VPD > e_s(T)!
        diag_rep = self.bench.evaluate_diagnostics(ev_expert)
        psych = diag_rep["diagnostics"]["greenhouse.psychrometrics@1"]
        self.assertTrue(psych["passed"])
        self.assertEqual(psych["pre_clip_thermodynamics"]["violation_count"], 0)
        self.assertEqual(psych["post_clip_thermodynamics"]["violation_count"], 0)
        self.assertGreater(psych["relative_humidity"]["skill"], 0.0)
        self.assertGreater(psych["absolute_humidity"]["skill"], 0.0)

        # Unphysical VPD_hat = 4.5 kPa at T_hat = 18C (inside [0, 6] target bounds, yet > e_s(18C)=2.06 kPa!)
        bad_raw = ev_expert.predicted.copy()
        t_rows = [i for i, c in enumerate(stage.cells) if c.target == "air_temperature"]
        v_rows = [i for i, c in enumerate(stage.cells) if c.target == "vpd_kpa"]
        bad_raw[t_rows, :] = 18.0
        bad_raw[v_rows, :] = 4.5
        bad_eval = Evaluation(
            ev_expert.genome,
            stage,
            bad_raw.copy(),
            np.zeros(len(stage.cells), dtype=np.int64),
            raw_predicted=bad_raw,
        )
        bad_diag = evaluate_diagnostics(bad_eval, self.task.diagnostics)["diagnostics"]["greenhouse.psychrometrics@1"]
        self.assertFalse(bad_diag["passed"])
        self.assertEqual(bad_diag["pre_clip_thermodynamics"]["vpd_above_es_rate"], 1.0)
        self.assertEqual(bad_diag["pre_clip_thermodynamics"]["rh_out_of_bounds_rate"], 1.0)

        # Verify judge.score() also populates raw_predicted for pre-clip diagnostics on streamed runs
        raw_stream = np.zeros((len(self.task.targets), len(self.task.horizons), stage.size), dtype=np.float64)
        raw_stream[0, :, :] = 18.0
        raw_stream[1, :, :] = -0.5  # negative pre-clip VPD -> clipped to 0.0 in predicted, caught in raw_predicted!
        raw_stream[2, :, :] = 600.0
        scored_ev = score(
            self.bench,
            stage,
            Run(raw_stream, "ok", [], 0.1, 0.2, ""),
            "test-stream",
        )
        self.assertIsNotNone(scored_ev.raw_predicted)
        stream_diag = self.bench.evaluate_diagnostics(scored_ev)["diagnostics"]["greenhouse.psychrometrics@1"]
        self.assertFalse(stream_diag["passed"])
        self.assertEqual(stream_diag["pre_clip_thermodynamics"]["vpd_below_zero_rate"], 1.0)
        self.assertEqual(stream_diag["post_clip_thermodynamics"]["violation_count"], 0)

    def test_streaming_judge_backward_compat_and_v2_future_and_backtest(self) -> None:
        if not HAVE_SANDBOX or RUNTIME is None:
            self.skipTest("agent runtime python (with pandas) or sandbox-exec not available")

        # 1. Old v1 Predictor (fit/forecast take ONLY history, no future parameter)
        v1_code = """
class Predictor:
    def __init__(self, spec):
        self.targets = spec["targets"]
        self.horizons = spec["horizons"]
    def fit(self, history):
        self.n_fit = len(history)
    def forecast(self, history):
        return {t: [float(history[t].iloc[-1])] * len(self.horizons) for t in self.targets}
"""
        # 2. New v2 Predictor (fit/forecast accept future, assert future DataFrame shape & NaN tail masking)
        v2_code = """
import math
import numpy as np

class Predictor:
    def __init__(self, spec):
        self.targets = spec["targets"]
        self.horizons = spec["horizons"]
        self.fcols = spec.get("known_future_columns", [])
    def fit(self, history, future=None):
        assert isinstance(future, dict) and "heating_setpoint" in future
        assert future["heating_setpoint"].shape == (len(history), max(self.horizons))
        # Last fit step must have NaN future at h=1 (cannot peek into stage!)
        assert np.isnan(future["heating_setpoint"][-1, 0])
    def forecast(self, history, future=None):
        assert future is not None
        assert list(future.columns) == self.fcols
        assert len(future) == max(self.horizons)
        cur_t = float(history["air_temperature"].iloc[-1])
        cur_v = float(history["vpd_kpa"].iloc[-1])
        cur_c = float(history["co2_concentration"].iloc[-1])
        cur_h = float(history["heating_setpoint"].iloc[-1])
        cur_co2sp = float(history["co2_setpoint_effective"].iloc[-1])
        out_t, out_v, out_c = [], [], []
        for h in self.horizons:
            fh = float(future["heating_setpoint"].iloc[h - 1])
            fc = float(future["co2_setpoint_effective"].iloc[h - 1])
            dh = 0.0 if (math.isnan(fh) or math.isnan(cur_h)) else (fh - cur_h)
            dc = 0.0 if (math.isnan(fc) or math.isnan(cur_co2sp)) else (fc - cur_co2sp)
            out_t.append(cur_t + 0.45 * dh)
            out_v.append(max(0.0, cur_v + 0.04 * dh))
            out_c.append(cur_c + 0.50 * dc)
        return {"air_temperature": out_t, "vpd_kpa": out_v, "co2_concentration": out_c}
"""
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            p1 = Path(tmp) / "v1_prog"
            p2 = Path(tmp) / "v2_prog"
            _write(p1 / "predictor.py", v1_code)
            _write(p2 / "predictor.py", v2_code)

            rep1, ev1 = judge_program(self.bench, p1, "calibration_uq", RUNTIME, limits=Limits(30, 5, 60))
            self.assertEqual(rep1["status"], "ok", rep1.get("stderr") or rep1.get("errors"))
            self.assertEqual(rep1["coverage"], 1.0)
            self.assertIsNotNone(ev1.raw_predicted)

            rep2, ev2 = judge_program(self.bench, p2, "calibration_uq", RUNTIME, limits=Limits(30, 5, 60))
            self.assertEqual(rep2["status"], "ok", rep2.get("stderr") or rep2.get("errors"))
            self.assertEqual(rep2["coverage"], 1.0)
            self.assertIsNotNone(ev2.raw_predicted)

            # 3. Verify ecotk/backtest.py future playback + stale_future=True via runtime python (which has pandas)
            data_dir = Path(tmp) / "ws" / "data"
            export_visible(self.bench, data_dir)
            backtest_dir = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "harness" / "seed" / "template"
            script = textwrap.dedent(
                f"""
                import json, sys
                from pathlib import Path
                import pandas as pd
                sys.path.insert(0, {str(backtest_dir)!r})
                sys.path.insert(0, {str(p2)!r})
                from ecotk import backtest
                from predictor import Predictor

                data_dir = Path({str(data_dir)!r})
                spec = json.loads((data_dir / "spec.json").read_text())
                history = pd.read_csv(data_dir / "history.csv", index_col="time", parse_dates=True)
                fut = backtest.load_future(data_dir / "future_known.npz")
                assert fut is not None
                spans = backtest.windows(history, count=1, days=6, step=spec["step"], fit_only=False, spec=spec)
                start, end = spans[0]
                res_full = backtest.run(Predictor, spec, history, start, end, future=fut, stale_future=False)
                res_stale = backtest.run(Predictor, spec, history, start, end, future=fut, stale_future=True)
                assert res_full["score"] is not None and res_stale["score"] is not None
                print(json.dumps({{"full": res_full["score"], "stale": res_stale["score"]}}))
                """
            )
            proc = subprocess.run(
                [str(RUNTIME.python), "-c", script],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertTrue(math.isfinite(parsed["full"]) and math.isfinite(parsed["stale"]))

    def test_predictor_runner_future_dispatch_backward_compat_and_judge_broker_wiring(self) -> None:
        import importlib.util
        import types

        from ecogym.episodes import judge as judge_mod

        # 1. Verify judge._execute_judge_tool_call forwards future arrays ONLY on v2 streams (v1 mock parity!)
        seen_kwargs: list[dict[str, object]] = []

        class _SpyBroker:
            def handle_judge_call(self, method, payload, **kwargs):
                seen_kwargs.append(dict(kwargs))
                return {"ok": True, "result": {"forecasts": {}}, "error": None, "cache_hit": True}

        v1_bench = synthetic_bench()
        v1_stream, _ = stage_stream(v1_bench, "calibration_uq")
        v2_stream, _ = stage_stream(self.bench, "calibration_uq")

        with tempfile.TemporaryDirectory() as tmp:
            ipc = Path(tmp)
            judge_mod._execute_judge_tool_call(
                broker=_SpyBroker(),
                model_context=None,
                request={"method": "forecast_tsfm", "payload": {"model_id": "chronos3_cov"}},
                session_id="s-v1",
                ipc_dir=ipc,
                stream=v1_stream,
                step="1h",
                spec=predictor_spec(v1_bench),
                position=0,
                timeout=10.0,
                cancel=None,
            )
            judge_mod._execute_judge_tool_call(
                broker=_SpyBroker(),
                model_context=None,
                request={"method": "forecast_tsfm", "payload": {"model_id": "chronos3_cov"}},
                session_id="s-v2",
                ipc_dir=ipc,
                stream=v2_stream,
                step="1h",
                spec=predictor_spec(self.bench),
                position=0,
                timeout=10.0,
                cancel=None,
            )
        self.assertNotIn("stage_future", seen_kwargs[0])
        self.assertNotIn("fit_future", seen_kwargs[0])
        self.assertNotIn("future_columns", seen_kwargs[0])
        self.assertIs(seen_kwargs[1]["stage_future"], v2_stream.stage_future)
        self.assertIs(seen_kwargs[1]["fit_future"], v2_stream.fit_future)
        self.assertEqual(seen_kwargs[1]["future_columns"], v2_stream.future_columns)

        # 2. Verify predictor_runner.py future dispatch (v1 no-future compat + v2 future DataFrame + fit_future_file)
        runner_path = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "episodes" / "predictor_runner.py"
        stub_pd = types.ModuleType("pandas")

        class _StubTimedelta:
            def __init__(self, val=None, *, hours=0, unit=None):
                if isinstance(val, str) and val.endswith("h"):
                    self.hours = int(val[:-1])
                elif hours:
                    self.hours = int(hours)
                else:
                    self.hours = 1

            def __gt__(self, other):
                return self.hours > other.hours

            def __mul__(self, k):
                return _StubTimedelta(hours=self.hours * int(k))

        class _StubTimestamp:
            def __init__(self, s):
                self.dt = datetime.fromisoformat(str(s))
                self.tzinfo = None

            def __add__(self, td):
                return _StubTimestamp((self.dt + timedelta(hours=td.hours)).isoformat(timespec="minutes"))

            def __repr__(self):
                return self.dt.isoformat(timespec="minutes")

        class _StubDF:
            def __init__(self, data, index=None, columns=None):
                self.data = np.asarray(data, dtype=float)
                self.index = index
                self.columns = list(columns or [])

        stub_pd.Timedelta = _StubTimedelta
        stub_pd.Timestamp = _StubTimestamp
        stub_pd.DatetimeIndex = lambda vals, name=None: list(vals)
        stub_pd.DataFrame = _StubDF
        stub_pd.notna = lambda x: x is not None

        # Load runner helper functions cleanly without detaching host stdout fd 1
        src_text = runner_path.read_text(encoding="utf-8")
        cut_marker = "# Detach OS fd 1"
        end_marker = "_RPC_SEQ = 0"
        pre, _, rest = src_text.partition(cut_marker)
        _, _, post = rest.partition(end_marker)
        safe_src = pre + "\nPROTOCOL = None\n_RPC_SEQ = 0\n" + post
        ns: dict[str, object] = {}
        with mock.patch.dict(sys.modules, {"pandas": stub_pd}):
            exec(compile(safe_src, str(runner_path), "exec"), ns)

        dispatch_mode = ns["_future_dispatch_mode"]
        invoke = ns["_invoke_with_future"]
        load_fit_fut = ns["_load_fit_future"]
        build_fut = ns["_build_future_frame"]

        class _OldPred:
            def fit(self, history):
                return ("old_fit", history)

            def forecast(self, history):
                return ("old_fc", history)

        class _NewPred:
            def fit(self, history, future=None):
                return ("new_fit", history, future)

            def forecast(self, history, future=None):
                return ("new_fc", history, future)

            def forecast_step(self, ts, row, future=None):
                return ("new_step", ts, row, future)

        old_p, new_p = _OldPred(), _NewPred()
        self.assertEqual(dispatch_mode(old_p.fit, 1), "none")
        self.assertEqual(dispatch_mode(old_p.forecast, 1), "none")
        self.assertEqual(dispatch_mode(new_p.fit, 1), "kw")
        self.assertEqual(dispatch_mode(new_p.forecast, 1), "kw")
        self.assertEqual(dispatch_mode(new_p.forecast_step, 2), "kw")

        self.assertEqual(invoke(old_p.forecast, "none", ("H",), "FUT"), ("old_fc", "H"))
        self.assertEqual(invoke(new_p.forecast, "kw", ("H",), "FUT"), ("new_fc", "H", "FUT"))
        self.assertEqual(invoke(new_p.forecast_step, "kw", ("T", {"a": 1}), "FUT"), ("new_step", "T", {"a": 1}, "FUT"))

        # Test _load_fit_future via .npz fast path + unlink cleanup
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                arr = np.arange(2 * 3 * 2, dtype=np.float64).reshape(2, 3, 2)
                np.savez("_ecogym_fit_future.npz", values=arr)
                loaded_f = load_fit_fut({"fit_future_file": "_ecogym_fit_future.npz"}, ["c0", "c1"])
                self.assertEqual(set(loaded_f), {"c0", "c1"})
                np.testing.assert_array_equal(loaded_f["c0"], arr[:, :, 0])
                np.testing.assert_array_equal(loaded_f["c1"], arr[:, :, 1])
                self.assertFalse(Path("_ecogym_fit_future.npz").exists())
            finally:
                os.chdir(old_cwd)

        # Test _build_future_frame preserves NaN masking & t+1..t+max_h timestamps
        fut_df = build_fut("2020-04-01T10:00", [[19.0, None], [20.0, 5.0]], ["h_sp", "nwp_t"], _StubTimedelta("1h"))
        self.assertEqual(fut_df.columns, ["h_sp", "nwp_t"])
        self.assertEqual([repr(t) for t in fut_df.index], ["2020-04-01T11:00", "2020-04-01T12:00"])
        self.assertEqual(fut_df.data[0, 0], 19.0)
        self.assertTrue(np.isnan(fut_df.data[0, 1]))
        self.assertEqual(fut_df.data[1, 1], 5.0)
        self.assertIsNotNone(importlib.util.spec_from_file_location)


class TsfmFutureCovariateAlignmentTests(unittest.TestCase):
    def test_worker_main_aligns_future_cov_keys_keeps_paired_past_and_avoids_winsor_cliff(self) -> None:
        # 4 columns: 0=target, 1=outside_rad (paired, winter max 180 -> spring 600!), 2=action (paired, low corr),
        # 3=unpaired_exog (should still get Winsor-clipped!)
        rng = np.random.default_rng(5)
        n_items, seq_len, n_cols, max_h = 2, 16, 4, 6
        windows = np.zeros((n_items, seq_len, n_cols), dtype=np.float64)
        windows[:, :, 0] = 20.0 + rng.normal(0, 0.5, (n_items, seq_len))
        windows[:, :, 1] = np.linspace(400.0, 620.0, seq_len)[None, :]  # spring radiation > winter fit_hi=180
        windows[:, :, 2] = 19.0  # constant in window -> would be dropped by variance filter if not paired!
        windows[:, :, 3] = 500.0 + rng.normal(0, 1.0, (n_items, seq_len))  # unpaired -> clipped to fit_hi=100

        fut_cov_arr = np.zeros((n_items, max_h, 2), dtype=np.float64)
        fut_cov_arr[:, :, 0] = np.linspace(630.0, 700.0, max_h)[None, :]  # paired to col 1
        fut_cov_arr[:, :, 1] = 21.5  # paired to col 2
        f2p_map = [1, 2]

        fit_lo = np.array([-np.inf, 0.0, 10.0, 0.0], dtype=np.float64)
        fit_hi = np.array([np.inf, 180.0, 22.0, 100.0], dtype=np.float64)
        # Deliberately omit col 2 from selected_cov_indices to prove force-inclusion of paired col_2!
        selected_cov_indices = np.array([[1, 3]], dtype=np.int32)
        live_mask = np.array([1, 1, 1, 1], dtype=np.int8)

        captured_inputs: list[dict[str, object]] = []

        class _MockChronosPipe:
            def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size=1, cross_learning=False):
                if len(captured_inputs) == 0:
                    captured_inputs.extend(inputs)
                # Deterministic per-item output depending only on item's own target mean (passes independence check)
                means = np.array([float(np.nanmean(it["target"])) for it in inputs], dtype=np.float64)
                out = np.repeat(means[:, None], prediction_length, axis=1)
                return out[:, None, :], out

        spec = {"targets": ["t0"], "horizons": [1, 6], "season_steps": 24}
        with mock.patch.object(worker_main, "_load_chronos", return_value=_MockChronosPipe()):
            preds, _info = worker_main._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params={"batch_size": 4, "max_covariates": 2},
                future_covariates=fut_cov_arr,
                future_to_past_col_map=f2p_map,
                fit_lo=fit_lo,
                fit_hi=fit_hi,
                live_exog_mask=live_mask,
                selected_cov_indices=selected_cov_indices,
            )

        self.assertEqual(preds.shape, (n_items, 1, 2))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertGreaterEqual(len(captured_inputs), 1)
        item0 = captured_inputs[0]
        past_cov = item0["past_covariates"]
        fut_cov = item0["future_covariates"]

        # Paired future covariates MUST live under col_{p_idx} matching past_cov["col_{p_idx}"], NOT fext_*!
        self.assertIn("col_1", past_cov)
        self.assertIn("col_1", fut_cov)
        self.assertIn("col_2", past_cov)  # force-kept even though omitted from selected_cov_indices!
        self.assertIn("col_2", fut_cov)
        self.assertFalse(any(k.startswith("fext_") for k in fut_cov))
        np.testing.assert_allclose(fut_cov["col_1"], fut_cov_arr[0, :, 0].astype(np.float32))
        np.testing.assert_allclose(fut_cov["col_2"], fut_cov_arr[0, :, 1].astype(np.float32))

        # No winter Winsor cliff on paired col_1 (spring values ~620 preserved!), while unpaired col_3 IS clipped to 100
        self.assertGreater(float(np.max(past_cov["col_1"])), 600.0)
        self.assertLessEqual(float(np.max(past_cov["col_3"])), 100.01)

    def test_broker_warmup_cache_versioning_sparse_drop_and_fit_position_shape(self) -> None:
        rng = np.random.default_rng(13)
        n_fit, n_stage, max_h = 40, 10, 6
        columns = ("t0", "outside_rad", "heat_sp", "sparse_vent_sp")
        fit_t = np.arange(0, n_fit, dtype=np.int64)
        st_t = np.arange(n_fit, n_fit + n_stage, dtype=np.int64)
        fit_v = np.column_stack([
            20.0 + rng.normal(0, 1.0, n_fit),
            100.0 + rng.normal(0, 20.0, n_fit),
            19.0 + rng.normal(0, 1.5, n_fit),
            np.full(n_fit, np.nan),  # sparse_vent_sp: only 3/40 = 7.5% present in fit (< 20%!)
        ])
        fit_v[:3, 3] = [18.0, 19.0, 20.0]
        st_v = np.column_stack([
            20.0 + rng.normal(0, 1.0, n_stage),
            500.0 + rng.normal(0, 30.0, n_stage),
            20.0 + rng.normal(0, 1.0, n_stage),
            np.full(n_stage, 30.0),  # 100% present in stage!
        ])
        fcols = ("nwp_rad", "heat_sp", "sparse_vent_sp")
        stage_fut = np.ones((n_stage, max_h, 3), dtype=np.float64) * 25.0
        fit_fut = np.ones((n_fit, max_h, 3), dtype=np.float64) * 20.0
        spec = {
            "targets": ["t0"],
            "horizons": [1, 6],
            "future_pairings": {"nwp_rad": "outside_rad"},
            "min_coverage": 0.20,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            seen_calls: list[dict[str, np.ndarray]] = []

            def _fake_worker(op, payload, in_arrays, **kwargs):
                seen_calls.append({k: np.asarray(v).copy() for k, v in in_arrays.items()})
                if "batch_windows" in in_arrays:
                    n_b = in_arrays["batch_windows"].shape[0]
                    return {}, {"forecasts": np.ones((n_b, 1, 2), dtype=np.float64)}
                return {}, {"forecasts": np.ones((1, 2), dtype=np.float64)}

            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                    # 1. v1 path (stage_future=None) -> tsfm_prep_version=3, no future arrays sent
                    r_v1 = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="model_selection",
                        columns=columns,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=16,
                    )
                    self.assertNotIn("future_covariates", seen_calls[-1])

                    # 2. v2 path (stage_future provided) -> distinct cache key, sparse_vent_sp dropped, map=[1, 2]
                    r_v2 = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="model_selection",
                        columns=columns,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        stage_future=stage_fut,
                        future_columns=fcols,
                        context_length=16,
                    )
                    self.assertNotEqual(r_v1["stage_key"], r_v2["stage_key"])
                    arrs = seen_calls[-1]
                    self.assertEqual(arrs["future_covariates"].shape, (n_stage, max_h, 2))
                    self.assertEqual(arrs["future_to_past_col_map"].tolist(), [1, 2])

                    # 3. Regression test for #15: handle_judge_call at position=-1 with use_known_future=True
                    #    MUST pass fit_fut_last with shape (max_h, 2), NOT transposed (2, max_h)!
                    resp = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "use_known_future": True,
                            "context_length": 16,
                        },
                        session_id="s1",
                        ipc_dir=root / "ipc",
                        stage="model_selection",
                        columns=columns,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        fit_future=fit_fut,
                        stage_future=stage_fut,
                        future_columns=fcols,
                        step="1h",
                        spec=spec,
                        position=-1,
                    )
                    self.assertTrue(resp["ok"], resp.get("error"))
                    fit_arrs = seen_calls[-1]
                    self.assertEqual(fit_arrs["future_covariates"].shape, (max_h, 2))
                    self.assertEqual(fit_arrs["future_to_past_col_map"].tolist(), [1, 2])
            finally:
                broker.close()

    def test_client_shim_stays_on_raw_history_when_use_known_future_true(self) -> None:
        shim = _load_shim_module({"ECOGYM_JUDGE_MODEL_RPC": "1"})
        calls: list[tuple[str, dict[str, object]]] = []

        class _FakeRpc:
            @staticmethod
            def call(method, payload):
                calls.append((method, dict(payload)))
                return {"ok": True, "result": {"forecasts": {"y": [1.0, 2.0]}}}

        spec = {"targets": ["y"], "horizons": [1, 6]}
        hist = np.ones((10, 2), dtype=np.float64)
        with (
            mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _FakeRpc}),
            mock.patch.dict(os.environ, {"ECOGYM_JUDGE_MODEL_RPC": "1"}),
        ):
            shim.forecast_tsfm("chronos3_cov", hist, spec, use_raw_history=True, use_known_future=True)
            shim.forecast_tsfm("chronos3_cov", hist, spec, use_raw_history=True)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1]["source"], "raw_history")
        self.assertTrue(calls[0][1].get("use_known_future"))
        # Default use_known_future=False keeps v1 payload byte-identical (omits key)
        self.assertEqual(calls[1][1]["source"], "raw_history")
        self.assertNotIn("use_known_future", calls[1][1])


def _find_cached_v1_npz(dataset_id: str) -> Path | None:
    if not _CACHE_ROOT.is_dir():
        return None
    spec = dataset_spec(dataset_id)
    for candidate in sorted(_CACHE_ROOT.glob(f"{dataset_id}-*.npz"), key=lambda p: p.stat().st_size, reverse=True):
        loaded = catalog_mod._load(candidate, spec)
        if (
            loaded is not None
            and len(loaded.episode_ids) >= 6
            and any(spec.is_external(ep) for ep in loaded.episode_ids)
        ):
            return candidate
    return None


class CachedRealDataDevSplitSmokeTests(unittest.TestCase):
    """Real-data dev-split smoke check via ~/.cache/ecogym/ (strictly dev splits, NEVER sealed)."""

    def test_cached_agc_v1_upgrade_to_v2_dev_splits_end_to_end(self) -> None:
        c2018 = _find_cached_v1_npz("agc_cucumber_2018")
        c2019 = _find_cached_v1_npz("agc_tomato_2019")
        if c2018 is None or c2019 is None:
            self.skipTest("cached AGC v1 .npz frames not available under ~/.cache/ecogym")

        f18_v1 = catalog_mod._load(c2018, dataset_spec("agc_cucumber_2018"))
        f19_v1 = catalog_mod._load(c2019, dataset_spec("agc_tomato_2019"))
        assert f18_v1 is not None and f19_v1 is not None

        f18_v2 = upgrade_v1_frame_to_v2(f18_v1, dataset_spec("agc_cucumber_2018_v2"))
        f19_v2 = upgrade_v1_frame_to_v2(f19_v1, dataset_spec("agc_tomato_2019_v2"))

        checks = (
            ("greenhouse.agc2018.cucumber.control_climate@1", f18_v2, "agc_cucumber_2018_v2"),
            ("greenhouse.agc2018.cucumber.control_climate@1:Sonoma", f18_v2, "agc_cucumber_2018_v2"),
            ("greenhouse.agc2019.tomato.control_climate@1", f19_v2, "agc_tomato_2019_v2"),
            ("greenhouse.agc2019.tomato.control_climate@1:Automatoes", f19_v2, "agc_tomato_2019_v2"),
        )
        for task_ref, frame_v2, ds_id in checks:
            with self.subTest(task=task_ref):
                ds = dataset_spec(ds_id)
                card = task_spec(task_ref)
                opt = [ep for ep in frame_v2.episode_ids if not ds.is_external(ep)]
                bench = Bench(card, frame_v2, optimization=opt, dataset_digest=ds.digest)

                # Strictly development split model_selection (NEVER sealed validation/final_test!)
                ev_exp = bench.evaluate(bench.preset("expert"), "model_selection")
                ev_past = bench.evaluate(bench.preset("past_only_expert"), "model_selection")
                self.assertTrue(np.all(np.isfinite(ev_exp.predicted)))
                self.assertGreater(ev_exp.score(), ev_past.score())

                # Counterfactual probes pass (Automatoes ventilation_to_temp cleanly skipped_inactive)
                probes = bench.run_counterfactual_probe(bench.preset("expert"), "model_selection", sample_size=48)
                self.assertTrue(probes["summary"]["all_passed"], probes)
                if task_ref.endswith(":Automatoes"):
                    vent_p = next(p for p in probes["probes"] if p["name"] == "ventilation_to_temp")
                    self.assertEqual(vent_p["status"], "skipped_inactive")

                # Thermodynamic diagnostics: 0% violations & positive RH/AH skill
                psych = bench.evaluate_diagnostics(ev_exp)["diagnostics"]["greenhouse.psychrometrics@1"]
                self.assertTrue(psych["passed"])
                self.assertEqual(psych["pre_clip_thermodynamics"]["violation_count"], 0)
                self.assertGreater(psych["relative_humidity"]["skill"], 0.0)
                self.assertGreater(psych["absolute_humidity"]["skill"], 0.0)

                # Stale-Future runs cleanly on Routine/Override strata and degrades on high-dynamic override teams
                stale = bench.evaluate_stale_future(
                    bench.preset("expert"),
                    "model_selection",
                    full_evaluation=ev_exp,
                    baseline_evaluation=ev_past,
                )
                self.assertTrue(stale["has_strata"])
                self.assertTrue(math.isfinite(stale["strata"]["override"]["score_drop"]))
                if task_ref.endswith((":Sonoma", ":Automatoes")) or "agc2019" in task_ref:
                    self.assertGreater(stale["strata"]["override"]["score_drop"], 0.01)


if __name__ == "__main__":
    unittest.main()
