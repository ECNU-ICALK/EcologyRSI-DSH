"""Comprehensive deterministic verification suite for Phase 3:
- P0-1: SuiteGates (`require_probes`, `max_diagnostic_violation_rate`), `compare_suite` gating,
  sandboxed counterfactual probe / diagnostic wiring, dynamic `atlas_max_lines`, and visible-only
  `known_future` probing in `atlas.py`.
- P0-2: Mode B cross-domain `train_standalone_model` per-task `season_steps` (zero `S=24 -> S=1`
  leakage), role-semantic exogenous + `fit_future` features on heterogeneous suites, unseen LODO
  inference parity, and single-domain backward parity.
- New Domains E2E on realistic synthetic fixtures:
  * Aquatics: USGS continuous hourly rivers (15-min UTC DST-free pre-cleaning, optional dam release,
    3D NWP vintages, probes, `aquatics.water_physics@1`, `aquatics.usgs.hourly@1`) & NEON EFI daily
    freshwater lakes/rivers (real-format Kelvin/flux NOAA GEFS 3D vintages, strict non-fabrication
    of `chlorophyll_a` on wadeable streams such as `NEON_POSE`, `aquatics.neon.lakes@1`,
    `aquatics.neon.thermal_do@1`, `aquatics.neon.daily@1`).
  * Hydrology: ResOpsUS + Caravan/CARS daily reservoirs (dual targets `inflow_m3s` + `storage_mcm`,
    `inflow_m3s` strictly excluded from `known_future`, causal `high_release_flag` `interval_any`,
    mass-balance probes under closed-loop flood confounding, `hydrology.water_balance@1`,
    `hydrology.resopsus.control@1`).
  * Bioreactor: Jena WWTP activated sludge (15-min UTC pre-cleaning across DST, `aeration_airflow`
    atomic action vs historical-only `influent_flow`, nitrification probes under PID confounding,
    `bioreactor.nitrification@1`, LODO card `bioreactor.jena.aeration@1`).
- Multi-domain suite registration (`greenhouse.control.compact@1`, `ecology.world_model.4domain@1`,
  `ecology.world_model.5domain@1`), LODO holdouts, `forbidden_terms` hygiene, and layer isolation.
"""

from __future__ import annotations

import csv
import gzip
import os
import sys
import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.domains import load_domains
from ecogym.domains.aquatics.loader import (
    CFS_TO_CMS,
    NEON_CHLA_SITES,
    USGS_STATIONS,
    do_saturation_mg_l,
    load_neon_aquatics_panel,
    load_usgs_hourly_tables,
)
from ecogym.domains.bioreactor.loader import load_jena_wwtp_tables
from ecogym.domains.hydrology.loader import SEC_PER_DAY_TO_MCM, load_resopsus_reservoir_tables
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import Run, calibration_fit_prefix_data, future_columns, visible_columns
from ecogym.evaluation import Bench, Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    compare_suite,
    extract_diagnostic_violation_rate,
    summarize_diagnostics,
    summarize_probes,
)
from ecogym.evolution.atlas import ATLAS_MAX_LINES, ATLAS_MAX_LINES_CAP, atlas_max_lines, build_data_atlas
from ecogym.evolution.evolver import (
    EvolverTools,
    evaluate_program_diagnostics,
    forbidden_terms,
    probe_failure_summary,
    run_program_counterfactual_probes,
)
from ecogym.evolution.loop import Evolution
from ecogym.kernel.config import ConfigError
from ecogym.protocol.views import LeakageError
from ecogym.task.spec import task_spec
from ecogym.task.suite import (
    SuiteGates,
    check_suite,
    gates_body,
    load_suite_spec,
    signed_rank_reachable,
    suite_spec,
    suite_specs,
)

from .helpers import synthetic_bench, synthetic_frame, synthetic_task

load_domains()

_MODULE_CACHE_DIR: tempfile.TemporaryDirectory[str] | None = None
_MODULE_ENV_PATCH: Any = None


def setUpModule() -> None:
    global _MODULE_CACHE_DIR, _MODULE_ENV_PATCH
    _MODULE_CACHE_DIR = tempfile.TemporaryDirectory(prefix="ecogym-v2-test-cache-")
    _MODULE_ENV_PATCH = mock.patch.dict(os.environ, {"ECOGYM_CACHE_DIR": _MODULE_CACHE_DIR.name})
    _MODULE_ENV_PATCH.start()


def tearDownModule() -> None:
    global _MODULE_CACHE_DIR, _MODULE_ENV_PATCH
    if _MODULE_ENV_PATCH is not None:
        _MODULE_ENV_PATCH.stop()
        _MODULE_ENV_PATCH = None
    if _MODULE_CACHE_DIR is not None:
        _MODULE_CACHE_DIR.cleanup()
        _MODULE_CACHE_DIR = None


# ---- Lightweight pandas-free DataFrame shim for executing rendered Mode B predictors ----


class _MiniSeries:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64)
        self.iloc = _MiniILoc(self._arr)

    def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
        return np.array(self._arr, dtype=dtype, copy=copy)

    def __len__(self) -> int:
        return int(self._arr.shape[0])


class _MiniILoc:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __getitem__(self, idx: Any) -> Any:
        return self._arr[idx]


class _MiniFrame:
    """Minimal DataFrame-like container compatible with rendered Mode B predictors (no pandas needed)."""

    def __init__(self, data: dict[str, np.ndarray], index: list[int] | None = None) -> None:
        self.columns = list(data)
        self._data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
        n = next((int(v.shape[0]) for v in self._data.values()), 0)
        self.index = list(range(n)) if index is None else list(index)
        self._n = n

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, col: str) -> _MiniSeries:
        return _MiniSeries(self._data[col])


def _dummy_runtime() -> sbx.Runtime:
    return sbx.Runtime(
        python=Path(sys.executable),
        python_roots=(Path(sys.prefix).resolve(),),
        node_root=None,
        dsh=None,
        links=(),
    )


def _improved_evaluation(base_eval: Evaluation, improve: float = 0.25) -> Evaluation:
    """Blend predictions toward observed labels so score strictly improves while keeping same stage."""

    obs = base_eval.stage.observed
    pred = base_eval.predicted.copy()
    ok = np.isfinite(obs) & np.isfinite(pred)
    pred[ok] = pred[ok] + improve * (obs[ok] - pred[ok])
    return Evaluation(
        genome=base_eval.genome,
        stage=base_eval.stage,
        predicted=pred,
        clipped=np.zeros_like(base_eval.clipped),
        fit=dict(base_eval.fit),
        raw_predicted=pred.copy(),
    )


def _adversarial_evaluation(base_eval: Evaluation, overrides: dict[str, np.ndarray]) -> Evaluation:
    """Replace raw_predicted for specified target names (preserving stage) to test pre-clip diagnostics."""

    raw = (base_eval.raw_predicted if base_eval.raw_predicted is not None else base_eval.predicted).copy()
    clipped_pred = base_eval.predicted.copy()
    clipped_cnt = base_eval.clipped.copy()
    for pos, cell in enumerate(base_eval.stage.cells):
        if cell.target in overrides:
            arr = np.asarray(overrides[cell.target], dtype=np.float64)
            raw[pos] = arr
            clipped_pred[pos] = np.clip(arr, 0.0, 1e6)
            clipped_cnt[pos] = int(np.sum(np.isfinite(arr) & (clipped_pred[pos] != arr)))
    return Evaluation(
        genome=base_eval.genome,
        stage=base_eval.stage,
        predicted=clipped_pred,
        clipped=clipped_cnt,
        fit=dict(base_eval.fit),
        raw_predicted=raw,
    )


# ---- Synthetic Multi-Domain Fixture Generators ----


def _build_usgs_fixture(root: Path, stations: tuple[str, ...] = USGS_STATIONS, days: int = 90) -> Path:
    """Write realistic 15-min UTC USGS CSVs spanning US spring-forward DST with sentinels & optional dam release."""

    # Start 2024-02-20 UTC so 90 days crosses US spring-forward DST (2024-03-10 07:00 UTC)!
    start_utc = datetime(2024, 2, 20, 0, 0, tzinfo=UTC)
    n_hours = days * 24
    for s_idx, station in enumerate(stations):
        rng = np.random.default_rng(1000 + s_idx)
        st_dir = root / station
        st_dir.mkdir(parents=True, exist_ok=True)
        has_dam = station == "USGS_01463500"

        hours = np.arange(n_hours, dtype=np.float64)
        hour_of_day = hours % 24.0
        doy = (50.0 + hours / 24.0) % 365.25
        annual = np.sin(2.0 * np.pi * (doy - 95.0) / 365.25)

        air_t = (
            14.0
            + 7.5 * annual
            + 5.5 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)
            + rng.normal(0, 0.8, n_hours)
        )
        solar = np.maximum(0.0, 720.0 * np.sin(np.pi * (hour_of_day - 6.0) / 12.0)) * (0.75 + 0.25 * annual)
        solar = np.where((hour_of_day >= 6.0) & (hour_of_day <= 18.0), solar, 0.0)

        # Realistic storm precipitation pulses
        precip = np.zeros(n_hours, dtype=np.float64)
        storm_starts = rng.choice(np.arange(24, n_hours - 24), size=max(6, days // 8), replace=False)
        for st in storm_starts:
            dur = int(rng.integers(3, 9))
            precip[st : st + dur] += rng.uniform(3.0, 14.0, size=dur)

        # Optional upstream dam release schedule (only on USGS_01463500)
        dam_rel_log = np.zeros(n_hours, dtype=np.float64)
        if has_dam:
            dam_rel_log = 3.2 + 0.55 * np.sin(2.0 * np.pi * hours / 168.0) + rng.normal(0, 0.15, n_hours)
            for pulse in range(120, n_hours - 36, 180):
                dam_rel_log[pulse : pulse + 18] += 1.0
            dam_rel_log = np.clip(dam_rel_log, 0.5, 8.0)

        # Coupled physical river dynamics: T_w, DO (Henry's law + photosynthesis), log1p(Q)
        tw = np.zeros(n_hours, dtype=np.float64)
        do = np.zeros(n_hours, dtype=np.float64)
        lq = np.zeros(n_hours, dtype=np.float64)
        tw[0] = 12.0 + 0.4 * s_idx
        lq[0] = 3.2 + 0.1 * s_idx
        do[0] = float(do_saturation_mg_l(tw[0])) * 0.96
        for t in range(1, n_hours):
            tw[t] = np.clip(
                0.86 * tw[t - 1]
                + 0.14 * (air_t[t] + 0.004 * solar[t])
                + rng.normal(0, 0.15),
                1.0,
                34.0,
            )
            sat_t = float(do_saturation_mg_l(tw[t]))
            diel_photo = 0.0020 * solar[t] - 0.35
            do[t] = np.clip(
                0.78 * do[t - 1] + 0.22 * (sat_t + diel_photo - 0.12 * (air_t[t] - tw[t])) + rng.normal(0, 0.12),
                1.0,
                min(22.0, 1.45 * sat_t),
            )
            dam_term = 0.42 * dam_rel_log[t] if has_dam else 0.42 * (3.0 + 0.08 * s_idx)
            lq[t] = np.clip(
                0.58 * lq[t - 1] + dam_term + 0.065 * precip[t] + 0.03 * precip[max(0, t - 1)] + rng.normal(0, 0.06),
                0.5,
                10.5,
            )

        q_cfs = np.expm1(lq) / CFS_TO_CMS
        stage_ft = 4.0 + 1.5 * lq

        # Write 15-min rows on USGS_01463500 (including DST transition offsets & USGS sentinels) and 1h on others
        use_15m = station == "USGS_01463500"
        with (st_dir / "water_quality.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["datetime", "00010", "00300", "00060", "00065"])
            for t in range(n_hours):
                base_dt = start_utc + timedelta(hours=t)
                sub_offsets = (0, 15, 30, 45) if use_15m else (0,)
                for sub_idx, mins in enumerate(sub_offsets):
                    dt = base_dt + timedelta(minutes=mins)
                    # Format spring-forward window with explicit EST (-05:00) / EDT (-04:00) offsets
                    if use_15m and dt.month == 3 and dt.day == 10:
                        if dt.hour < 7:
                            stamp = (dt - timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%S-05:00")
                        else:
                            stamp = (dt - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%S-04:00")
                    else:
                        stamp = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    # Inject USGS sentinel tokens into sub-step 3 of hour 100 (other 3 sub-steps valid!)
                    if use_15m and t == 100 and sub_idx == 3:
                        w.writerow([stamp, "Ice", "Eqp", "-999999", "Dry"])
                    else:
                        w.writerow([
                            stamp,
                            f"{tw[t]:.4f}",
                            f"{do[t]:.4f}",
                            f"{q_cfs[t]:.4f}",
                            f"{stage_ft[t]:.4f}",
                        ])

        with (st_dir / "weather.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["datetime", "air_temperature", "precipitation", "solar_radiation"])
            for t in range(n_hours):
                stamp = (start_utc + timedelta(hours=t)).strftime("%Y-%m-%dT%H:%M:%SZ")
                w.writerow([stamp, f"{air_t[t]:.4f}", f"{precip[t]:.4f}", f"{solar[t]:.4f}"])

        if has_dam:
            with (st_dir / "dam_release.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["datetime", "upstream_release_log1p"])
                for t in range(n_hours):
                    stamp = (start_utc + timedelta(hours=t)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    w.writerow([stamp, f"{dam_rel_log[t]:.4f}"])
    return root


def _build_neon_fixture(root: Path, days: int = 240) -> Path:
    """Write real-format NEON EFI `aquatics-targets.csv.gz` (10 chla sites + wadeable POSE) + Kelvin NOAA GEFS."""

    root.mkdir(parents=True, exist_ok=True)
    start = datetime(2023, 1, 1, tzinfo=UTC)
    all_sites = [*NEON_CHLA_SITES, "NEON_POSE"]

    target_rows: list[tuple[str, str, str, str]] = []
    gefs_rows: list[tuple[str, str, str, str, str, str]] = []

    for s_idx, full_site in enumerate(all_sites):
        rng = np.random.default_rng(2000 + s_idx)
        short_code = full_site.removeprefix("NEON_")
        has_chla = full_site in NEON_CHLA_SITES

        d = np.arange(days, dtype=np.float64)
        annual = np.sin(2.0 * np.pi * (d - 105.0) / 365.25)
        air_t = 16.0 - 0.5 * s_idx + 9.0 * annual + rng.normal(0, 2.5, days)
        solar = np.clip(190.0 + 95.0 * annual + rng.normal(0, 35.0, days), 25.0, 360.0)
        precip_mm_d = np.where(rng.random(days) < 0.25, rng.exponential(8.0, days), 0.0)
        wind = np.clip(3.2 + rng.normal(0, 1.1, days), 0.3, 15.0)

        tw = np.zeros(days, dtype=np.float64)
        do = np.zeros(days, dtype=np.float64)
        chla = np.zeros(days, dtype=np.float64)
        tw[0] = max(1.0, air_t[0] - 1.0)
        do[0] = float(do_saturation_mg_l(tw[0])) * 0.98
        chla[0] = 8.0 + 0.5 * s_idx
        for t in range(1, days):
            tw[t] = np.clip(0.68 * tw[t - 1] + 0.32 * air_t[t] + 0.01 * solar[t] - 1.5 + rng.normal(0, 0.4), 0.5, 36.0)
            sat_t = float(do_saturation_mg_l(tw[t]))
            do[t] = np.clip(
                0.55 * do[t - 1] + 0.45 * (sat_t - 0.06 * (air_t[t] - tw[t]) + 0.004 * solar[t] - 0.6)
                + rng.normal(0, 0.22),
                1.0,
                min(22.0, 1.45 * sat_t),
            )
            chla[t] = np.clip(
                0.62 * chla[t - 1] + 0.045 * solar[t] + 0.12 * max(0.0, tw[t] - 5.0) - 2.0 + rng.normal(0, 0.7),
                0.5,
                120.0,
            )

        for t in range(days):
            date_str = (start + timedelta(days=t)).strftime("%Y-%m-%d")
            target_rows.append((date_str, short_code, "temperature", f"{tw[t]:.4f}"))
            target_rows.append((date_str, short_code, "oxygen", f"{do[t]:.4f}"))
            if has_chla:
                target_rows.append((date_str, short_code, "chla", f"{chla[t]:.4f}"))

            # Emit real-format NOAA GEFS long rows (2 ensemble members, Kelvin temp, kg m-2 s-1 precip flux)
            for h in range(1, 8):
                if t + h >= days:
                    continue
                valid_str = (start + timedelta(days=t + h)).strftime("%Y-%m-%d")
                lead_scale = 0.4 + 0.25 * h
                for ens in (0, 1):
                    sign = 1.0 if ens == 0 else -1.0
                    t_kelvin = air_t[t + h] + 273.15 + sign * 0.15 * lead_scale + rng.normal(0, 0.25 * lead_scale)
                    sol_fc = max(0.0, solar[t + h] + rng.normal(0, 5.0 * lead_scale))
                    p_flux = max(0.0, precip_mm_d[t + h] + rng.normal(0, 0.5 * lead_scale)) / 86400.0
                    w_fc = max(0.1, wind[t + h] + rng.normal(0, 0.2 * lead_scale))
                    gefs_rows.append((date_str, valid_str, short_code, "air_temperature", str(ens), f"{t_kelvin:.4f}"))
                    gefs_rows.append((
                        date_str, valid_str, short_code,
                        "surface_downwelling_shortwave_flux_in_air", str(ens), f"{sol_fc:.4f}",
                    ))
                    gefs_rows.append((date_str, valid_str, short_code, "precipitation_flux", str(ens), f"{p_flux:.8f}"))
                    gefs_rows.append((date_str, valid_str, short_code, "wind_speed", str(ens), f"{w_fc:.4f}"))

    with gzip.open(root / "aquatics-targets.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["datetime", "site_id", "variable", "observation"])
        w.writerows(target_rows)

    with gzip.open(root / "gefs_forecasts.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reference_datetime", "datetime", "site_id", "variable", "parameter", "prediction"])
        w.writerows(gefs_rows)
    return root


def _build_resopsus_fixture(
    root: Path,
    reservoirs: tuple[str, ...] = (
        "RES_SHASTA",
        "RES_FONTANA",
        "RES_GRAND_COULEE",
        "RES_GLEN_CANYON",
        "RES_GARRISON",
        "RES_BUFORD",
        "RES_OROVILLE",
        "RES_ELEPHANT_BUTTE",
        "RES_FOLSOM",
        "RES_HOOVER",
    ),
    days: int = 240,
) -> Path:
    """Write realistic daily ResOpsUS + Caravan/CARS tables with mass balance & flood-release confounding."""

    start = datetime(2020, 1, 1)
    for r_idx, res_id in enumerate(reservoirs):
        rng = np.random.default_rng(3000 + r_idx)
        rdir = root / res_id
        rdir.mkdir(parents=True, exist_ok=True)

        d = np.arange(days, dtype=np.float64)
        annual = np.sin(2.0 * np.pi * (d - 100.0) / 365.25)
        precip = np.where(rng.random(days) < 0.28, rng.exponential(14.0, days), 0.0)
        air_t = 12.0 + 10.0 * annual + rng.normal(0, 2.5, days)
        pet = np.clip(3.0 + 2.2 * annual + 0.08 * air_t + rng.normal(0, 0.3, days), 0.2, 12.0)
        swe = np.clip(40.0 * np.maximum(0.0, -annual) + rng.normal(0, 3.0, days), 0.0, 200.0)
        soil_m = np.clip(0.28 + 0.08 * np.tanh(precip / 20.0), 0.05, 0.6)

        inflow = np.zeros(days, dtype=np.float64)
        outflow = np.zeros(days, dtype=np.float64)
        storage = np.zeros(days, dtype=np.float64)
        evap = np.clip(0.12 + 0.08 * pet, 0.02, 2.5)

        inflow[0] = 120.0 + 15.0 * r_idx
        outflow[0] = 110.0 + 15.0 * r_idx
        storage[0] = 1800.0 + 150.0 * r_idx

        for t in range(1, days):
            melt = min(swe[t - 1], 3.5 * max(0.0, air_t[t]))
            inflow[t] = np.clip(
                0.55 * inflow[t - 1]
                + 5.5 * precip[t]
                + 2.2 * precip[max(0, t - 1)]
                + 1.4 * melt
                - 3.0 * pet[t]
                + 55.0
                + rng.normal(0, 6.0),
                10.0,
                5000.0,
            )
            # Closed-loop flood-operation confounding (outflow responds positively to inflow)
            # PLUS independent scheduled hydropower/irrigation release steps!
            sched_step = 45.0 * np.sin(2.0 * np.pi * t / 21.0) + rng.normal(0, 18.0)
            outflow[t] = np.clip(0.55 * outflow[t - 1] + 0.45 * inflow[t] + sched_step, 5.0, 5000.0)
            # Exact daily mass balance: ΔS = 0.0864 * (Q_in - Q_out) - E + small measurement noise
            storage[t] = np.clip(
                storage[t - 1] + SEC_PER_DAY_TO_MCM * (inflow[t] - outflow[t]) - evap[t] + rng.normal(0, 0.4),
                200.0,
                20000.0,
            )

        with (rdir / "reservoir.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "inflow_m3s", "storage_mcm", "outflow_m3s", "elevation_m", "evaporation_mcm"])
            for t in range(days):
                ds = (start + timedelta(days=t)).strftime("%Y-%m-%d")
                elev = 250.0 + 0.02 * storage[t]
                w.writerow([
                    ds, f"{inflow[t]:.4f}", f"{storage[t]:.4f}", f"{outflow[t]:.4f}", f"{elev:.4f}", f"{evap[t]:.4f}",
                ])

        with (rdir / "forcing.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "date", "precipitation_mm", "air_temperature_c",
                "pet_mm", "snow_water_eq_mm", "soil_moisture_frac",
            ])
            for t in range(days):
                ds = (start + timedelta(days=t)).strftime("%Y-%m-%d")
                w.writerow([
                    ds, f"{precip[t]:.4f}", f"{air_t[t]:.4f}", f"{pet[t]:.4f}", f"{swe[t]:.4f}", f"{soil_m[t]:.4f}",
                ])
    return root


def _build_jena_wwtp_fixture(root: Path, days: int = 45) -> Path:
    """Write 15-min UTC/offset-aware Jena WWTP CSV across spring-forward DST with PID confounding & spikes."""

    ep_dir = root / "WWTP_JENA_MAIN"
    ep_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4000)
    # Start 2024-03-01 UTC so 45 days crosses European/US spring-forward DST
    start_utc = datetime(2024, 3, 1, 0, 0, tzinfo=UTC)
    n_hours = days * 24

    hours = np.arange(n_hours, dtype=np.float64)
    hod = hours % 24.0
    diurnal = np.sin(2.0 * np.pi * (hod - 8.0) / 24.0)

    influent = np.clip(900.0 + 260.0 * diurnal + rng.normal(0, 35.0, n_hours), 300.0, 2500.0)
    wtemp = np.clip(14.5 + 0.6 * diurnal + rng.normal(0, 0.15, n_hours), 8.0, 24.0)

    do = np.zeros(n_hours, dtype=np.float64)
    nh4 = np.zeros(n_hours, dtype=np.float64)
    no3 = np.zeros(n_hours, dtype=np.float64)
    airflow = np.zeros(n_hours, dtype=np.float64)
    do[0], nh4[0], no3[0], airflow[0] = 2.4, 8.0, 9.5, 4200.0

    for t in range(1, n_hours):
        # Closed-loop PID raises airflow when NH4 rises, PLUS exogenous blower step overrides!
        override = 1600.0 if (t % 96 in range(20, 32)) else 0.0
        airflow[t] = np.clip(
            3200.0 + 180.0 * nh4[t - 1] + 1.1 * (influent[t] - 900.0) + override + rng.normal(0, 350.0),
            0.0,
            18000.0,
        )
        air_k = airflow[t] / 1000.0
        load_nh4 = 0.0045 * influent[t]
        nitrif = 0.42 * air_k * (nh4[t - 1] / (nh4[t - 1] + 2.5))
        do[t] = np.clip(0.55 * do[t - 1] + 0.68 * air_k - 0.18 * nitrif + rng.normal(0, 0.12), 0.2, 11.5)
        nh4[t] = np.clip(0.68 * nh4[t - 1] + load_nh4 - 0.85 * nitrif + rng.normal(0, 0.25), 0.2, 45.0)
        no3[t] = np.clip(0.72 * no3[t - 1] + 0.72 * nitrif - 0.45 + rng.normal(0, 0.22), 0.5, 45.0)

    with (ep_dir / "aeration.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "timestamp", "dissolved_oxygen", "ammonium_n", "nitrate_n", "water_temperature",
            "aeration_airflow", "influent_flow", "return_sludge_flow", "blower_power_kw",
            "air_header_pressure_mbar", "valve_opening_pct",
        ])
        for t in range(n_hours):
            base_dt = start_utc + timedelta(hours=t)
            for sub_idx, mins in enumerate((0, 15, 30, 45)):
                dt = base_dt + timedelta(minutes=mins)
                # Mix CET (+01:00) / CEST (+02:00) across Europe DST (2024-03-31 01:00 UTC)
                if dt.month == 3 and dt.day == 31:
                    if dt.hour < 1:
                        stamp = (dt + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S+01:00")
                    else:
                        stamp = (dt + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S+02:00")
                else:
                    stamp = dt.strftime("%Y-%m-%dT%H:%M:%SZ")

                # Hour 50: inject invalid out-of-range sub-step at sub_idx==3 (must be rejected pre-agg!)
                # Hour 60: 2 sub-steps active (>100), 2 sub-steps off (0) -> exact duty_cycle == 0.5!
                if t == 50 and sub_idx == 3:
                    w.writerow([stamp, "-5.0", "500.0", "250.0", "99.0", "-100.0", "-1.0", "0", "0", "0", "0"])
                    continue
                air_sub = (airflow[t] if sub_idx < 2 else 0.0) if t == 60 else airflow[t]
                w.writerow([
                    stamp,
                    f"{do[t]:.4f}",
                    f"{nh4[t]:.4f}",
                    f"{no3[t]:.4f}",
                    f"{wtemp[t]:.4f}",
                    f"{air_sub:.4f}",
                    f"{influent[t]:.4f}",
                    f"{0.6 * influent[t]:.4f}",
                    f"{0.025 * air_sub:.4f}",
                    "620.0",
                    f"{min(100.0, air_sub / 120.0):.2f}",
                ])
    return root


# ---- 1. P0-1: SuiteGates, Compare Suite, Probes/Diagnostics & Atlas ----


class SuiteGatesAndProbeGatingTests(unittest.TestCase):
    def test_v1_v2_default_suite_digests_unchanged_and_gates_body_clean(self) -> None:
        default_gate_suites = (
            "greenhouse.climate@1",
            "greenhouse.wide.climate@1",
            "greenhouse.wide.climate@2",
            "microcosm.community@1",
            "ecology.cross_domain@1",
            "ecology.all@1",
        )
        for sid in default_gate_suites:
            spec = suite_spec(sid)
            self.assertFalse(spec.gates.require_probes, sid)
            self.assertIsNone(spec.gates.max_diagnostic_violation_rate, sid)
            gb = gates_body(spec.gates)
            self.assertNotIn("require_probes", gb, sid)
            self.assertNotIn("max_diagnostic_violation_rate", gb, sid)

        v2_gated_suites = (
            "greenhouse.control.climate@1",
            "microcosm.control.world_model@1",
            "ecology.control.cross_domain@1",
        )
        for sid in v2_gated_suites:
            spec = suite_spec(sid)
            self.assertTrue(spec.gates.require_probes, sid)
            self.assertAlmostEqual(spec.gates.max_diagnostic_violation_rate or 0.0, 0.05, msg=sid)
            gb = gates_body(spec.gates)
            self.assertEqual(gb.get("require_probes"), True, sid)
            self.assertAlmostEqual(gb.get("max_diagnostic_violation_rate"), 0.05, msg=sid)

        # Enabling new fields enters gates_body and changes SuiteSpec.digest
        with tempfile.TemporaryDirectory() as tmp:
            base_toml = Path(tmp) / "base.toml"
            gated_toml = Path(tmp) / "gated.toml"
            bad_toml = Path(tmp) / "bad.toml"
            common = (
                'id = "test.suite.digest@1"\n'
                'title = "Digest test"\n'
                'train = ["greenhouse.agc2018.cucumber.control_climate@1"]\n'
                "holdout = []\n\n"
                "[gates]\n"
                'test = "t"\n'
                "min_delta = 0.005\n"
            )
            base_toml.write_text(common, encoding="utf-8")
            gated_toml.write_text(
                common + "require_probes = true\nmax_diagnostic_violation_rate = 0.05\n",
                encoding="utf-8",
            )
            bad_toml.write_text(common + "max_diagnostic_violation_rate = 1.5\n", encoding="utf-8")

            s_base = load_suite_spec(base_toml)
            s_gated = load_suite_spec(gated_toml)
            self.assertNotEqual(s_base.digest, s_gated.digest)
            self.assertEqual(gates_body(s_gated.gates)["require_probes"], True)
            self.assertAlmostEqual(gates_body(s_gated.gates)["max_diagnostic_violation_rate"], 0.05)
            with self.assertRaises(ConfigError):
                load_suite_spec(bad_toml)

    def test_compare_suite_rejects_probe_and_diagnostic_failures_including_pareto_bypass(self) -> None:
        pairs_good: list[TaskPair] = []
        pairs_bad_probe: list[TaskPair] = []
        pairs_bad_diag: list[TaskPair] = []
        pairs_skipped_probe: list[TaskPair] = []

        for idx in range(4):
            frame = synthetic_frame(days=40, seed=50 + idx)
            task = synthetic_task(id=f"syn_gate_{idx}@1", episodes=("A",))
            bench = synthetic_bench(task=task, frame=frame)
            naive_g = bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            inc = bench.evaluate(naive_g, "model_selection")
            cand = _improved_evaluation(inc, improve=0.35)

            pairs_good.append(TaskPair(
                task.id, (cand,), (inc,), group=f"g{idx}",
                probe_passed=True, probe_pass_rate=1.0, diagnostic_violation_rate=0.01,
            ))
            pairs_bad_probe.append(TaskPair(
                task.id, (cand,), (inc,), group=f"g{idx}",
                probe_passed=(idx != 2),
                probe_pass_rate=(1.0 if idx != 2 else 0.5),
                diagnostic_violation_rate=0.0,
                failed_probes=(("wrong_sign_probe",) if idx == 2 else ()),
            ))
            pairs_bad_diag.append(TaskPair(
                task.id, (cand,), (inc,), group=f"g{idx}",
                probe_passed=True, probe_pass_rate=1.0,
                diagnostic_violation_rate=(0.12 if idx == 1 else 0.01),
            ))
            pairs_skipped_probe.append(TaskPair(
                task.id, (cand,), (inc,), group=f"g{idx}",
                probe_passed=None, probe_pass_rate=None, diagnostic_violation_rate=0.0,
                probe_status="skipped_inactive",
            ))

        # 1) Default v1 gates ignore probe/diag flags (100% backward compatibility)
        default_gates = SuiteGates(min_delta=0.005, resamples=200)
        self.assertTrue(compare_suite(pairs_bad_probe, default_gates, "seed", deterministic=True).adopted)
        self.assertTrue(compare_suite(pairs_bad_diag, default_gates, "seed", deterministic=True).adopted)

        # 2) require_probes=True rejects wrong-signed candidate (and blocks deterministic Pareto bypass!)
        probe_gates = SuiteGates(
            min_delta=0.005, resamples=200, require_probes=True, max_diagnostic_violation_rate=0.05,
        )
        dec_ok = compare_suite(pairs_good, probe_gates, "seed", deterministic=True)
        self.assertTrue(dec_ok.adopted, dec_ok.reason)
        self.assertEqual(dec_ok.probe_failures, {})
        self.assertEqual(dec_ok.diagnostic_violations, {})

        for det in (False, True):
            dec_bad_p = compare_suite(pairs_bad_probe, probe_gates, "seed", deterministic=det)
            self.assertFalse(dec_bad_p.adopted)
            self.assertTrue(dec_bad_p.reason.startswith("probe_gate_failed:"), dec_bad_p.reason)
            self.assertEqual(dec_bad_p.probe_failures, {"syn_gate_2@1": ["wrong_sign_probe"]})

            dec_bad_d = compare_suite(pairs_bad_diag, probe_gates, "seed", deterministic=det)
            self.assertFalse(dec_bad_d.adopted)
            self.assertTrue(dec_bad_d.reason.startswith("diagnostic_violation_above_cap:"), dec_bad_d.reason)
            self.assertAlmostEqual(dec_bad_d.diagnostic_violations["syn_gate_1@1"], 0.12)

        # 3) Legitimately skipped_inactive probes do NOT falsely block
        dec_skip = compare_suite(pairs_skipped_probe, probe_gates, "seed", deterministic=True)
        self.assertTrue(dec_skip.adopted, dec_skip.reason)

        # 4) Missing/unexecuted probes (probe_passed=None without skipped_inactive) FAIL CLOSED
        pairs_missing_probe = [
            TaskPair(p.task, p.candidate, p.incumbent, group=p.group, probe_passed=None, diagnostic_violation_rate=0.0)
            for p in pairs_skipped_probe
        ]
        dec_miss = compare_suite(pairs_missing_probe, probe_gates, "seed", deterministic=True)
        self.assertFalse(dec_miss.adopted)
        self.assertTrue(dec_miss.reason.startswith("probe_gate_failed:"), dec_miss.reason)

    def test_summarize_probes_and_extract_diagnostic_violation_rate(self) -> None:
        rep_skip = {"summary": {"total": 2, "passed": 0, "failed": 0, "skipped": 2, "failed_probes": []}}
        s_skip = summarize_probes(rep_skip)
        assert s_skip is not None
        self.assertIsNone(s_skip["probe_passed"])
        self.assertIsNone(s_skip["probe_pass_rate"])

        rep_fail = {"summary": {"total": 3, "passed": 2, "failed": 1, "skipped": 0, "failed_probes": ["p_bad"]}}
        s_fail = summarize_probes(rep_fail)
        assert s_fail is not None
        self.assertFalse(s_fail["probe_passed"])
        self.assertAlmostEqual(s_fail["probe_pass_rate"], round(2 / 3, 4))
        self.assertEqual(s_fail["failed_probes"], ["p_bad"])

        diag_rep = {
            "diagnostics": {
                "d1": {
                    "passed": False,
                    "pre_clip_bounds": {"n": 100, "violation_rate": 0.07},
                    "post_clip_bounds": {"n": 100, "violation_rate": 0.99},  # MUST be ignored!
                    "uninoculated": {"n_uninoculated": 0, "violation_rate": 1.0},  # MUST be ignored!
                    "horizons": {1: {"violation_rate": 0.88}},  # MUST be ignored!
                },
                "d2": {"passed": True, "violation_rate": 0.02},
            }
        }
        self.assertAlmostEqual(extract_diagnostic_violation_rate(diag_rep), 0.07)
        dsum = summarize_diagnostics(diag_rep)
        assert dsum is not None
        self.assertFalse(dsum["passed"])
        self.assertAlmostEqual(dsum["violation_rate"], 0.07)

    def test_run_program_counterfactual_probes_forbids_sealed_and_checks_signs(self) -> None:
        frame = synthetic_frame(days=40, seed=7)
        task = synthetic_task(
            id="syn_probe@1",
            known_future_roles=("action",),
            probes=(
                {
                    "name": "x_to_y_pos",
                    "column": "x",
                    "delta": 5.0,
                    "target": "y",
                    "expected_sign": 1,
                    "min_compliance": 0.8,
                },
            ),
        )
        bench = synthetic_bench(task=task, frame=frame)
        rt = _dummy_runtime()
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp) / "prog"
            prog.mkdir()
            (prog / "predictor.py").write_text("# stub\n", encoding="utf-8")

            # Strictly forbids sealed stages!
            for sealed in ("validation", "final_test"):
                with self.assertRaises(PermissionError):
                    run_program_counterfactual_probes(bench, prog, sealed, rt)

            # Right-signed mock predictor -> probe_passed=True
            def _fake_good_run(_pdir, stream, _spec, _rt, **_kw) -> Run:
                n_ask = stream.ask.size
                fut_x = stream.stage_future[stream.ask, :, 0]  # (n_ask, max_h)
                pred = np.zeros((1, len(task.horizons), n_ask), dtype=np.float64)
                for hi, h in enumerate(task.horizons):
                    pred[0, hi, :] = 20.0 + 0.5 * fut_x[:, h - 1]
                return Run(predicted=pred, status="ok", errors=[], fit_seconds=0.01, seconds=0.02, stderr="")

            with mock.patch("ecogym.evolution.evolver.run_predictor", side_effect=_fake_good_run):
                good = run_program_counterfactual_probes(bench, prog, "calibration_uq", rt, sample_size=16)
            assert good is not None
            self.assertTrue(good["probe_passed"])
            self.assertEqual(good["failed_probes"], [])

            # Wrong-signed mock predictor -> probe_passed=False
            def _fake_bad_run(_pdir, stream, _spec, _rt, **_kw) -> Run:
                n_ask = stream.ask.size
                fut_x = stream.stage_future[stream.ask, :, 0]
                pred = np.zeros((1, len(task.horizons), n_ask), dtype=np.float64)
                for hi, h in enumerate(task.horizons):
                    pred[0, hi, :] = 20.0 - 0.5 * fut_x[:, h - 1]
                return Run(predicted=pred, status="ok", errors=[], fit_seconds=0.01, seconds=0.02, stderr="")

            with mock.patch("ecogym.evolution.evolver.run_predictor", side_effect=_fake_bad_run):
                bad = run_program_counterfactual_probes(bench, prog, "calibration_uq", rt, sample_size=16)
            assert bad is not None
            self.assertFalse(bad["probe_passed"])
            self.assertEqual(bad["failed_probes"], ["x_to_y_pos"])

            # Crashing mock predictor (status="error", all-NaN) MUST fail closed, NOT return probe_passed=None!
            def _fake_crash_run(_pdir, stream, _spec, _rt, **_kw) -> Run:
                n_ask = stream.ask.size
                pred = np.full((1, len(task.horizons), n_ask), np.nan, dtype=np.float64)
                return Run(predicted=pred, status="error", errors=["boom"], fit_seconds=0.01, seconds=0.02, stderr="")

            with mock.patch("ecogym.evolution.evolver.run_predictor", side_effect=_fake_crash_run):
                crashed = run_program_counterfactual_probes(bench, prog, "calibration_uq", rt, sample_size=16)
            assert crashed is not None
            self.assertFalse(crashed["probe_passed"], "crashing probe run must fail closed, not skip!")
            self.assertIn("probe_run_error", crashed["failed_probes"])

            # Verify probe_failure_summary & Evolution._task_pair_v2_metadata fail closed on probe runtime exceptions
            fail_sum = probe_failure_summary(bench, "probe_error_RuntimeError")
            self.assertFalse(fail_sum["probe_passed"])
            self.assertEqual(fail_sum["failed_probes"], ["probe_error_RuntimeError"])

            fake_evo = object.__new__(Evolution)
            fake_evo.benches = {task.id: bench}
            fake_evo.config = types.SimpleNamespace(limits=None)
            fake_evo.cancel = None
            fake_evo._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]
            cand_harness = types.SimpleNamespace(root=Path(tmp))
            tpl_dir = Path(tmp) / "template"
            tpl_dir.mkdir()
            (tpl_dir / "predictor.py").write_text("# stub\n", encoding="utf-8")
            naive_g = bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            ev_sel = bench.evaluate(naive_g, "model_selection")
            entry = {"scored_start": True, "program_digest": "d1"}
            with (
                mock.patch("ecogym.evolution.loop.discover_runtime", return_value=rt),
                mock.patch(
                    "ecogym.evolution.loop.run_program_counterfactual_probes",
                    side_effect=RuntimeError("sandbox probe crash"),
                ),
            ):
                meta = fake_evo._task_pair_v2_metadata(
                    task, [entry], [ev_sel], cand_harness, run_id="r1", generation=1,
                )
            self.assertFalse(meta["probe_passed"])
            self.assertEqual(meta["failed_probes"], ("probe_error_RuntimeError",))

    def test_atlas_dynamic_max_lines_and_visible_known_future_probing_zero_leakage(self) -> None:
        self.assertEqual(atlas_max_lines(1), ATLAS_MAX_LINES)
        self.assertEqual(atlas_max_lines(3), ATLAS_MAX_LINES)
        self.assertEqual(atlas_max_lines(4), 102)
        self.assertEqual(atlas_max_lines(5), 120)
        self.assertEqual(atlas_max_lines(20), ATLAS_MAX_LINES_CAP)

        # Build a synthetic frame where known-future x strongly drives y(t+h)
        frame = synthetic_frame(days=60, seed=11)
        task = synthetic_task(id="syn_atlas_kf@1", known_future_roles=("action",))
        bench = synthetic_bench(task=task, frame=frame)
        naive_g = bench.genome({
            "solver": "recipe_ridge@1",
            "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
        })
        uq_eval = bench.evaluate(naive_g, "calibration_uq")

        # Also build a poisoned copy where model_selection + validation + final_test rows are corrupted
        sel_start = bench.partitions.intervals["model_selection"]["A"][0]
        poison_y = frame.columns["y"].copy()
        poison_x = frame.columns["x"].copy()
        ep_rows = frame.episode_rows("A")
        ep_t = frame.time[ep_rows]
        hidden_mask = ep_t >= sel_start
        p_y_ep = poison_y[ep_rows].copy()
        p_x_ep = poison_x[ep_rows].copy()
        p_y_ep[hidden_mask] = 99999.0
        p_x_ep[hidden_mask] = -99999.0
        poison_frame = Frame.build(
            "synthetic",
            "1h",
            [("A", ep_t, {"y": p_y_ep, "x": p_x_ep})],
            frame.specs,
        )
        poison_bench = Bench(task, poison_frame, optimization=["A"])
        poison_uq = poison_bench.evaluate(naive_g, "calibration_uq")

        atlas_clean = build_data_atlas(
            [task],
            {task.id: bench},
            local_evals={task.id: uq_eval},
        )
        atlas_poison = build_data_atlas(
            [task],
            {task.id: poison_bench},
            local_evals={task.id: poison_uq},
        )

        self.assertIn("known_future", atlas_clean.residual_stats)
        self.assertTrue(atlas_clean.residual_stats["known_future"])
        self.assertIn("已知未来协变量与目标相关", atlas_clean.markdown)
        self.assertLessEqual(len(atlas_clean.markdown.splitlines()), atlas_max_lines(1))
        # Bit-identical despite poisoning model_selection/validation/final_test -> strict zero leakage!
        self.assertEqual(atlas_clean.markdown, atlas_poison.markdown)
        self.assertEqual(atlas_clean.residual_stats, atlas_poison.residual_stats)


# ---- 2. P0-2: Mode B Cross-Domain Standalone Trainer Fixes ----


class ModeBCrossDomainStandaloneTests(unittest.TestCase):
    @staticmethod
    def _make_heterogeneous_prefix_items() -> list[dict[str, Any]]:
        rng = np.random.default_rng(77)
        # Task 1: Hourly (season_steps=24, horizons=[1, 6, 24]) with action + weather + 3D NWP future
        n1 = 240
        h1 = np.arange(n1, dtype=np.float64)
        phase1 = 2.0 * np.pi * (h1 % 24.0) / 24.0
        act1 = 35.0 + 10.0 * np.sin(phase1) + rng.normal(0, 1.5, n1)
        env1 = 15.0 + 4.0 * np.cos(phase1) + rng.normal(0, 0.5, n1)
        y1 = 22.0 + 5.0 * np.sin(phase1 - 0.3) + 0.15 * act1 + 0.2 * env1 + rng.normal(0, 0.25, n1)
        fut1 = np.full((n1, 24, 2), np.nan, dtype=np.float64)
        for t in range(n1):
            for k in range(1, 25):
                if t + k < n1:
                    fut1[t, k - 1, 0] = act1[t + k]
                    fut1[t, k - 1, 1] = env1[t + k] + rng.normal(0, 0.2)
        item1 = {
            "task_id": "domain_a.hourly@1",
            "stage": "calibration_fit_prefix",
            "step": "1h",
            "columns": ["temp_a", "act_a", "env_a"],
            "time": np.arange(10_000, 10_000 + n1, dtype=np.int64),
            "values": np.column_stack([y1, act1, env1]),
            "future_columns": ["act_a", "nwp_env_a"],
            "fit_future": fut1,
            "spec": {
                "task": "domain_a.hourly@1",
                "targets": ["temp_a"],
                "horizons": [1, 6, 24],
                "season_steps": 24,
                "columns": [
                    {"name": "temp_a", "role": "state"},
                    {"name": "act_a", "role": "action"},
                    {"name": "env_a", "role": "weather"},
                ],
                "known_future_columns": ["act_a", "nwp_env_a"],
                "known_future_specs": [
                    {"name": "act_a", "role": "action"},
                    {"name": "nwp_env_a", "role": "weather_forecast"},
                ],
                "future_pairings": {"nwp_env_a": "env_a"},
            },
        }

        # Task 2: Daily (season_steps=1, horizons=[1, 3, 7]) with completely disjoint columns!
        n2 = 160
        act2 = rng.uniform(0.0, 0.4, n2)
        env2 = 100.0 + 30.0 * np.sin(2.0 * np.pi * np.arange(n2) / 30.0) + rng.normal(0, 5.0, n2)
        y2 = np.zeros(n2, dtype=np.float64)
        y2[0] = 5.0
        for t in range(1, n2):
            y2[t] = 0.85 * y2[t - 1] + 0.01 * env2[t] - 2.0 * act2[t - 1] + 0.5 + rng.normal(0, 0.1)
        fut2 = np.full((n2, 7, 1), np.nan, dtype=np.float64)
        for t in range(n2):
            for k in range(1, 8):
                if t + k < n2:
                    fut2[t, k - 1, 0] = act2[t + k]
        item2 = {
            "task_id": "domain_b.daily@1",
            "stage": "calibration_fit_prefix",
            "step": "1d",
            "columns": ["bio_b", "dil_b", "light_b"],
            "time": np.arange(40_000, 40_000 + n2, dtype=np.int64),
            "values": np.column_stack([y2, act2, env2]),
            "future_columns": ["dil_b"],
            "fit_future": fut2,
            "spec": {
                "task": "domain_b.daily@1",
                "targets": ["bio_b"],
                "horizons": [1, 3, 7],
                "season_steps": 1,
                "columns": [
                    {"name": "bio_b", "role": "state"},
                    {"name": "dil_b", "role": "action"},
                    {"name": "light_b", "role": "environment"},
                ],
                "known_future_columns": ["dil_b"],
                "known_future_specs": [{"name": "dil_b", "role": "action"}],
                "future_pairings": {},
            },
        }
        return [item1, item2]

    def test_heterogeneous_per_task_season_and_role_semantic_exog_future_tabular(self) -> None:
        prefix_items = self._make_heterogeneous_prefix_items()
        payload, channel_indep, schema = EvolverTools._prepare_standalone_train_data(
            prefix_items, is_sequence=False, feature_schema={},
        )
        self.assertTrue(channel_indep)
        self.assertTrue(schema.get("has_seasonal_features"))
        self.assertTrue(schema.get("per_task_season"))
        self.assertEqual(schema["season_steps_by_task"]["domain_a.hourly@1"], 24)
        self.assertEqual(schema["season_steps_by_task"]["domain_b.daily@1"], 1)
        self.assertEqual(schema["seasonal_horizons_by_task"]["domain_b.daily@1"], [])
        self.assertIn(6, schema["seasonal_horizons_by_task"]["domain_a.hourly@1"])

        self.assertTrue(schema.get("role_semantic_exog"))
        self.assertTrue(schema.get("role_semantic_future"))
        self.assertTrue(schema.get("column_agnostic"))

        X_train = payload["X_train"]
        # V2 tabular_features: 9 lag + 4 season + 16 role exog + (1 action + 1 env + 0 state + 0 other)*3 = 35
        self.assertEqual(schema.get("role_future_slots"), {"action": 1, "environment": 1, "state": 0, "other": 0})
        self.assertEqual(X_train.shape[1], 35)
        self.assertTrue(np.all(np.isfinite(X_train)))
        self.assertGreater(float(np.std(X_train[:, 13:29])), 1e-3, "role_semantic_exog must be active")
        self.assertGreater(float(np.std(X_train[:, 29:35])), 1e-3, "role_semantic_future must be active")

        # Verify rendered predictor.py matches exact training feature width on S=24, S=1, AND unseen LODO!
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "probe"
            EvolverTools._render_artifact_probe_template(
                tdir,
                artifact_digest="abc123",
                kind="ridge_mlp",
                alias="probe_tab",
                is_sequence=False,
                channel_independent=True,
                feature_schema=schema,
            )
            code = (tdir / "predictor.py").read_text(encoding="utf-8")

            captured_X: list[np.ndarray] = []

            def _fake_predict_artifact(_dig: str, body: dict[str, Any], **_kw: Any) -> np.ndarray:
                X = np.asarray(body["X_test"], dtype=np.float64)
                captured_X.append(X.copy())
                # Linear sensitivity on action future slot (col 29 = action fz, col 30 = action fdz)
                return 0.05 * X[:, 29] + 0.1 * X[:, 30]

            stub_mod = types.ModuleType("ecogym_models")
            stub_mod.predict_artifact = _fake_predict_artifact  # type: ignore[attr-defined]
            ns: dict[str, Any] = {}
            with mock.patch.dict(sys.modules, {"ecogym_models": stub_mod}):
                exec(compile(code, "predictor.py", "exec"), ns)
                Predictor = ns["Predictor"]

                # 1) Daily S=1 task: seasonal feature slots [9:13] MUST be strictly 0.0!
                daily_spec = prefix_items[1]["spec"]
                p_daily = Predictor(daily_spec)
                vals_d = prefix_items[1]["values"]
                hist_d = _MiniFrame({"bio_b": vals_d[:, 0], "dil_b": vals_d[:, 1], "light_b": vals_d[:, 2]})
                p_daily.fit(hist_d, future={"dil_b": prefix_items[1]["fit_future"][:, :, 0]})
                out_d = p_daily.forecast(hist_d, future=_MiniFrame({"dil_b": np.full(7, 0.3)}))
                self.assertEqual(len(out_d["bio_b"]), 3)
                self.assertTrue(np.all(np.isfinite(out_d["bio_b"])))
                self.assertEqual(captured_X[-1].shape, (3, 35))
                self.assertTrue(np.allclose(captured_X[-1][:, 9:13], 0.0), "S=1 task must zero-pad seasonal slots")

                # 2) Unseen LODO domain (brand-new columns, season_steps=24): exact width 35 & future-sensitive!
                lodo_spec = {
                    "task": "unseen.lodo.bioreactor@1",
                    "targets": ["do_lodo"],
                    "horizons": [1, 6, 24],
                    "season_steps": 24,
                    "columns": [
                        {"name": "do_lodo", "role": "state"},
                        {"name": "air_lodo", "role": "action"},
                        {"name": "load_lodo", "role": "exogenous"},
                    ],
                    "known_future_columns": ["air_lodo"],
                    "known_future_specs": [{"name": "air_lodo", "role": "action"}],
                    "future_pairings": {},
                }
                p_lodo = Predictor(lodo_spec)
                rng = np.random.default_rng(99)
                n_l = 80
                hist_l = _MiniFrame({
                    "do_lodo": 3.0 + np.sin(np.arange(n_l) * 2 * np.pi / 24.0),
                    "air_lodo": 4000.0 + rng.normal(0, 400.0, n_l),
                    "load_lodo": 900.0 + rng.normal(0, 100.0, n_l),
                })
                p_lodo.fit(hist_l, future={"air_lodo": np.full((n_l, 24), 4000.0)})
                out_lo = p_lodo.forecast(hist_l, future=_MiniFrame({"air_lodo": np.full(24, 3000.0)}))
                out_hi = p_lodo.forecast(hist_l, future=_MiniFrame({"air_lodo": np.full(24, 6000.0)}))
                self.assertEqual(captured_X[-1].shape, (3, 35))
                self.assertTrue(np.all(np.isfinite(out_hi["do_lodo"])))
                self.assertGreater(out_hi["do_lodo"][0], out_lo["do_lodo"][0])

    def test_heterogeneous_sequence_role_semantic_channels_and_single_domain_parity(self) -> None:
        prefix_items = self._make_heterogeneous_prefix_items()
        payload, ch_ind, schema = EvolverTools._prepare_standalone_train_data(
            prefix_items, is_sequence=True, feature_schema={},
        )
        self.assertTrue(ch_ind)
        self.assertTrue(schema.get("role_semantic_exog"))
        self.assertTrue(schema.get("role_semantic_future"))
        # 1 target + 4 role_exog + 12 multi-horizon role_future ([h1, mean, far] x 4) = 17 channels
        for hist in payload["histories"]:
            self.assertEqual(hist.shape[1], 17)
            self.assertTrue(np.all(np.isfinite(hist)))

        # Verify sequence rendered template sends width 17 on unseen LODO task & reacts to h>1 future
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "seq_probe"
            EvolverTools._render_artifact_probe_template(
                tdir,
                artifact_digest="seq123",
                kind="linear_seq",
                alias="probe_seq",
                is_sequence=True,
                channel_independent=True,
                feature_schema=schema,
            )
            code = (tdir / "predictor.py").read_text(encoding="utf-8")
            seen_arrs: list[np.ndarray] = []

            def _fake_seq_predict(
                _dig: str, body: dict[str, Any], *, spec: dict[str, Any], **_kw: Any,
            ) -> dict[str, list[float]]:
                arr = np.asarray(body["history_tail"], dtype=np.float64)
                seen_arrs.append(arr.copy())
                return {"y": [float(arr[-1, 0]) for _ in spec["horizons"]]}

            stub_mod = types.ModuleType("ecogym_models")
            stub_mod.predict_artifact = _fake_seq_predict  # type: ignore[attr-defined]
            ns: dict[str, Any] = {}
            with mock.patch.dict(sys.modules, {"ecogym_models": stub_mod}):
                exec(compile(code, "predictor.py", "exec"), ns)
                p = ns["Predictor"](prefix_items[1]["spec"])
                v = prefix_items[1]["values"]
                hf = _MiniFrame({"bio_b": v[:, 0], "dil_b": v[:, 1], "light_b": v[:, 2]})
                p.fit(hf, future={"dil_b": prefix_items[1]["fit_future"][:, :, 0]})
                out_a = p.forecast(hf, future=_MiniFrame({"dil_b": np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])}))
                out_b = p.forecast(hf, future=_MiniFrame({"dil_b": np.array([0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9])}))
                self.assertEqual(seen_arrs[-1].shape[1], 17)
                self.assertTrue(np.all(np.isfinite(out_a["bio_b"])))
                self.assertTrue(np.all(np.isfinite(out_b["bio_b"])))
                # Perturbing h>1 while holding h=1 fixed MUST change multi-horizon future channels!
                self.assertAlmostEqual(seen_arrs[-2][-1, 5], seen_arrs[-1][-1, 5], places=12)
                self.assertGreater(seen_arrs[-1][-1, 6], seen_arrs[-2][-1, 6])
                self.assertGreater(seen_arrs[-1][-1, 7], seen_arrs[-2][-1, 7])

        # Homogeneous single-domain suite without fit_future keeps exact shared_exog (no role_semantic_exog)
        homog_item = dict(prefix_items[0])
        homog_item.pop("fit_future", None)
        homog_item.pop("future_columns", None)
        _, _, h_schema = EvolverTools._prepare_standalone_train_data(
            [homog_item], is_sequence=False, feature_schema={},
        )
        self.assertFalse(h_schema.get("role_semantic_exog", False))
        self.assertEqual(h_schema["shared_exog"], ["act_a", "env_a"])
        self.assertEqual(h_schema.get("season_steps"), 24)


# ---- 3. Aquatics Domain E2E Tests (USGS 1h UTC + NEON EFI 1d + NOAA GEFS) ----


class AquaticsDomainE2ETests(unittest.TestCase):
    def test_usgs_river_hourly_utc_dst_clean_optional_release_probes_and_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_usgs_fixture(Path(tmp) / "usgs", stations=USGS_STATIONS, days=130)
            dspec = dataset_spec("usgs_river_hourly")
            frame = load_usgs_hourly_tables(dspec, root)

            # 1) UTC DST continuity, sentinel cleaning, Benson-Krause DO_sat, and 3D NWP vintages
            self.assertEqual(set(frame.episode_ids), set(USGS_STATIONS))
            r_dam = frame.episode_rows("USGS_01463500")
            t_dam = frame.time[r_dam]
            self.assertTrue(np.all(np.diff(t_dam) == 1), "strict 1h UTC grid must have zero DST jumps")
            self.assertTrue(np.isfinite(frame.columns["water_temperature"][r_dam][100]))
            self.assertTrue(np.isfinite(frame.columns["log1p_discharge"][r_dam][100]))
            self.assertAlmostEqual(float(do_saturation_mg_l(20.0)), 9.09, delta=0.05)

            # Optional upstream_release_log1p present on USGS_01463500 and all-NaN on free-flowing station
            free_station = next(s for s in USGS_STATIONS if s != "USGS_01463500")
            self.assertTrue(np.all(np.isfinite(frame.columns["upstream_release_log1p"][r_dam])))
            r_free = frame.episode_rows(free_station)
            self.assertTrue(np.all(np.isnan(frame.columns["upstream_release_log1p"][r_free])))

            # 3D NWP vintages shape (N, 24), synoptic 6h cycle coherence & monotonic lead RMSE degradation
            nwp_t = frame.vintages["nwp_air_temperature"][r_dam]
            self.assertEqual(nwp_t.shape[1], 24)
            obs_t = frame.columns["air_temperature"][r_dam]
            rmse_by_h = {}
            for h in (1, 6, 24):
                err = nwp_t[:-h, h - 1] - obs_t[h:]
                rmse_by_h[h] = float(np.sqrt(np.nanmean(err * err)))
            self.assertLess(rmse_by_h[1], rmse_by_h[6])
            self.assertLess(rmse_by_h[6], rmse_by_h[24])

            # 2) Bench E2E on dam-regulated USGS_01463500 and free-flowing station
            t_dam_spec = task_spec("aquatics.usgs.river@1")
            b_dam = Bench(t_dam_spec, frame, optimization=list(USGS_STATIONS[:8]))
            self.assertNotIn("storm_flow_flag", visible_columns(b_dam))
            self.assertNotIn("storm_flow_flag", future_columns(b_dam))
            with self.assertRaises(LeakageError):
                b_dam.stage("model_selection").origins.future_known("storm_flow_flag", 1)

            ev_exp = b_dam.evaluate(b_dam.preset("expert"), "model_selection")
            ev_po = b_dam.evaluate(b_dam.preset("past_only_expert"), "model_selection")
            ev_rec = b_dam.evaluate(b_dam.preset("recipe_seed"), "model_selection")
            self.assertTrue(np.all(np.isfinite(ev_exp.predicted)))
            self.assertTrue(np.all(np.isfinite(ev_rec.predicted)))
            self.assertGreater(ev_exp.score(), 0.0)
            self.assertGreater(ev_exp.score(), ev_po.score())

            # Counterfactual probes: 4/4 on dam-regulated station, 3/3 active (release skipped) on free-flowing
            p_dam = summarize_probes(
                b_dam.run_counterfactual_probe(b_dam.preset("expert"), "model_selection", sample_size=32)
            )
            assert p_dam is not None
            self.assertTrue(p_dam["probe_passed"], p_dam)
            self.assertEqual(p_dam["evaluated"], 4)

            b_free = Bench(
                task_spec(f"aquatics.usgs.river@1:{free_station}"),
                frame,
                optimization=list(USGS_STATIONS[:8]),
            )
            p_free = summarize_probes(
                b_free.run_counterfactual_probe(b_free.preset("expert"), "model_selection", sample_size=32)
            )
            assert p_free is not None
            self.assertTrue(p_free["probe_passed"], p_free)
            self.assertEqual(p_free["evaluated"], 3)
            self.assertEqual(p_free["skipped_count"], 1)

            # Water-physics diagnostic: 0% violation on expert; catches adversarial negative DO / supersat / neg Q
            d_exp = evaluate_program_diagnostics(b_dam, ev_exp)
            assert d_exp is not None
            self.assertTrue(d_exp["passed"])
            self.assertEqual(d_exp["violation_rate"], 0.0)

            n_orig = ev_exp.stage.size
            adv_do = np.full(n_orig, 24.0)  # > 1.8 * DO_sat(T)
            adv_do[:10] = -1.5
            adv_eval = _adversarial_evaluation(
                ev_exp, {"dissolved_oxygen": adv_do, "log1p_discharge": np.full(n_orig, -0.5)},
            )
            d_adv = evaluate_program_diagnostics(b_dam, adv_eval)
            assert d_adv is not None
            self.assertFalse(d_adv["passed"])
            self.assertGreater(d_adv["violation_rate"], 0.5)

            # 3) Suite compare_suite on aquatics.usgs.hourly@1 (8 train, signed_rank + require_probes)
            suite = suite_spec("aquatics.usgs.hourly@1")
            pairs: list[TaskPair] = []
            for ref in suite.train:
                t_i = task_spec(ref)
                b_i = Bench(t_i, frame, optimization=list(USGS_STATIONS[:8]))
                e_c = b_i.evaluate(b_i.preset("expert"), "model_selection")
                e_i = b_i.evaluate(b_i.preset("past_only_expert"), "model_selection")
                ps = summarize_probes(
                    b_i.run_counterfactual_probe(b_i.preset("expert"), "model_selection", sample_size=24)
                )
                ds = evaluate_program_diagnostics(b_i, e_c)
                pairs.append(TaskPair(
                    t_i.id, (e_c,), (e_i,), group=t_i.dataset,
                    probe_passed=ps["probe_passed"] if ps else None,
                    probe_pass_rate=ps["probe_pass_rate"] if ps else None,
                    diagnostic_violation_rate=ds["violation_rate"] if ds else None,
                    failed_probes=tuple(ps["failed_probes"]) if ps else (),
                ))
            dec = compare_suite(pairs, suite.gates, "usgs-e2e", deterministic=True)
            self.assertEqual(dec.basis, "tasks_signed_rank")
            self.assertTrue(dec.adopted, dec)

    def test_neon_lakes_vs_wadeable_stream_and_real_gefs_vintages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_neon_fixture(Path(tmp) / "neon", days=520)
            dspec = dataset_spec("neon_aquatics_daily")
            frame = load_neon_aquatics_panel(dspec, root)

            # 1) Wadeable stream NEON_POSE has ZERO fabricated chlorophyll_a; suite strictly uses NEON_CHLA_SITES
            r_pose = frame.episode_rows("NEON_POSE")
            self.assertTrue(np.all(np.isnan(frame.columns["chlorophyll_a"][r_pose])))
            r_barc = frame.episode_rows("NEON_BARC")
            self.assertTrue(np.all(np.isfinite(frame.columns["chlorophyll_a"][r_barc])))

            neon_suite = suite_spec("aquatics.neon.daily@1")
            for ref in (*neon_suite.train, *neon_suite.holdout):
                ep = task_spec(ref).episodes[0]
                self.assertIn(ep, NEON_CHLA_SITES, f"wadeable stream {ep} must never enter 3-target NEON suite")

            # 2) Real NOAA GEFS Kelvin -> degC and kg m-2 s-1 -> mm/d converted cleanly into (N, 7) vintages
            gefs_t = frame.vintages["nwp_air_temperature"][r_barc]
            gefs_p = frame.vintages["nwp_precipitation"][r_barc]
            self.assertEqual(gefs_t.shape[1], 7)
            self.assertTrue(np.nanmax(gefs_t) < 60.0 and np.nanmin(gefs_t) > -40.0, "Kelvin must convert to degC")
            self.assertTrue(np.nanmax(gefs_p) > 0.5, "kg m-2 s-1 flux must convert to mm/d")

            # 3) Wadeable stream NEON_POSE works cleanly on 2-target aquatics.neon.thermal_do@1
            b_pose = Bench(task_spec("aquatics.neon.thermal_do@1:NEON_POSE"), frame, optimization=["NEON_POSE"])
            ev_pose = b_pose.evaluate(b_pose.preset("expert"), "model_selection")
            ev_pose_po = b_pose.evaluate(b_pose.preset("past_only_expert"), "model_selection")
            self.assertGreater(ev_pose.score(), ev_pose_po.score())
            p_pose = summarize_probes(
                b_pose.run_counterfactual_probe(b_pose.preset("expert"), "model_selection", sample_size=24)
            )
            assert p_pose is not None
            self.assertTrue(p_pose["probe_passed"], p_pose)
            self.assertEqual(p_pose["evaluated"], 2)

            # 4) 3-target aquatics.neon.lakes@1 + full 8-site aquatics.neon.daily@1 suite
            pairs: list[TaskPair] = []
            for ref in neon_suite.train:
                t_i = task_spec(ref)
                b_i = Bench(t_i, frame, optimization=list(NEON_CHLA_SITES[:8]))
                e_c = b_i.evaluate(b_i.preset("expert"), "model_selection")
                e_i = b_i.evaluate(b_i.preset("past_only_expert"), "model_selection")
                ps = summarize_probes(
                    b_i.run_counterfactual_probe(b_i.preset("expert"), "model_selection", sample_size=24)
                )
                ds = evaluate_program_diagnostics(b_i, e_c)
                self.assertIsNotNone(ps)
                assert ps is not None and ds is not None
                self.assertTrue(ps["probe_passed"], (t_i.id, ps))
                self.assertEqual(ps["evaluated"], 3)
                self.assertEqual(ds["violation_rate"], 0.0)
                pairs.append(TaskPair(
                    t_i.id, (e_c,), (e_i,), group=t_i.dataset,
                    probe_passed=ps["probe_passed"],
                    probe_pass_rate=ps["probe_pass_rate"],
                    diagnostic_violation_rate=ds["violation_rate"],
                    failed_probes=tuple(ps["failed_probes"]),
                ))
            dec = compare_suite(pairs, neon_suite.gates, "neon-e2e", deterministic=True)
            self.assertEqual(dec.basis, "tasks_signed_rank")
            self.assertTrue(dec.adopted, dec)

            # Verify adversarial negative chlorophyll_a caught pre-clip by aquatics.water_physics@1
            b_barc = Bench(task_spec("aquatics.neon.lakes@1"), frame, optimization=list(NEON_CHLA_SITES[:8]))
            ev_barc = b_barc.evaluate(b_barc.preset("expert"), "model_selection")
            adv_barc = _adversarial_evaluation(ev_barc, {"chlorophyll_a": np.full(ev_barc.stage.size, -3.0)})
            d_adv = evaluate_program_diagnostics(b_barc, adv_barc)
            assert d_adv is not None
            self.assertFalse(d_adv["passed"])
            self.assertGreater(d_adv["violation_rate"], 0.9)


# ---- 4. Hydrology (ResOpsUS) & Bioreactor (Jena WWTP) E2E Tests ----


class HydrologyAndBioreactorE2ETests(unittest.TestCase):
    def test_resopsus_reservoir_dual_target_no_future_inflow_probes_and_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_resopsus_fixture(Path(tmp) / "resopsus", days=760)
            dspec = dataset_spec("resopsus_reservoir_daily")
            frame = load_resopsus_reservoir_tables(dspec, root)

            # 1) Strict anti-leakage: inflow_m3s NEVER in known_future; high_release_flag audit blocked
            t_shasta = task_spec("hydrology.resopsus.reservoir@1")
            self.assertEqual(t_shasta.strata_mode, "interval_any")
            b_shasta = Bench(t_shasta, frame, optimization=list(frame.episode_ids[:8]))
            self.assertNotIn("inflow_m3s", future_columns(b_shasta))
            self.assertIn("outflow_m3s", future_columns(b_shasta))
            self.assertIn("nwp_precipitation_mm", future_columns(b_shasta))
            self.assertNotIn("high_release_flag", visible_columns(b_shasta))
            self.assertNotIn("high_release_flag", future_columns(b_shasta))
            with self.assertRaises(LeakageError):
                b_shasta.stage("model_selection").origins.future_known("inflow_m3s", 1)
            with self.assertRaises(LeakageError):
                b_shasta.stage("model_selection").origins.future_known("high_release_flag", 1)

            # 2) Expert beats past_only_expert & passes all 3 causal probes under flood confounding
            ev_exp = b_shasta.evaluate(b_shasta.preset("expert"), "model_selection")
            ev_po = b_shasta.evaluate(b_shasta.preset("past_only_expert"), "model_selection")
            self.assertGreater(ev_exp.score(), 0.0)
            self.assertGreater(ev_exp.score(), ev_po.score())

            probe_raw = b_shasta.run_counterfactual_probe(b_shasta.preset("expert"), "model_selection", sample_size=32)
            p_sum = summarize_probes(probe_raw)
            assert p_sum is not None
            self.assertTrue(p_sum["probe_passed"], p_sum)
            self.assertEqual(p_sum["evaluated"], 3)
            # Confirm outflow -> inflow neutrality is exact zero!
            neutral = next(p for p in probe_raw["probes"] if p["name"] == "outflow_to_inflow_neutral")
            self.assertAlmostEqual(float(neutral["mean_delta"]), 0.0, places=10)

            # 3) Water-balance diagnostic: 0% pre-clip violation on expert; catches negative inflow/storage
            d_exp = evaluate_program_diagnostics(b_shasta, ev_exp)
            assert d_exp is not None
            self.assertTrue(d_exp["passed"])
            self.assertEqual(d_exp["violation_rate"], 0.0)

            adv_eval = _adversarial_evaluation(ev_exp, {"inflow_m3s": np.full(ev_exp.stage.size, -15.0)})
            d_adv = evaluate_program_diagnostics(b_shasta, adv_eval)
            assert d_adv is not None
            self.assertFalse(d_adv["passed"])
            self.assertGreater(d_adv["violation_rate"], 0.4)

            # 4) Full 8-reservoir hydrology.resopsus.control@1 suite adoption
            h_suite = suite_spec("hydrology.resopsus.control@1")
            pairs: list[TaskPair] = []
            for ref in h_suite.train:
                t_i = task_spec(ref)
                b_i = Bench(t_i, frame, optimization=list(frame.episode_ids[:8]))
                e_c = b_i.evaluate(b_i.preset("expert"), "model_selection")
                e_i = b_i.evaluate(b_i.preset("past_only_expert"), "model_selection")
                ps = summarize_probes(
                    b_i.run_counterfactual_probe(b_i.preset("expert"), "model_selection", sample_size=24)
                )
                ds = evaluate_program_diagnostics(b_i, e_c)
                assert ps is not None and ds is not None
                self.assertTrue(ps["probe_passed"], (t_i.id, ps))
                self.assertEqual(ds["violation_rate"], 0.0)
                pairs.append(TaskPair(
                    t_i.id, (e_c,), (e_i,), group=t_i.dataset,
                    probe_passed=ps["probe_passed"],
                    probe_pass_rate=ps["probe_pass_rate"],
                    diagnostic_violation_rate=ds["violation_rate"],
                    failed_probes=tuple(ps["failed_probes"]),
                ))
            dec = compare_suite(pairs, h_suite.gates, "hydro-e2e", deterministic=True)
            self.assertEqual(dec.basis, "tasks_signed_rank")
            self.assertTrue(dec.adopted, dec)

    def test_jena_wwtp_15min_preclean_utc_nitrification_probes_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_jena_wwtp_fixture(Path(tmp) / "jena", days=130)
            dspec = dataset_spec("jena_wwtp_hourly")
            frame = load_jena_wwtp_tables(dspec, root)

            # 1) Clean 1h UTC grid (zero DST jump), 15-min spike rejection, duty_cycle==0.5 at hour 60, DIN sum
            r = frame.episode_rows("WWTP_JENA_MAIN")
            self.assertTrue(np.all(np.diff(frame.time[r]) == 1))
            self.assertGreaterEqual(float(frame.columns["dissolved_oxygen"][r][50]), 0.0)
            self.assertLessEqual(float(frame.columns["ammonium_n"][r][50]), 100.0)
            self.assertAlmostEqual(float(frame.columns["aeration_duty_cycle"][r][60]), 0.5, places=6)
            np.testing.assert_allclose(
                frame.columns["total_inorganic_n"][r],
                frame.columns["ammonium_n"][r] + frame.columns["nitrate_n"][r],
                rtol=1e-6,
            )

            # 2) Strict anti-leakage: influent_flow & aeration_override_flag NEVER in known_future
            t_bio = task_spec("bioreactor.jena.aeration@1")
            b_bio = Bench(t_bio, frame, optimization=["WWTP_JENA_MAIN"])
            self.assertEqual(tuple(future_columns(b_bio)), ("aeration_airflow",))
            self.assertNotIn("aeration_override_flag", visible_columns(b_bio))
            with self.assertRaises(LeakageError):
                b_bio.stage("model_selection").origins.future_known("influent_flow", 1)
            with self.assertRaises(LeakageError):
                b_bio.stage("model_selection").origins.future_known("aeration_override_flag", 1)

            # 3) Expert beats past_only_expert, passes 3/3 nitrification probes under PID confounding, 0% diag viol
            ev_exp = b_bio.evaluate(b_bio.preset("expert"), "model_selection")
            ev_po = b_bio.evaluate(b_bio.preset("past_only_expert"), "model_selection")
            ev_rec = b_bio.evaluate(b_bio.preset("recipe_seed"), "model_selection")
            self.assertTrue(np.all(np.isfinite(ev_rec.predicted)))
            self.assertGreater(ev_exp.score(), 0.0)
            self.assertGreater(ev_exp.score(), ev_po.score())

            p_bio = summarize_probes(
                b_bio.run_counterfactual_probe(b_bio.preset("expert"), "model_selection", sample_size=32)
            )
            assert p_bio is not None
            self.assertTrue(p_bio["probe_passed"], p_bio)
            self.assertEqual(p_bio["evaluated"], 3)

            # Stale-future ablation confirms genuine future airflow utilization
            stale = b_bio.evaluate_stale_future(b_bio.preset("expert"), "model_selection", full_evaluation=ev_exp)
            self.assertGreater(float(stale["degradation"]["score_drop"]), 0.0)

            d_exp = evaluate_program_diagnostics(b_bio, ev_exp)
            assert d_exp is not None
            self.assertTrue(d_exp["passed"])
            self.assertEqual(d_exp["violation_rate"], 0.0)

            # Adversarial negative NH4 + DO > 15 caught pre-clip!
            n_orig = ev_exp.stage.size
            adv_bio = _adversarial_evaluation(
                ev_exp,
                {"dissolved_oxygen": np.full(n_orig, 19.0), "ammonium_n": np.full(n_orig, -2.0)},
            )
            d_adv = evaluate_program_diagnostics(b_bio, adv_bio)
            assert d_adv is not None
            self.assertFalse(d_adv["passed"])
            self.assertGreater(d_adv["violation_rate"], 0.6)

            # Adversarial wrong-signed dummy predictor caught on all 3 nitrification probes!
            def _wrong_sign_predict(origins, _ctx):
                out = {}
                for cell in t_bio.cells:
                    base = origins.past(cell.target, 0)
                    fut_air = origins.future_known("aeration_airflow", cell.horizon)
                    cur_air = origins.past("aeration_airflow", 0)
                    step = np.where(np.isfinite(fut_air) & np.isfinite(cur_air), fut_air - cur_air, 0.0)
                    # Deliberately invert every stoichiometry sign!
                    sgn = -1.0 if cell.target in ("dissolved_oxygen", "nitrate_n") else 1.0
                    out[cell.key] = base + sgn * 0.001 * step
                return out

            p_bad = summarize_probes(
                b_bio.run_counterfactual_probe(_wrong_sign_predict, "model_selection", sample_size=24)
            )
            assert p_bad is not None
            self.assertFalse(p_bad["probe_passed"])
            self.assertEqual(set(p_bad["failed_probes"]), {"aeration_to_do", "aeration_to_nh4", "aeration_to_no3"})

            # Verify calibration_fit_prefix_data exposes fit_future cleanly for Mode B standalone training
            prefix = calibration_fit_prefix_data(b_bio)
            self.assertEqual(tuple(prefix["future_columns"]), ("aeration_airflow",))
            self.assertEqual(prefix["fit_future"].shape[1:], (24, 1))


# ---- 5. Multi-Domain Suite Registration, LODO Holdouts & Layer Hygiene ----


class MultiDomainSuiteRegistrationAndLayerIntegrityTests(unittest.TestCase):
    def test_compact_4domain_5domain_suite_specs_and_lodo_holdouts(self) -> None:
        # 1) Compact Greenhouse v2 suite
        compact = suite_spec("greenhouse.control.compact@1")
        check_suite(compact)
        self.assertEqual(len(compact.train), 4)
        self.assertEqual(len(compact.holdout), 2)
        self.assertEqual(compact.gates.test, "t")
        self.assertTrue(compact.gates.require_probes)
        self.assertAlmostEqual(compact.gates.max_diagnostic_violation_rate or 0.0, 0.05)

        # 2) Balanced 4-Domain Config A suite (N=8 train + native LODO holdouts)
        s4 = suite_spec("ecology.world_model.4domain@1")
        check_suite(s4)
        self.assertEqual(len(s4.train), 8)
        self.assertEqual(s4.gates.test, "signed_rank")
        self.assertTrue(signed_rank_reachable(len(s4.train), s4.gates.confidence))
        self.assertTrue(s4.gates.require_probes)
        self.assertIn("bioreactor.jena.aeration@1", s4.holdout)
        self.assertIn("aquatics.usgs.river@1", s4.holdout)

        # 3) Flagship 5-Domain Config B suite (N=10 train breaking 1h confound + native LODO bioreactor)
        s5 = suite_spec("ecology.world_model.5domain@1")
        check_suite(s5)
        self.assertEqual(len(s5.train), 10)
        self.assertEqual(s5.gates.test, "signed_rank")
        self.assertTrue(signed_rank_reachable(len(s5.train), s5.gates.confidence, candidates=4))
        self.assertTrue(s5.gates.require_probes)
        self.assertIn("bioreactor.jena.aeration@1", s5.holdout)
        hourly_train = [t for t in s5.tasks("train") if t.season_steps == 24]
        daily_train = [t for t in s5.tasks("train") if t.season_steps == 1]
        self.assertEqual(len(hourly_train), 4, "5-domain train must have 2 GH + 2 USGS hourly tasks")
        self.assertEqual(len(daily_train), 6, "5-domain train must have 2 Microcosm + 2 NEON + 2 ResOpsUS daily tasks")

        # 4) Every registered suite passes check_suite & has zero forbidden_terms collision with train columns/episodes
        for spec in suite_specs():
            with self.subTest(suite=spec.id):
                check_suite(spec)
                ft = set(forbidden_terms(spec.tasks("holdout")))
                for tt in spec.tasks("train"):
                    ds = dataset_spec(tt.dataset)
                    col_names = {c.name for c in ds.columns}
                    ep_names = set(tt.episodes)
                    self.assertEqual(ft & col_names, set(), f"{spec.id}: forbidden_terms collided with train columns")
                    self.assertEqual(ft & ep_names, set(), f"{spec.id}: forbidden_terms collided with train episodes")

    def test_framework_layers_contain_no_new_domain_terms(self) -> None:
        root = Path(__file__).resolve().parents[2] / "src" / "ecogym"
        new_domain_terms = (
            "usgs_",
            "neon_",
            "resopsus",
            "jena_wwtp",
            "chlorophyll_a",
            "ammonium_n",
            "nitrate_n",
            "inflow_m3s",
            "storage_mcm",
            "aeration_airflow",
        )
        hits: list[str] = []
        for pattern in ("*.py", "*.md"):
            for path in root.rglob(pattern):
                rel = path.relative_to(root)
                if rel.parts[0] == "domains":
                    continue
                text = path.read_text(encoding="utf-8").lower()
                hits.extend(f"{rel}: {term}" for term in new_domain_terms if term in text)
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
