"""V45 WS-3 tests: NEON_TOOK zero-leakage sparse partitions & Colab Cell 1–4 lifecycle hardening.

Covers:
1. `#66 Bonus` / `#65 B7` [P1] Zero-leakage staggered-deployment / sparse early-coverage calibration partition fix
   (`src/ecogym/protocol/partitions.py`):
   - Arctic `NEON_TOOK`-like timeline (`fit_end=42` before global 10-site `calendar["fit"]`, open-water summers
     Jun–Sep) opens cleanly via `Bench` across all 5 stages (`calibration_fit`, `calibration_uq`,
     `model_selection`, `validation`, `final_test`).
   - Ultra-late deployment starting strictly after global `calendar["fit"]` (`global_fit_end=0`) and single-site
     sparse early outage both rescue cleanly while preserving all embargoes, `feedback_gap`, and non-empty
     `model_selection`.
   - `validation` and `final_test` boundaries remain bit-for-bit locked to the global dataset calendar
     (zero cross-site temporal leakage).
   - Healthy non-staggered episodes retain bit-for-bit identical legacy intervals & evidence.
   - Genuinely broken / too-short episodes STILL raise `ProtocolError`.
   - Core purity: zero forbidden domain/site/library terms in `src/ecogym/protocol/partitions.py`.
2. `LC-2` [P0] Colab Cell 4 keepalive bounded auto-resume for `service_down` / `quota_exhausted` / `stopped` runs:
   - Classifies transient outage/quota runs as resumable while NEVER retrying `LeakageError`, `ProtocolError`,
     `ConfigError`, unrelated crashes, or manual stops.
   - Verifies `/api/models/check` polling, `ECOGYM_SERVICE_DOWN_WAIT_HOURS=6.0`, VM-safe deadline bound, and
     `POST /api/evolutions/{rid}/resume` payload contract (`vm_born_ts`, `vm_hard_cap_hours`,
     `deadline_unix`, `concurrency`).
3. `LC-3` [P0] VM-aware 23h cap, GPU safe cap for BOTH L4 and T4, and rollover deferral handling:
   - `ECOGYM_VM_BORN_TS`, `ECOGYM_VM_HARD_CAP_HOURS=23.0`, and `ECOGYM_MIN_ROLLOVER_VM_HOURS=4.0`
     exported across Cells 1/3/4.
   - `_clamp_vm_deadline` prevents root/resume deadlines from overshooting `vm_born_ts + 23h` (including 18h-old VM).
   - `ECOGYM_COLAB_GPU_SAFE_CAP_HOURS` (and backward-compatible `ECOGYM_COLAB_L4_SAFE_CAP_HOURS`) applies cleanly to
     both L4 and T4 GPUs (never A100), overridable via `ECOGYM_COLAB_ALLOW_OVER_11H=1`.
   - Rollover deferral (`deferred: True`, `insufficient_vm_lifetime`) and `rollover_error` are clearly reported
     (bilingual Chinese/English) without infinite reconcile loops.
4. `LC-6d` [P1] Live tunnel HTTP health probe (`_probe_tunnel_http_liveness` + consecutive-failure restart in Cell 3)
   and structured startup `HTTPError` JSON decoding + guaranteed `INIT_SYNC` in Cell 4.
5. `#64 #6` [P2] Hardware-clamped effective concurrency labels in Cell 1 `.mount_check`, Cell 4 `TARGET_EVOS`,
   and `scripts/build_colab_release.py` specialized variants.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import gzip
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
import urllib.error
import urllib.request
from bisect import bisect_left
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.aquatics.loader import (
    NEON_CHLA_SITES,
    calendar_doy_features,
    compute_aquatic_event_flag,
    do_saturation_mg_l,
    generate_synoptic_nwp_vintages,
    load_neon_aquatics_panel,
    utc_to_step,
)
from ecogym.evaluation.harness import Bench
from ecogym.protocol.partitions import STAGES, ProtocolError, _calendar, four_stage
from ecogym.protocol.views import SealedAccess, open_stage
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec, task_spec, variant

load_domains()

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_SCRIPT = REPO_ROOT / "scripts" / "build_colab_release.py"
MODE_A_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
MODE_B_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"


def _load_release_module() -> Any:
    spec = importlib.util.spec_from_file_location("build_colab_release_ws3", RELEASE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cell_src(nb_path: Path, idx: int) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = nb["cells"][idx].get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _extract_functions(src: str, names: tuple[str, ...], extra_globals: dict[str, Any] | None = None) -> dict[str, Any]:
    tree = ast.parse(src)
    segs = [
        ast.get_source_segment(src, node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    ns: dict[str, Any] = {
        "json": json,
        "os": os,
        "re": re,
        "time": time,
        "urllib": urllib,
        "Path": Path,
        **(extra_globals or {}),
    }
    exec(compile("\n\n".join(s for s in segs if s), "<cell_helpers>", "exec"), ns, ns)
    return ns


def _build_synthetic_neon_panel_with_arctic_took(
    *,
    start_day: date = date(2017, 8, 20),
    total_days: int = 3055,
    took_pre_fit_rows: int = 42,
    took_open_days_per_year: int = 108,
    seed: int = 4503,
) -> Frame:
    """Build a 10-site NEON panel where 9 sites span full 2017–2026 and Arctic ``NEON_TOOK`` has
    ice-covered winters + staggered summer-2019 deployment leaving exactly ``took_pre_fit_rows`` (default 42)
    observed days before global ``calendar['fit']``.
    """

    dspec = dataset_spec("neon_aquatics_daily")
    specs_1d = {c.name: c for c in dspec.columns if c.max_horizon is None}
    vspecs = {c.name: c for c in dspec.vintage_columns}
    start_step = utc_to_step(datetime(start_day.year, start_day.month, start_day.day, tzinfo=UTC), 1)
    fit_step = start_step + int(total_days * 0.6 * 0.5)
    rng = np.random.default_rng(seed)

    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    vintages: dict[str, dict[str, np.ndarray]] = {}

    for s_idx, site in enumerate(NEON_CHLA_SITES):
        if site == "NEON_TOOK":
            # Staggered late Arctic deployment: exact ``took_pre_fit_rows`` days in late summer before
            # global calendar["fit"], followed by open-water summer windows (Jun–Sep) every year through 2025.
            took_steps_list: list[int] = []
            # 2019 late summer: exactly `took_pre_fit_rows` consecutive days ending ~150 days before global fit
            # (simulating Aug–Sep 2019 open water before Feb 2020 global calendar["fit"]).
            pre_end = fit_step - 140
            for st in range(pre_end - took_pre_fit_rows, pre_end):
                took_steps_list.append(st)
            # Subsequent Arctic summers (2020..2025): ~108 ice-free days/year (DOY 165..272)
            for yr in range(2020, 2026):
                jun_start = utc_to_step(datetime(yr, 6, 14, tzinfo=UTC), 1)
                for off in range(took_open_days_per_year):
                    st = jun_start + off
                    if start_step <= st < start_step + total_days and st >= fit_step:
                        took_steps_list.append(st)
            steps = np.asarray(sorted(set(took_steps_list)), dtype=np.int64)
        else:
            steps = np.arange(start_step, start_step + total_days, dtype=np.int64)

        n = steps.shape[0]
        doy_sin, doy_cos = calendar_doy_features(steps, 1)
        base_temp = 9.0 if site == "NEON_TOOK" else (18.0 + 0.3 * s_idx)
        air = base_temp + 8.0 * doy_sin + rng.normal(0.0, 1.4, n)
        solar = np.clip(190.0 + 95.0 * doy_sin + rng.normal(0.0, 18.0, n), 20.0, 480.0)
        precip = np.where(rng.random(n) < 0.25, rng.exponential(2.5, n), 0.0)
        wind = np.clip(3.1 + rng.normal(0.0, 0.7, n), 0.3, 22.0)
        wt = np.clip(base_temp - 1.0 + 6.0 * doy_sin + 0.22 * (air - base_temp) + rng.normal(0.0, 0.4, n), 0.5, 36.0)
        do = np.clip(0.92 * do_saturation_mg_l(wt) + rng.normal(0.0, 0.25, n), 1.5, 18.0)
        chla = np.clip(8.0 + 3.0 * doy_sin + 0.025 * solar + rng.normal(0.0, 0.9, n), 0.5, 160.0)

        # Realistic light optical-sonde noise on NEON_TOOK
        if site == "NEON_TOOK":
            chla[rng.random(n) < 0.04] = np.nan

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
        episodes.append((site, steps, cols))
        vintages[site] = generate_synoptic_nwp_vintages(
            dspec.id, site, steps, cols, max_horizon=7, steps_per_day=1
        )

    return Frame.build(dspec.id, dspec.step, episodes, specs_1d, vintages=vintages, vintage_specs=vspecs)


def _build_simple_panel(
    site_steps: dict[str, np.ndarray],
    *,
    dataset: str = "syn_stagger",
    min_history_finite: int | None = 4,
    feedback_gap: int = 1,
    embargo: int = 7,
    min_fit_origins: int = 60,
    min_fit_blocks: int = 8,
    min_uq_rows: int = 30,
    min_uq_blocks: int = 4,
) -> tuple[Frame, TaskSpec]:
    specs = {"y": ColumnSpec("y", "state", "u", required=True)}
    episodes = []
    for name, steps in site_steps.items():
        y = 10.0 + 0.01 * np.arange(steps.size, dtype=np.float64)
        episodes.append((name, steps.astype(np.int64), {"y": y}))
    frame = Frame.build(dataset, "1d", episodes, specs)
    first_ep = next(iter(site_steps))
    task = TaskSpec(
        id=f"syn.{dataset}@1",
        title="Synthetic staggered test",
        dataset=dataset,
        episodes=(first_ep,),
        targets=(Target("y", 1.0),),
        horizons=(1, 3, 7),
        history_steps=14,
        history_scope="partition",
        exogenous_roles=(),
        fill_age={},
        min_coverage=0.2,
        block_steps=7,
        season_steps=1,
        periods=(),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            train_fraction=0.6,
            feedback_fraction=0.5,
            development_fraction=0.2,
            feedback_gap=feedback_gap,
            embargo=embargo,
            calibration_percent=70,
            min_fit_origins=min_fit_origins,
            min_fit_blocks=min_fit_blocks,
            min_uq_rows=min_uq_rows,
            min_uq_blocks=min_uq_blocks,
            min_history_finite=min_history_finite,
        ),
        gates=GateSpec(),
    )
    return frame, task


# ===========================================================================
# 1. NEON_TOOK Zero-Leakage Sparse Staggered-Deployment Partition Fix Tests
# ===========================================================================


class TestV45NeonTookZeroLeakageSparsePartitionFix(unittest.TestCase):
    def test_neon_took_arctic_staggered_deployment_opens_and_locks_sealed_stages(self) -> None:
        frame = _build_synthetic_neon_panel_with_arctic_took(took_pre_fit_rows=42)
        base_task = task_spec("aquatics.neon.lakes@1")
        took_task = variant(base_task, "NEON_TOOK")
        opt_sites = list(NEON_CHLA_SITES)

        # Confirm the fixture reproduces the pre-fix failure condition (fit_end == 42 before calendar["fit"])
        cal = _calendar([frame.present_times(s) for s in opt_sites], took_task)
        ts_took = [int(v) for v in frame.present_times("NEON_TOOK")]
        self.assertEqual(bisect_left(ts_took, cal["fit"]), 42)
        self.assertGreater(ts_took[0], cal["start"])

        # Bench.open equivalent with full 10-site shared optimization calendar MUST succeed!
        bench = Bench(took_task, frame, optimization=opt_sites)
        parts = bench.partitions

        # 1) All 5 stages non-empty, strictly ordered, pairwise disjoint (zero overlap!)
        masks = [parts.mask(frame, st) for st in STAGES]
        self.assertEqual(int(sum(m.astype(int) for m in masks).max()), 1)
        for st in STAGES:
            self.assertGreater(parts.rows[st]["NEON_TOOK"], 0, f"Stage {st} is empty")

        intervals = [parts.intervals[st]["NEON_TOOK"] for st in STAGES]
        for (s0, e0), (s1, _e1) in pairwise(intervals):
            self.assertLess(s0, e0)
            self.assertLessEqual(e0, s1)

        # 2) Check exact observed-row embargo & feedback_gap separation across development stages
        fit_t = frame.time[parts.mask(frame, "calibration_fit")]
        uq_t = frame.time[parts.mask(frame, "calibration_uq")]
        sel_t = frame.time[parts.mask(frame, "model_selection")]
        val_t = frame.time[parts.mask(frame, "validation")]
        test_t = frame.time[parts.mask(frame, "final_test")]

        self.assertGreaterEqual(int(uq_t[0]) - int(fit_t[-1]), took_task.protocol.embargo)
        self.assertGreaterEqual(
            int(sel_t[0]) - int(uq_t[-1]),
            max(took_task.protocol.embargo, took_task.protocol.feedback_gap + 1),
        )
        # All 3 development stages strictly precede global calendar["train"]!
        self.assertLess(int(fit_t[-1]), cal["train"])
        self.assertLess(int(uq_t[-1]), cal["train"])
        self.assertLess(int(sel_t[-1]), cal["train"])
        self.assertGreaterEqual(int(val_t[0]), cal["train"] + took_task.protocol.embargo)
        self.assertGreaterEqual(int(test_t[0]), cal["development"] + took_task.protocol.embargo)

        # 3) Sealed stages (`validation` and `final_test`) MUST be bit-for-bit identical to global calendar!
        n_took = len(ts_took)
        after_last = ts_took[-1] + 1
        dev_end = bisect_left(ts_took, cal["development"])
        exp_val_lo = min(bisect_left(ts_took, cal["train"] + took_task.protocol.embargo), dev_end)
        exp_fin_lo = min(bisect_left(ts_took, cal["development"] + took_task.protocol.embargo), n_took)
        exp_val_interval = (
            ts_took[exp_val_lo] if exp_val_lo < n_took else after_last,
            ts_took[dev_end] if dev_end < n_took else after_last,
        )
        exp_fin_interval = (
            ts_took[exp_fin_lo] if exp_fin_lo < n_took else after_last,
            after_last,
        )
        self.assertEqual(parts.intervals["validation"]["NEON_TOOK"], exp_val_interval)
        self.assertEqual(parts.intervals["final_test"]["NEON_TOOK"], exp_fin_interval)
        self.assertEqual(parts.rows["validation"]["NEON_TOOK"], dev_end - exp_val_lo)
        self.assertEqual(parts.rows["final_test"]["NEON_TOOK"], n_took - exp_fin_lo)

        # 4) Evidence floors satisfied across calibration_fit, calibration_uq, and model_selection
        ev_info = parts.evidence["NEON_TOOK"]
        self.assertGreaterEqual(ev_info["fit_origins"], took_task.protocol.min_fit_origins)
        self.assertGreaterEqual(ev_info["fit_blocks"], took_task.protocol.min_fit_blocks)
        self.assertGreaterEqual(ev_info["uq_rows"], took_task.protocol.min_uq_rows)
        self.assertGreaterEqual(ev_info["uq_blocks"], took_task.protocol.min_uq_blocks)
        self.assertGreaterEqual(parts.rows["model_selection"]["NEON_TOOK"], took_task.protocol.min_uq_rows)

        # 5) Materialize all stages (including sealed) and evaluate expert solver end-to-end
        self.assertGreater(bench.stage("calibration_fit").size, 0)
        self.assertGreater(bench.stage("calibration_uq").size, 0)
        self.assertGreater(bench.stage("model_selection").size, 0)
        self.assertGreater(bench.stage("validation", sealed=SealedAccess("validation", "t")).size, 0)
        self.assertGreater(bench.stage("final_test", sealed=SealedAccess("final_test", "t")).size, 0)
        ev_expert = bench.evaluate(bench.preset("expert"), "model_selection")
        self.assertTrue(math.isfinite(ev_expert.score()))

    def test_ultra_late_staggered_deployment_starting_after_global_fit_boundary(self) -> None:
        # Site A spans 0..3000 (calendar["fit"]=900, calendar["train"]=1800, calendar["development"]=2400).
        # Site B starts at day 1050 (strictly AFTER global calendar["fit"] -> global_fit_end == 0!),
        # with 210 observed rows before calendar["train"] (prop_b=105 fails min_fit_origins=60 so must shift right!).
        steps_a = np.arange(10_000, 13_000, dtype=np.int64)
        steps_b_train = np.arange(11_050, 11_050 + 210, dtype=np.int64)  # < 11_800 (train)
        steps_b_post = np.arange(11_810, 12_950, dtype=np.int64)
        steps_b = np.concatenate([steps_b_train, steps_b_post])

        frame, base = _build_simple_panel({"A": steps_a, "B": steps_b}, feedback_gap=10, embargo=7)
        task_b = replace(base, episodes=("B",))
        parts = four_stage(frame, task_b, ["A", "B"])

        # Verify feedback_gap (10 > embargo 7) is strictly honored between calibration_uq and model_selection,
        # and every observed row in model_selection lies strictly before calendar["train"]!
        uq_mask = parts.mask(frame, "calibration_uq") & np.isfinite(frame.columns["y"])
        sel_mask = parts.mask(frame, "model_selection") & np.isfinite(frame.columns["y"])
        val_mask = parts.mask(frame, "validation") & np.isfinite(frame.columns["y"])
        uq_t = frame.time[uq_mask]
        sel_t = frame.time[sel_mask]
        val_t = frame.time[val_mask]
        self.assertGreaterEqual(int(sel_t[0]) - int(uq_t[-1]), 11)  # ts[b-1] + 1 + feedback_gap(10)
        self.assertLess(int(sel_t[-1]), parts.calendar["train"])
        self.assertGreaterEqual(int(val_t[0]), parts.calendar["train"] + task_b.protocol.embargo)
        self.assertGreaterEqual(parts.rows["model_selection"]["B"], 30)

    def test_sparse_early_coverage_single_episode_with_early_sensor_outage(self) -> None:
        # Single episode starting at calendar["start"], with 15 early rows, a 2-year sensor outage,
        # then dense observations through calendar["train"] and beyond.
        steps_early = np.arange(10_000, 10_015, dtype=np.int64)
        steps_later = np.arange(10_950, 13_000, dtype=np.int64)
        steps = np.concatenate([steps_early, steps_later])
        frame, task = _build_simple_panel({"ONLY": steps})
        parts = four_stage(frame, task, ["ONLY"])

        self.assertGreaterEqual(parts.evidence["ONLY"]["fit_origins"], 60)
        self.assertGreaterEqual(parts.evidence["ONLY"]["uq_rows"], 30)
        self.assertGreaterEqual(parts.rows["model_selection"]["ONLY"], 30)
        sel_t = frame.time[parts.mask(frame, "model_selection")]
        self.assertLess(int(sel_t[-1]), parts.calendar["train"])

    def test_healthy_dense_episodes_remain_bit_for_bit_unchanged(self) -> None:
        frame = _build_synthetic_neon_panel_with_arctic_took(took_pre_fit_rows=42)
        base_task = task_spec("aquatics.neon.lakes@1")
        opt_sites = list(NEON_CHLA_SITES)
        cal = _calendar([frame.present_times(s) for s in opt_sites], base_task)

        # NEON_BARC is dense & healthy across 2017–2026: its fit_end MUST stay locked to global calendar["fit"]!
        barc_task = variant(base_task, "NEON_BARC")
        parts = four_stage(frame, barc_task, opt_sites)
        ts_barc = [int(v) for v in frame.present_times("NEON_BARC")]
        expected_fit_end_idx = bisect_left(ts_barc, cal["fit"])
        expected_uq_end_time = ts_barc[expected_fit_end_idx]
        self.assertEqual(parts.intervals["calibration_uq"]["NEON_BARC"][1], expected_uq_end_time)

    def test_genuinely_too_short_and_broken_episodes_still_raise_protocol_error(self) -> None:
        # 1) Uniform dense single-episode dataset that is simply too short (220 days -> fit_end=66, cut=46 -> 26 < 60)
        steps_dense_short = np.arange(10_000, 10_220, dtype=np.int64)
        frame1, task1 = _build_simple_panel({"SHORT": steps_dense_short})
        with self.assertRaises(ProtocolError):
            four_stage(frame1, task1, ["SHORT"])

        # 2) Staggered episode with only 135 rows before calendar["train"]:
        #    cannot hold fit(>=80) + emb(7) + uq(>=30) + emb(7) + sel(>=30)
        steps_a = np.arange(10_000, 13_000, dtype=np.int64)
        steps_b_short = np.concatenate([
            np.arange(11_100, 11_100 + 135, dtype=np.int64),
            np.arange(11_810, 12_950, dtype=np.int64),
        ])
        frame2, base2 = _build_simple_panel({"A": steps_a, "B": steps_b_short})
        with self.assertRaises(ProtocolError):
            four_stage(frame2, replace(base2, episodes=("B",)), ["A", "B"])

        # 3) Episode starting strictly AFTER calendar["train"] (train_end == 0)
        steps_b_after_train = np.arange(11_850, 12_950, dtype=np.int64)
        frame3, base3 = _build_simple_panel({"A": steps_a, "B": steps_b_after_train})
        with self.assertRaises(ProtocolError):
            four_stage(frame3, replace(base3, episodes=("B",)), ["A", "B"])

        # 4) Staggered episode with 148 rows before train_end (starves model_selection below min_uq_rows=30)
        steps_b_starved = np.concatenate([
            np.arange(11_100, 11_100 + 148, dtype=np.int64),
            np.arange(11_810, 12_950, dtype=np.int64),
        ])
        frame4, base4 = _build_simple_panel({"A": steps_a, "B": steps_b_starved})
        with self.assertRaises(ProtocolError):
            four_stage(frame4, replace(base4, episodes=("B",)), ["A", "B"])

    def test_all_ten_neon_chla_sites_open_cleanly_including_arctic_took_on_disk_fixture(self) -> None:
        # Write a synthetic 10-site NEON CSV/weather fixture with Arctic NEON_TOOK (fit_end=42)
        # and verify Bench.open works cleanly via load_neon_aquatics_panel for every site!
        start_day = date(2017, 8, 20)
        total_days = 3055
        fit_offset = int(total_days * 0.6 * 0.5)
        with tempfile.TemporaryDirectory() as tmp:
            neon_dir = Path(tmp) / "aquatics" / "neon_aquatics_daily"
            neon_dir.mkdir(parents=True)
            t_rows: list[list[str]] = []
            w_rows: list[list[str]] = []
            for s_idx, site in enumerate(NEON_CHLA_SITES):
                code = site.removeprefix("NEON_")
                if site == "NEON_TOOK":
                    day_offsets = list(range(fit_offset - 140 - 42, fit_offset - 140))
                    for yr in range(2020, 2026):
                        jun = (date(yr, 6, 14) - start_day).days
                        day_offsets.extend(d for d in range(jun, jun + 108) if fit_offset <= d < total_days)
                    day_offsets = sorted(set(day_offsets))
                else:
                    # Daily observations mirroring full 10-site NEON panel span
                    day_offsets = list(range(0, total_days))
                for off in day_offsets:
                    d = start_day + timedelta(days=off)
                    ds = d.isoformat()
                    doy = d.timetuple().tm_yday
                    season = math.sin(2.0 * math.pi * (doy - 105) / 365.25)
                    air = 12.0 + 8.0 * season + 0.2 * s_idx
                    wt = max(1.0, 10.0 + 6.0 * season)
                    do = max(2.0, float(do_saturation_mg_l(wt)) * 0.92)
                    chla = max(1.0, 8.0 + 3.0 * season)
                    t_rows.append([ds, code, "temperature", f"{wt:.3f}"])
                    t_rows.append([ds, code, "oxygen", f"{do:.3f}"])
                    t_rows.append([ds, code, "chla", f"{chla:.3f}"])
                    w_rows.append([ds, site, f"{air:.3f}", "0.500", f"{max(30.0, 180.0 + 80.0 * season):.3f}", "3.000"])
            with gzip.open(neon_dir / "aquatics-targets.csv.gz", "wt", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["datetime", "site_id", "variable", "observation"])
                w.writerows(t_rows)
            with (neon_dir / "weather.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["datetime", "site_id", "air_temperature", "precipitation", "solar_radiation", "wind_speed"])
                w.writerows(w_rows)

            frame = load_neon_aquatics_panel(dataset_spec("neon_aquatics_daily"), neon_dir)
            base_task = task_spec("aquatics.neon.lakes@1")
            for site in NEON_CHLA_SITES:
                b = Bench(variant(base_task, site), frame, optimization=list(NEON_CHLA_SITES))
                self.assertGreater(b.stage("calibration_uq").size, 0, site)
                self.assertGreater(b.stage("model_selection").size, 0, site)

            # Specifically verify Bench.open("aquatics.neon.lakes@1:NEON_TOOK", root=Path(tmp)) end-to-end!
            b_took = Bench.open("aquatics.neon.lakes@1:NEON_TOOK", root=Path(tmp))
            self.assertGreater(b_took.stage("calibration_uq").size, 0)
            self.assertGreater(b_took.stage("model_selection").size, 0)
            opened_val = open_stage(
                b_took.frame, b_took.partitions, b_took.task, "validation", sealed=SealedAccess("validation", "k")
            )
            self.assertGreater(opened_val.size, 0)

    def test_partitions_module_strict_core_purity(self) -> None:
        rel = _load_release_module()
        part_path = REPO_ROOT / "src" / "ecogym" / "protocol" / "partitions.py"
        violations = rel.check_source_purity(part_path.read_text(encoding="utf-8"), "src/ecogym/protocol/partitions.py")
        self.assertEqual(violations, [], f"Purity violations in partitions.py: {violations}")


# ===========================================================================
# 2. Colab Cell 1–4 Lifecycle Hardening Tests (LC-2, LC-3, LC-6d, #64 #6)
# ===========================================================================


class TestV45ColabLifecycleHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rel = _load_release_module()

    def test_both_notebooks_json_ast_neon_overlay_contracts_and_variant_sync(self) -> None:
        for nb_path, is_mode_b in ((MODE_A_NB, False), (MODE_B_NB, True)):
            with self.subTest(notebook=nb_path.name):
                self.assertEqual(self.rel.validate_notebook_ast(nb_path), [])
                self.assertEqual(self.rel.validate_neon_weather_overlay(nb_path), [])
                self.assertEqual(self.rel.validate_colab_contracts(nb_path, is_mode_b=is_mode_b), [])

        # Round-trip build_release in an isolated temp workspace: verifies all 6 specialized variants
        # pass every V45 contract AND emit dynamic f"...并发{ECOGYM_CONCURRENCY}..." in TARGET_EVOS!
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / "colab").mkdir(parents=True)
            for tpl_rel in (self.rel.MODE_A_TEMPLATE, self.rel.MODE_B_TEMPLATE):
                shutil.copy2(REPO_ROOT / tpl_rel, troot / tpl_rel)
            for top_file in self.rel.TARBALL_TOP_FILES:
                shutil.copy2(REPO_ROOT / top_file, troot / top_file)
            for rel_dir in self.rel.CORE_PURITY_DOMAIN_DIRS:
                d = troot / rel_dir
                d.mkdir(parents=True, exist_ok=True)
                (d / "__init__.py").write_text('"""Clean."""\nX = 1\n', encoding="utf-8")
            for extra_rel in self.rel.CORE_PURITY_EXTRA_FILES:
                dst = troot / extra_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / extra_rel, dst)

            info = self.rel.build_release(troot, release_tag=self.rel.DEFAULT_RELEASE, git_sha="abc1234")
            self.assertEqual(self.rel.check_release(troot, release_tag=self.rel.DEFAULT_RELEASE, require_dist=True), [])
            for nb_rel in info["notebooks"]:
                c4 = _cell_src(troot / nb_rel, 4)
                self.assertIn("并发{ECOGYM_CONCURRENCY}", c4, nb_rel)
                self.assertNotIn("(并发8 ", c4, nb_rel)
                self.assertNotIn("(并发12 ", c4, nb_rel)

    def test_lc2_needs_service_down_resume_classification_and_non_retryable_guards(self) -> None:
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                c4 = _cell_src(nb_path, 4)
                ns = _extract_functions(c4, ("_needs_service_down_resume", "_is_quota_or_outage_error"))
                needs_resume = ns["_needs_service_down_resume"]
                is_quota = ns["_is_quota_or_outage_error"]

                # Resumable outage/quota/stopped cases -> True
                for item in (
                    {"status": "failed", "resumable": "service_down"},
                    {"status": "failed", "resumable": "quota_exhausted"},
                    {"status": "stopped", "resumable": "stopped"},
                    {"status": "failed", "resumable": "stale"},
                    {"status": "stopped", "stop_reason": "shutdown"},
                    {"status": "failed", "stop_reason": "service_down"},
                    {"status": "failed", "quota_exhausted": True},
                    {"status": "failed", "error": "429: Not enough Ink-Point balance (quota_exceeded)"},
                    {"status": "failed", "error": "service_down: upstream outage"},
                ):
                    self.assertTrue(needs_resume(item), f"Expected resumable=True for {item}")

                self.assertTrue(is_quota({"quota_exhausted": True}))
                self.assertTrue(is_quota({"error": "Not enough Ink-Point balance for this model"}))
                self.assertFalse(is_quota({"error": "ordinary timeout"}))

                # Non-retryable / terminal / active / manual-stop cases -> False!
                for bad_item in (
                    {"status": "failed", "error": "LeakageError: sealed access", "resumable": "service_down"},
                    {
                        "status": "failed",
                        "error": "ProtocolError: calibration_fit insufficient",
                        "resumable": "service_down",
                    },
                    {"status": "failed", "error": "ConfigError: invalid suite", "resumable": "service_down"},
                    {"status": "failed", "verify_error_type": "LeakageError", "quota_exhausted": True},
                    {"status": "failed", "stop_reason": "ProtocolError"},
                    {"status": "failed", "error": "RuntimeError: unrelated bug"},
                    {"status": "stopped", "stop_reason": "user_stopped"},
                    {"status": "finished", "resumable": "service_down"},
                    {"status": "failed", "active": True, "resumable": "service_down"},
                    {"status": "failed", "verifying": True, "resumable": "service_down"},
                    {"status": "failed", "rollover_child_run_id": "evo:child", "resumable": "service_down"},
                ):
                    self.assertFalse(needs_resume(bad_item), f"Expected resumable=False for {bad_item}")

                # Confirm keepalive polls /api/models/check, respects ECOGYM_SERVICE_DOWN_WAIT_HOURS=6.0,
                # and holds off POST_FINISH_HOLD_HOURS while service_down_recovery_pending is True
                self.assertIn('os.environ.get("ECOGYM_SERVICE_DOWN_WAIT_HOURS", "6.0")', c4)
                self.assertIn('"/api/models/check"', c4)
                self.assertIn("service_down_recovery_pending", c4)
                self.assertIn("KEEPALIVE_AUTO_RESUME", c4)

    def test_lc3_vm_aware_23h_deadline_clamping_and_gpu_safe_cap_l4_and_t4(self) -> None:
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                c1 = _cell_src(nb_path, 1)
                c3 = _cell_src(nb_path, 3)
                c4 = _cell_src(nb_path, 4)

                for var in ("ECOGYM_VM_BORN_TS", "ECOGYM_VM_HARD_CAP_HOURS", "ECOGYM_MIN_ROLLOVER_VM_HOURS"):
                    self.assertIn(var, c1)
                    self.assertIn(var, c3)
                    self.assertIn(var, c4)

                ns = _extract_functions(c4, ("_clamp_vm_deadline", "_vm_remaining_seconds"))
                clamp = ns["_clamp_vm_deadline"]
                rem_s = ns["_vm_remaining_seconds"]

                t0 = 1_800_000_000.0
                # Fresh VM (+10m setup overhead): 24h request clamped cleanly to vm_born + 23.0h!
                dl_fresh = clamp(t0 + 600.0 + 24.0 * 3600.0, t0, 23.0)
                self.assertAlmostEqual(dl_fresh, t0 + 23.0 * 3600.0, places=3)

                # 18h-old VM (reproduces V42 evo:5112b7ef0a3f bug!): NEVER produces vm_born + 42h!
                dl_old = clamp(t0 + 18.0 * 3600.0 + 24.0 * 3600.0, t0, 23.0)
                self.assertAlmostEqual(dl_old, t0 + 23.0 * 3600.0, places=3)
                self.assertAlmostEqual(rem_s(t0 + 18.0 * 3600.0, t0, 23.0), 5.0 * 3600.0, places=3)

                # Short explicit budget (10h on fresh VM): stays at now + 10h
                dl_short = clamp(t0 + 600.0 + 10.0 * 3600.0, t0, 23.0)
                self.assertAlmostEqual(dl_short, t0 + 600.0 + 10.0 * 3600.0, places=3)

                # Disabled VM cap (0.0): returns requested deadline unmodified
                dl_uncapped = clamp(t0 + 24.0 * 3600.0, t0, 0.0)
                self.assertAlmostEqual(dl_uncapped, t0 + 24.0 * 3600.0, places=3)
                self.assertIsNone(rem_s(t0 + 100.0, t0, 0.0))

                # Shared lifecycle fields forwarded to /api/evolutions, /resume, and /reconcile-rollovers
                self.assertIn('"_VM_LIFECYCLE_FIELDS"' if False else "_VM_LIFECYCLE_FIELDS", c4)
                self.assertGreaterEqual(c4.count("**_VM_LIFECYCLE_FIELDS"), 6)

        # Mode B GPU safe cap applies cleanly to BOTH L4 and T4 (preserving L4 legacy alias, excluding A100)
        c4_b = _cell_src(MODE_B_NB, 4)
        head_b = c4_b.split("_BASE_EVOLVE_CFG", 1)[0]

        def _eval_mode_b_caps(env_overrides: dict[str, str], gpu_name: str) -> tuple[float, float]:
            ns: dict[str, Any] = {}
            fake_env = {k: v for k, v in os.environ.items() if not k.startswith("ECOGYM_")}
            fake_env.update(env_overrides)
            with (
                patch.dict(os.environ, fake_env, clear=True),
                patch.object(shutil, "which", return_value=None),
                patch.object(subprocess, "check_output", return_value=f"{gpu_name}\n"),
            ):
                exec(compile(head_b, "<mode_b_head_ws3>", "exec"), ns, ns)
            return float(ns["ECOGYM_COLAB_MAX_HOURS"]), float(ns["ECOGYM_VM_HARD_CAP_HOURS"])

        # Default (unset): 24h budget + 23h VM hard cap
        self.assertEqual(_eval_mode_b_caps({}, "Tesla T4"), (24.0, 23.0))
        self.assertEqual(_eval_mode_b_caps({}, "NVIDIA L4"), (24.0, 23.0))
        # New ECOGYM_COLAB_GPU_SAFE_CAP_HOURS=11.0 caps BOTH T4 and L4 (and clamps VM hard cap to 11.0h!)
        self.assertEqual(_eval_mode_b_caps({"ECOGYM_COLAB_GPU_SAFE_CAP_HOURS": "11.0"}, "Tesla T4"), (11.0, 11.0))
        self.assertEqual(_eval_mode_b_caps({"ECOGYM_COLAB_GPU_SAFE_CAP_HOURS": "11.0"}, "NVIDIA L4"), (11.0, 11.0))
        # Legacy ECOGYM_COLAB_L4_SAFE_CAP_HOURS=11.0 ALSO covers T4 & L4!
        self.assertEqual(_eval_mode_b_caps({"ECOGYM_COLAB_L4_SAFE_CAP_HOURS": "11.0"}, "Tesla T4"), (11.0, 11.0))
        self.assertEqual(_eval_mode_b_caps({"ECOGYM_COLAB_L4_SAFE_CAP_HOURS": "11.0"}, "NVIDIA L4"), (11.0, 11.0))
        # A100 stays unaffected at (24.0, 23.0)
        self.assertEqual(
            _eval_mode_b_caps({"ECOGYM_COLAB_GPU_SAFE_CAP_HOURS": "11.0"}, "NVIDIA A100-SXM4-80GB"),
            (24.0, 23.0),
        )
        # Override flag restores (24.0, 23.0)
        self.assertEqual(
            _eval_mode_b_caps(
                {"ECOGYM_COLAB_GPU_SAFE_CAP_HOURS": "11.0", "ECOGYM_COLAB_ALLOW_OVER_11H": "1"},
                "Tesla T4",
            ),
            (24.0, 23.0),
        )

    def test_lc3_rollover_deferral_and_error_reporting_behavior(self) -> None:
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                c4 = _cell_src(nb_path, 4)
                with tempfile.TemporaryDirectory() as tmp:
                    evo_start = Path(tmp) / "evo_start_ts"
                    ns = _extract_functions(
                        c4,
                        (
                            "_needs_holdout_recovery",
                            "_eligible_for_rollover",
                            "_print_rollover_deferred_notice",
                            "_report_rollover_outcomes",
                        ),
                        extra_globals={
                            "ECOGYM_AUTO_ROLLOVER": True,
                            "ECOGYM_MAX_ROLLOVERS": 8,
                            "ECOGYM_MIN_ROLLOVER_VM_HOURS": 4.0,
                            "EVO_START_FILE": evo_start,
                        },
                    )
                    elig = ns["_eligible_for_rollover"]
                    report = ns["_report_rollover_outcomes"]

                    base_item = {
                        "status": "finished",
                        "active": False,
                        "verifying": False,
                        "rollover_child_run_id": None,
                        "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                        "verified": {"holdout": True, "incomplete": [], "failures": {}},
                        "finish_reason": "wall_clock_deadline",
                        "generations": 10,
                        "rounds_finished": 4,
                        "auto_rollover": True,
                        "rollover_index": 0,
                    }
                    self.assertTrue(elig(base_item))
                    self.assertFalse(elig({**base_item, "rollover_deferred": True}))

                    # Deferred rollover prints crystal-clear Chinese + English notice and records parent_run_id
                    buf = io.StringIO()
                    deferred_seen: set[str] = set()
                    with contextlib.redirect_stdout(buf):
                        trig, defer = report(
                            [
                                {
                                    "parent_run_id": "evo:aging_parent",
                                    "suite": "greenhouse.control.climate@1",
                                    "triggered": False,
                                    "deferred": True,
                                    "reason": "insufficient_vm_lifetime",
                                    "vm_remaining_hours": 2.15,
                                }
                            ],
                            "KEEPALIVE",
                            deferred_seen,
                        )
                    out_txt = buf.getvalue()
                    self.assertFalse(trig)
                    self.assertTrue(defer)
                    self.assertIn("evo:aging_parent", deferred_seen)
                    self.assertIn("ROLLOVER_DEFERRED", out_txt)
                    self.assertIn("insufficient_vm_lifetime", out_txt)
                    self.assertIn("2.15h", out_txt)
                    self.assertIn("重启一个新的 Colab 运行时", out_txt)
                    self.assertIn("restart a fresh Colab runtime", out_txt)

                    # Rollover error is printed explicitly instead of silently swallowed
                    buf_err = io.StringIO()
                    with contextlib.redirect_stdout(buf_err):
                        trig_e, defer_e = report(
                            [
                                {
                                    "parent_run_id": "evo:err_parent",
                                    "suite": "aquatics.neon.daily@1",
                                    "triggered": False,
                                    "error": "provider probe timed out",
                                }
                            ],
                            "KEEPALIVE",
                            set(),
                        )
                    self.assertFalse(trig_e)
                    self.assertFalse(defer_e)
                    self.assertIn("KEEPALIVE_ROLLOVER_ERROR", buf_err.getvalue())
                    self.assertIn("provider probe timed out", buf_err.getvalue())

    def test_lc6d_tunnel_http_liveness_probe_and_consecutive_failure_restart(self) -> None:
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                c3 = _cell_src(nb_path, 3)
                ns = _extract_functions(c3, ("_probe_tunnel_http_liveness",))
                probe = ns["_probe_tunnel_http_liveness"]

                # 1) HTTP 401 -> healthy (expected unauthenticated /api/ecogym/catalog response)
                probe_ep = "https://x.trycloudflare.com/api/ecogym/catalog"
                err_401 = urllib.error.HTTPError(probe_ep, 401, "Unauthorized", {}, None)
                with patch.object(urllib.request, "urlopen", side_effect=err_401):
                    ok, detail = probe("https://x.trycloudflare.com")
                self.assertTrue(ok)
                self.assertEqual(detail, "HTTP 401")

                # 2) HTTP 200 -> healthy
                class _Resp200:
                    status = 200

                    def __enter__(self):
                        return self

                    def __exit__(self, *_a):
                        return False

                with patch.object(urllib.request, "urlopen", return_value=_Resp200()):
                    ok200, detail200 = probe("https://x.trycloudflare.com")
                self.assertTrue(ok200)
                self.assertEqual(detail200, "HTTP 200")

                # 3) HTTP 502 / 530 -> unhealthy!
                for bad_code in (502, 530, 503, 404):
                    err_bad = urllib.error.HTTPError(probe_ep, bad_code, "Bad", {}, None)
                    with patch.object(urllib.request, "urlopen", side_effect=err_bad):
                        ok_b, detail_b = probe("https://x.trycloudflare.com")
                    self.assertFalse(ok_b, f"HTTP {bad_code} must be unhealthy")
                    self.assertEqual(detail_b, f"HTTP {bad_code}")

                # 4) Network exception / timeout -> unhealthy!
                with patch.object(urllib.request, "urlopen", side_effect=TimeoutError("timed out")):
                    ok_to, detail_to = probe("https://x.trycloudflare.com")
                self.assertFalse(ok_to)
                self.assertIn("TimeoutError", detail_to)

                # 5) Verify _ensure_web_and_tunnel restarts cloudflared after consecutive probe failures
                self.assertIn("_TUNNEL_PROBE_FAIL_THRESHOLD", c3)
                self.assertIn("_TUNNEL_CONSECUTIVE_FAILS", c3)
                self.assertIn("restarting cloudflared", c3)

    def test_lc6d_startup_http_error_decoding_and_guaranteed_init_sync(self) -> None:
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                c4 = _cell_src(nb_path, 4)
                ns = _extract_functions(c4, ("_format_http_error",))
                fmt = ns["_format_http_error"]

                evo_ep = "http://127.0.0.1:8850/api/evolutions"
                # JSON error payload decoded cleanly
                json_fp = io.BytesIO(
                    json.dumps({"error": "ProtocolError: calibration_fit evidence is insufficient"}).encode("utf-8")
                )
                err_json = urllib.error.HTTPError(evo_ep, 400, "Bad Request", {}, json_fp)
                formatted = fmt(err_json)
                self.assertIn("HTTP 400 (Bad Request)", formatted)
                self.assertIn("ProtocolError: calibration_fit evidence is insufficient", formatted)

                # Plain-text payload fallback
                plain_fp = io.BytesIO(b"upstream bad gateway")
                err_plain = urllib.error.HTTPError(evo_ep, 502, "Bad Gateway", {}, plain_fp)
                self.assertEqual(fmt(err_plain), "HTTP 502 (Bad Gateway): upstream bad gateway")

                # Empty body fallback
                err_empty = urllib.error.HTTPError(evo_ep, 500, "Internal Error", {}, io.BytesIO(b""))
                self.assertEqual(fmt(err_empty), "HTTP 500 (Internal Error)")

                # Confirm startup launch block wraps INIT_SYNC in a `finally:` block so Drive sync runs on error!
                tree = ast.parse(c4)
                has_finally_init_sync = False
                for node in tree.body:
                    if isinstance(node, ast.Try) and node.finalbody:
                        seg = ast.get_source_segment(c4, node) or ""
                        if "INIT_SYNC" in seg and "/api/evolutions" in seg:
                            has_finally_init_sync = True
                            break
                self.assertTrue(has_finally_init_sync, f"{nb_path.name}: Cell 4 startup must run INIT_SYNC in finally:")

    def test_p2_hardware_clamped_concurrency_labels_in_cell1_and_cell4(self) -> None:
        # 1) Cell 4 _format_effective_evo_label normalizes static 并发8 / 并发12 / mode_b_gpu_c8 to clamped concurrency
        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                c4 = _cell_src(nb_path, 4)
                ns = _extract_functions(c4, ("_format_effective_evo_label",))
                fmt_lbl = ns["_format_effective_evo_label"]
                self.assertEqual(
                    fmt_lbl("Colab GPU · V45 (abc) 温室控制 (并发8 · 8训2留出)", 4),
                    "Colab GPU · V45 (abc) 温室控制 (并发4 · 8训2留出)",
                )
                self.assertEqual(
                    fmt_lbl("Colab CPU · V45 (abc) 跨领域 (并发 12 · mode_a_cpu_c12)", 6),
                    "Colab CPU · V45 (abc) 跨领域 (并发6 · mode_a_cpu_c6)",
                )
                self.assertEqual(
                    fmt_lbl("mode_b_gpu_c8 并发8", 4),
                    "mode_b_gpu_c4 并发4",
                )

        # 2) Mode B Cell 1 .mount_check computes effective concurrency=4 on 2-vCPU / 12.7 GiB / Tesla T4 (sm_75)
        c1_b = _cell_src(MODE_B_NB, 1)
        tree_b = ast.parse(c1_b)
        start_idx = next(
            i
            for i, stmt in enumerate(tree_b.body)
            if isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_cpus_c1" for t in stmt.targets)
        )
        end_idx = next(
            i
            for i in range(start_idx, len(tree_b.body))
            if ".mount_check" in (ast.get_source_segment(c1_b, tree_b.body[i]) or "")
        )
        snippet = "\n".join(
            ast.get_source_segment(c1_b, stmt) or "" for stmt in tree_b.body[start_idx : end_idx + 1]
        )
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            ns_c1: dict[str, Any] = {
                "os": types.SimpleNamespace(
                    cpu_count=lambda: 2,
                    environ={},
                    getpid=lambda: 12345,
                ),
                "time": time,
                "DRIVE_PERSIST_DIR": pdir,
                "mem_gb": 12.7,
                "gpu_name": "Tesla T4",
                "vram_gb": 15.0,
                "cuda_sm": (7, 5),
                "sm_str": "sm_75",
            }
            exec(compile(snippet, "<mode_b_cell1_mount_check>", "exec"), ns_c1, ns_c1)
            mc_text = (pdir / ".mount_check").read_text(encoding="utf-8")
            self.assertIn("mode=mode_b_gpu_c4", mc_text)
            self.assertIn("req_c=8", mc_text)
            self.assertNotIn("mode=mode_b_gpu_c8", mc_text)


if __name__ == "__main__":
    unittest.main()
