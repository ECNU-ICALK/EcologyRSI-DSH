"""Unit tests for Track A external-baseline parity, metadata compliance, and causal-aligned Chronos baselines.

Covers:
1. Probe sample size parity (default 32 across core, greenhouse_gpu, runner, and Colab v2 notebook)
   plus explicit JSON persistence and cache/checkpoint invalidation on mismatch.
2. Judge wall-time limit (1800s) and non-judge online probe hook compliance metadata in core.py
   for both single-seed and multi-seed evaluations.
3. ``Chronos3_Small_WeatherOnly`` strict action-column masking from ``future_covariates``,
   preservation of weather NWP + clock harmonics + causal past covariates, ``cross_learning=False``,
   ``batch_independence_max_diff == 0.0``, action-probe invariance + origin-cache reuse, and
   weather-perturbation sensitivity (cache miss).
4. ``Chronos3_Small_ActionMasked`` and ``Chronos2_ActionMasked`` fit-only signed causal action-response
   head: exact physical monotonicity on counterfactual probes (``heating_setpoint -> +T, +VPD``,
   ``ventilation_setpoint -> +T``, ``co2_setpoint_effective -> +CO2`` and EXACT ``0.0`` on ``T``),
   adversarial negative-confounding resilience, pre-clip psychrometric bounds (``0 <= VPD <= e_s(T)``),
   and ``AiCU``/``Automatoes``/``AICU`` NaN/sparsity robustness.
5. Registration & routing in ``greenhouse_gpu.py`` and ``runner.py`` (leaving existing
   ``Chronos2_FutureCov`` and ``Chronos3_Small_FutureCov`` completely intact).
"""

from __future__ import annotations

import importlib.util
import inspect
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import benchmarks.external_baselines.runner as runner
import numpy as np

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_BASELINE_DEPS = HAS_PANDAS and HAS_SKLEARN

if HAS_PANDAS:
    import benchmarks.external_baselines.core as core
    import pandas as pd

if HAS_BASELINE_DEPS:
    import benchmarks.external_baselines.greenhouse_gpu as gh_gpu

_REPO_ROOT = Path(__file__).resolve().parents[1]
_COLAB_V2_NOTEBOOK = (
    _REPO_ROOT / "benchmarks" / "external_baselines" / "notebooks" / "ecogym_baselines_v2_colab.ipynb"
)


class _DeterministicMockChronosPipeline:
    """Pure-NumPy mock Chronos-2/3 pipeline (zero torch dependency, tracks covariates & kwargs)."""

    def __init__(self, *, bias_vpd: float = 0.0) -> None:
        self.calls: int = 0
        self.seen_future_keys: set[str] = set()
        self.seen_past_keys: set[str] = set()
        self.seen_cross_learning: list[Any] = []
        self.bias_vpd = float(bias_vpd)

    def predict_quantiles(
        self,
        inputs: list[dict[str, Any]],
        prediction_length: int,
        quantile_levels: list[float],
        batch_size: int = 32,
        cross_learning: bool = True,
    ) -> tuple[np.ndarray, None]:
        self.calls += 1
        self.seen_cross_learning.append(cross_learning)
        n_q = len(quantile_levels)
        outs = []
        for item in inputs:
            fc = item.get("future_covariates") or {}
            pc = item.get("past_covariates") or {}
            self.seen_future_keys.update(fc.keys())
            self.seen_past_keys.update(pc.keys())
            assert set(fc.keys()).issubset(set(pc.keys())), (
                f"Chronos API rule violated: future_covariates {set(fc)} not subset of past_covariates {set(pc)}"
            )
            tgt = np.asarray(item["target"], dtype=np.float64)
            fin = tgt[np.isfinite(tgt)]
            last = float(fin[-1]) if fin.size else 0.0
            # Deterministic per-item weather sensitivity (purely independent across items!)
            weather_shift = np.zeros(prediction_length, dtype=np.float64)
            if "nwp_outside_temperature" in fc:
                wt = np.asarray(fc["nwp_outside_temperature"], dtype=np.float64)
                weather_shift += 0.02 * np.where(np.isfinite(wt), wt - 12.0, 0.0)
            if "heating_setpoint" in fc:
                hs = np.asarray(fc["heating_setpoint"], dtype=np.float64)
                weather_shift -= 0.25 * np.where(np.isfinite(hs), hs - 18.0, 0.0)
            base_fc = last + weather_shift + self.bias_vpd
            outs.append(np.tile(base_fc[None, :], (n_q, 1)))
        return np.stack(outs, axis=0), None


class _SyntheticGreenhouseBatch:
    """Lightweight strictly causal batch implementing the exact interface read by greenhouse_gpu predictors."""

    def __init__(
        self,
        df: pd.DataFrame,
        origin_pos: np.ndarray,
        future_dict: dict[str, np.ndarray],
        spec: dict[str, Any],
        *,
        task_ref: str = "synthetic.greenhouse.control@1:Unit",
    ) -> None:
        self.spec = dict(spec)
        self.task_ref = task_ref
        self.columns = tuple(df.columns)
        self._col_index = {c: i for i, c in enumerate(self.columns)}
        self._all_values = df.to_numpy(dtype=np.float64, copy=True)
        self._all_steps = core.index_to_unix_steps(df.index, "1h")
        self._origin_pos = np.asarray(origin_pos, dtype=np.int64)
        self.origin_steps = self._all_steps[self._origin_pos]
        self.origin_unix_steps = self.origin_steps
        self.n_origins = int(self._origin_pos.size)
        self.targets = tuple(spec["targets"])
        self.horizons = tuple(int(h) for h in spec["horizons"])
        self.max_horizon = max(self.horizons)
        self.future_pairings = dict(spec.get("future_pairings") or {})
        self.future_columns = tuple(sorted(future_dict.keys()))
        self._fut_col_index = {c: i for i, c in enumerate(self.future_columns)}
        self._origin_future = (
            np.stack(
                [np.asarray(future_dict[c], dtype=np.float64)[self._origin_pos] for c in self.future_columns],
                axis=-1,
            )
            if self.future_columns
            else None
        )
        self.has_known_future = bool(self._origin_future is not None and self.future_columns)
        norm_h = np.where(np.isfinite(self._all_values), self._all_values, -9.87654321e15)
        self.history_fingerprint = gh_gpu.hashlib.sha256(norm_h.tobytes()).hexdigest()[:16]
        if self._origin_future is not None:
            norm_f = np.where(np.isfinite(self._origin_future), self._origin_future, -9.87654321e15)
            self.future_fingerprint = gh_gpu.hashlib.sha256(norm_f.tobytes()).hexdigest()[:16]
        else:
            self.future_fingerprint = "none"

    def has_column(self, column: str) -> bool:
        return column in self._col_index

    def lag(self, column: str, k: int) -> np.ndarray:
        assert k >= 0
        ci = self._col_index[column]
        q = self._origin_pos - int(k)
        out = np.full(self.n_origins, np.nan, dtype=np.float64)
        ok = q >= 0
        out[ok] = self._all_values[q[ok], ci]
        return out

    def current(self, column: str) -> np.ndarray:
        return self.lag(column, 0)

    def window_matrix(self, columns: list[str] | tuple[str, ...], lookback: int = 48) -> np.ndarray:
        lb = int(lookback)
        out = np.full((self.n_origins, lb, len(columns)), np.nan, dtype=np.float64)
        offsets = np.arange(lb - 1, -1, -1, dtype=np.int64)
        pos = self._origin_pos[:, None] - offsets[None, :]
        ok = (pos >= 0) & (pos < len(self._all_steps))
        rows, wpos = np.nonzero(ok)
        for ci, col in enumerate(columns):
            arr = self._all_values[:, self._col_index[col]]
            out[rows, wpos, ci] = arr[pos[rows, wpos]]
        return out

    def future_known(self, column: str, h: int) -> np.ndarray:
        assert self._origin_future is not None
        ci = self._fut_col_index[column]
        return self._origin_future[:, int(h) - 1, ci].copy()

    def future_trajectory(
        self,
        columns: list[str] | tuple[str, ...] | None = None,
        max_h: int | None = None,
    ) -> np.ndarray:
        cols = self.future_columns if columns is None else tuple(columns)
        h_eff = self.max_horizon if max_h is None else int(max_h)
        assert self._origin_future is not None
        idx = [self._fut_col_index[c] for c in cols]
        return self._origin_future[:, :h_eff, :][:, :, idx].copy()

    def with_perturbed_future(
        self,
        column: str,
        delta: float,
        *,
        subset_indices: np.ndarray | None = None,
        clip: tuple[float, float] | None = None,
    ) -> _SyntheticGreenhouseBatch:
        pos = self._origin_pos if subset_indices is None else self._origin_pos[subset_indices]
        new_b = _SyntheticGreenhouseBatch.__new__(_SyntheticGreenhouseBatch)
        new_b.__dict__.update(self.__dict__)
        new_b._origin_pos = np.asarray(pos, dtype=np.int64)
        new_b.origin_steps = self._all_steps[new_b._origin_pos]
        new_b.origin_unix_steps = new_b.origin_steps
        new_b.n_origins = int(new_b._origin_pos.size)
        assert self._origin_future is not None
        of = (
            self._origin_future.copy()
            if subset_indices is None
            else self._origin_future[subset_indices].copy()
        )
        ci = self._fut_col_index[column]
        vals = of[:, :, ci]
        pert = np.where(np.isfinite(vals), vals + float(delta), np.nan)
        if clip is not None:
            pert = np.where(np.isfinite(pert), np.clip(pert, clip[0], clip[1]), np.nan)
        of[:, :, ci] = pert
        new_b._origin_future = of
        norm_f = np.where(np.isfinite(of), of, -9.87654321e15)
        new_b.future_fingerprint = gh_gpu.hashlib.sha256(norm_f.tobytes()).hexdigest()[:16]
        return new_b


def _make_synthetic_greenhouse_data(
    *,
    n_fit: int = 360,
    n_stage: int = 120,
    confound_heating_negative: bool = False,
    heating_nan_mode: str = "none",
    vent_nan_mode: str = "none",
    co2_nan_mode: str = "none",
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray], _SyntheticGreenhouseBatch]:
    """Generate synthetic hourly greenhouse fit + stage data with realistic physics & optional NaN/confounding."""
    rng = np.random.default_rng(seed)
    n_total = n_fit + n_stage + 30
    idx = pd.date_range("2024-03-01", periods=n_total, freq="1h")
    t = np.arange(n_total, dtype=np.float64)
    hod = t % 24.0
    diurnal = np.sin(2.0 * np.pi * (hod - 8.0) / 24.0)

    out_temp = 12.0 + 6.0 * diurnal + rng.normal(0.0, 0.8, n_total)
    out_rh = np.clip(70.0 - 15.0 * diurnal + rng.normal(0.0, 3.0, n_total), 25.0, 98.0)
    out_rad = np.maximum(0.0, 500.0 * np.sin(np.pi * np.clip((hod - 6.0) / 12.0, 0.0, 1.0))) + rng.normal(
        0.0, 15.0, n_total
    )
    out_rad = np.maximum(0.0, out_rad)
    out_wind = np.clip(2.5 + 1.0 * diurnal + rng.normal(0.0, 0.4, n_total), 0.1, 15.0)

    # Action setpoints with realistic diurnal schedule + multi-day overrides
    heat_ovr = np.repeat(rng.normal(0.0, 1.5, n_total // 24 + 1), 24)[:n_total]
    vent_ovr = np.repeat(rng.normal(0.0, 1.5, n_total // 24 + 1), 24)[:n_total]
    co2_ovr = np.repeat(rng.normal(0.0, 120.0, n_total // 24 + 1), 24)[:n_total]
    hd_ovr = np.repeat(rng.normal(0.0, 0.8, n_total // 24 + 1), 24)[:n_total]

    heating_sp = np.clip(18.0 + 2.0 * diurnal + heat_ovr + rng.normal(0.0, 0.3, n_total), 10.0, 30.0)
    vent_sp = np.clip(22.0 + 2.0 * diurnal + vent_ovr + rng.normal(0.0, 0.3, n_total), 15.0, 35.0)
    co2_sp = np.clip(650.0 + 150.0 * np.maximum(0.0, diurnal) + co2_ovr + rng.normal(0.0, 20.0, n_total), 400.0, 1500.0)
    hd_sp = np.clip(3.5 + 1.0 * diurnal + hd_ovr + rng.normal(0.0, 0.2, n_total), 1.0, 9.0)

    if confound_heating_negative:
        # Adversarial negative observational confounding: heating_sp negatively correlated with residual temp
        air_temp = 20.0 + 3.0 * diurnal + 0.3 * out_temp - 0.5 * heat_ovr + rng.normal(0.0, 0.25, n_total)
        vpd = np.clip(0.8 + 0.3 * diurnal - 0.08 * heat_ovr + rng.normal(0.0, 0.05, n_total), 0.1, 2.5)
    else:
        air_temp = (
            15.0
            + 2.5 * diurnal
            + 0.25 * out_temp
            + 0.25 * heat_ovr
            + 0.20 * vent_ovr
            + rng.normal(0.0, 0.35, n_total)
        )
        vpd = np.clip(
            0.75 + 0.25 * diurnal + 0.04 * heat_ovr + 0.03 * hd_ovr + rng.normal(0.0, 0.06, n_total),
            0.1,
            2.5,
        )
    co2 = np.clip(
        520.0 + 0.45 * (co2_sp - 520.0) + rng.normal(0.0, 25.0, n_total),
        350.0,
        2500.0,
    )

    # Apply requested NaN / sparsity patterns (matching AiCU, Automatoes, AICU)
    if heating_nan_mode == "aicu_all_nan":
        heating_sp[:] = np.nan
    elif heating_nan_mode == "sparse_25pct":
        mask = rng.random(n_total) > 0.28
        heating_sp[mask] = np.nan

    if vent_nan_mode == "automatoes_sparse_fit":
        # 84% NaN in fit (< 0.20 min_coverage), 0% NaN in stage!
        fit_mask = rng.random(n_fit) > 0.15
        vent_sp[:n_fit][fit_mask] = np.nan
    elif vent_nan_mode == "sparse_30pct":
        mask = rng.random(n_total) > 0.32
        vent_sp[mask] = np.nan

    if co2_nan_mode == "sparse_25pct":
        mask = rng.random(n_total) > 0.27
        co2_sp[mask] = np.nan

    df = pd.DataFrame(
        {
            "air_temperature": air_temp,
            "vpd_kpa": vpd,
            "co2_concentration": co2,
            "outside_temperature": out_temp,
            "outside_relative_humidity": out_rh,
            "outside_radiation": out_rad,
            "outside_wind_speed": out_wind,
            "heating_setpoint": heating_sp,
            "ventilation_setpoint": vent_sp,
            "co2_setpoint_effective": co2_sp,
            "humidity_deficit_setpoint": hd_sp,
        },
        index=idx,
    )

    max_h = 24
    n_usable = n_fit + n_stage
    df_all = df.iloc[:n_usable].copy()
    fit_df = df_all.iloc[:n_fit].copy()

    def _build_future(series: np.ndarray, n_rows: int, *, boundary: int | None = None) -> np.ndarray:
        mat = np.full((n_rows, max_h), np.nan, dtype=np.float64)
        for h in range(1, max_h + 1):
            end = n_rows if boundary is None else min(n_rows, boundary - h)
            if end > 0:
                mat[:end, h - 1] = series[h : end + h]
        return mat

    full_future = {
        "nwp_outside_temperature": _build_future(out_temp, n_usable),
        "nwp_outside_relative_humidity": _build_future(out_rh, n_usable),
        "nwp_outside_radiation": _build_future(out_rad, n_usable),
        "nwp_outside_wind_speed": _build_future(out_wind, n_usable),
        "heating_setpoint": _build_future(heating_sp, n_usable),
        "ventilation_setpoint": _build_future(vent_sp, n_usable),
        "co2_setpoint_effective": _build_future(co2_sp, n_usable),
        "humidity_deficit_setpoint": _build_future(hd_sp, n_usable),
    }
    fit_future = {
        k: _build_future(
            {
                "nwp_outside_temperature": out_temp,
                "nwp_outside_relative_humidity": out_rh,
                "nwp_outside_radiation": out_rad,
                "nwp_outside_wind_speed": out_wind,
                "heating_setpoint": heating_sp,
                "ventilation_setpoint": vent_sp,
                "co2_setpoint_effective": co2_sp,
                "humidity_deficit_setpoint": hd_sp,
            }[k],
            n_fit,
            boundary=n_fit,
        )
        for k in full_future
    }

    spec: dict[str, Any] = {
        "targets": ["air_temperature", "vpd_kpa", "co2_concentration"],
        "horizons": [1, 6, 24],
        "season_steps": 24,
        "min_coverage": 0.20,
        "bounds": {
            "air_temperature": [-10.0, 60.0],
            "vpd_kpa": [0.0, 6.0],
            "co2_concentration": [0.0, 5000.0],
        },
        "known_future_columns": list(full_future.keys()),
        "future_pairings": {
            "nwp_outside_temperature": "outside_temperature",
            "nwp_outside_relative_humidity": "outside_relative_humidity",
            "nwp_outside_radiation": "outside_radiation",
            "nwp_outside_wind_speed": "outside_wind_speed",
        },
        "known_future_specs": {
            "nwp_outside_temperature": {"role": "weather_forecast"},
            "nwp_outside_relative_humidity": {"role": "weather_forecast"},
            "nwp_outside_radiation": {"role": "weather_forecast"},
            "nwp_outside_wind_speed": {"role": "weather_forecast"},
            "heating_setpoint": {"role": "action"},
            "ventilation_setpoint": {"role": "action"},
            "co2_setpoint_effective": {"role": "action"},
            "humidity_deficit_setpoint": {"role": "action"},
        },
        "baselines": {
            "air_temperature@1": "persistence",
            "air_temperature@6": "seasonal",
            "air_temperature@24": "seasonal",
            "vpd_kpa@1": "persistence",
            "vpd_kpa@6": "seasonal",
            "vpd_kpa@24": "seasonal",
            "co2_concentration@1": "persistence",
            "co2_concentration@6": "seasonal",
            "co2_concentration@24": "seasonal",
        },
    }
    stage_origins = np.arange(n_fit, n_fit + min(48, n_stage), dtype=np.int64)
    batch = _SyntheticGreenhouseBatch(df_all, stage_origins, full_future, spec)
    return spec, fit_df, fit_future, batch


@unittest.skipUnless(HAS_BASELINE_DEPS, "requires optional pandas + scikit-learn baseline dependencies")
class TestProbeSampleSizeAndComplianceMetadata(unittest.TestCase):
    """Verify probe_sample_size=32 parity and judge wall-time/hook metadata persistence."""

    def test_probe_sample_size_defaults_are_32_everywhere(self) -> None:
        self.assertEqual(core.DEFAULT_PROBE_SAMPLE_SIZE, 32)
        for fn in (core.evaluate_builtin, core.evaluate_method, core.evaluate_dataset):
            sig = inspect.signature(fn)
            self.assertEqual(
                sig.parameters["probe_sample_size"].default,
                32,
                f"{fn.__name__} probe_sample_size default should be 32",
            )
        gh_args = gh_gpu.build_arg_parser().parse_args([])
        self.assertEqual(gh_args.probe_sample_size, 32)

        # Verify Colab v2 notebook parses cleanly and uses PROBE_SAMPLE_SIZE = 32
        nb = json.loads(_COLAB_V2_NOTEBOOK.read_text(encoding="utf-8"))
        cfg_sources = [
            "".join(cell.get("source") or [])
            for cell in nb.get("cells") or []
            if cell.get("id") == "eco-v2-sec1-config"
        ]
        self.assertEqual(len(cfg_sources), 1)
        self.assertIn("PROBE_SAMPLE_SIZE = 32", cfg_sources[0])
        self.assertNotIn("PROBE_SAMPLE_SIZE = 64", cfg_sources[0])

    def test_runner_defaults_to_probe_sample_size_32_on_v2(self) -> None:
        recorded_cmds: list[list[str]] = []

        def _fake_run_step(label: str, cmd: list[str], **_kw: Any) -> dict[str, Any]:
            recorded_cmds.append(list(cmd))
            return {"label": label, "cmd": list(cmd), "status": "ok", "rc": 0, "wall_seconds": 0.0}

        with tempfile.TemporaryDirectory() as tmp:
            args = runner.build_arg_parser().parse_args(
                [
                    "--mode",
                    "smoke",
                    "--domain",
                    "greenhouse",
                    "--protocol",
                    "v2_disjoint",
                    "--results-dir",
                    tmp,
                    "--run-gpu-on-cpu",
                    "--skip-cpu",
                    "--skip-aggregate",
                    "--skip-plots",
                    "--methods",
                    "Chronos3_Small_WeatherOnly",
                ]
            )
            with (
                patch.object(runner, "_run_step", side_effect=_fake_run_step),
                patch.object(
                    runner,
                    "_detect_gpu_available",
                    return_value={"device": "cpu", "cuda": False, "mps": False, "name": None, "vram_gb": None},
                ),
            ):
                runner.run_benchmark(args)
        gh_cmds = [c for c in recorded_cmds if any("greenhouse_gpu.py" in tok for tok in c)]
        self.assertTrue(gh_cmds, f"Expected greenhouse_gpu.py execution invocation, got: {recorded_cmds}")
        cmd = gh_cmds[0]
        self.assertIn("--probe-sample-size", cmd)
        idx = cmd.index("--probe-sample-size")
        self.assertEqual(cmd[idx + 1], "32")
        self.assertIn("--methods", cmd)
        self.assertIn("Chronos3_Small_WeatherOnly", cmd)

    def test_wall_limit_and_hook_metadata_single_and_multiseed(self) -> None:
        self.assertEqual(core.DEFAULT_JUDGE_WALL_LIMIT_SECONDS, 1800.0)
        ds = "agc_cucumber_2018_v2"
        refs = core.dataset_tasks(ds, split="all")

        # 1. Single-seed within limit, clean R2_static (no non-judge online hook)
        tasks_ok = {
            r: {
                "task": r,
                "dataset": ds,
                "episode": core.task_episode(r),
                "split": core.split_of_task(r),
                "stage": core.ALLOWED_STAGE,
                "method": "Chronos3_Small_ActionMasked",
                "regime": "R2_static",
                "status": "ok",
                "score": 0.42,
                "coverage": 1.0,
                "origins": 100,
                "clipped": 0,
                "fit_seconds": 1.0,
                "wall_seconds": 120.0,
                "extra": {
                    "seed": 0,
                    "probe_sample_size": 32,
                    "judge_wall_limit_seconds": 1800.0,
                    "max_seed_wall_seconds": 120.0,
                    "within_judge_wall_limit": True,
                    "uses_non_judge_online_probe_hook": False,
                    "non_judge_online_probe_hooks": [],
                },
            }
            for r in refs
        }
        payload_ok = core.summarize_dataset_results(
            ds,
            tasks_ok,
            method="Chronos3_Small_ActionMasked",
            regime="R2_static",
            hardware={"label": "CPU"},
            protocol="v2_disjoint",
            probe_sample_size=32,
        )
        self.assertEqual(payload_ok["probe_sample_size"], 32)
        self.assertEqual(payload_ok["extra"]["probe_sample_size"], 32)
        self.assertEqual(payload_ok["judge_wall_limit_seconds"], 1800.0)
        self.assertEqual(payload_ok["max_seed_wall_seconds"], 120.0)
        self.assertTrue(payload_ok["within_judge_wall_limit"])
        self.assertFalse(payload_ok["uses_non_judge_online_probe_hook"])
        self.assertEqual(payload_ok["extra"]["uses_non_judge_online_probe_hook"], False)

        # 2. Multi-seed where seed 1 exceeds 1800s and an R3_online method used predict_online_with_probes
        merged_r = core._merge_multiseed_task_results(
            {
                0: {
                    **tasks_ok[refs[0]],
                    "regime": "R3_online",
                    "wall_seconds": 900.0,
                    "extra": {
                        "seed": 0,
                        "probe_sample_size": 32,
                        "uses_non_judge_online_probe_hook": True,
                        "non_judge_online_probe_hooks": ["predict_online_with_probes"],
                    },
                },
                1: {
                    **tasks_ok[refs[0]],
                    "regime": "R3_online",
                    "wall_seconds": 1950.5,
                    "extra": {
                        "seed": 1,
                        "probe_sample_size": 32,
                        "uses_non_judge_online_probe_hook": True,
                        "non_judge_online_probe_hooks": ["predict_online_with_probes"],
                    },
                },
            }
        )
        self.assertEqual(merged_r["extra"]["max_seed_wall_seconds"], 1950.5)
        self.assertFalse(merged_r["extra"]["within_judge_wall_limit"])
        self.assertTrue(merged_r["extra"]["uses_non_judge_online_probe_hook"])
        self.assertEqual(merged_r["extra"]["non_judge_online_probe_hooks"], ["predict_online_with_probes"])

        tasks_over = {**tasks_ok, refs[0]: merged_r}
        payload_over = core.summarize_dataset_results(
            ds,
            tasks_over,
            method="Online_Fake",
            regime="R3_online",
            hardware={"label": "CPU"},
            protocol="v2_disjoint",
            probe_sample_size=32,
            seeds=[0, 1],
        )
        self.assertEqual(payload_over["max_seed_wall_seconds"], 1950.5)
        self.assertFalse(payload_over["within_judge_wall_limit"])
        self.assertTrue(payload_over["uses_non_judge_online_probe_hook"])
        self.assertIn("predict_online_with_probes", payload_over["extra"]["non_judge_online_probe_hooks"])

    def test_checkpoint_and_skipped_record_probe_sample_size(self) -> None:
        ds = "agc_cucumber_2018_v2"
        ref = core.dataset_tasks(ds, split="all")[0]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # record_skipped_method persists probe_sample_size & judge_wall_limit_seconds
            skipped = core.record_skipped_method(
                ds,
                method="Chronos3_Small_WeatherOnly",
                regime="R2_static",
                track=core.TRACK_FOUNDATION,
                reason="test_skip",
                hardware={"label": "CPU"},
                results_dir=tdir,
                protocol="v2_disjoint",
                probe_sample_size=32,
            )
            self.assertEqual(skipped["probe_sample_size"], 32)
            self.assertEqual(skipped["extra"]["probe_sample_size"], 32)
            self.assertEqual(skipped["judge_wall_limit_seconds"], 1800.0)

            # Task checkpoint invalidates when probe_sample_size mismatches (64 vs 32)
            ckpt = core.task_checkpoint_path(ds, "TestM", ref, tdir, seed=0)
            core.save_result_json(
                ckpt,
                {
                    "task": ref,
                    "stage": core.ALLOWED_STAGE,
                    "regime": "R2_static",
                    "status": "ok",
                    "coverage": 1.0,
                    "strata": {"routine": {}},
                    "probes": {"summary": {}},
                    "diagnostics": {},
                    "extra": {"seed": 0, "max_origins": None, "probe_sample_size": 64},
                },
            )
            self.assertIsNone(
                core._load_valid_task_checkpoint(
                    ckpt,
                    task_ref=ref,
                    regime="R2_static",
                    seed=0,
                    max_origins=None,
                    require_v2_audits=True,
                    probe_sample_size=32,
                )
            )
            self.assertIsNotNone(
                core._load_valid_task_checkpoint(
                    ckpt,
                    task_ref=ref,
                    regime="R2_static",
                    seed=0,
                    max_origins=None,
                    require_v2_audits=True,
                    probe_sample_size=64,
                )
            )

    def test_evaluate_method_detects_non_judge_online_probe_hook_live(self) -> None:
        # Bundled microcosm v2_disjoint task requires zero external data downloads
        ref = core.dataset_tasks("microcosm_algae_b1_2026_v2_disjoint", split="all")[0]

        class _HookOnlineWithProbesPred:
            def __init__(self, spec: dict[str, Any]) -> None:
                self.targets = list(spec["targets"])
                self.horizons = list(spec["horizons"])
                self.runtime_meta: dict[str, Any] = {}

            def fit(self, fit_df: pd.DataFrame, future: Any = None) -> None:
                pass

            def predict_online_with_probes(
                self,
                stream: Any,
                raw_stream: Any,
                step: str,
                targets: Any,
                horizons: Any,
                scenarios: Any,
            ) -> tuple[np.ndarray, list[np.ndarray]]:
                n_t, n_h = len(targets), len(horizons)
                pred = np.zeros((n_t, n_h, int(stream.ask.size)), dtype=np.float64)
                probe_preds = [
                    np.zeros((n_t, n_h, int(sc.batch.n_origins)), dtype=np.float64) for sc in scenarios
                ]
                return pred, probe_preds

        class _HookOnlineCausalPred:
            point_in_time_probes: bool = True

            def __init__(self, spec: dict[str, Any]) -> None:
                self.targets = list(spec["targets"])
                self.horizons = list(spec["horizons"])
                self.runtime_meta: dict[str, Any] = {}

            def fit(self, fit_df: pd.DataFrame, future: Any = None) -> None:
                pass

            def predict_online_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                return {t: np.zeros((batch.n_origins, len(self.horizons)), dtype=np.float64) for t in self.targets}

            def predict_probe_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                return {t: np.zeros((batch.n_origins, len(self.horizons)), dtype=np.float64) for t in self.targets}

        res_online_wp = core.evaluate_method(
            ref,
            lambda spec: _HookOnlineWithProbesPred(spec),
            method="FakeOnlineWithProbes",
            regime="R3_online",
            run_v2_audits=True,
        )
        self.assertEqual(res_online_wp.extra["probe_sample_size"], 32)
        self.assertEqual(res_online_wp.extra["judge_wall_limit_seconds"], 1800.0)
        self.assertTrue(res_online_wp.extra["within_judge_wall_limit"])
        self.assertTrue(res_online_wp.extra["uses_non_judge_online_probe_hook"])
        self.assertIn("predict_online_with_probes", res_online_wp.extra["non_judge_online_probe_hooks"])

        res_online_c = core.evaluate_method(
            ref,
            lambda spec: _HookOnlineCausalPred(spec),
            method="FakeOnlineCausal",
            regime="R3_online",
            run_v2_audits=True,
        )
        self.assertTrue(res_online_c.extra["uses_non_judge_online_probe_hook"])
        self.assertIn("predict_online_causal", res_online_c.extra["non_judge_online_probe_hooks"])
        self.assertIn("predict_probe_causal", res_online_c.extra["non_judge_online_probe_hooks"])

        # Builtin method must report uses_non_judge_online_probe_hook == False and probe_sample_size == 32
        res_builtin = core.evaluate_builtin(ref, "naive", run_v2_audits=True)
        self.assertEqual(res_builtin.extra["probe_sample_size"], 32)
        self.assertEqual(res_builtin.extra["judge_wall_limit_seconds"], 1800.0)
        self.assertTrue(res_builtin.extra["within_judge_wall_limit"])
        self.assertFalse(res_builtin.extra["uses_non_judge_online_probe_hook"])


@unittest.skipUnless(HAS_BASELINE_DEPS, "requires optional pandas + scikit-learn baseline dependencies")
class TestChronosWeatherOnlyAndActionMasked(unittest.TestCase):
    """Verify WeatherOnly masking, ActionMasked signed causal head, psychrometrics, and NaN robustness."""

    def setUp(self) -> None:
        gh_gpu._release_model_cache()

    def tearDown(self) -> None:
        gh_gpu._release_model_cache()

    def test_split_future_columns_by_role_fail_closed(self) -> None:
        spec = {
            "known_future_specs": {
                "nwp_outside_temperature": {"role": "weather_forecast"},
                "nwp_outside_radiation": {"role": "weather_forecast"},
                "heating_setpoint": {"role": "action"},
                "ventilation_setpoint": {"role": "action"},
                "co2_setpoint_effective": {"role": "action"},
                "humidity_deficit_setpoint": {"role": "action"},
            }
        }
        cols = [
            "nwp_outside_temperature",
            "nwp_outside_radiation",
            "heating_setpoint",
            "ventilation_setpoint",
            "co2_setpoint_effective",
            "humidity_deficit_setpoint",
            "lighting_on",  # undeclared fallback must still fail-closed to action!
        ]
        weather, actions = gh_gpu._split_future_columns_by_role(spec, cols)
        self.assertEqual(weather, ["nwp_outside_temperature", "nwp_outside_radiation"])
        self.assertEqual(
            actions,
            [
                "heating_setpoint",
                "ventilation_setpoint",
                "co2_setpoint_effective",
                "humidity_deficit_setpoint",
                "lighting_on",
            ],
        )

    def test_chronos3_weather_only_masks_all_future_actions_and_caches_probes(self) -> None:
        spec, fit_df, fit_future, batch = _make_synthetic_greenhouse_data()
        mock_pipe = _DeterministicMockChronosPipeline()

        pred = gh_gpu.ChronosTSFMPredictor(
            spec,
            model_id="amazon/chronos-3-small",
            use_covariates=True,
            use_future_covariates=True,
            mask_future_actions=True,
            context_length=96,
            device="cpu",
            batch_size=16,
        )
        pred.fit(fit_df, future=fit_future)

        # Strictly weather-only known_future_cols_, zero action cols!
        self.assertEqual(
            sorted(pred.known_future_cols_),
            [
                "nwp_outside_radiation",
                "nwp_outside_relative_humidity",
                "nwp_outside_temperature",
                "nwp_outside_wind_speed",
            ],
        )
        self.assertEqual(
            sorted(pred.masked_future_action_cols_),
            [
                "co2_setpoint_effective",
                "heating_setpoint",
                "humidity_deficit_setpoint",
                "ventilation_setpoint",
            ],
        )

        with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(mock_pipe, "bf16")):
            base_out = pred.predict_causal(batch)
            calls_after_base = mock_pipe.calls
            self.assertGreater(calls_after_base, 0)
            self.assertTrue(all(cl is False for cl in mock_pipe.seen_cross_learning))
            self.assertEqual(pred.runtime_meta["batch_independence_max_diff"], 0.0)
            self.assertTrue(pred.runtime_meta["batch_independence_passed"])
            self.assertTrue(pred.runtime_meta["mask_future_actions"])

            # Verify ZERO action columns ever entered Chronos future_covariates
            for act_col in (
                "heating_setpoint",
                "ventilation_setpoint",
                "co2_setpoint_effective",
                "humidity_deficit_setpoint",
            ):
                self.assertNotIn(act_col, mock_pipe.seen_future_keys)
            # Weather + clock harmonics MUST be present in future_covariates
            for keep_col in (
                "nwp_outside_temperature",
                "nwp_outside_radiation",
                "sin_24",
                "cos_24",
                "sin_12",
                "cos_12",
            ):
                self.assertIn(keep_col, mock_pipe.seen_future_keys)
            # Past observations remain causal in past_covariates
            self.assertIn("outside_temperature", mock_pipe.seen_past_keys)

            # Action perturbation on a 16-origin probe subset MUST hit origin cache (0 new calls) and be 100% invariant
            sub_idx = np.arange(0, 32, 2, dtype=np.int64)
            pert_act = batch.with_perturbed_future("heating_setpoint", +2.0, subset_indices=sub_idx)
            pert_act_out = pred.predict_causal(pert_act)
            self.assertEqual(mock_pipe.calls, calls_after_base, "Action-only probe should reuse weather origin cache!")
            for tname in spec["targets"]:
                np.testing.assert_allclose(pert_act_out[tname], base_out[tname][sub_idx], atol=0.0, rtol=0.0)

            # Weather NWP perturbation MUST miss cache and change predictions!
            pert_wx = batch.with_perturbed_future("nwp_outside_temperature", +5.0, subset_indices=sub_idx)
            pert_wx_out = pred.predict_causal(pert_wx)
            self.assertGreater(mock_pipe.calls, calls_after_base, "Weather perturbation must miss cache!")
            self.assertGreater(
                float(np.max(np.abs(pert_wx_out["air_temperature"] - base_out["air_temperature"][sub_idx]))),
                0.05,
            )

        # Verify existing Chronos3_Small_FutureCov (mask_future_actions=False) is NOT crippled!
        mock_pipe_fc = _DeterministicMockChronosPipeline()
        pred_fc = gh_gpu.ChronosTSFMPredictor(
            spec,
            model_id="amazon/chronos-3-small",
            use_covariates=True,
            use_future_covariates=True,
            mask_future_actions=False,
            context_length=96,
            device="cpu",
            batch_size=16,
        )
        pred_fc.fit(fit_df, future=fit_future)
        self.assertIn("heating_setpoint", pred_fc.known_future_cols_)
        with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(mock_pipe_fc, "bf16")):
            _ = pred_fc.predict_causal(batch)
        self.assertIn("heating_setpoint", mock_pipe_fc.seen_future_keys)

    def test_action_masked_monotonicity_confounding_and_psychrometrics(self) -> None:
        # Test BOTH Chronos3_Small_ActionMasked (under adversarial negative confounding!) and Chronos2_ActionMasked
        for method_name, expected_model_id, confound in (
            ("Chronos3_Small_ActionMasked", "amazon/chronos-3-small", True),
            ("Chronos2_ActionMasked", "amazon/chronos-2", False),
        ):
            with self.subTest(method=method_name, confound=confound):
                gh_gpu._release_model_cache()
                spec, fit_df, fit_future, batch = _make_synthetic_greenhouse_data(
                    confound_heating_negative=confound,
                    seed=123 if confound else 456,
                )
                regime, track, make_pred, meta = gh_gpu._method_spec(
                    method_name,
                    device="cpu",
                    batch_size=16,
                    seed=0,
                    max_epochs=10,
                    allow_cpu_fallback=False,
                )
                self.assertEqual(regime, "R2_static")
                self.assertEqual(track, core.TRACK_FOUNDATION)
                self.assertEqual(meta["checkpoint"], expected_model_id)
                self.assertTrue(meta["mask_future_actions"])
                self.assertTrue(meta["causal_action_head"])

                pred = make_pred(spec)
                self.assertEqual(pred.model_id, expected_model_id)
                pred.fit(fit_df, future=fit_future)

                mock_pipe = _DeterministicMockChronosPipeline()
                with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(mock_pipe, "bf16")):
                    base_out = pred.predict_causal(batch)
                    calls_after_base = mock_pipe.calls
                    self.assertEqual(pred.runtime_meta["batch_independence_max_diff"], 0.0)
                    self.assertNotIn("heating_setpoint", mock_pipe.seen_future_keys)
                    self.assertNotIn("ventilation_setpoint", mock_pipe.seen_future_keys)
                    self.assertNotIn("co2_setpoint_effective", mock_pipe.seen_future_keys)

                    # 1. heating_setpoint (+2.0C) -> strictly increases air_temperature & vpd_kpa
                    b_heat = batch.with_perturbed_future("heating_setpoint", +2.0, clip=(5.0, 40.0))
                    out_heat = pred.predict_causal(b_heat)
                    d_t_heat = out_heat["air_temperature"] - base_out["air_temperature"]
                    d_v_heat = out_heat["vpd_kpa"] - base_out["vpd_kpa"]
                    self.assertTrue(np.all(d_t_heat > 0.01), f"{method_name}: min d_t_heat={d_t_heat.min()}")
                    self.assertTrue(np.all(d_v_heat > 0.002), f"{method_name}: min d_v_heat={d_v_heat.min()}")

                    # 2. ventilation_setpoint (+2.0C) -> strictly increases air_temperature (>= 0.005)
                    b_vent = batch.with_perturbed_future("ventilation_setpoint", +2.0, clip=(5.0, 45.0))
                    out_vent = pred.predict_causal(b_vent)
                    d_t_vent = out_vent["air_temperature"] - base_out["air_temperature"]
                    self.assertTrue(np.all(d_t_vent >= 0.005), f"{method_name}: min d_t_vent={d_t_vent.min()}")

                    # 3. co2_setpoint_effective (+200ppm) -> strictly increases co2_concentration
                    #    AND EXACT 0.0 on air_temperature!
                    b_co2 = batch.with_perturbed_future("co2_setpoint_effective", +200.0, clip=(400.0, 5000.0))
                    out_co2 = pred.predict_causal(b_co2)
                    d_c_co2 = out_co2["co2_concentration"] - base_out["co2_concentration"]
                    d_t_co2 = out_co2["air_temperature"] - base_out["air_temperature"]
                    self.assertTrue(np.all(d_c_co2 > 2.0), f"{method_name}: min d_c_co2={d_c_co2.min()}")
                    np.testing.assert_allclose(d_t_co2, 0.0, atol=0.0, rtol=0.0)

                    # All 3 action probes hit the weather-only cache (zero redundant Chronos calls!)
                    self.assertEqual(mock_pipe.calls, calls_after_base)

                # 4. Pre-clip psychrometric bounds even when backbone predicts extreme negative / super-saturated VPD
                for extreme_vpd_bias in (-5.0, +10.0):
                    gh_gpu._release_model_cache()
                    bad_pipe = _DeterministicMockChronosPipeline(bias_vpd=extreme_vpd_bias)
                    with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(bad_pipe, "bf16")):
                        bounded = pred.predict_causal(batch)
                    t_hat = bounded["air_temperature"]
                    v_hat = bounded["vpd_kpa"]
                    es = gh_gpu._tetens_es_kpa(t_hat)
                    self.assertTrue(np.all(np.isfinite(t_hat) & np.isfinite(v_hat)))
                    self.assertTrue(np.all(v_hat >= -1e-12))
                    self.assertTrue(np.all(v_hat <= es + 1e-12))

    def test_aicu_automatoes_and_sparse_nan_robustness(self) -> None:
        # Case 1: AiCU-like (heating_setpoint 100% NaN in fit & stage)
        spec1, fit1, fut1, batch1 = _make_synthetic_greenhouse_data(heating_nan_mode="aicu_all_nan", seed=7)
        pred1 = gh_gpu.ChronosActionMaskedPredictor(spec1, model_id="amazon/chronos-3-small", device="cpu")
        pred1.fit(fit1, future=fut1)
        self.assertIn("air_temperature@1", pred1.action_head_.skipped_terms_)
        skipped_cols = {e["col"] for e in pred1.action_head_.skipped_terms_["air_temperature@1"]}
        self.assertIn("heating_setpoint", skipped_cols)
        with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(_DeterministicMockChronosPipeline(), "bf16")):
            out1 = pred1.predict_causal(batch1)
            out1_vent = pred1.predict_causal(batch1.with_perturbed_future("ventilation_setpoint", +2.0))
        for tname in spec1["targets"]:
            self.assertTrue(np.all(np.isfinite(out1[tname])))
        self.assertTrue(np.all(out1_vent["air_temperature"] - out1["air_temperature"] >= 0.005))

        # Case 2: Automatoes-like (ventilation_setpoint 84% NaN in fit -> 0% NaN in stage)
        gh_gpu._release_model_cache()
        spec2, fit2, fut2, batch2 = _make_synthetic_greenhouse_data(vent_nan_mode="automatoes_sparse_fit", seed=11)
        pred2 = gh_gpu.ChronosActionMaskedPredictor(spec2, model_id="amazon/chronos-3-small", device="cpu")
        pred2.fit(fit2, future=fut2)
        self.assertIn("air_temperature@1", pred2.action_head_.skipped_terms_)
        skipped_cols2 = {e["col"] for e in pred2.action_head_.skipped_terms_["air_temperature@1"]}
        self.assertIn("ventilation_setpoint", skipped_cols2)
        with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(_DeterministicMockChronosPipeline(), "bf16")):
            out2 = pred2.predict_causal(batch2)
            out2_heat = pred2.predict_causal(batch2.with_perturbed_future("heating_setpoint", +2.0))
            out2_co2 = pred2.predict_causal(batch2.with_perturbed_future("co2_setpoint_effective", +200.0))
        for tname in spec2["targets"]:
            self.assertTrue(np.all(np.isfinite(out2[tname])))
        # Heating & CO2 remain active and compliant; CO2 -> temp remains exact 0.0
        self.assertTrue(np.all(out2_heat["air_temperature"] - out2["air_temperature"] > 0.01))
        self.assertTrue(np.all(out2_co2["co2_concentration"] - out2["co2_concentration"] > 2.0))
        np.testing.assert_allclose(out2_co2["air_temperature"] - out2["air_temperature"], 0.0, atol=0.0)

        # Case 3: AICU-like (~25-30% intermittent finite coverage in both fit & stage)
        gh_gpu._release_model_cache()
        spec3, fit3, fut3, batch3 = _make_synthetic_greenhouse_data(
            heating_nan_mode="sparse_25pct",
            vent_nan_mode="sparse_30pct",
            co2_nan_mode="sparse_25pct",
            seed=19,
        )
        pred3 = gh_gpu.ChronosActionMaskedPredictor(spec3, model_id="amazon/chronos-2", device="cpu")
        pred3.fit(fit3, future=fut3)
        with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(_DeterministicMockChronosPipeline(), "bf16")):
            out3 = pred3.predict_causal(batch3)
            out3_heat = pred3.predict_causal(batch3.with_perturbed_future("heating_setpoint", +2.0))
        for tname in spec3["targets"]:
            self.assertTrue(np.all(np.isfinite(out3[tname])))
        # On rows where future heating_setpoint is finite, response is strictly positive; where NaN, exact 0.0
        fin_h1 = np.isfinite(batch3.future_known("heating_setpoint", 1))
        if np.any(fin_h1):
            self.assertTrue(
                np.all((out3_heat["air_temperature"][fin_h1, 0] - out3["air_temperature"][fin_h1, 0]) > 0.01)
            )
        if np.any(~fin_h1):
            np.testing.assert_allclose(
                out3_heat["air_temperature"][~fin_h1, 0] - out3["air_temperature"][~fin_h1, 0], 0.0, atol=0.0
            )


@unittest.skipUnless(HAS_BASELINE_DEPS, "requires optional pandas + scikit-learn baseline dependencies")
class TestRegistrationAndRealAGCIntegration(unittest.TestCase):
    """Verify runner/greenhouse_gpu registration and optional real-AGC end-to-end compliance."""

    def test_runner_and_greenhouse_gpu_registration(self) -> None:
        new_methods = (
            "Chronos2_ActionMasked",
            "Chronos3_Small_WeatherOnly",
            "Chronos3_Small_ActionMasked",
        )
        for m in new_methods:
            self.assertIn(m, gh_gpu.ALL_GPU_METHODS)
            self.assertIn(m, gh_gpu.DEFAULT_GPU_METHODS_V2)
            self.assertIn(m, gh_gpu.FULL_GPU_METHODS_V2)
            self.assertIn(m, runner.DETERMINISTIC_METHODS)
            self.assertFalse(runner.is_stochastic_method(m))

        # Existing FutureCov baselines remain untouched
        self.assertIn("Chronos2_FutureCov", gh_gpu.DEFAULT_GPU_METHODS_V2)
        self.assertIn("Chronos3_Small_FutureCov", gh_gpu.DEFAULT_GPU_METHODS_V2)

        resolved_std = runner.resolve_suite_mode_methods(
            "greenhouse_gpu", mode="standard", protocol="v2_disjoint", include_chronos3=True
        )
        for m in new_methods:
            self.assertIn(m, resolved_std)

        # CLI --list-methods prints all 3
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = gh_gpu.main(["--list-methods"])
        self.assertEqual(rc, 0)
        listed = set(buf.getvalue().splitlines())
        for m in new_methods:
            self.assertIn(m, listed)

    def test_real_agc_edge_cases_end_to_end(self) -> None:
        data_root = core.resolve_data_root(None)
        if not (data_root / "greenhouse" / "agc_cucumber_2018").is_dir() or not (
            data_root / "greenhouse" / "agc_tomato_2019"
        ).is_dir():
            self.skipTest(f"Real AGC data not present under {data_root}")

        from ecogym.evaluation.suite import extract_diagnostic_violation_rate

        gh_gpu._release_model_cache()
        mock_pipe = _DeterministicMockChronosPipeline()
        with patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(mock_pipe, "bf16")):
            for ref in (
                "greenhouse.agc2018.cucumber.control_climate@1:Sonoma",
                "greenhouse.agc2018.cucumber.control_climate@1:AiCU",
                "greenhouse.agc2019.tomato.control_climate@1:AICU",
                "greenhouse.agc2019.tomato.control_climate@1:Automatoes",
            ):
                res_wo = core.evaluate_method(
                    ref,
                    lambda spec: gh_gpu.ChronosTSFMPredictor(
                        spec,
                        model_id="amazon/chronos-3-small",
                        use_covariates=True,
                        use_future_covariates=True,
                        mask_future_actions=True,
                        device="cpu",
                    ),
                    method="Chronos3_Small_WeatherOnly",
                    regime="R2_static",
                    run_v2_audits=True,
                )
                self.assertEqual(res_wo.extra["probe_sample_size"], 32)
                self.assertEqual(res_wo.extra["judge_wall_limit_seconds"], 1800.0)
                self.assertTrue(res_wo.extra["within_judge_wall_limit"])
                self.assertFalse(res_wo.extra["uses_non_judge_online_probe_hook"])
                self.assertEqual(res_wo.extra["batch_independence_max_diff"], 0.0)

                res_am = core.evaluate_method(
                    ref,
                    lambda spec: gh_gpu.ChronosActionMaskedPredictor(
                        spec, model_id="amazon/chronos-3-small", device="cpu"
                    ),
                    method="Chronos3_Small_ActionMasked",
                    regime="R2_static",
                    run_v2_audits=True,
                )
                ps = (res_am.probes or {}).get("summary") or {}
                self.assertTrue(ps.get("probe_passed"), f"{ref}: probes failed: {res_am.probes}")
                self.assertEqual(ps.get("active_control_pass_rate"), 1.0)
                self.assertEqual(res_am.extra["probe_sample_size"], 32)
                self.assertTrue(res_am.extra["upstream_base_cache_reused"])
                self.assertEqual(res_am.extra["batch_independence_max_diff"], 0.0)
                viol = extract_diagnostic_violation_rate(res_am.diagnostics or {})
                self.assertEqual(viol, 0.0)


if __name__ == "__main__":
    unittest.main()
