"""Zero-leakage, ecogym-exact evaluation harness for external baselines.

Strict invariants enforced by this module:
1. Only ``stage == "model_selection"`` is permitted. Requesting ``"validation"``,
   ``"final_test"``, or any other stage raises ``ValueError``. Sealed APIs are
   never imported or invoked.
2. Evaluation reuses ``ecogym.evaluation.harness.Bench``,
   ``ecogym.episodes.judge.stage_stream``, ``ecogym.episodes.judge.score``, and
   ``ecogym.evaluation.scoring`` directly so physical bounds clipping,
   fit-selected naive baselines, eligible origins, coverage penalty (-1.0), and
   bounded symmetric RMSE skill match ``ecogym`` bit-for-bit.
3. Supports Regime 1 (``R1_cal_fit``), Regime 2 (``R2_static``, fit once on
   ``t < stage_start`` with strictly causal ``<= t`` batched or streaming reads),
   and Regime 3 (``R3_online``, full ``causal_stream/2`` step-by-step streaming).
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ecogym.data.catalog import dataset_spec
from ecogym.domains import load_domains
from ecogym.episodes.judge import (
    SUBMISSION,
    Run,
    Stream,
    episode_of,
    predictor_spec,
    score as ecogym_score,
    stage_stream,
    timestamps as ecogym_timestamps,
    visible_columns,
)
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.suite import signed_rank_critical, signed_rank_interval, t_quantile
from ecogym.protocol.views import forward_fill
from ecogym.solvers.base import Genome
from ecogym.task.spec import task_spec

ALLOWED_STAGE = "model_selection"
FORBIDDEN_STAGES = frozenset({"validation", "final_test"})
VALID_REGIMES = ("R1_cal_fit", "R2_static", "R3_online", "R4_cross_episode")
BUILTIN_METHODS = ("naive", "recipe_seed", "recipe_seed_eq", "expert", "expert_equal_history")
BUILTIN_REGIMES: dict[str, str] = {
    "naive": "R1_cal_fit",
    "recipe_seed": "R1_cal_fit",
    "recipe_seed_eq": "R2_static",
    "expert": "R1_cal_fit",
    "expert_equal_history": "R2_static",
}
RESULT_SCHEMA_VERSION = "ecogym.external_baseline/1"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

DATASET_TASKS: dict[str, dict[str, Any]] = {
    "agc_cucumber_2018": {
        "domain": "greenhouse",
        "suite": "greenhouse.wide.climate@2",
        "step": "1h",
        "horizons": (1, 6, 24),
        "targets": ("air_temperature", "relative_humidity", "co2_concentration"),
        "train": (
            "greenhouse.agc2018.cucumber.climate@1",
            "greenhouse.agc2018.cucumber.climate@1:DeepGreens",
            "greenhouse.agc2018.cucumber.climate@1:Croperators",
            "greenhouse.agc2018.cucumber.climate@1:iGrow",
        ),
        "holdout": (
            "greenhouse.agc2018.cucumber.climate@1:Sonoma",
        ),
    },
    "agc_tomato_2019": {
        "domain": "greenhouse",
        "suite": "greenhouse.wide.climate@2",
        "step": "1h",
        "horizons": (1, 6, 24),
        "targets": ("air_temperature", "relative_humidity", "co2_concentration"),
        "train": (
            "greenhouse.agc2019.tomato.climate@1",
            "greenhouse.agc2019.tomato.climate@1:Automatoes",
            "greenhouse.agc2019.tomato.climate@1:Digilog",
            "greenhouse.agc2019.tomato.climate@1:TheAutomators",
        ),
        "holdout": (
            "greenhouse.agc2019.tomato.climate@1:IUACAAS",
        ),
    },
    "microcosm_algae_b1_2026": {
        "domain": "microcosm",
        "suite": "microcosm.community@1",
        "step": "1d",
        "horizons": (1, 2, 3),
        "targets": ("log_synwsp", "log_chlre", "log_gollo", "log_scesp", "log_chlvu"),
        "train": (
            "microcosm.b1.community@1",
            "microcosm.b1.community@1:B1_T35_L0",
            "microcosm.b1.community@1:B1_T25_L9",
        ),
        "holdout": (
            "microcosm.b1.community@1:B1_T35_L9",
        ),
    },
    "microcosm_algae_b2_2026": {
        "domain": "microcosm",
        "suite": "microcosm.community@1",
        "step": "1d",
        "horizons": (1, 2, 3),
        "targets": ("log_synwsp", "log_chlre", "log_scesp", "log_chlvu"),
        "train": (
            "microcosm.b2.community@1",
            "microcosm.b2.community@1:B2_RD_N001",
            "microcosm.b2.community@1:B2_BU_N100",
            "microcosm.b2.community@1:B2_RB_N001",
            "microcosm.b2.community@1:B2_WT_L0_L3",
        ),
        "holdout": (
            "microcosm.b2.community@1:B2_BU_N001",
            "microcosm.b2.community@1:B2_RB_N100",
            "microcosm.b2.community@1:B2_WT_L6_L9",
        ),
    },
}

ALL_DATASETS: tuple[str, ...] = tuple(DATASET_TASKS.keys())
GREENHOUSE_DATASETS: tuple[str, ...] = ("agc_cucumber_2018", "agc_tomato_2019")
MICROCOSM_DATASETS: tuple[str, ...] = ("microcosm_algae_b1_2026", "microcosm_algae_b2_2026")

SUITES: dict[str, dict[str, Any]] = {
    "greenhouse.wide.climate@2": {
        "domain": "greenhouse",
        "datasets": GREENHOUSE_DATASETS,
        "train": DATASET_TASKS["agc_cucumber_2018"]["train"] + DATASET_TASKS["agc_tomato_2019"]["train"],
        "holdout": DATASET_TASKS["agc_cucumber_2018"]["holdout"] + DATASET_TASKS["agc_tomato_2019"]["holdout"],
    },
    "microcosm.community@1": {
        "domain": "microcosm",
        "datasets": MICROCOSM_DATASETS,
        "train": DATASET_TASKS["microcosm_algae_b1_2026"]["train"] + DATASET_TASKS["microcosm_algae_b2_2026"]["train"],
        "holdout": (
            DATASET_TASKS["microcosm_algae_b1_2026"]["holdout"]
            + DATASET_TASKS["microcosm_algae_b2_2026"]["holdout"]
        ),
    },
}

_TASK_TO_META: dict[str, tuple[str, str]] = {}
for _ds, _info in DATASET_TASKS.items():
    for _ref in _info["train"]:
        _TASK_TO_META[_ref] = (_ds, "train")
    for _ref in _info["holdout"]:
        _TASK_TO_META[_ref] = (_ds, "holdout")

_SAFE_METHOD_RE = re.compile(r"[^A-Za-z0-9._+-]+")


def assert_allowed_stage(stage: str) -> str:
    """Hard-enforce development-only evaluation on ``model_selection``."""
    if not isinstance(stage, str):
        raise ValueError(f"stage must be a string, got {type(stage).__name__}")
    if stage in FORBIDDEN_STAGES:
        raise ValueError(
            f"Forbidden sealed stage {stage!r}: external baselines must ONLY evaluate on {ALLOWED_STAGE!r}."
        )
    if stage != ALLOWED_STAGE:
        raise ValueError(f"Unsupported stage {stage!r}: only {ALLOWED_STAGE!r} is permitted.")
    return stage


def assert_valid_regime(regime: str) -> str:
    if regime not in VALID_REGIMES:
        raise ValueError(f"Invalid regime {regime!r}; expected one of {VALID_REGIMES}")
    return regime


def dataset_tasks(dataset: str, split: str = "all") -> tuple[str, ...]:
    """Return canonical task refs for ``dataset`` (split: ``'train'``, ``'holdout'``, or ``'all'``)."""
    if dataset not in DATASET_TASKS:
        raise KeyError(f"Unknown dataset {dataset!r}; known: {', '.join(ALL_DATASETS)}")
    info = DATASET_TASKS[dataset]
    if split == "train":
        return tuple(info["train"])
    if split == "holdout":
        return tuple(info["holdout"])
    if split == "all":
        return tuple(info["train"]) + tuple(info["holdout"])
    raise ValueError(f"split must be 'train', 'holdout', or 'all'; got {split!r}")


def dataset_of_task(task_ref: str) -> str:
    if task_ref in _TASK_TO_META:
        return _TASK_TO_META[task_ref][0]
    load_domains()
    return task_spec(task_ref).dataset


def split_of_task(task_ref: str) -> str:
    if task_ref in _TASK_TO_META:
        return _TASK_TO_META[task_ref][1]
    return "unknown"


def task_episode(task_ref: str) -> str:
    load_domains()
    spec = task_spec(task_ref)
    if len(spec.episodes) != 1:
        raise ValueError(f"{task_ref} is not a single-episode task")
    return spec.episodes[0]


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve ``ECOGYM_DATA_ROOT`` with safe local & Colab fallbacks."""
    if data_root is not None and str(data_root).strip():
        return Path(data_root).expanduser().resolve()
    configured = os.environ.get("ECOGYM_DATA_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    candidates = (
        Path.home() / ".ecogym" / "data",
        Path.home() / ".ecologyrsi-dsh" / "data",
        Path("/content/ecogym_data"),
        Path("/content/data"),
        Path("/content/drive/MyDrive/ecogym_data"),
    )
    for path in candidates:
        if (path / "greenhouse" / "agc_cucumber_2018").is_dir() or (path / "greenhouse" / "agc_tomato_2019").is_dir():
            return path
    for path in candidates:
        if path.is_dir():
            return path
    return Path.home() / ".ecogym" / "data"


def open_bench(task_ref: str, *, data_root: str | Path | None = None) -> Bench:
    """Open an ``ecogym`` ``Bench`` for ``task_ref`` without breaking bundled microcosm data."""
    load_domains()
    spec = task_spec(task_ref)
    dspec = dataset_spec(spec.dataset)
    resolved = resolve_data_root(data_root)
    if (resolved / dspec.path).is_dir():
        return Bench.open(spec, root=resolved)
    # Note: ecogym.data.catalog.dataset_dir only checks bundled_dir when root is None.
    if dspec.bundled_dir is not None and dspec.bundled_dir.is_dir():
        return Bench.open(spec, root=None)
    return Bench.open(spec, root=resolved)


def get_reference_scores(
    task_ref: str,
    *,
    data_root: str | Path | None = None,
    stage: str = ALLOWED_STAGE,
) -> dict[str, float]:
    """Return ``Bench.reference_scores('model_selection')`` (strictly development stage)."""
    assert_allowed_stage(stage)
    bench = open_bench(task_ref, data_root=data_root)
    return bench.reference_scores(stage)


def _cpu_model_name() -> str:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
            if out:
                return out
        elif Path("/proc/cpuinfo").is_file():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _ram_gb() -> float | None:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            return round(int(out) / (1024**3), 2)
        if Path("/proc/meminfo").is_file():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    except Exception:
        pass
    return None


def detect_hardware(hardware: str | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Detect runtime CPU/GPU/RAM metadata; respects explicit ``hardware`` ('cpu', 'cuda', 'mps', or dict)."""
    if isinstance(hardware, Mapping):
        info = dict(hardware)
        info.setdefault("label", info.get("device", "unknown"))
        return info

    requested = str(hardware).strip().lower() if hardware else "auto"
    cpu = _cpu_model_name()
    cpu_count = os.cpu_count() or 1
    ram_gb = _ram_gb()
    torch_version: str | None = None
    cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    mps_available = False

    try:
        import torch  # type: ignore[import-not-found]

        torch_version = str(getattr(torch, "__version__", ""))
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            gpu_vram_gb = round(float(props.total_memory) / (1024**3), 2)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_available = True
    except Exception:
        pass

    if requested == "cpu":
        device = "cpu"
        accelerator = "none"
        label = f"CPU ({cpu}, {cpu_count} cores)"
    elif requested in ("cuda", "gpu") or (requested == "auto" and gpu_name is not None):
        if gpu_name is not None:
            device = "cuda"
            accelerator = gpu_name
            vram_txt = f" ({gpu_vram_gb:.1f}GB)" if gpu_vram_gb is not None else ""
            label = f"GPU ({gpu_name}{vram_txt})"
        elif requested in ("cuda", "gpu") and mps_available:
            device = "mps"
            accelerator = f"Apple MPS ({cpu})"
            label = f"MPS ({cpu})"
        else:
            device = "cpu"
            accelerator = "none"
            label = f"CPU ({cpu}, {cpu_count} cores)"
    elif requested == "mps" or (requested == "auto" and mps_available):
        device = "mps" if mps_available else "cpu"
        accelerator = f"Apple MPS ({cpu})" if mps_available else "none"
        label = f"MPS ({cpu})" if mps_available else f"CPU ({cpu}, {cpu_count} cores)"
    else:
        device = requested
        accelerator = gpu_name or ("Apple MPS" if mps_available else "none")
        label = str(hardware)

    return {
        "device": device,
        "requested": requested,
        "accelerator": accelerator,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "cpu": cpu,
        "cpu_count": cpu_count,
        "ram_gb": ram_gb,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "label": label,
    }


def _steps_to_datetime_index(steps: np.ndarray, step: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(ecogym_timestamps(steps, step), name="time")


def _build_dataframe(steps: np.ndarray, values: np.ndarray, columns: Sequence[str], step: str) -> pd.DataFrame:
    return pd.DataFrame(
        np.asarray(values, dtype=np.float64).copy(),
        index=_steps_to_datetime_index(steps, step),
        columns=list(columns),
    )


def _coerce_finite(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def safe_method_filename(method: str) -> str:
    cleaned = _SAFE_METHOD_RE.sub("_", str(method).strip()).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid method name for filename: {method!r}")
    return cleaned


def result_path(dataset: str, method: str, results_dir: str | Path = DEFAULT_RESULTS_DIR) -> Path:
    return Path(results_dir) / dataset / f"{safe_method_filename(method)}.json"


def save_result_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write strictly RFC-8259 JSON (no NaN/Infinity literals)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(dict(payload))
    encoded = (json.dumps(clean, indent=2, sort_keys=False, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_result_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CausalBatch:
    """Immutable, strictly causal view over eligible ``model_selection`` origins for ``R2_static`` predictors.

    Every accessor enforces ``step <= origin_step`` (exact integer step arithmetic,
    automatically immune to 2019 DST row-shift traps) and never exposes rows after
    any origin or non-visible (``outcome``) columns.
    """

    def __init__(
        self,
        bench: Bench,
        stream: Stream,
        data: StageData,
        spec: dict[str, Any],
        *,
        regime: str = "R2_static",
    ) -> None:
        assert_allowed_stage(stream.stage)
        assert_valid_regime(regime)
        self.spec: dict[str, Any] = dict(spec)
        self.regime: str = regime
        self.task_ref: str = bench.task.id
        self.dataset: str = bench.task.dataset
        self.episode: str = episode_of(bench)
        self.step: str = bench.frame.step
        self.columns: tuple[str, ...] = tuple(stream.columns)
        self._col_index: dict[str, int] = {name: i for i, name in enumerate(self.columns)}
        self.targets: tuple[str, ...] = tuple(bench.task.target_names)
        self.horizons: tuple[int, ...] = tuple(bench.task.horizons)

        fit_len = int(stream.fit_time.size)
        all_steps = np.concatenate([stream.fit_time, stream.time]).astype(np.int64, copy=True)
        all_values = np.vstack([stream.fit_values, stream.values]).astype(np.float64, copy=True)
        if all_steps.size > 1 and np.any(np.diff(all_steps) <= 0):
            raise ValueError(f"{self.task_ref}: concatenated stream steps must be strictly increasing")
        all_steps.setflags(write=False)
        all_values.setflags(write=False)

        self._fit_len: int = fit_len
        self._all_steps: np.ndarray = all_steps
        self._all_values: np.ndarray = all_values
        self._origin_pos: np.ndarray = (fit_len + stream.ask).astype(np.int64, copy=True)
        self._origin_pos.setflags(write=False)
        if self._origin_pos.size and (
            int(self._origin_pos.min()) < fit_len or int(self._origin_pos.max()) >= int(all_steps.size)
        ):
            raise ValueError(f"{self.task_ref}: origin positions out of bounds")

        origin_steps = all_steps[self._origin_pos].copy()
        origin_steps.setflags(write=False)
        self.origin_steps: np.ndarray = origin_steps
        self.origin_times: pd.DatetimeIndex = _steps_to_datetime_index(origin_steps, self.step)

        if regime == "R1_cal_fit":
            cal_start, cal_end = bench.partitions.intervals["calibration_fit"][self.episode]
            cal_mask = (stream.fit_time >= cal_start) & (stream.fit_time < cal_end)
            fit_steps_arr = stream.fit_time[cal_mask].astype(np.int64, copy=True)
            fit_values_arr = stream.fit_values[cal_mask].astype(np.float64, copy=True)
        else:
            fit_steps_arr = all_steps[:fit_len].copy()
            fit_values_arr = all_values[:fit_len].copy()
        fit_steps_arr.setflags(write=False)
        fit_values_arr.setflags(write=False)
        self._fit_values: np.ndarray = fit_values_arr
        self.fit_steps: np.ndarray = fit_steps_arr
        self.fit_times: pd.DatetimeIndex = _steps_to_datetime_index(self.fit_steps, self.step)
        self._fill_cache: dict[tuple[str, int], np.ndarray] = {}
        self._zeros_episode: np.ndarray = np.zeros(all_steps.size, dtype=np.int32)
        self._zeros_episode.setflags(write=False)

    @property
    def n_origins(self) -> int:
        return int(self._origin_pos.size)

    def fit_frame(self) -> pd.DataFrame:
        """Read-only copy of the exact fit window (``calibration_fit`` for R1, ``t < stage_start`` for R2)."""
        return _build_dataframe(
            self.fit_steps,
            self._fit_values,
            self.columns,
            self.step,
        )

    def _lookup_exact(self, col_values: np.ndarray, k: int) -> np.ndarray:
        if isinstance(k, bool) or int(k) < 0:
            raise ValueError(f"Causal violation: lag k must be an integer >= 0, got {k!r}")
        lag_steps = int(k)
        target_steps = self.origin_steps - lag_steps
        n_total = int(self._all_steps.size)
        if n_total == 0 or self.n_origins == 0:
            return np.full(self.n_origins, np.nan, dtype=np.float64)
        idx = np.searchsorted(self._all_steps, target_steps)
        clipped = np.clip(idx, 0, n_total - 1)
        valid = (idx < n_total) & (self._all_steps[clipped] == target_steps) & (clipped <= self._origin_pos)
        out = np.full(self.n_origins, np.nan, dtype=np.float64)
        out[valid] = col_values[clipped[valid]]
        return out

    def lag(self, column: str, k: int) -> np.ndarray:
        """Values of ``column`` at exact step ``t_origin - k`` (``k >= 0``), NaN if absent."""
        if column not in self._col_index:
            raise KeyError(f"Unknown visible column {column!r}; available: {self.columns}")
        return self._lookup_exact(self._all_values[:, self._col_index[column]], k)

    def current(self, column: str) -> np.ndarray:
        """Values of ``column`` at each origin ``t_origin`` (``k = 0``)."""
        return self.lag(column, 0)

    def baseline(self, target: str, horizon: int) -> np.ndarray:
        """Fit-selected causal naive baseline value for ``(target, horizon)`` at each origin."""
        cell_key = f"{target}@{int(horizon)}"
        baselines = self.spec.get("baselines") or {}
        kind = baselines.get(cell_key, "persistence")
        persistence = self.lag(target, 0)
        season = int(self.spec.get("season_steps", 1))
        if kind == "seasonal" and int(horizon) <= season:
            seasonal = self.lag(target, season - int(horizon))
            return np.where(np.isfinite(seasonal), seasonal, persistence)
        return persistence

    def lag_filled(self, column: str, k: int, max_age: int) -> np.ndarray:
        """Causally forward-filled (up to ``max_age`` steps) values of ``column`` at ``t_origin - k``."""
        if column not in self._col_index:
            raise KeyError(f"Unknown visible column {column!r}; available: {self.columns}")
        if isinstance(max_age, bool) or int(max_age) < 0:
            raise ValueError(f"max_age must be an integer >= 0, got {max_age!r}")
        key = (column, int(max_age))
        filled = self._fill_cache.get(key)
        if filled is None:
            raw = self._all_values[:, self._col_index[column]]
            filled = forward_fill(raw, self._all_steps, self._zeros_episode, int(max_age))
            filled.setflags(write=False)
            self._fill_cache[key] = filled
        return self._lookup_exact(filled, k)

    def window_array(
        self,
        origin_idx: int,
        columns: Sequence[str] | None = None,
        lookback: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly causal ``(steps, values)`` ending at ``origin_idx`` (inclusive)."""
        if origin_idx < 0 or origin_idx >= self.n_origins:
            raise IndexError(f"origin_idx {origin_idx} out of range [0, {self.n_origins})")
        end = int(self._origin_pos[origin_idx]) + 1
        if lookback is not None:
            if isinstance(lookback, bool) or int(lookback) < 1:
                raise ValueError(f"lookback must be >= 1, got {lookback!r}")
            start = max(0, end - int(lookback))
        else:
            start = 0
        steps = self._all_steps[start:end].copy()
        if columns is None:
            vals = self._all_values[start:end].copy()
        else:
            col_idx = [self._col_index[c] for c in columns]
            vals = self._all_values[start:end, col_idx].copy()
        return steps, vals

    def window(self, origin_idx: int, lookback: int | None = None) -> pd.DataFrame:
        """Return strictly causal ``DataFrame`` containing only rows with ``step <= origin_steps[origin_idx]``."""
        steps, vals = self.window_array(origin_idx, columns=None, lookback=lookback)
        return _build_dataframe(steps, vals, self.columns, self.step)

    def window_matrix(self, columns: Sequence[str] | None = None, lookback: int = 48) -> np.ndarray:
        """Vectorized strictly causal 3D tensor of shape ``(n_origins, lookback, n_cols)``.

        Entry ``[i, j, c]`` is column ``c`` at exact step ``origin_steps[i] - (lookback - 1 - j)``,
        so ``j = lookback - 1`` is ``t_origin`` and every entry is strictly ``<= t_origin``.
        """
        if isinstance(lookback, bool) or int(lookback) < 1:
            raise ValueError(f"lookback must be >= 1, got {lookback!r}")
        lb = int(lookback)
        cols = self.columns if columns is None else tuple(columns)
        col_idx = [self._col_index[c] for c in cols]
        out = np.full((self.n_origins, lb, len(col_idx)), np.nan, dtype=np.float64)
        n_total = int(self._all_steps.size)
        if n_total == 0 or self.n_origins == 0 or not col_idx:
            return out
        offsets = np.arange(lb - 1, -1, -1, dtype=np.int64)
        target_steps = self.origin_steps[:, None] - offsets[None, :]
        idx = np.searchsorted(self._all_steps, target_steps)
        clipped = np.clip(idx, 0, n_total - 1)
        valid = (idx < n_total) & (self._all_steps[clipped] == target_steps) & (clipped <= self._origin_pos[:, None])
        src = self._all_values[:, col_idx]
        rows, win_pos = np.nonzero(valid)
        out[rows, win_pos, :] = src[clipped[rows, win_pos], :]
        return out

    def iter_origins(self, lookback: int | None = None) -> Iterator[tuple[int, pd.Timestamp, pd.DataFrame]]:
        """Yield ``(origin_idx, origin_timestamp, causal_history_df)`` strictly causally."""
        for i in range(self.n_origins):
            yield i, self.origin_times[i], self.window(i, lookback=lookback)


@dataclass(slots=True)
class TaskResult:
    task: str
    dataset: str
    episode: str
    split: str
    stage: str
    method: str
    regime: str
    status: str
    error: str | None
    score: float | None
    coverage: float | None
    origins: int
    clipped: int
    fit_seconds: float | None
    wall_seconds: float
    horizons: dict[str, float] = field(default_factory=dict)
    targets: dict[str, float] = field(default_factory=dict)
    rmse: dict[str, dict[str, float | None]] = field(default_factory=dict)
    baseline_rmse: dict[str, dict[str, float | None]] = field(default_factory=dict)
    cells: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(asdict(self))


def _evaluation_to_task_result(
    bench: Bench,
    evaluation: Evaluation,
    *,
    method: str,
    regime: str,
    fit_seconds: float | None,
    wall_seconds: float,
    status: str = "ok",
    error: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> TaskResult:
    task_ref = bench.task.id
    raw_cells = evaluation.cells()
    horizons = {str(h): float(v) for h, v in evaluation.horizon_scores().items()}

    target_sums: dict[str, tuple[float, float]] = {}
    rmse_map: dict[str, dict[str, float | None]] = {}
    base_rmse_map: dict[str, dict[str, float | None]] = {}
    enriched_cells: list[dict[str, Any]] = []

    for cell, row, weight in zip(evaluation.stage.cells, raw_cells, evaluation.stage.weights, strict=True):
        total, total_w = target_sums.get(cell.target, (0.0, 0.0))
        target_sums[cell.target] = (total + float(weight) * float(row["objective"]), total_w + float(weight))
        rmse_map.setdefault(cell.target, {})[str(cell.horizon)] = (
            float(row["rmse"]) if math.isfinite(row["rmse"]) else None
        )
        base_rmse_map.setdefault(cell.target, {})[str(cell.horizon)] = (
            float(row["baseline_rmse"]) if math.isfinite(row["baseline_rmse"]) else None
        )
        enriched = dict(row)
        enriched["target"] = cell.target
        enriched["horizon"] = int(cell.horizon)
        enriched_cells.append(enriched)

    targets = {
        target: total / total_w
        for target, (total, total_w) in target_sums.items()
        if total_w > 0
    }
    coverage = float(np.isfinite(evaluation.predicted).mean()) if evaluation.predicted.size else 0.0
    score_val = float(evaluation.score())
    final_status = status if (status != "ok" or (math.isfinite(score_val) and coverage >= 1.0 - 1e-12)) else "partial"
    return TaskResult(
        task=task_ref,
        dataset=bench.task.dataset,
        episode=episode_of(bench),
        split=split_of_task(task_ref),
        stage=evaluation.stage.name,
        method=method,
        regime=regime,
        status=final_status,
        error=error,
        score=score_val if math.isfinite(score_val) else None,
        coverage=coverage,
        origins=int(evaluation.stage.size),
        clipped=int(evaluation.clipped.sum()),
        fit_seconds=round(float(fit_seconds), 4) if fit_seconds is not None else None,
        wall_seconds=round(float(wall_seconds), 4),
        horizons=horizons,
        targets=targets,
        rmse=rmse_map,
        baseline_rmse=base_rmse_map,
        cells=enriched_cells,
        extra=dict(extra or {}),
    )


def _fit_frame_for_regime(bench: Bench, stream: Stream, regime: str) -> pd.DataFrame:
    if regime == "R1_cal_fit":
        episode = episode_of(bench)
        fit_start, fit_end = bench.partitions.intervals["calibration_fit"][episode]
        rows = bench.frame.episode_rows(episode)
        times = bench.frame.time[rows]
        mask = (times >= fit_start) & (times < fit_end)
        cols = visible_columns(bench)
        values = np.column_stack([bench.frame.columns[name][rows][mask] for name in cols])
        return _build_dataframe(times[mask], values, cols, bench.frame.step)
    return _build_dataframe(stream.fit_time, stream.fit_values, stream.columns, bench.frame.step)


def _extract_step_forecast(
    result: Any,
    targets: Sequence[str],
    horizons: Sequence[int],
    predicted: np.ndarray,
    origin_idx: int,
) -> None:
    if not isinstance(result, Mapping):
        return
    width = len(horizons)
    for t_idx, target in enumerate(targets):
        found = result.get(target)
        if isinstance(found, (list, tuple)):
            items = found
        elif isinstance(found, np.ndarray) and found.ndim >= 1:
            items = found.tolist()
        else:
            items = []
        for h_idx in range(min(width, len(items))):
            predicted[t_idx, h_idx, origin_idx] = _coerce_finite(items[h_idx])


def _extract_batch_forecast(
    result: Any,
    targets: Sequence[str],
    horizons: Sequence[int],
    n_origins: int,
) -> np.ndarray:
    predicted = np.full((len(targets), len(horizons), n_origins), np.nan, dtype=np.float64)
    if not isinstance(result, Mapping):
        raise TypeError(f"predict_causal must return a dict mapping targets to arrays, got {type(result).__name__}")
    for t_idx, target in enumerate(targets):
        if target in result:
            arr = np.asarray(result[target], dtype=np.float64)
            if arr.shape == (n_origins, len(horizons)):
                for h_idx in range(len(horizons)):
                    col = arr[:, h_idx]
                    predicted[t_idx, h_idx, :] = np.where(np.isfinite(col), col, np.nan)
            elif len(horizons) == 1 and arr.shape == (n_origins,):
                predicted[t_idx, 0, :] = np.where(np.isfinite(arr), arr, np.nan)
            else:
                raise ValueError(
                    f"predict_causal returned shape {arr.shape} for {target!r}, "
                    f"expected ({n_origins}, {len(horizons)})"
                )
        else:
            for h_idx, horizon in enumerate(horizons):
                cell_key = f"{target}@{horizon}"
                if cell_key in result:
                    arr = np.asarray(result[cell_key], dtype=np.float64)
                    if arr.shape != (n_origins,):
                        raise ValueError(
                            f"predict_causal returned shape {arr.shape} for {cell_key!r}, expected ({n_origins},)"
                        )
                    predicted[t_idx, h_idx, :] = np.where(np.isfinite(arr), arr, np.nan)
    return predicted


def evaluate_builtin(
    task_ref: str,
    builtin_name: str,
    *,
    hardware: str | Mapping[str, Any] | None = "cpu",
    results_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    stage: str = ALLOWED_STAGE,
) -> TaskResult:
    """Evaluate a built-in ``ecogym`` reference method with bit-for-bit parity."""
    assert_allowed_stage(stage)
    if builtin_name not in BUILTIN_METHODS:
        raise ValueError(f"Unknown builtin {builtin_name!r}; expected one of {BUILTIN_METHODS}")
    del hardware, results_dir  # accepted for signature consistency

    t0 = time.monotonic()
    bench = open_bench(task_ref, data_root=data_root)
    data = bench.stage(stage)
    if builtin_name == "naive":
        regime = "R1_cal_fit"
        evaluation = Evaluation(
            Genome(SUBMISSION, {"label": "naive"}),
            data,
            data.baseline.copy(),
            np.zeros(len(data.cells), dtype=np.int64),
        )
    elif builtin_name == "recipe_seed":
        regime = "R1_cal_fit"
        evaluation = bench.evaluate(bench.preset("recipe_seed"), stage, equal_history=False)
    elif builtin_name == "recipe_seed_eq":
        regime = "R2_static"
        evaluation = bench.evaluate(bench.preset("recipe_seed"), stage, equal_history=True)
    elif builtin_name == "expert":
        regime = "R1_cal_fit"
        evaluation = bench.evaluate(bench.preset("expert"), stage, equal_history=False)
    elif builtin_name == "expert_equal_history":
        regime = "R2_static"
        evaluation = bench.evaluate(bench.preset("expert"), stage, equal_history=True)
    else:
        raise ValueError(f"Unhandled builtin {builtin_name!r}")
    wall = time.monotonic() - t0
    return _evaluation_to_task_result(
        bench,
        evaluation,
        method=builtin_name,
        regime=regime,
        fit_seconds=wall,
        wall_seconds=wall,
    )


def evaluate_method(
    task_ref: str,
    make_predictor: Callable[[dict[str, Any]], Any] | str,
    *,
    method: str,
    regime: str = "R2_static",
    hardware: str | Mapping[str, Any] | None = None,
    results_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    stage: str = ALLOWED_STAGE,
    seed: int = 0,
    extra_meta: Mapping[str, Any] | None = None,
) -> TaskResult:
    """Evaluate a predictor on one ``ecogym`` task strictly on ``model_selection``.

    Predictor contract:
    - Constructed via ``predictor = make_predictor(spec)`` where ``spec`` is
      ``ecogym.episodes.judge.predictor_spec(bench)``.
    - Fitted once via ``predictor.fit(fit_df)`` where ``fit_df`` contains ONLY
      rows strictly before ``model_selection`` starts (or ``calibration_fit`` for
      ``R1_cal_fit``).
    - Evaluated according to ``regime``:
      * ``R2_static`` (or ``R1_cal_fit``): supports ``predict_causal(batch: CausalBatch)``
        (preferred for fast vectorized / batched GPU models), ``forecast_step(ts, row)``,
        or ``forecast(history_df)``. Parameters must remain frozen after ``fit()``.
      * ``R3_online``: exact ``causal_stream/2`` step-by-step streaming over every row
        of ``model_selection`` via ``forecast_step(ts, row)`` or ``forecast(history_df)``.
    """
    assert_allowed_stage(stage)
    if isinstance(make_predictor, str):
        if make_predictor not in BUILTIN_REGIMES:
            raise ValueError(f"Unknown builtin {make_predictor!r}; expected one of {BUILTIN_METHODS}")
        regime = BUILTIN_REGIMES[make_predictor]
    assert_valid_regime(regime)

    if isinstance(make_predictor, str):
        return evaluate_builtin(
            task_ref,
            make_predictor,
            hardware=hardware,
            results_dir=results_dir,
            data_root=data_root,
            stage=stage,
        )

    del hardware, results_dir  # recorded at dataset-level JSON by evaluate_dataset
    random.seed(seed)
    np.random.seed(seed)

    bench = open_bench(task_ref, data_root=data_root)
    stream, data = stage_stream(bench, stage)
    spec = predictor_spec(bench)
    targets = tuple(bench.task.target_names)
    horizons = tuple(bench.task.horizons)
    fit_df = _fit_frame_for_regime(bench, stream, regime)

    t_start = time.monotonic()
    predictor = make_predictor(spec)
    t_fit_start = time.monotonic()
    predictor.fit(fit_df.copy())
    fit_seconds = time.monotonic() - t_fit_start

    has_causal_batch = callable(getattr(predictor, "predict_causal", None))
    has_step = callable(getattr(predictor, "forecast_step", None))
    has_forecast = callable(getattr(predictor, "forecast", None))

    if regime == "R3_online":
        if not (has_step or has_forecast):
            raise TypeError(
                f"Method {method!r} in R3_online must implement forecast_step(ts, row) or forecast(history_df)."
            )
        predicted = _run_stream(
            predictor,
            stream,
            bench.frame.step,
            targets,
            horizons,
            use_step=has_step,
            only_asked=False,
        )
    else:
        if has_causal_batch:
            batch = CausalBatch(bench, stream, data, spec, regime=regime)
            raw = predictor.predict_causal(batch)
            predicted = _extract_batch_forecast(raw, targets, horizons, data.size)
        elif has_step:
            predicted = _run_stream(
                predictor,
                stream,
                bench.frame.step,
                targets,
                horizons,
                use_step=True,
                only_asked=False,
            )
        elif has_forecast:
            predicted = _run_stream(
                predictor,
                stream,
                bench.frame.step,
                targets,
                horizons,
                use_step=False,
                only_asked=True,
            )
        else:
            raise TypeError(
                f"Method {method!r} must implement predict_causal(batch), forecast_step(ts, row), "
                "or forecast(history_df)."
            )

    wall_seconds = time.monotonic() - t_start
    run = Run(
        predicted=predicted,
        status="ok",
        errors=[],
        fit_seconds=fit_seconds,
        seconds=wall_seconds,
        stderr="",
    )
    evaluation = ecogym_score(bench, data, run, label=f"{method}:{regime}")
    return _evaluation_to_task_result(
        bench,
        evaluation,
        method=method,
        regime=regime,
        fit_seconds=fit_seconds,
        wall_seconds=wall_seconds,
        extra=extra_meta,
    )


def _run_stream(
    predictor: Any,
    stream: Stream,
    step: str,
    targets: Sequence[str],
    horizons: Sequence[int],
    *,
    use_step: bool,
    only_asked: bool,
) -> np.ndarray:
    """Strictly causal streaming execution mirroring ``ecogym.episodes.predictor_runner``."""
    predicted = np.full((len(targets), len(horizons), stream.ask.size), np.nan, dtype=np.float64)
    asked = {int(pos): idx for idx, pos in enumerate(stream.ask)}
    columns = list(stream.columns)
    stream_times = _steps_to_datetime_index(stream.time, step)

    if use_step:
        for pos in range(stream.time.size):
            ts = stream_times[pos]
            row_vals = stream.values[pos]
            row_map = {col: float(val) for col, val in zip(columns, row_vals, strict=True)}
            result = predictor.forecast_step(ts, row_map)
            if pos in asked:
                _extract_step_forecast(result, targets, horizons, predicted, asked[pos])
        return predicted

    # Preallocated history buffer for forecast(history_df)
    n_fit = int(stream.fit_time.size)
    n_stream = int(stream.time.size)
    all_steps = np.concatenate([stream.fit_time, stream.time]).astype(np.int64)
    all_values = np.vstack([stream.fit_values, stream.values]).astype(np.float64)
    all_times = _steps_to_datetime_index(all_steps, step)

    positions = stream.ask.tolist() if only_asked else list(range(n_stream))
    for pos in positions:
        end = n_fit + int(pos) + 1
        hist_df = pd.DataFrame(all_values[:end].copy(), index=all_times[:end], columns=columns)
        result = predictor.forecast(hist_df)
        if int(pos) in asked:
            _extract_step_forecast(result, targets, horizons, predicted, asked[int(pos)])
    return predicted


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return None
    return float(np.mean([float(v) for v in values]))


def _aggregate_keyed_means(
    task_dicts: Sequence[Mapping[str, Any]],
    field_name: str,
) -> dict[str, float | None]:
    buckets: dict[str, list[float]] = {}
    for td in task_dicts:
        mapping = td.get(field_name) or {}
        for k, v in mapping.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                buckets.setdefault(str(k), []).append(float(v))
    expected_n = len(task_dicts)
    out: dict[str, float | None] = {}
    for k in sorted(buckets, key=lambda x: (int(x) if x.isdigit() else 999999, x)):
        vals = buckets[k]
        out[k] = float(np.mean(vals)) if len(vals) == expected_n and expected_n > 0 else None
    return out


def summarize_dataset_results(
    dataset: str,
    task_results: Mapping[str, Mapping[str, Any]],
    *,
    method: str,
    regime: str,
    hardware: str | Mapping[str, Any] | None = None,
    seed: int = 0,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized dataset-level result JSON payload from per-task result dicts."""
    if dataset not in DATASET_TASKS:
        raise KeyError(f"Unknown dataset {dataset!r}; known: {', '.join(ALL_DATASETS)}")
    info = DATASET_TASKS[dataset]
    hw = detect_hardware(hardware)
    train_refs = tuple(info["train"])
    holdout_refs = tuple(info["holdout"])
    all_refs = train_refs + holdout_refs

    train_items = [task_results[r] for r in train_refs if r in task_results]
    holdout_items = [task_results[r] for r in holdout_refs if r in task_results]
    all_items = [task_results[r] for r in all_refs if r in task_results]

    train_complete = len(train_items) == len(train_refs) and all(t.get("status") == "ok" for t in train_items)
    holdout_complete = len(holdout_items) == len(holdout_refs) and all(t.get("status") == "ok" for t in holdout_items)
    all_complete = train_complete and holdout_complete

    train_mean = _mean_or_none([t.get("score") for t in train_items]) if train_complete else None
    holdout_mean = _mean_or_none([t.get("score") for t in holdout_items]) if holdout_complete else None
    all_mean = _mean_or_none([t.get("score") for t in all_items]) if all_complete else None

    coverages = [float(t["coverage"]) for t in all_items if isinstance(t.get("coverage"), (int, float))]
    coverage_min = min(coverages) if coverages else 0.0
    coverage_mean = float(np.mean(coverages)) if coverages else 0.0
    wall_seconds = round(sum(float(t.get("wall_seconds") or 0.0) for t in all_items), 4)
    fit_seconds = round(sum(float(t.get("fit_seconds") or 0.0) for t in all_items), 4)

    errors = [f"{r}: {task_results[r].get('error')}" for r in all_refs if r in task_results and task_results[r].get("error")]
    if all_complete and coverage_min >= 1.0 - 1e-12:
        status = "ok"
    elif any(t.get("status") == "ok" for t in all_items):
        status = "partial"
    else:
        status = "error"

    return _sanitize_json(
        {
            "schema": RESULT_SCHEMA_VERSION,
            "dataset": dataset,
            "domain": info["domain"],
            "suite": info["suite"],
            "stage": ALLOWED_STAGE,
            "method": method,
            "regime": regime,
            "status": status,
            "error": "; ".join(errors) if errors else None,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": seed,
            "hardware": hw,
            "hardware_label": hw.get("label", "unknown"),
            "train_mean": train_mean,
            "holdout_mean": holdout_mean,
            "all_mean": all_mean,
            "coverage_min": coverage_min,
            "coverage_mean": coverage_mean,
            "fit_seconds": fit_seconds,
            "wall_seconds": wall_seconds,
            "horizon_means": {
                "train": _aggregate_keyed_means(train_items, "horizons") if train_items else {},
                "holdout": _aggregate_keyed_means(holdout_items, "horizons") if holdout_items else {},
                "all": _aggregate_keyed_means(all_items, "horizons") if all_items else {},
            },
            "target_means": {
                "train": _aggregate_keyed_means(train_items, "targets") if train_items else {},
                "holdout": _aggregate_keyed_means(holdout_items, "targets") if holdout_items else {},
                "all": _aggregate_keyed_means(all_items, "targets") if all_items else {},
            },
            "tasks": {r: dict(task_results[r]) for r in all_refs if r in task_results},
            "extra": dict(extra_meta or {}),
        }
    )


def record_skipped_method(
    dataset: str,
    *,
    method: str,
    regime: str,
    reason: str,
    hardware: str | Mapping[str, Any] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a transparent ``status='skipped'`` record (e.g. gated HF weights or missing optional pkg)."""
    if dataset not in DATASET_TASKS:
        raise KeyError(f"Unknown dataset {dataset!r}")
    assert_valid_regime(regime)
    info = DATASET_TASKS[dataset]
    hw = detect_hardware(hardware)
    payload = _sanitize_json(
        {
            "schema": RESULT_SCHEMA_VERSION,
            "dataset": dataset,
            "domain": info["domain"],
            "suite": info["suite"],
            "stage": ALLOWED_STAGE,
            "method": method,
            "regime": regime,
            "status": "skipped",
            "error": str(reason),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": None,
            "hardware": hw,
            "hardware_label": hw.get("label", "unknown"),
            "train_mean": None,
            "holdout_mean": None,
            "all_mean": None,
            "coverage_min": 0.0,
            "coverage_mean": 0.0,
            "fit_seconds": 0.0,
            "wall_seconds": 0.0,
            "horizon_means": {"train": {}, "holdout": {}, "all": {}},
            "target_means": {"train": {}, "holdout": {}, "all": {}},
            "tasks": {},
            "extra": dict(extra_meta or {}),
        }
    )
    save_result_json(result_path(dataset, method, results_dir), payload)
    return payload


def evaluate_dataset(
    dataset: str,
    make_predictor: Callable[[dict[str, Any]], Any] | str,
    *,
    method: str,
    regime: str = "R2_static",
    hardware: str | Mapping[str, Any] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    data_root: str | Path | None = None,
    stage: str = ALLOWED_STAGE,
    force: bool = False,
    seed: int = 0,
    catch_errors: bool = True,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``method`` across all train + holdout tasks of ``dataset`` and atomically save JSON.

    Skips recomputation when a complete ``status == "ok"`` JSON already exists unless ``force=True``.
    """
    assert_allowed_stage(stage)
    if isinstance(make_predictor, str):
        if make_predictor not in BUILTIN_REGIMES:
            raise ValueError(f"Unknown builtin {make_predictor!r}; expected one of {BUILTIN_METHODS}")
        regime = BUILTIN_REGIMES[make_predictor]
    assert_valid_regime(regime)
    all_refs = dataset_tasks(dataset, split="all")
    out_file = result_path(dataset, method, results_dir)

    if out_file.is_file() and not force:
        try:
            existing = load_result_json(out_file)
            if (
                existing.get("status") == "ok"
                and existing.get("stage") == ALLOWED_STAGE
                and set(all_refs).issubset(set((existing.get("tasks") or {}).keys()))
                and all((existing["tasks"][r].get("status") == "ok") for r in all_refs)
            ):
                return existing
        except Exception:
            pass  # Corrupt/incomplete file -> recompute cleanly

    hw = detect_hardware(hardware)
    task_results: dict[str, dict[str, Any]] = {}
    for task_ref in all_refs:
        t0 = time.monotonic()
        try:
            res = evaluate_method(
                task_ref,
                make_predictor,
                method=method,
                regime=regime,
                hardware=hw,
                results_dir=results_dir,
                data_root=data_root,
                stage=stage,
                seed=seed,
                extra_meta=extra_meta,
            )
            task_results[task_ref] = res.to_dict()
        except Exception as exc:
            if not catch_errors:
                raise
            tb = traceback.format_exc(limit=8)
            task_results[task_ref] = TaskResult(
                task=task_ref,
                dataset=dataset,
                episode=task_episode(task_ref),
                split=split_of_task(task_ref),
                stage=stage,
                method=method,
                regime=regime,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                score=None,
                coverage=0.0,
                origins=0,
                clipped=0,
                fit_seconds=None,
                wall_seconds=round(time.monotonic() - t0, 4),
                extra={"traceback": tb[-2000:]},
            ).to_dict()

    payload = summarize_dataset_results(
        dataset,
        task_results,
        method=method,
        regime=regime,
        hardware=hw,
        seed=seed,
        extra_meta=extra_meta,
    )
    save_result_json(out_file, payload)
    return payload


def paired_task_comparison(
    candidate_scores: Mapping[str, float],
    baseline_scores: Mapping[str, float],
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Paired statistical comparison over overlapping tasks using ``ecogym.evaluation.suite`` primitives."""
    shared = [k for k in candidate_scores if k in baseline_scores]
    pairs = [
        (k, float(candidate_scores[k]), float(baseline_scores[k]))
        for k in shared
        if candidate_scores[k] is not None
        and baseline_scores[k] is not None
        and math.isfinite(float(candidate_scores[k]))
        and math.isfinite(float(baseline_scores[k]))
    ]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "mean_delta": None, "hl_delta": None, "wins": 0, "losses": 0, "ties": 0}

    gains = np.array([c - b for _, c, b in pairs], dtype=np.float64)
    mean_delta = float(gains.mean())
    upper = np.triu_indices(n)
    walsh = np.sort((gains[:, None] + gains[None, :])[upper] / 2.0)
    hl_delta = float(np.median(walsh))
    tail = (1.0 - confidence) / 2.0

    # Paired t 95% CI (valid for n >= 2)
    t_ci: tuple[float, float] | None = None
    if n >= 2:
        std = float(gains.std(ddof=1))
        half = t_quantile(1.0 - tail, n - 1) * std / math.sqrt(n)
        t_ci = (mean_delta - half, mean_delta + half)

    # Exact Wilcoxon signed-rank interval (from ecogym.evaluation.suite)
    sr_c = signed_rank_critical(n, tail)
    sr_reachable = sr_c >= 0
    sr_ci = signed_rank_interval(gains, tail)

    # Exact two-sided Wilcoxon p-value via scipy if installed, else exact DP over non-zero ranks
    wilcoxon_p: float | None = None
    try:
        from scipy.stats import wilcoxon  # type: ignore[import-not-found]

        nz = gains[np.abs(gains) > 1e-12]
        if nz.size >= 1:
            wilcoxon_p = float(wilcoxon(nz, alternative="two-sided", method="exact").pvalue)
        else:
            wilcoxon_p = 1.0
    except Exception:
        wilcoxon_p = None

    wins = int(np.sum(gains > 1e-12))
    losses = int(np.sum(gains < -1e-12))
    ties = n - wins - losses

    return {
        "n": n,
        "tasks": [k for k, _, _ in pairs],
        "mean_delta": mean_delta,
        "hl_delta": hl_delta,
        "min_delta": float(gains.min()),
        "max_delta": float(gains.max()),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "confidence": confidence,
        "t_ci": list(t_ci) if t_ci is not None else None,
        "signed_rank_reachable": sr_reachable,
        "signed_rank_ci": list(sr_ci),
        "wilcoxon_p": wilcoxon_p,
        "significant_signed_rank": bool(sr_reachable and (sr_ci[0] > 0.0 or sr_ci[1] < 0.0)),
        "significant_t": bool(t_ci is not None and (t_ci[0] > 0.0 or t_ci[1] < 0.0)),
    }


__all__ = [
    "ALL_DATASETS",
    "ALLOWED_STAGE",
    "BUILTIN_METHODS",
    "BUILTIN_REGIMES",
    "DATASET_TASKS",
    "DEFAULT_RESULTS_DIR",
    "FORBIDDEN_STAGES",
    "GREENHOUSE_DATASETS",
    "MICROCOSM_DATASETS",
    "RESULT_SCHEMA_VERSION",
    "SUITES",
    "VALID_REGIMES",
    "CausalBatch",
    "TaskResult",
    "assert_allowed_stage",
    "assert_valid_regime",
    "dataset_of_task",
    "dataset_tasks",
    "detect_hardware",
    "evaluate_builtin",
    "evaluate_dataset",
    "evaluate_method",
    "get_reference_scores",
    "load_result_json",
    "open_bench",
    "paired_task_comparison",
    "record_skipped_method",
    "resolve_data_root",
    "result_path",
    "safe_method_filename",
    "save_result_json",
    "split_of_task",
    "summarize_dataset_results",
    "task_episode",
]
