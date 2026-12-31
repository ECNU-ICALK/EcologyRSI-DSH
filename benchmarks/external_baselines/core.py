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

import contextlib
import copy
import gc
import hashlib
import inspect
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
from datetime import UTC, datetime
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
    stage_stream,
    visible_columns,
)
from ecogym.episodes.judge import (
    score as ecogym_score,
)
from ecogym.episodes.judge import (
    timestamps as ecogym_timestamps,
)
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.probes import probe_history_overrides, probe_stage_values
from ecogym.evaluation.suite import (
    extract_diagnostic_violation_rate,
    signed_rank_critical,
    signed_rank_interval,
    summarize_diagnostics,
    summarize_probes,
    t_quantile,
)
from ecogym.protocol.baselines import baseline_values
from ecogym.protocol.views import forward_fill
from ecogym.solvers.base import Genome
from ecogym.task.spec import task_spec
from ecogym.task.suite import suite_spec, suite_specs

ALLOWED_STAGE = "model_selection"
FORBIDDEN_STAGES = frozenset({"validation", "final_test"})
VALID_REGIMES = ("R1_cal_fit", "R2_static", "R3_online", "R4_cross_episode")
TRACK_BUILTIN = "builtin"
TRACK_FOUNDATION = "track1_foundation"
TRACK_R2_SCRATCH = "track2_r2_scratch"
TRACK_R3_ONLINE = "track3_r3_online"
TRACK_EVO = "track4_evo"
VALID_TRACKS = (
    TRACK_BUILTIN,
    TRACK_FOUNDATION,
    TRACK_R2_SCRATCH,
    TRACK_R3_ONLINE,
    TRACK_EVO,
)
BUILTIN_METHODS = (
    "naive",
    "recipe_seed",
    "recipe_seed_eq",
    "past_only_expert",
    "past_only_expert_equal_history",
    "expert",
    "expert_equal_history",
)
BUILTIN_REGIMES: dict[str, str] = {
    "naive": "R1_cal_fit",
    "recipe_seed": "R1_cal_fit",
    "recipe_seed_eq": "R2_static",
    "past_only_expert": "R1_cal_fit",
    "past_only_expert_equal_history": "R2_static",
    "expert": "R1_cal_fit",
    "expert_equal_history": "R2_static",
}
RESULT_SCHEMA_VERSION = "ecogym.external_baseline/2"
RESULT_SCHEMA_VERSION_V3 = "ecogym.external_baseline/3"
VALID_PROTOCOLS = ("v1", "v2", "v2_disjoint")
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_RESULTS_DIR_V2 = Path(__file__).resolve().parent / "results_v2_control"
DEFAULT_RESULTS_DIR_V2_DISJOINT = Path(__file__).resolve().parent / "results_v2_control_disjoint"
DEFAULT_MIN_PROBE_PASS_RATE = 0.70
DEFAULT_MIN_ACTIVE_CONTROL_PASS_RATE = 0.70
DEFAULT_MAX_DIAGNOSTIC_VIOLATION_RATE = 0.05
DEFAULT_PROBE_SAMPLE_SIZE = 32
DEFAULT_JUDGE_WALL_LIMIT_SECONDS = 1800.0
LEGACY_V2_MICROCOSM_WARNING = (
    "Legacy @1 microcosm v2 split (legacy_leaked_ood): 100% OOD calibration_uq leakage + "
    "320-well train/holdout sharing; use --protocol v2_disjoint (@2) for physically well-disjoint evaluation."
)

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

# Phase 1 Control World Model (v2 / ecogym.external_baseline/3) datasets & suites.
DATASET_TASKS_V2: dict[str, dict[str, Any]] = {
    "agc_cucumber_2018_v2": {
        "domain": "greenhouse",
        "suite": "greenhouse.control.climate@1",
        "protocol": "v2",
        "step": "1h",
        "horizons": (1, 6, 24),
        "targets": ("air_temperature", "vpd_kpa", "co2_concentration"),
        "train": (
            "greenhouse.agc2018.cucumber.control_climate@1",
            "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens",
            "greenhouse.agc2018.cucumber.control_climate@1:Croperators",
            "greenhouse.agc2018.cucumber.control_climate@1:iGrow",
        ),
        "holdout": (
            "greenhouse.agc2018.cucumber.control_climate@1:Sonoma",
        ),
    },
    "agc_tomato_2019_v2": {
        "domain": "greenhouse",
        "suite": "greenhouse.control.climate@1",
        "protocol": "v2",
        "step": "1h",
        "horizons": (1, 6, 24),
        "targets": ("air_temperature", "vpd_kpa", "co2_concentration"),
        "train": (
            "greenhouse.agc2019.tomato.control_climate@1",
            "greenhouse.agc2019.tomato.control_climate@1:Digilog",
            "greenhouse.agc2019.tomato.control_climate@1:IUACAAS",
            "greenhouse.agc2019.tomato.control_climate@1:TheAutomators",
        ),
        "holdout": (
            "greenhouse.agc2019.tomato.control_climate@1:Automatoes",
        ),
    },
    "microcosm_algae_b1_2026_v2": {
        "domain": "microcosm",
        "suite": "microcosm.control.world_model@1",
        "protocol": "v2",
        "isolation_status": "legacy_leaked_ood",
        "legacy_warning": LEGACY_V2_MICROCOSM_WARNING,
        "step": "1d",
        "horizons": (1, 2, 3),
        "targets": ("log_synwsp", "log_chlre", "log_gollo", "log_scesp", "log_chlvu"),
        "train": (
            "microcosm.b1.control@1",
            "microcosm.b1.control@1:B1_OOD_A",
        ),
        "holdout": (
            "microcosm.b1.control@1:B1_OOD_B",
        ),
    },
    "microcosm_algae_b2_2026_v2": {
        "domain": "microcosm",
        "suite": "microcosm.control.world_model@1",
        "protocol": "v2",
        "isolation_status": "legacy_leaked_ood",
        "legacy_warning": LEGACY_V2_MICROCOSM_WARNING,
        "step": "1d",
        "horizons": (1, 2, 3),
        "targets": ("log_synwsp", "log_chlre", "log_scesp", "log_chlvu"),
        "train": (
            "microcosm.b2.control@1",
            "microcosm.b2.control@1:B2_OOD_A",
        ),
        "holdout": (
            "microcosm.b2.control@1:B2_OOD_B",
        ),
    },
}

# Physically well-disjoint Control World Model (@2 / protocol v2_disjoint / ecogym.loaders/6) datasets & suites.
DATASET_TASKS_V2_DISJOINT: dict[str, dict[str, Any]] = {
    "agc_cucumber_2018_v2": DATASET_TASKS_V2["agc_cucumber_2018_v2"],
    "agc_tomato_2019_v2": DATASET_TASKS_V2["agc_tomato_2019_v2"],
    "microcosm_algae_b1_2026_v2_disjoint": {
        "domain": "microcosm",
        "suite": "microcosm.control.world_model@2",
        "protocol": "v2_disjoint",
        "isolation_status": "physically_well_disjoint",
        "step": "1d",
        "horizons": (1, 2, 3),
        "targets": ("log_synwsp", "log_chlre", "log_gollo", "log_scesp", "log_chlvu"),
        "train": (
            "microcosm.b1.control@2",
            "microcosm.b1.control@2:B1_OOD_A",
        ),
        "holdout": (
            "microcosm.b1.control@2:B1_OOD_B",
        ),
    },
    "microcosm_algae_b2_2026_v2_disjoint": {
        "domain": "microcosm",
        "suite": "microcosm.control.world_model@2",
        "protocol": "v2_disjoint",
        "isolation_status": "physically_well_disjoint",
        "step": "1d",
        "horizons": (1, 2, 3),
        "targets": ("log_synwsp", "log_chlre", "log_scesp", "log_chlvu"),
        "train": (
            "microcosm.b2.control@2",
            "microcosm.b2.control@2:B2_OOD_A",
        ),
        "holdout": (
            "microcosm.b2.control@2:B2_OOD_B",
        ),
    },
}

GREENHOUSE_DATASETS_V2: tuple[str, ...] = ("agc_cucumber_2018_v2", "agc_tomato_2019_v2")
MICROCOSM_DATASETS_V2: tuple[str, ...] = ("microcosm_algae_b1_2026_v2", "microcosm_algae_b2_2026_v2")
MICROCOSM_DATASETS_V2_DISJOINT: tuple[str, ...] = (
    "microcosm_algae_b1_2026_v2_disjoint",
    "microcosm_algae_b2_2026_v2_disjoint",
)
ALL_DATASETS_V2: tuple[str, ...] = GREENHOUSE_DATASETS_V2 + MICROCOSM_DATASETS_V2
ALL_DATASETS_V2_DISJOINT: tuple[str, ...] = GREENHOUSE_DATASETS_V2 + MICROCOSM_DATASETS_V2_DISJOINT
ALL_DATASET_TASKS: dict[str, dict[str, Any]] = {
    **DATASET_TASKS,
    **DATASET_TASKS_V2,
    "microcosm_algae_b1_2026_v2_disjoint": DATASET_TASKS_V2_DISJOINT["microcosm_algae_b1_2026_v2_disjoint"],
    "microcosm_algae_b2_2026_v2_disjoint": DATASET_TASKS_V2_DISJOINT["microcosm_algae_b2_2026_v2_disjoint"],
}

SUITES_V2: dict[str, dict[str, Any]] = {
    "greenhouse.control.climate@1": {
        "domain": "greenhouse",
        "protocol": "v2",
        "datasets": GREENHOUSE_DATASETS_V2,
        "train": DATASET_TASKS_V2["agc_cucumber_2018_v2"]["train"] + DATASET_TASKS_V2["agc_tomato_2019_v2"]["train"],
        "holdout": (
            DATASET_TASKS_V2["agc_cucumber_2018_v2"]["holdout"] + DATASET_TASKS_V2["agc_tomato_2019_v2"]["holdout"]
        ),
    },
    "greenhouse.control.compact@1": {
        "domain": "greenhouse",
        "protocol": "v2",
        "datasets": GREENHOUSE_DATASETS_V2,
        "train": (
            "greenhouse.agc2018.cucumber.control_climate@1",
            "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens",
            "greenhouse.agc2019.tomato.control_climate@1",
            "greenhouse.agc2019.tomato.control_climate@1:Digilog",
        ),
        "holdout": (
            "greenhouse.agc2018.cucumber.control_climate@1:Sonoma",
            "greenhouse.agc2019.tomato.control_climate@1:Automatoes",
        ),
    },
    "microcosm.control.world_model@1": {
        "domain": "microcosm",
        "protocol": "v2",
        "isolation_status": "legacy_leaked_ood",
        "legacy_warning": LEGACY_V2_MICROCOSM_WARNING,
        "datasets": MICROCOSM_DATASETS_V2,
        "train": (
            DATASET_TASKS_V2["microcosm_algae_b1_2026_v2"]["train"]
            + DATASET_TASKS_V2["microcosm_algae_b2_2026_v2"]["train"]
        ),
        "holdout": (
            DATASET_TASKS_V2["microcosm_algae_b1_2026_v2"]["holdout"]
            + DATASET_TASKS_V2["microcosm_algae_b2_2026_v2"]["holdout"]
        ),
    },
    "ecology.control.cross_domain@1": {
        "domain": "cross_domain",
        "protocol": "v2",
        "isolation_status": "legacy_leaked_ood",
        "legacy_warning": LEGACY_V2_MICROCOSM_WARNING,
        "datasets": ALL_DATASETS_V2,
        "train": (
            "greenhouse.agc2018.cucumber.control_climate@1",
            "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens",
            "greenhouse.agc2019.tomato.control_climate@1",
            "greenhouse.agc2019.tomato.control_climate@1:Digilog",
            "microcosm.b1.control@1",
            "microcosm.b1.control@1:B1_OOD_A",
            "microcosm.b2.control@1",
            "microcosm.b2.control@1:B2_OOD_A",
        ),
        "holdout": (
            "greenhouse.agc2018.cucumber.control_climate@1:Sonoma",
            "greenhouse.agc2019.tomato.control_climate@1:Automatoes",
            "microcosm.b1.control@1:B1_OOD_B",
            "microcosm.b2.control@1:B2_OOD_B",
        ),
    },
}

SUITES_V2_DISJOINT: dict[str, dict[str, Any]] = {
    "greenhouse.control.climate@1": SUITES_V2["greenhouse.control.climate@1"],
    "greenhouse.control.compact@1": SUITES_V2["greenhouse.control.compact@1"],
    "microcosm.control.world_model@2": {
        "domain": "microcosm",
        "protocol": "v2_disjoint",
        "isolation_status": "physically_well_disjoint",
        "datasets": MICROCOSM_DATASETS_V2_DISJOINT,
        "train": (
            DATASET_TASKS_V2_DISJOINT["microcosm_algae_b1_2026_v2_disjoint"]["train"]
            + DATASET_TASKS_V2_DISJOINT["microcosm_algae_b2_2026_v2_disjoint"]["train"]
        ),
        "holdout": (
            DATASET_TASKS_V2_DISJOINT["microcosm_algae_b1_2026_v2_disjoint"]["holdout"]
            + DATASET_TASKS_V2_DISJOINT["microcosm_algae_b2_2026_v2_disjoint"]["holdout"]
        ),
    },
    "ecology.control.cross_domain@2": {
        "domain": "cross_domain",
        "protocol": "v2_disjoint",
        "isolation_status": "physically_well_disjoint",
        "datasets": ALL_DATASETS_V2_DISJOINT,
        "train": (
            "greenhouse.agc2018.cucumber.control_climate@1",
            "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens",
            "greenhouse.agc2019.tomato.control_climate@1",
            "greenhouse.agc2019.tomato.control_climate@1:Digilog",
            "microcosm.b1.control@2",
            "microcosm.b1.control@2:B1_OOD_A",
            "microcosm.b2.control@2",
            "microcosm.b2.control@2:B2_OOD_A",
        ),
        "holdout": (
            "greenhouse.agc2018.cucumber.control_climate@1:Sonoma",
            "greenhouse.agc2019.tomato.control_climate@1:Automatoes",
            "microcosm.b1.control@2:B1_OOD_B",
            "microcosm.b2.control@2:B2_OOD_B",
        ),
    },
}

_TASK_TO_META: dict[str, tuple[str, str]] = {}
for _ds, _info in ALL_DATASET_TASKS.items():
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


def assert_valid_track(track: str | None) -> str | None:
    if track is None:
        return None
    if track not in VALID_TRACKS:
        raise ValueError(f"Invalid track {track!r}; expected one of {VALID_TRACKS}")
    return track


def default_track_for(method: str, regime: str, extra_meta: Mapping[str, Any] | None = None) -> str:
    """Infer Four-Track evaluation category when not explicitly supplied."""
    if method in BUILTIN_METHODS:
        return TRACK_BUILTIN
    if regime == "R3_online":
        return TRACK_R3_ONLINE
    fam = str((extra_meta or {}).get("family") or "").lower()
    if fam in ("tsfm", "tabfm", "foundation"):
        return TRACK_FOUNDATION
    return TRACK_R2_SCRATCH


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and (when available) PyTorch CPU + CUDA RNGs."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass


def cuda_compute_capability(device: str | None = None) -> tuple[int, int] | None:
    """Return ``(major, minor)`` CUDA SM capability for ``device``, or ``None`` if unavailable."""
    if device is not None:
        req = str(device).strip().lower()
        if req in ("cpu", "mps"):
            return None
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return None
        dev_idx = 0
        if device is not None and ":" in str(device):
            try:
                dev_idx = int(str(device).split(":", 1)[1])
            except ValueError:
                dev_idx = 0
        major, minor = torch.cuda.get_device_capability(dev_idx)
        return (int(major), int(minor))
    except Exception:
        return None


def select_autocast_dtype(device: str = "auto") -> str:
    """Select hardware-safe autocast precision (``'bf16'``, ``'fp16'``, or ``'fp32'``).

    Avoids PyTorch >=2.3's ``is_bf16_supported(including_emulation=True)`` Turing T4 trap:
    - Ampere/Ada/Hopper (``sm >= 8.0``, native bf16): ``'bf16'``
    - Turing/Volta (``sm < 8.0``, e.g. Colab T4 ``sm_75``): ``'fp16'``
    - CPU / MPS / no CUDA: ``'fp32'``
    """
    req = str(device).strip().lower() if device else "auto"
    if req in ("cpu", "mps"):
        return "fp32"
    cap = cuda_compute_capability(None if req in ("auto", "gpu") else req)
    if cap is None:
        return "fp32"
    try:
        import torch  # type: ignore[import-not-found]

        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.is_bf16_supported()) and cap >= (8, 0)
        if native_bf16 and cap >= (8, 0):
            return "bf16"
    except Exception:
        if cap >= (8, 0):
            return "bf16"
    return "fp16"


def recommended_batch_size(
    device: str = "auto",
    base_l4: int = 32,
    t4_cap: int = 16,
    a100_cap: int = 64,
) -> int:
    """Return a VRAM-safe batch size for Colab T4 (16GB), L4 (24GB), A100 (40GB+), or CPU."""
    req = str(device).strip().lower() if device else "auto"
    if req in ("cpu", "mps"):
        return max(1, int(min(base_l4, t4_cap)))
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(props.total_memory) / (1024**3)
            if vram_gb >= 36.0:
                return max(1, int(a100_cap))
            if vram_gb >= 20.0:
                return max(1, int(base_l4))
            return max(1, int(min(base_l4, t4_cap)))
    except Exception:
        pass
    return max(1, int(min(base_l4, t4_cap)))


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA / MPS / host out-of-memory exceptions."""
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda error: out of memory" in msg or "mps backend out of memory" in msg:
        return True
    try:
        import torch  # type: ignore[import-not-found]

        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    return False


def clear_accelerator_cache() -> None:
    """Run GC and empty CUDA / MPS allocator caches safely."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif (
            hasattr(torch, "backends")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and hasattr(torch, "mps")
            and hasattr(torch.mps, "empty_cache")
        ):
            torch.mps.empty_cache()
    except Exception:
        pass


def run_batched_with_oom_backoff(
    fn: Callable[..., Any],
    items: Sequence[Any],
    batch_size: int,
    min_batch_size: int = 1,
) -> tuple[list[Any], int]:
    """Execute ``fn`` over ``items`` in chunks, automatically halving ``batch_size`` on OOM.

    Supports both ``fn(chunk)`` and ``fn(chunk, current_batch_size)`` callables.
    Returns ``(results_list, effective_batch_size)``.
    """
    n = len(items)
    bs = max(int(min_batch_size), int(batch_size))
    min_bs = max(1, int(min_batch_size))
    if n == 0:
        return [], bs

    takes_two_args = False
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        takes_two_args = len(params) >= 2
    except (TypeError, ValueError):
        takes_two_args = False

    results: list[Any] = []
    pos = 0
    while pos < n:
        end = min(n, pos + bs)
        chunk = items[pos:end]
        try:
            out = fn(chunk, bs) if takes_two_args else fn(chunk)
            if isinstance(out, np.ndarray):
                results.extend([out[i] for i in range(out.shape[0])])
            else:
                results.extend(list(out))
            pos = end
        except RuntimeError as exc:
            if is_oom_error(exc) and bs > min_bs:
                clear_accelerator_cache()
                bs = max(min_bs, bs // 2)
                continue
            raise
    return results, bs


def perturb_sequence_shape(arr: np.ndarray, seed: int = 0) -> np.ndarray:
    """Return a shape-altered copy of ``arr`` that CANNOT cancel under instance normalization.

    Unlike a constant additive shift (which cancels identically in ``(x - mean(x)) / std(x)``),
    this applies sign-flip + time-reversal + a non-constant ramp/sinusoid + deterministic noise
    along the last axis while preserving original dtype and NaN mask.
    """
    src = np.asarray(arr)
    orig_dtype = src.dtype
    work = src.astype(np.float64, copy=True)
    if work.size == 0:
        return src.copy()

    finite_mask = np.isfinite(work)
    if not np.any(finite_mask):
        return src.copy()

    rng = np.random.default_rng(int(seed))
    flat_shape = work.shape
    length = flat_shape[-1]
    reshaped = work.reshape(-1, length)
    fmask = finite_mask.reshape(-1, length)

    t = np.linspace(-1.0, 1.0, length, dtype=np.float64) if length > 1 else np.array([1.0], dtype=np.float64)
    wave = 1.6 * (t * t - 1.0 / 3.0) + 1.4 * np.sin(5.3 * t + 0.4) - 1.1 * np.cos(9.7 * t - 0.2)

    out = np.full_like(reshaped, np.nan)
    for row_i in range(reshaped.shape[0]):
        fm = fmask[row_i]
        if not np.any(fm):
            continue
        vals = reshaped[row_i, fm]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        scale = max(sd, 1.0)
        # Sign-flip around mean + non-linear/non-symmetric wave + noise (cannot cancel on ramps or under RevIN)
        flipped = mu - (vals - mu)
        noise = rng.normal(0.0, 0.5 * scale, size=vals.size)
        pert = flipped + scale * wave[fm] + noise
        if length == 1:
            pert = vals * -2.0 + 3.0 * scale
        out[row_i, fm] = pert

    out = out.reshape(flat_shape)
    if np.issubdtype(orig_dtype, np.floating):
        return out.astype(orig_dtype, copy=False)
    return out


def perturb_tsfm_item(item: Any, seed: int = 0) -> Any:
    """Recursively apply ``perturb_sequence_shape`` to a TSFM input dict, ndarray, or tensor."""
    if isinstance(item, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(item.items()):
            sub_seed = int(seed) + 31 * (idx + 1)
            if k == "target":
                if hasattr(v, "detach") and hasattr(v, "cpu"):
                    import torch  # type: ignore[import-not-found]

                    arr = perturb_sequence_shape(v.detach().cpu().numpy(), seed=sub_seed)
                    out[k] = torch.from_numpy(arr).to(device=v.device, dtype=v.dtype)
                else:
                    out[k] = perturb_sequence_shape(np.asarray(v), seed=sub_seed)
            elif isinstance(v, np.ndarray):
                out[k] = perturb_sequence_shape(v, seed=sub_seed)
            elif hasattr(v, "detach") and hasattr(v, "cpu"):
                import torch  # type: ignore[import-not-found]

                arr = perturb_sequence_shape(v.detach().cpu().numpy(), seed=sub_seed)
                out[k] = torch.from_numpy(arr).to(device=v.device, dtype=v.dtype)
            elif isinstance(v, dict):
                out[k] = {
                    ck: perturb_sequence_shape(np.asarray(cv), seed=sub_seed + ci + 1)
                    for ci, (ck, cv) in enumerate(v.items())
                }
            else:
                out[k] = copy.deepcopy(v)
        return out
    if isinstance(item, np.ndarray):
        return perturb_sequence_shape(item, seed=seed)
    if hasattr(item, "detach") and hasattr(item, "cpu"):
        import torch  # type: ignore[import-not-found]

        arr = perturb_sequence_shape(item.detach().cpu().numpy(), seed=seed)
        return torch.from_numpy(arr).to(device=item.device, dtype=item.dtype)
    return copy.deepcopy(item)


def verify_batch_independence(
    predict_batch_fn: Callable[[list[Any]], Any],
    sample_items: list[Any],
    perturb_fn: Callable[[Any], Any] | None = None,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Adversarial 2-item shape-perturbation check guaranteeing zero cross-origin leakage.

    Compares ``predict_batch_fn([item_0, item_1])[0]`` against
    ``predict_batch_fn([item_0, perturb_fn(item_1)])[0]``. If ``item_0`` changes by more
    than ``tol * max(1, ||out_0||_inf)`` (or OOMs at batch size 2), returns
    ``passed=False`` and ``safe_batch_size=1`` so callers isolate every rolling origin.
    """
    if len(sample_items) < 2:
        return {"passed": True, "max_diff": 0.0, "safe_batch_size": None, "n_checked": len(sample_items)}

    perturber = perturb_fn if perturb_fn is not None else perturb_tsfm_item
    item0, item1 = sample_items[0], sample_items[1]
    item1_pert = perturber(item1)

    def _first_to_array(raw: Any) -> np.ndarray:
        first = raw[0]
        if hasattr(first, "detach") and hasattr(first, "cpu"):
            return np.asarray(first.detach().float().cpu().numpy(), dtype=np.float64)
        return np.asarray(first, dtype=np.float64)

    try:
        out_a = _first_to_array(predict_batch_fn([item0, item1]))
        out_b = _first_to_array(predict_batch_fn([item0, item1_pert]))
    except RuntimeError as exc:
        if is_oom_error(exc):
            clear_accelerator_cache()
            return {"passed": False, "max_diff": float("inf"), "safe_batch_size": 1, "n_checked": 2}
        raise

    fin_a = np.isfinite(out_a)
    fin_b = np.isfinite(out_b)
    if out_a.shape != out_b.shape or not np.array_equal(fin_a, fin_b):
        max_diff = float("inf")
    elif not np.any(fin_a):
        max_diff = 0.0
    else:
        max_diff = float(np.max(np.abs(out_a[fin_a] - out_b[fin_b])))

    scale = max(1.0, float(np.max(np.abs(out_a[fin_a])))) if np.any(fin_a) else 1.0
    passed = bool(math.isfinite(max_diff) and max_diff <= float(tol) * scale)
    return {
        "passed": passed,
        "max_diff": max_diff,
        "safe_batch_size": None if passed else 1,
        "n_checked": 2,
    }


def select_safe_exog_columns(
    fit_df: pd.DataFrame,
    candidate_cols: Sequence[str],
    *,
    min_finite_frac: float = 0.05,
    min_std: float = 1e-8,
    monotonic_diff_frac: float = 0.98,
    monotonic_corr_thresh: float = 0.95,
) -> tuple[list[str], dict[str, str]]:
    """Strictly ``fit_df``-only domain-general exogenous column filter.

    Drops columns that are missing, too sparse, near-constant, or monotonically
    drifting (catching cumulative counters without hardcoding holdout column names).
    Returns ``(kept_columns, dropped_reasons)``.
    """
    kept: list[str] = []
    dropped: dict[str, str] = {}
    for col in candidate_cols:
        name = str(col)
        if name not in fit_df.columns:
            dropped[name] = "missing_column"
            continue
        arr = fit_df[name].to_numpy(dtype=np.float64, copy=False)
        if arr.size == 0:
            dropped[name] = "empty"
            continue
        fin_mask = np.isfinite(arr)
        fin_frac = float(np.mean(fin_mask))
        fin = arr[fin_mask]
        if fin_frac < float(min_finite_frac) or fin.size < 10:
            dropped[name] = f"low_finite_frac({fin_frac:.3f})"
            continue
        sd = float(np.std(fin))
        if sd < float(min_std):
            dropped[name] = f"near_constant(std={sd:.2e})"
            continue

        # Strictly fit-window monotonicity & linear-trend drift detector
        idx_fin = np.flatnonzero(fin_mask).astype(np.float64)
        idx_std = float(np.std(idx_fin))
        corr = 0.0
        if idx_std > 1e-12:
            corr = float(np.corrcoef(idx_fin, fin)[0, 1])
            if not math.isfinite(corr):
                corr = 0.0
        diffs = np.diff(fin)
        nz = diffs[np.abs(diffs) > 1e-12]
        dir_frac = float(max(np.mean(nz > 0.0), np.mean(nz < 0.0))) if nz.size >= 5 else 0.0
        if abs(corr) >= float(monotonic_corr_thresh) or (
            nz.size >= 10 and dir_frac >= float(monotonic_diff_frac) and abs(corr) >= 0.85
        ):
            dropped[name] = f"monotonic_drift(corr={corr:+.3f},dir={dir_frac:.3f})"
            continue

        # Strictly fit-window daily-resetting sawtooth cumulative counter detector
        # (e.g., cumulative_irrigation resetting to 0 at midnight -> linear corr < 0.95).
        if nz.size >= 15:
            min_v = float(np.min(fin))
            max_v = float(np.max(fin))
            rng_v = max(max_v - min_v, 1e-12)
            pos_nz = nz[nz > 0.0]
            neg_nz = nz[nz < 0.0]
            pos_frac = float(pos_nz.size) / float(nz.size)
            if min_v >= -1e-6 and min_v <= 0.05 * rng_v and pos_frac >= 0.82 and neg_nz.size >= 5 and pos_nz.size >= 10:
                neg_idx = np.flatnonzero(diffs < -1e-12)
                reset_near_min = float(np.mean(fin[neg_idx + 1] <= min_v + 0.15 * rng_v)) if neg_idx.size else 0.0
                med_ratio = float(np.median(np.abs(neg_nz))) / max(float(np.median(pos_nz)), 1e-12)
                if reset_near_min >= 0.50 and med_ratio >= 3.0:
                    dropped[name] = (
                        f"sawtooth_cumulative(pos={pos_frac:.3f},reset={reset_near_min:.2f},ratio={med_ratio:.1f})"
                    )
                    continue

        kept.append(name)
    return kept, dropped


def assert_valid_protocol(protocol: str) -> str:
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(f"Invalid protocol {protocol!r}; expected one of {VALID_PROTOCOLS}")
    return protocol


def is_v2_protocol(protocol: str) -> bool:
    """Return True for Control World Model protocols (``'v2'`` legacy ``@1`` and ``'v2_disjoint'`` ``@2``)."""
    return str(protocol) in ("v2", "v2_disjoint")


def assert_dataset_protocol_compatible(dataset: str, protocol: str) -> str:
    """Fail closed when a dataset does not belong to the requested protocol (blocks @1/@2 contamination)."""
    eff = assert_valid_protocol(protocol)
    if dataset in MICROCOSM_DATASETS_V2_DISJOINT or str(dataset).endswith("_v2_disjoint"):
        if eff != "v2_disjoint":
            raise ValueError(
                f"Disjoint @2 dataset {dataset!r} requires protocol='v2_disjoint'; got protocol={eff!r}."
            )
    elif dataset in MICROCOSM_DATASETS_V2:
        if eff != "v2":
            raise ValueError(
                f"Legacy @1 microcosm dataset {dataset!r} (legacy_leaked_ood) is incompatible with "
                f"protocol={eff!r}; use protocol='v2' or switch to *_v2_disjoint with protocol='v2_disjoint'."
            )
    elif dataset in GREENHOUSE_DATASETS_V2:
        if not is_v2_protocol(eff):
            raise ValueError(
                f"Control World Model dataset {dataset!r} requires protocol in ('v2', 'v2_disjoint'); got {eff!r}."
            )
    elif dataset in ALL_DATASETS:
        if eff != "v1":
            raise ValueError(
                f"Legacy v1 dataset {dataset!r} requires protocol='v1'; got protocol={eff!r}."
            )
    return eff


def default_results_dir(protocol: str = "v1") -> Path:
    assert_valid_protocol(protocol)
    if protocol == "v2_disjoint":
        return DEFAULT_RESULTS_DIR_V2_DISJOINT
    return DEFAULT_RESULTS_DIR_V2 if protocol == "v2" else DEFAULT_RESULTS_DIR


def schema_version_for(protocol: str = "v1") -> str:
    assert_valid_protocol(protocol)
    return RESULT_SCHEMA_VERSION_V3 if is_v2_protocol(protocol) else RESULT_SCHEMA_VERSION


def datasets_for_protocol(protocol: str = "v1", domain: str = "all") -> tuple[str, ...]:
    assert_valid_protocol(protocol)
    if protocol == "v2_disjoint":
        if domain == "greenhouse":
            return GREENHOUSE_DATASETS_V2
        if domain == "microcosm":
            return MICROCOSM_DATASETS_V2_DISJOINT
        return ALL_DATASETS_V2_DISJOINT
    if protocol == "v2":
        if domain == "greenhouse":
            return GREENHOUSE_DATASETS_V2
        if domain == "microcosm":
            return MICROCOSM_DATASETS_V2
        return ALL_DATASETS_V2
    if domain == "greenhouse":
        return GREENHOUSE_DATASETS
    if domain == "microcosm":
        return MICROCOSM_DATASETS
    return ALL_DATASETS


def suites_for_protocol(protocol: str = "v1") -> dict[str, dict[str, Any]]:
    assert_valid_protocol(protocol)
    if protocol == "v2_disjoint":
        return dict(SUITES_V2_DISJOINT)
    return dict(SUITES_V2) if protocol == "v2" else dict(SUITES)


def is_v2_dataset(dataset: str) -> bool:
    if dataset in DATASET_TASKS_V2 or dataset in DATASET_TASKS_V2_DISJOINT:
        return True
    if dataset in DATASET_TASKS:
        return False
    info = dataset_info(dataset)
    return is_v2_protocol(str(info.get("protocol") or "v1"))


def suite_info(suite_id: str) -> dict[str, Any]:
    """Resolve static (v1/v2/v2_disjoint) or dynamic ``ecogym.task.suite.suite_spec`` metadata."""
    if suite_id in SUITES:
        return dict(SUITES[suite_id])
    if suite_id in SUITES_V2:
        return dict(SUITES_V2[suite_id])
    if suite_id in SUITES_V2_DISJOINT:
        return dict(SUITES_V2_DISJOINT[suite_id])
    load_domains()
    spec = suite_spec(suite_id)
    tr_tasks = [task_spec(r) for r in spec.train]
    ho_tasks = [task_spec(r) for r in spec.holdout]
    all_tasks = tr_tasks + ho_tasks
    ds_list: list[str] = []
    domains: list[str] = []
    has_future = False
    for t in all_tasks:
        if t.dataset not in ds_list:
            ds_list.append(t.dataset)
        dom = t.id.split(".", 1)[0]
        if dom not in domains:
            domains.append(dom)
        if t.known_future_roles:
            has_future = True
    eff_dyn_proto = (
        "v2_disjoint"
        if any(str(ds).endswith("_v2_disjoint") for ds in ds_list)
        else ("v2" if has_future else "v1")
    )
    return {
        "domain": domains[0] if len(domains) == 1 else "cross_domain",
        "protocol": eff_dyn_proto,
        "datasets": tuple(ds_list),
        "train": tuple(spec.train),
        "holdout": tuple(spec.holdout),
    }


def dataset_info(dataset: str) -> dict[str, Any]:
    """Resolve static (v1/v2) or dynamic ``ecogym`` dataset task metadata (supports Phase 2 domains)."""
    if dataset in ALL_DATASET_TASKS:
        return ALL_DATASET_TASKS[dataset]
    load_domains()
    dspec = dataset_spec(dataset)
    # Dynamically infer train/holdout tasks from registered ecogym suites referencing this dataset.
    train_refs: list[str] = []
    holdout_refs: list[str] = []
    matched_suite = ""
    sample_task = None
    for s in suite_specs():
        s_tr = [r for r in s.train if task_spec(r).dataset == dataset]
        s_ho = [r for r in s.holdout if task_spec(r).dataset == dataset]
        if s_tr or s_ho:
            # Prefer a single-domain suite for the dataset when multiple suites include it.
            s_domains = {r.split(".", 1)[0] for r in (*s.train, *s.holdout)}
            is_single_domain = len(s_domains) == 1
            if not matched_suite or (is_single_domain and len(s_tr) + len(s_ho) >= len(train_refs) + len(holdout_refs)):
                matched_suite = s.id
                train_refs = list(s_tr)
                holdout_refs = list(s_ho)
                sample_task = task_spec((s_tr or s_ho)[0])
    if sample_task is None:
        raise KeyError(
            f"Unknown dataset {dataset!r}; known static: {', '.join(ALL_DATASET_TASKS)} "
            "(and no registered ecogym suite references this dataset)"
        )
    protocol = "v2" if sample_task.known_future_roles else "v1"
    return {
        "domain": sample_task.id.split(".", 1)[0],
        "suite": matched_suite,
        "protocol": protocol,
        "step": dspec.step,
        "horizons": tuple(int(h) for h in sample_task.horizons),
        "targets": tuple(sample_task.target_names),
        "train": tuple(train_refs),
        "holdout": tuple(holdout_refs),
    }


def dataset_tasks(dataset: str, split: str = "all") -> tuple[str, ...]:
    """Return canonical task refs for ``dataset`` (split: ``'train'``, ``'holdout'``, or ``'all'``)."""
    info = dataset_info(dataset)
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
    try:
        ds = dataset_of_task(task_ref)
        info = dataset_info(ds)
        if task_ref in info["train"]:
            return "train"
        if task_ref in info["holdout"]:
            return "holdout"
    except Exception:
        pass
    return "unknown"


def task_episode(task_ref: str) -> str:
    load_domains()
    spec = task_spec(task_ref)
    if len(spec.episodes) != 1:
        raise ValueError(f"{task_ref} is not a single-episode task")
    return spec.episodes[0]


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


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
        if _safe_is_dir(path / "greenhouse" / "agc_cucumber_2018") or _safe_is_dir(
            path / "greenhouse" / "agc_tomato_2019"
        ):
            return path
    for path in candidates:
        if _safe_is_dir(path):
            return path
    return Path.home() / ".ecogym" / "data"


def open_bench(task_ref: str, *, data_root: str | Path | None = None) -> Bench:
    """Open an ``ecogym`` ``Bench`` for ``task_ref`` without breaking bundled microcosm data."""
    load_domains()
    spec = task_spec(task_ref)
    dspec = dataset_spec(spec.dataset)
    resolved = resolve_data_root(data_root)
    if _safe_is_dir(resolved / dspec.path):
        return Bench.open(spec, root=resolved)
    # Note: ecogym.data.catalog.dataset_dir only checks bundled_dir when root is None.
    if dspec.bundled_dir is not None and _safe_is_dir(dspec.bundled_dir):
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


def index_to_unix_steps(index: pd.DatetimeIndex, step: str = "1h") -> np.ndarray:
    """Convert any pandas DatetimeIndex (pandas 2.x or 3.x) into exact integer Unix steps.

    Uses ``1970-01-01T00:00`` epoch so ``mod 24`` (hour-of-day) AND ``mod 168`` (hour-of-week)
    are 100% consistent across ``fit_df`` and ``CausalBatch``.
    """
    unit = "h" if step == "1h" else "D"
    return index.to_numpy(dtype=f"datetime64[{unit}]").astype(np.int64)


def steps_to_unix_steps(steps: np.ndarray, step: str = "1h") -> np.ndarray:
    """Convert ``ecogym`` integer steps (1899-12-30 epoch) into exact integer Unix steps."""
    unit = "h" if step == "1h" else "D"
    return ecogym_timestamps(np.asarray(steps, dtype=np.int64), step).astype(f"datetime64[{unit}]").astype(np.int64)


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


def task_checkpoint_path(
    dataset: str,
    method: str,
    episode: str,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    seed: int | None = None,
) -> Path:
    """Path to an atomic per-task checkpoint under ``<results_dir>/<dataset>/.tasks/<method>/``."""
    ep_safe = safe_method_filename(episode)
    suffix = f"_seed{int(seed)}" if seed is not None else ""
    return Path(results_dir) / dataset / ".tasks" / safe_method_filename(method) / f"{ep_safe}{suffix}.json"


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
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_result_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_causal_ewma_diurnal(
    steps: np.ndarray,
    values: np.ndarray,
    horizons: Sequence[int],
    *,
    alpha: float = 0.25,
    fallback_median: float = 0.0,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Purely deterministic strictly causal 24-hour EWMA diurnal filter (zero learned parameters).

    At each timestamp ``t = steps[i]`` (``hod = t % 24``):
    - Computes pre-update same-hour innovation ``a(t) = y(t) - P_pre[hod]`` (``0.0`` on first hit;
      smooth ``0.5 * prev_a`` decay when ``y(t)`` is NaN without zero-reset spike on next valid step).
    - Updates ``P[hod] = (1 - alpha) * P[hod] + alpha * y(t)`` strictly causally using ONLY ``y(t)``.
    - Computes exact timestamp ``t - 1`` innovation difference ``da(t) = a(t) - a(t - 1)`` (``0.0`` if
      ``t - 1`` was absent or NaN).
    - Reads horizon anchor ``P_t[(t + h) % 24]`` (fallback ``last_valid`` -> ``fallback_median``).

    Returns ``(anchors_by_h, anom_feat, da_feat)`` each of length ``len(steps)``.
    """
    s_arr = np.asarray(steps, dtype=np.int64)
    y_arr = np.asarray(values, dtype=np.float64)
    n = int(s_arr.size)
    h_list = [int(h) for h in horizons]
    anchors: dict[int, np.ndarray] = {h: np.empty(n, dtype=np.float64) for h in h_list}
    anom_out = np.empty(n, dtype=np.float64)
    da_out = np.empty(n, dtype=np.float64)
    if n == 0:
        return anchors, anom_out, da_out

    prof = np.full(24, np.nan, dtype=np.float64)
    a_rate = float(alpha)
    one_m_a = 1.0 - a_rate
    last_y = float(fallback_median)
    prev_a = float("nan")
    prev_t: int | None = None

    for i in range(n):
        t = int(s_arr[i])
        hod = t % 24
        y = float(y_arr[i])
        is_adj = prev_t is not None and (t - prev_t) == 1
        if math.isfinite(y):
            p_cur = float(prof[hod])
            if math.isfinite(p_cur):
                a = y - p_cur
                prof[hod] = one_m_a * p_cur + a_rate * y
            else:
                a = 0.0
                prof[hod] = y
            last_y = y
            da = (a - prev_a) if (is_adj and math.isfinite(prev_a)) else 0.0
            a_feat = a
            next_prev_a = a
        else:
            a_feat = (0.5 * prev_a) if (is_adj and math.isfinite(prev_a)) else 0.0
            da = 0.0
            next_prev_a = float("nan")

        anom_out[i] = a_feat
        da_out[i] = da
        for h in h_list:
            p_fut = float(prof[(t + h) % 24])
            anchors[h][i] = p_fut if math.isfinite(p_fut) else last_y
        prev_a = next_prev_a
        prev_t = t

    return anchors, anom_out, da_out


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
        origin_future_override: np.ndarray | None = None,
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
        self.max_horizon: int = max(self.horizons)
        self.future_columns: tuple[str, ...] = tuple(getattr(stream, "future_columns", ()) or ())
        self._fut_col_index: dict[str, int] = {name: i for i, name in enumerate(self.future_columns)}
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})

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
        origin_unix = steps_to_unix_steps(origin_steps, self.step)
        origin_unix.setflags(write=False)
        self.origin_unix_steps: np.ndarray = origin_unix

        raw_fit_future = getattr(stream, "fit_future", None)
        raw_stage_future = getattr(stream, "stage_future", None)

        if regime == "R1_cal_fit":
            cal_start, cal_end = bench.partitions.intervals["calibration_fit"][self.episode]
            cal_mask = (stream.fit_time >= cal_start) & (stream.fit_time < cal_end)
            fit_steps_arr = stream.fit_time[cal_mask].astype(np.int64, copy=True)
            fit_values_arr = stream.fit_values[cal_mask].astype(np.float64, copy=True)
            if raw_fit_future is not None and self.future_columns:
                ff = raw_fit_future[cal_mask].astype(np.float64, copy=True)
                # Strict zero leakage across calibration_fit boundary: NaN whenever t + h >= cal_end
                h_grid = np.arange(1, ff.shape[1] + 1, dtype=np.int64)[None, :]
                oob = (fit_steps_arr[:, None] + h_grid) >= int(cal_end)
                ff[oob, :] = np.nan
                ff.setflags(write=False)
                self._fit_future: np.ndarray | None = ff
            else:
                self._fit_future = None
        else:
            fit_steps_arr = all_steps[:fit_len].copy()
            fit_values_arr = all_values[:fit_len].copy()
            if raw_fit_future is not None and self.future_columns:
                ff = np.asarray(raw_fit_future, dtype=np.float64).copy()
                ff.setflags(write=False)
                self._fit_future = ff
            else:
                self._fit_future = None

        if origin_future_override is not None and self.future_columns:
            of = np.asarray(origin_future_override, dtype=np.float64).copy()
            expected_shape = (self.n_origins, self.max_horizon, len(self.future_columns))
            if of.shape != expected_shape:
                raise ValueError(f"origin_future_override shape {of.shape} != expected {expected_shape}")
            of.setflags(write=False)
            self._origin_future: np.ndarray | None = of
        elif raw_stage_future is not None and self.future_columns:
            of = np.asarray(raw_stage_future[stream.ask], dtype=np.float64).copy()
            of.setflags(write=False)
            self._origin_future = of
        else:
            self._origin_future = None

        self.has_known_future: bool = bool(self.future_columns and self._origin_future is not None)
        if self._origin_future is not None:
            fp_arr = np.where(np.isfinite(self._origin_future), self._origin_future, -9.87654321e15)
            self.future_fingerprint: str = hashlib.sha256(fp_arr.tobytes()).hexdigest()[:16]
        else:
            self.future_fingerprint = "none"
        if all_values.size:
            hist_arr = np.where(np.isfinite(all_values), all_values, -9.87654321e15)
            self.history_fingerprint: str = hashlib.sha256(hist_arr.tobytes()).hexdigest()[:16]
        else:
            self.history_fingerprint = "none"

        fit_steps_arr.setflags(write=False)
        fit_values_arr.setflags(write=False)
        self._fit_values: np.ndarray = fit_values_arr
        self.fit_steps: np.ndarray = fit_steps_arr
        self.fit_times: pd.DatetimeIndex = _steps_to_datetime_index(self.fit_steps, self.step)
        fit_unix = steps_to_unix_steps(fit_steps_arr, self.step)
        fit_unix.setflags(write=False)
        self.fit_unix_steps: np.ndarray = fit_unix
        self._fill_cache: dict[tuple[str, int], np.ndarray] = {}
        self._ewma_full_cache: dict[
            tuple[str, float, tuple[int, ...], float], tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]
        ] = {}
        self._ewma_cache: dict[
            tuple[str, float, tuple[int, ...], float], tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]
        ] = {}
        self._zeros_episode: np.ndarray = np.zeros(all_steps.size, dtype=np.int32)
        self._zeros_episode.setflags(write=False)

    def select_origins(self, indices: Sequence[int] | np.ndarray) -> CausalBatch:
        """Return a lightweight strictly causal view over a subset of origins sharing read-only history."""
        idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx_arr.size and (int(idx_arr.min()) < 0 or int(idx_arr.max()) >= self.n_origins):
            raise IndexError(f"select_origins indices out of range [0, {self.n_origins})")
        child = object.__new__(CausalBatch)
        child.spec = self.spec
        child.regime = self.regime
        child.task_ref = self.task_ref
        child.dataset = self.dataset
        child.episode = self.episode
        child.step = self.step
        child.columns = self.columns
        child._col_index = self._col_index
        child.targets = self.targets
        child.horizons = self.horizons
        child.max_horizon = self.max_horizon
        child.future_columns = self.future_columns
        child._fut_col_index = self._fut_col_index
        child.future_pairings = self.future_pairings
        child._fit_len = self._fit_len
        child._all_steps = self._all_steps
        child._all_values = self._all_values
        child._origin_pos = self._origin_pos[idx_arr].copy()
        child._origin_pos.setflags(write=False)
        child.origin_steps = self.origin_steps[idx_arr].copy()
        child.origin_steps.setflags(write=False)
        child.origin_times = self.origin_times[idx_arr]
        child.origin_unix_steps = self.origin_unix_steps[idx_arr].copy()
        child.origin_unix_steps.setflags(write=False)
        child._fit_future = self._fit_future
        if self._origin_future is not None:
            of = self._origin_future[idx_arr].copy()
            of.setflags(write=False)
            child._origin_future = of
            fp_arr = np.where(np.isfinite(of), of, -9.87654321e15)
            child.future_fingerprint = hashlib.sha256(fp_arr.tobytes()).hexdigest()[:16]
        else:
            child._origin_future = None
            child.future_fingerprint = "none"
        child.has_known_future = bool(child.future_columns and child._origin_future is not None)
        child.history_fingerprint = self.history_fingerprint
        child._fit_values = self._fit_values
        child.fit_steps = self.fit_steps
        child.fit_times = self.fit_times
        child.fit_unix_steps = self.fit_unix_steps
        child._fill_cache = self._fill_cache
        child._ewma_full_cache = self._ewma_full_cache
        child._ewma_cache = {}
        child._zeros_episode = self._zeros_episode
        return child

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

    def causal_ewma_diurnal(
        self,
        column: str,
        horizons: Sequence[int],
        *,
        alpha: float = 0.25,
        fallback_median: float = 0.0,
    ) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
        """Strictly causal 24-hour EWMA diurnal anchor + same-hour innovation ``(a, da)`` at each origin.

        Runs ``compute_causal_ewma_diurnal`` sequentially over ``[fit; stream]`` and slices ONLY
        at ``_origin_pos``, guaranteeing every origin depends strictly on ``step <= origin_step``.
        """
        if column not in self._col_index:
            raise KeyError(f"Unknown visible column {column!r}; available: {self.columns}")
        h_tuple = tuple(sorted({int(h) for h in horizons}))
        key = (column, round(float(alpha), 8), h_tuple, round(float(fallback_median), 8))
        cached = self._ewma_cache.get(key)
        if cached is None:
            full_cached = self._ewma_full_cache.get(key)
            if full_cached is None:
                unix_all = steps_to_unix_steps(self._all_steps, self.step)
                vals = self._all_values[:, self._col_index[column]]
                anc_all, anom_all, da_all = compute_causal_ewma_diurnal(
                    unix_all, vals, h_tuple, alpha=alpha, fallback_median=fallback_median
                )
                for h in h_tuple:
                    anc_all[h].setflags(write=False)
                anom_all.setflags(write=False)
                da_all.setflags(write=False)
                full_cached = (anc_all, anom_all, da_all)
                self._ewma_full_cache[key] = full_cached
            anc_all, anom_all, da_all = full_cached
            pos = self._origin_pos
            sliced = (
                {h: anc_all[h][pos].copy() for h in h_tuple},
                anom_all[pos].copy(),
                da_all[pos].copy(),
            )
            self._ewma_cache[key] = sliced
            cached = sliced
        return (
            {h: cached[0][h].copy() for h in h_tuple},
            cached[1].copy(),
            cached[2].copy(),
        )

    def future_known(self, column: str, h: int) -> np.ndarray:
        """Known-future values of ``column`` at horizon ``1 <= h <= max_horizon`` for each origin."""
        if not self.has_known_future or self._origin_future is None:
            raise KeyError(f"Task {self.task_ref} exposes no known-future columns")
        if column not in self._fut_col_index:
            raise KeyError(f"Unknown known-future column {column!r}; available: {self.future_columns}")
        if isinstance(h, bool) or int(h) < 1 or int(h) > self.max_horizon:
            raise ValueError(f"Horizon h must be in [1, {self.max_horizon}], got {h!r}")
        return self._origin_future[:, int(h) - 1, self._fut_col_index[column]].copy()

    def future_trajectory(
        self,
        columns: Sequence[str] | None = None,
        max_h: int | None = None,
    ) -> np.ndarray:
        """Strictly causal known-future tensor of shape ``(n_origins, H, C)``."""
        h_eff = self.max_horizon if max_h is None else int(max_h)
        if h_eff < 1 or h_eff > self.max_horizon:
            raise ValueError(f"max_h must be in [1, {self.max_horizon}], got {max_h!r}")
        cols = self.future_columns if columns is None else tuple(columns)
        if not cols or self._origin_future is None:
            return np.full((self.n_origins, h_eff, len(cols)), np.nan, dtype=np.float64)
        idx = [self._fut_col_index[c] for c in cols]
        return self._origin_future[:, :h_eff, idx].copy()

    def future_frame(self, origin_idx: int) -> pd.DataFrame | None:
        """Known-future ``DataFrame(max_h, C_fut)`` for a single origin, or ``None`` if unavailable."""
        if not self.has_known_future or self._origin_future is None:
            return None
        if origin_idx < 0 or origin_idx >= self.n_origins:
            raise IndexError(f"origin_idx {origin_idx} out of range [0, {self.n_origins})")
        t_i = int(self.origin_steps[origin_idx])
        f_steps = np.arange(t_i + 1, t_i + self.max_horizon + 1, dtype=np.int64)
        return _build_dataframe(f_steps, self._origin_future[origin_idx], self.future_columns, self.step)

    def fit_future_tensor(self) -> np.ndarray | None:
        """Read-only copy of fit-window known-future tensor ``(T_fit, max_h, C_fut)``."""
        return None if self._fit_future is None else self._fit_future.copy()

    def fit_future_dict(self) -> dict[str, np.ndarray] | None:
        """Mapping ``{col: ndarray(T_fit, max_h)}`` matching the ``ecogym`` Mode B ``fit(..., future)`` contract."""
        if self._fit_future is None or not self.future_columns:
            return None
        return {col: self._fit_future[:, :, ci].copy() for ci, col in enumerate(self.future_columns)}

    def iter_origins(self, lookback: int | None = None) -> Iterator[tuple[int, pd.Timestamp, pd.DataFrame]]:
        """Yield ``(origin_idx, origin_timestamp, causal_history_df)`` strictly causally."""
        for i in range(self.n_origins):
            yield i, self.origin_times[i], self.window(i, lookback=lookback)


# Alias requested by v3 Control World Model protocol docs
CausalWindowView = CausalBatch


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
    strata: dict[str, Any] | None = None
    probes: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        # Keep v1 payloads lean when v2 audits are absent
        for opt_key in ("strata", "probes", "diagnostics"):
            if raw.get(opt_key) is None:
                raw.pop(opt_key, None)
        return _sanitize_json(raw)


def _compact_strata_report(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or not raw.get("has_strata"):
        return None
    out_strata: dict[str, Any] = {}
    for name, blk in (raw.get("strata") or {}).items():
        if not isinstance(blk, Mapping):
            continue
        out_strata[str(name)] = {
            "score": blk.get("score"),
            "origins": int(blk.get("origins") or 0),
            "n": int(blk.get("n") or 0),
            "eligible": int(blk.get("eligible") or 0),
            "mean_rmse": blk.get("mean_rmse"),
            "mean_baseline_rmse": blk.get("mean_baseline_rmse"),
            "mean_skill": blk.get("mean_skill"),
            "horizon_scores": {str(k): v for k, v in (blk.get("horizon_scores") or {}).items()},
        }
    overall = raw.get("overall") or {}
    return _sanitize_json(
        {
            "has_strata": True,
            "unknown_entries": int(raw.get("unknown_entries") or 0),
            "overall": {
                "score": overall.get("score"),
                "origins": int(overall.get("origins") or 0),
                "n": int(overall.get("n") or 0),
                "mean_rmse": overall.get("mean_rmse"),
                "mean_skill": overall.get("mean_skill"),
            },
            "strata": out_strata,
        }
    )


def _compact_probes_report(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    gate_summary = summarize_probes(raw)
    if gate_summary is None:
        return None
    compact_items: list[dict[str, Any]] = []
    for item in raw.get("probes") or []:
        if not isinstance(item, Mapping):
            continue
        compact_items.append(
            {
                "name": item.get("name"),
                "column": item.get("column"),
                "target": item.get("target"),
                "delta": item.get("delta"),
                "expected_sign": item.get("expected_sign"),
                "status": item.get("status"),
                "passed": item.get("passed"),
                "compliance_rate": item.get("compliance_rate"),
                "strict_sign_rate": item.get("strict_sign_rate"),
                "mean_delta": item.get("mean_delta"),
                "median_delta": item.get("median_delta"),
                "p10_delta": item.get("p10_delta"),
                "p90_delta": item.get("p90_delta"),
                "n_total": int(item.get("n_total") or 0),
                "reason": item.get("reason"),
            }
        )
    return _sanitize_json({"summary": gate_summary, "probes": compact_items})


def _compact_diagnostics_report(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    gate_summary = summarize_diagnostics(raw)
    if gate_summary is None:
        return None
    viol_rate = extract_diagnostic_violation_rate(raw)
    compact_diags: dict[str, Any] = {}
    for name, body in (raw.get("diagnostics") or {}).items():
        if not isinstance(body, Mapping):
            continue
        # Strip verbose per-horizon nested blocks while keeping top-level metrics and violation rates
        cleaned = {
            str(k): v
            for k, v in body.items()
            if str(k) not in ("horizons",)
        }
        compact_diags[str(name)] = cleaned
    return _sanitize_json(
        {
            "count": int(raw.get("count") or len(compact_diags)),
            "passed": bool(gate_summary["passed"]),
            "violation_rate": viol_rate,
            "summary": gate_summary,
            "diagnostics": compact_diags,
        }
    )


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
    strata: Mapping[str, Any] | None = None,
    probes: Mapping[str, Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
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
        strata=_compact_strata_report(strata),
        probes=_compact_probes_report(probes),
        diagnostics=_compact_diagnostics_report(diagnostics),
        extra=dict(extra or {}),
    )


def _accepts_future_arg(fn: Any, base_positional: int) -> bool:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    for param in params:
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "future":
            return True
    pos_count = sum(
        1
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    return pos_count > base_positional


def _fit_future_for_regime(
    bench: Bench,
    stream: Stream,
    regime: str,
) -> dict[str, np.ndarray] | None:
    """Return ``{col: (T_fit, max_h)}`` known-future arrays strictly masked to the regime's fit boundary."""
    fcols = tuple(getattr(stream, "future_columns", ()) or ())
    raw_ff = getattr(stream, "fit_future", None)
    if not fcols or raw_ff is None:
        return None
    if regime == "R1_cal_fit":
        episode = episode_of(bench)
        fit_start, fit_end = bench.partitions.intervals["calibration_fit"][episode]
        cal_mask = (stream.fit_time >= fit_start) & (stream.fit_time < fit_end)
        fit_steps = stream.fit_time[cal_mask]
        ff = raw_ff[cal_mask].astype(np.float64, copy=True)
        h_grid = np.arange(1, ff.shape[1] + 1, dtype=np.int64)[None, :]
        ff[(fit_steps[:, None] + h_grid) >= int(fit_end), :] = np.nan
    else:
        ff = np.asarray(raw_ff, dtype=np.float64).copy()
    return {col: ff[:, :, ci].copy() for ci, col in enumerate(fcols)}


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


def _slice_stage_data(data: StageData, max_origins: int | None) -> StageData:
    """Slice ``StageData`` to its first ``max_origins`` eligible origins (for fast smoke checks)."""
    if max_origins is None or max_origins <= 0 or max_origins >= data.size:
        return data
    k = int(max_origins)
    sel = np.arange(k, dtype=np.int64)
    return StageData(
        name=data.name,
        origins=data.origins.take(sel),
        cells=data.cells,
        observed=data.observed[:, :k].copy(),
        baseline=data.baseline[:, :k].copy(),
        blocks=data.blocks[:k].copy(),
        scales=data.scales,
        weights=data.weights,
        strata=data.strata[:, :k].copy() if data.strata is not None else None,
    )


def _slice_stream_and_stage(stream: Stream, data: StageData, max_origins: int | None) -> tuple[Stream, StageData]:
    """Synchronously truncate ``Stream`` and ``StageData`` to the first ``max_origins`` eligible origins."""
    if max_origins is None or max_origins <= 0 or max_origins >= data.size:
        return stream, data
    k = int(max_origins)
    sliced_data = _slice_stage_data(data, k)
    ask_sub = stream.ask[:k].copy()
    last_pos = int(ask_sub[-1]) + 1 if ask_sub.size else 0
    raw_sf = getattr(stream, "stage_future", None)
    raw_fseg = getattr(stream, "fit_segment_id", None)
    raw_sseg = getattr(stream, "stage_segment_id", None)
    sliced_stream = Stream(
        stage=stream.stage,
        columns=stream.columns,
        fit_time=stream.fit_time,
        fit_values=stream.fit_values,
        time=stream.time[:last_pos].copy(),
        values=stream.values[:last_pos].copy(),
        ask=ask_sub,
        future_columns=tuple(getattr(stream, "future_columns", ()) or ()),
        fit_future=getattr(stream, "fit_future", None),
        stage_future=raw_sf[:last_pos].copy() if raw_sf is not None else None,
        fit_segment_id=raw_fseg,
        stage_segment_id=raw_sseg[:last_pos].copy() if raw_sseg is not None else None,
    )
    return sliced_stream, sliced_data


def _should_run_v2_audits(bench: Bench, explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    t = bench.task
    return bool(t.known_future_roles or t.strata_column or t.probes or t.diagnostics)


@dataclass(slots=True)
class _PreparedProbeScenario:
    ask: np.ndarray
    origin_times: np.ndarray
    has_future_override: bool
    has_history_perturbation: bool
    pert_future: np.ndarray | None
    pert_stage_values: np.ndarray | None
    pert_fit_values: np.ndarray | None
    pert_stage_future: np.ndarray | None
    stream: Stream
    batch: CausalBatch


class _CapturedProbeOrigins(Exception):
    def __init__(self, origins_list: list[Any]) -> None:
        self.origins_list = origins_list


def _plan_probe_origins(
    bench: Bench,
    stage: str,
    *,
    equal_history: bool,
    sample_size: int,
) -> list[Any]:
    """Deterministically capture the exact ``eval_origins`` list requested by ``run_counterfactual_probe``."""
    if not getattr(bench.task, "probes", None):
        return []

    class _Planner:
        def predict_many(self, origins_list: Sequence[Any], _ctx: Any) -> list[dict[str, np.ndarray]]:
            raise _CapturedProbeOrigins(list(origins_list))

    try:
        bench.run_counterfactual_probe(
            _Planner(),
            stage,
            equal_history=equal_history,
            sample_size=sample_size,
        )
    except _CapturedProbeOrigins as captured:
        return captured.origins_list
    return []


def _prepare_probe_scenario(
    probe_origins: Any,
    bench: Bench,
    stream: Stream,
    data: StageData,
    spec: dict[str, Any],
    regime: str,
    *,
    shared_unperturbed_caches: tuple[dict[Any, Any], dict[Any, Any]] | None = None,
) -> _PreparedProbeScenario:
    """Build a non-mutating probe ``Stream`` + ``CausalBatch`` propagating both history and future perturbations."""
    n_p = int(probe_origins.size)
    horizons = tuple(bench.task.horizons)
    max_h = max(horizons)
    fcols = tuple(getattr(stream, "future_columns", ()) or ())
    base_sf = getattr(stream, "stage_future", None)
    orig_times = np.asarray(probe_origins.time, dtype=np.int64).copy()

    if n_p == 0:
        ask_sub = np.empty(0, dtype=np.int64)
        pert_future = np.empty((0, max_h, len(fcols)), dtype=np.float64) if fcols else None
        pert_stage_values = None
        pert_fit_values = None
        pert_stage_future = None
        has_history_perturbation = False
        has_future_override = False
    else:
        ask_sub = np.searchsorted(stream.time, orig_times).astype(np.int64)
        if int(ask_sub.max()) >= stream.time.size or np.any(stream.time[ask_sub] != orig_times):
            raise ValueError(f"{bench.task.id}: probe origins not aligned with stage stream timestamps")

        pert_future = None
        if fcols:
            pert_future = np.full((n_p, max_h, len(fcols)), np.nan, dtype=np.float64)
            for ci, fcol in enumerate(fcols):
                for h in range(1, max_h + 1):
                    pert_future[:, h - 1, ci] = probe_origins.future_known(fcol, h)

        pert_stage_values = probe_stage_values(
            probe_origins,
            stream.time,
            stream.columns,
            base_values=stream.values,
        )
        pert_fit_values = (
            probe_stage_values(
                probe_origins,
                stream.fit_time,
                stream.columns,
                base_values=stream.fit_values,
            )
            if stream.fit_time.size > 0
            else None
        )
        if pert_stage_values is not None:
            pert_stage_values.setflags(write=False)
        if pert_fit_values is not None:
            pert_fit_values.setflags(write=False)
        has_history_perturbation = (pert_stage_values is not None) or (pert_fit_values is not None)

        has_future_override = getattr(probe_origins, "_future_override", None) is not None
        pert_stage_future = None
        if (
            base_sf is not None
            and fcols
            and pert_future is not None
            and (has_history_perturbation or has_future_override)
        ):
            sf_copy = np.asarray(base_sf, dtype=np.float64).copy()
            if has_history_perturbation:
                hist_ov = probe_history_overrides(probe_origins, bench.frame)
                if hist_ov:
                    ep_code = int(probe_origins.episode[0])
                    ep_rows = np.flatnonzero(probe_origins._frame.episode == ep_code)
                    ep_times = probe_origins._frame.time[ep_rows]
                    for ci, fcol in enumerate(fcols):
                        ov_arr = hist_ov.get(fcol)
                        if ov_arr is None:
                            continue
                        ep_vals = ov_arr[ep_rows]
                        for h in range(1, max_h + 1):
                            fin_mask = np.isfinite(sf_copy[:, h - 1, ci])
                            if not np.any(fin_mask):
                                continue
                            target_t = stream.time[fin_mask] + h
                            idx = np.searchsorted(ep_times, target_t)
                            clipped_idx = np.minimum(idx, max(ep_times.size - 1, 0))
                            ok = (idx < ep_times.size) & (ep_times[clipped_idx] == target_t)
                            fin_pos = np.flatnonzero(fin_mask)
                            if np.any(ok):
                                sf_copy[fin_pos[ok], h - 1, ci] = ep_vals[clipped_idx[ok]]
            sf_copy[ask_sub] = pert_future
            if not np.array_equal(sf_copy, base_sf, equal_nan=True):
                sf_copy.setflags(write=False)
                pert_stage_future = sf_copy
                has_future_override = True
            else:
                has_future_override = False
        elif fcols and pert_future is not None and base_sf is None:
            has_future_override = getattr(probe_origins, "_future_override", None) is not None

    eff_fit_values = pert_fit_values if pert_fit_values is not None else stream.fit_values
    eff_stage_values = pert_stage_values if pert_stage_values is not None else stream.values
    eff_stage_future = pert_stage_future if pert_stage_future is not None else base_sf
    probe_stream = Stream(
        stage=stream.stage,
        columns=stream.columns,
        fit_time=stream.fit_time,
        fit_values=eff_fit_values,
        time=stream.time,
        values=eff_stage_values,
        ask=ask_sub,
        future_columns=fcols,
        fit_future=getattr(stream, "fit_future", None),
        stage_future=eff_stage_future,
        fit_segment_id=getattr(stream, "fit_segment_id", None),
        stage_segment_id=getattr(stream, "stage_segment_id", None),
    )
    probe_batch = CausalBatch(
        bench,
        probe_stream,
        data,
        spec,
        regime=regime,
        origin_future_override=pert_future,
    )
    if not has_history_perturbation and shared_unperturbed_caches is not None:
        probe_batch._fill_cache = shared_unperturbed_caches[0]
        probe_batch._ewma_full_cache = shared_unperturbed_caches[1]

    return _PreparedProbeScenario(
        ask=ask_sub,
        origin_times=orig_times,
        has_future_override=has_future_override,
        has_history_perturbation=has_history_perturbation,
        pert_future=pert_future,
        pert_stage_values=pert_stage_values,
        pert_fit_values=pert_fit_values,
        pert_stage_future=pert_stage_future,
        stream=probe_stream,
        batch=probe_batch,
    )


def _pred_3d_to_cell_map(
    pred_3d: np.ndarray,
    targets: Sequence[str],
    horizons: Sequence[int],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for ti, tname in enumerate(targets):
        for hi, h in enumerate(horizons):
            out[f"{tname}@{h}"] = pred_3d[ti, hi, :].copy()
    return out


def _clone_predictor_or_none(predictor: Any) -> Any | None:
    try:
        return copy.deepcopy(predictor)
    except Exception:
        return None


def _matches_precomputed_scenarios(
    origins_list: Sequence[Any],
    planned_scenarios: Sequence[_PreparedProbeScenario],
    bench: Bench,
    stream: Stream,
) -> bool:
    if len(origins_list) != len(planned_scenarios):
        return False
    fcols = tuple(getattr(stream, "future_columns", ()) or ())
    max_h = max(int(h) for h in bench.task.horizons)
    for orig, sc in zip(origins_list, planned_scenarios, strict=True):
        if int(orig.size) != int(sc.origin_times.size):
            return False
        if orig.size == 0:
            continue
        if not np.array_equal(np.asarray(orig.time, dtype=np.int64), sc.origin_times):
            return False
        pert_stage = probe_stage_values(orig, stream.time, stream.columns, base_values=stream.values)
        if sc.pert_stage_values is None:
            if pert_stage is not None:
                return False
        elif pert_stage is None or not np.array_equal(pert_stage, sc.pert_stage_values, equal_nan=True):
            return False
        if fcols and sc.pert_future is not None:
            for ci, fcol in enumerate(fcols):
                for h in range(1, max_h + 1):
                    if not np.array_equal(orig.future_known(fcol, h), sc.pert_future[:, h - 1, ci], equal_nan=True):
                        return False
    return True


def _future_df_from_stream(
    stream: Stream,
    pos: int,
    step: str,
    max_h: int,
) -> pd.DataFrame | None:
    fcols = tuple(getattr(stream, "future_columns", ()) or ())
    stage_future = getattr(stream, "stage_future", None)
    if not fcols or stage_future is None:
        return None
    t_pos = int(stream.time[pos])
    f_steps = np.arange(t_pos + 1, t_pos + max_h + 1, dtype=np.int64)
    return _build_dataframe(f_steps, stage_future[pos], fcols, step)


def _replay_online_causal_probes(
    base_snapshot: Any,
    scenarios: Sequence[_PreparedProbeScenario],
    bench: Bench,
    stream: Stream,
    data: StageData,
    spec: dict[str, Any],
    regime: str,
    *,
    has_probe_causal: bool,
    rebuild_fitted: Callable[[], Any] | None = None,
) -> list[np.ndarray]:
    """Strictly causal point-in-time probe replay for ``predict_online_causal`` predictors."""
    targets = tuple(bench.task.target_names)
    horizons = tuple(bench.task.horizons)
    fcols = tuple(getattr(stream, "future_columns", ()) or ())
    base_sf = getattr(stream, "stage_future", None)
    base_fseg = getattr(stream, "fit_segment_id", None)
    base_sseg = getattr(stream, "stage_segment_id", None)

    out_preds = [
        np.full((len(targets), len(horizons), int(sc.ask.size)), np.nan, dtype=np.float64)
        for sc in scenarios
    ]
    pos_to_requests: dict[int, list[tuple[int, int]]] = {}
    for g_idx, sc in enumerate(scenarios):
        for local_idx, raw_pos in enumerate(sc.ask):
            pos_to_requests.setdefault(int(raw_pos), []).append((g_idx, local_idx))

    def _fresh_runner() -> Any:
        if base_snapshot is not None:
            cloned = _clone_predictor_or_none(base_snapshot)
            if cloned is not None:
                return cloned
        if rebuild_fitted is not None:
            return rebuild_fitted()
        raise RuntimeError("failed to clone fitted R3_online predictor for point-in-time probe replay")

    for pos in sorted(pos_to_requests):
        requests = pos_to_requests[pos]
        prefix_len = pos + 1
        prefix_ask = stream.ask[stream.ask <= pos]
        if prefix_ask.size == 0 or int(prefix_ask[-1]) != pos:
            prefix_ask = np.unique(np.append(prefix_ask, pos)).astype(np.int64)

        if has_probe_causal:
            runner = _fresh_runner()
            prefix_stream = Stream(
                stage=stream.stage,
                columns=stream.columns,
                fit_time=stream.fit_time,
                fit_values=stream.fit_values,
                time=stream.time[:prefix_len],
                values=stream.values[:prefix_len],
                ask=prefix_ask,
                future_columns=fcols,
                fit_future=getattr(stream, "fit_future", None),
                stage_future=base_sf[:prefix_len] if base_sf is not None else None,
                fit_segment_id=base_fseg,
                stage_segment_id=base_sseg[:prefix_len] if base_sseg is not None else None,
            )
            prefix_batch = CausalBatch(bench, prefix_stream, data, spec, regime=regime)
            runner.predict_online_causal(prefix_batch)
            for g_idx, local_idx in requests:
                sub_batch = scenarios[g_idx].batch.select_origins([local_idx])
                raw_p = runner.predict_probe_causal(sub_batch)
                pred_3d = _extract_batch_forecast(raw_p, targets, horizons, 1)
                out_preds[g_idx][:, :, local_idx] = pred_3d[:, :, 0]
        else:
            for g_idx, local_idx in requests:
                sc = scenarios[g_idx]
                runner = _fresh_runner()
                pref_vals = sc.stream.values[:prefix_len]
                pref_fit_vals = sc.stream.fit_values
                src_sf = sc.stream.stage_future if sc.has_history_perturbation else base_sf
                pref_sf = src_sf[:prefix_len] if src_sf is not None else None
                of_override: np.ndarray | None = None
                if fcols and sc.pert_future is not None:
                    if pref_sf is not None:
                        of_override = np.asarray(pref_sf[prefix_ask], dtype=np.float64).copy()
                    else:
                        of_override = np.full((prefix_ask.size, max(horizons), len(fcols)), np.nan, dtype=np.float64)
                    of_override[-1] = sc.pert_future[local_idx]
                pref_stream = Stream(
                    stage=stream.stage,
                    columns=stream.columns,
                    fit_time=stream.fit_time,
                    fit_values=pref_fit_vals,
                    time=stream.time[:prefix_len],
                    values=pref_vals,
                    ask=prefix_ask,
                    future_columns=fcols,
                    fit_future=getattr(stream, "fit_future", None),
                    stage_future=pref_sf,
                    fit_segment_id=base_fseg,
                    stage_segment_id=base_sseg[:prefix_len] if base_sseg is not None else None,
                )
                pref_batch = CausalBatch(
                    bench,
                    pref_stream,
                    data,
                    spec,
                    regime=regime,
                    origin_future_override=of_override,
                )
                raw_p = runner.predict_online_causal(pref_batch)
                pred_3d = _extract_batch_forecast(raw_p, targets, horizons, int(prefix_ask.size))
                out_preds[g_idx][:, :, local_idx] = pred_3d[:, :, -1]
    return out_preds


def _replay_streaming_probes(
    base_snapshot: Any,
    scenarios: Sequence[_PreparedProbeScenario],
    raw_stream: Stream,
    step: str,
    targets: Sequence[str],
    horizons: Sequence[int],
    *,
    use_step: bool,
    has_probe_causal: bool,
    rebuild_fitted: Callable[[], Any] | None = None,
) -> list[np.ndarray]:
    """Chronological point-in-time replay of ``scenarios`` from a fitted streaming ``R3_online`` predictor."""
    out_preds = [
        np.full((len(targets), len(horizons), int(sc.ask.size)), np.nan, dtype=np.float64)
        for sc in scenarios
    ]
    all_max = [int(sc.ask.max()) for sc in scenarios if sc.ask.size > 0]
    if not all_max:
        return out_preds
    max_pos = max(all_max)

    def _fresh_runner() -> Any:
        if base_snapshot is not None:
            cloned = _clone_predictor_or_none(base_snapshot)
            if cloned is not None:
                return cloned
        if rebuild_fitted is not None:
            return rebuild_fitted()
        raise RuntimeError("failed to clone fitted R3_online streaming predictor for probe replay")

    runner = _fresh_runner()
    trunc_len = max_pos + 1
    raw_sf = getattr(raw_stream, "stage_future", None)
    raw_sseg = getattr(raw_stream, "stage_segment_id", None)
    replay_stream = Stream(
        stage=raw_stream.stage,
        columns=raw_stream.columns,
        fit_time=raw_stream.fit_time,
        fit_values=raw_stream.fit_values,
        time=raw_stream.time[:trunc_len],
        values=raw_stream.values[:trunc_len],
        ask=np.empty(0, dtype=np.int64),
        future_columns=tuple(getattr(raw_stream, "future_columns", ()) or ()),
        fit_future=getattr(raw_stream, "fit_future", None),
        stage_future=raw_sf[:trunc_len] if raw_sf is not None else None,
        fit_segment_id=getattr(raw_stream, "fit_segment_id", None),
        stage_segment_id=raw_sseg[:trunc_len] if raw_sseg is not None else None,
    )
    _, probe_preds = _run_stream_with_probes(
        runner,
        replay_stream,
        raw_stream,
        step,
        targets,
        horizons,
        use_step=use_step,
        only_asked=False,
        scenarios=scenarios,
        has_probe_causal=has_probe_causal,
        fitted_snapshot=base_snapshot,
        rebuild_fitted=rebuild_fitted,
    )
    return probe_preds


class _ProbeCallable:
    """Zero-leakage probe adapter supporting both single ``__call__`` and batched ``predict_many``."""

    def __init__(
        self,
        predictor: Any,
        bench: Bench,
        stream: Stream,
        data: StageData,
        spec: dict[str, Any],
        regime: str,
        *,
        fitted_snapshot: Any = None,
        rebuild_fitted: Callable[[], Any] | None = None,
        precomputed_scenarios: Sequence[_PreparedProbeScenario] | None = None,
        precomputed_preds: Sequence[np.ndarray] | None = None,
    ) -> None:
        self._predictor = predictor
        self._bench = bench
        self._stream = stream
        self._data = data
        self._spec = spec
        self._regime = regime
        self._fitted_snapshot = fitted_snapshot
        self._rebuild_fitted = rebuild_fitted
        self._precomputed_scenarios = precomputed_scenarios
        self._precomputed_preds = precomputed_preds
        self._targets = tuple(bench.task.target_names)
        self._horizons = tuple(bench.task.horizons)
        self._has_probe_causal = callable(getattr(predictor, "predict_probe_causal", None))
        self._has_causal = callable(getattr(predictor, "predict_causal", None))
        self._has_online_causal = callable(getattr(predictor, "predict_online_causal", None))
        self._has_step = callable(getattr(predictor, "forecast_step", None))
        self._has_forecast = callable(getattr(predictor, "forecast", None))
        self._point_in_time_probes = bool(getattr(predictor, "point_in_time_probes", False))

    def predict_many(self, origins_list: Sequence[Any], ctx: Any) -> list[dict[str, np.ndarray]]:
        if not origins_list:
            return []
        if (
            self._precomputed_scenarios is not None
            and self._precomputed_preds is not None
            and _matches_precomputed_scenarios(origins_list, self._precomputed_scenarios, self._bench, self._stream)
        ):
            return [
                (
                    {cell.key: np.empty(0, dtype=np.float64) for cell in ctx.task.cells}
                    if int(orig.size) == 0
                    else _pred_3d_to_cell_map(pred_3d, self._targets, self._horizons)
                )
                for orig, pred_3d in zip(origins_list, self._precomputed_preds, strict=True)
            ]

        shared_caches: tuple[dict[Any, Any], dict[Any, Any]] = ({}, {})
        scenarios = [
            _prepare_probe_scenario(
                orig,
                self._bench,
                self._stream,
                self._data,
                self._spec,
                self._regime,
                shared_unperturbed_caches=shared_caches,
            )
            for orig in origins_list
        ]

        if self._regime == "R3_online":
            if self._has_online_causal:
                if self._point_in_time_probes and self._has_probe_causal:
                    results: list[dict[str, np.ndarray]] = []
                    for orig, sc in zip(origins_list, scenarios, strict=True):
                        if int(orig.size) == 0:
                            results.append({cell.key: np.empty(0, dtype=np.float64) for cell in ctx.task.cells})
                            continue
                        raw = self._predictor.predict_probe_causal(sc.batch)
                        pred_3d = _extract_batch_forecast(raw, self._targets, self._horizons, int(orig.size))
                        results.append(_pred_3d_to_cell_map(pred_3d, self._targets, self._horizons))
                    return results

                base_snap = self._fitted_snapshot if self._fitted_snapshot is not None else self._predictor
                preds_list = _replay_online_causal_probes(
                    base_snap,
                    scenarios,
                    self._bench,
                    self._stream,
                    self._data,
                    self._spec,
                    self._regime,
                    has_probe_causal=self._has_probe_causal,
                    rebuild_fitted=self._rebuild_fitted,
                )
                return [
                    (
                        {cell.key: np.empty(0, dtype=np.float64) for cell in ctx.task.cells}
                        if int(orig.size) == 0
                        else _pred_3d_to_cell_map(pred_3d, self._targets, self._horizons)
                    )
                    for orig, pred_3d in zip(origins_list, preds_list, strict=True)
                ]

            if self._has_step or self._has_forecast:
                base_snap = self._fitted_snapshot if self._fitted_snapshot is not None else self._predictor
                preds_list = _replay_streaming_probes(
                    base_snap,
                    scenarios,
                    self._stream,
                    self._bench.frame.step,
                    self._targets,
                    self._horizons,
                    use_step=self._has_step,
                    has_probe_causal=self._has_probe_causal,
                    rebuild_fitted=self._rebuild_fitted,
                )
                return [
                    (
                        {cell.key: np.empty(0, dtype=np.float64) for cell in ctx.task.cells}
                        if int(orig.size) == 0
                        else _pred_3d_to_cell_map(pred_3d, self._targets, self._horizons)
                    )
                    for orig, pred_3d in zip(origins_list, preds_list, strict=True)
                ]

        results = []
        for orig, sc in zip(origins_list, scenarios, strict=True):
            n_p = int(orig.size)
            if n_p == 0:
                results.append({cell.key: np.empty(0, dtype=np.float64) for cell in ctx.task.cells})
                continue
            if self._has_probe_causal:
                raw = self._predictor.predict_probe_causal(sc.batch)
                pred_3d = _extract_batch_forecast(raw, self._targets, self._horizons, n_p)
                results.append(_pred_3d_to_cell_map(pred_3d, self._targets, self._horizons))
            elif self._has_causal:
                raw = self._predictor.predict_causal(sc.batch)
                pred_3d = _extract_batch_forecast(raw, self._targets, self._horizons, n_p)
                results.append(_pred_3d_to_cell_map(pred_3d, self._targets, self._horizons))
            else:
                from ecogym.evaluation.probes import _predict_streaming_predictor

                target_pred = self._fitted_snapshot if self._fitted_snapshot is not None else self._predictor
                results.append(_predict_streaming_predictor(target_pred, orig, ctx))
        return results

    def __call__(self, probe_origins: Any, ctx: Any) -> dict[str, np.ndarray]:
        return self.predict_many([probe_origins], ctx)[0]


def _make_probe_callable(
    predictor: Any,
    bench: Bench,
    stream: Stream,
    data: StageData,
    spec: dict[str, Any],
    regime: str,
    *,
    fitted_snapshot: Any = None,
    rebuild_fitted: Callable[[], Any] | None = None,
    precomputed_scenarios: Sequence[_PreparedProbeScenario] | None = None,
    precomputed_preds: Sequence[np.ndarray] | None = None,
) -> Callable[[Any, Any], dict[str, np.ndarray]]:
    """Build a zero-leakage ``Origins -> {cell.key: ndarray}`` adapter for counterfactual probes."""
    return _ProbeCallable(
        predictor,
        bench,
        stream,
        data,
        spec,
        regime,
        fitted_snapshot=fitted_snapshot,
        rebuild_fitted=rebuild_fitted,
        precomputed_scenarios=precomputed_scenarios,
        precomputed_preds=precomputed_preds,
    )


def evaluate_builtin(
    task_ref: str,
    builtin_name: str,
    *,
    hardware: str | Mapping[str, Any] | None = "cpu",
    results_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    stage: str = ALLOWED_STAGE,
    max_origins: int | None = None,
    run_v2_audits: bool | None = None,
    probe_sample_size: int = DEFAULT_PROBE_SAMPLE_SIZE,
    extra_meta: Mapping[str, Any] | None = None,
) -> TaskResult:
    """Evaluate a built-in ``ecogym`` reference method with bit-for-bit parity."""
    assert_allowed_stage(stage)
    if builtin_name not in BUILTIN_METHODS:
        raise ValueError(f"Unknown builtin {builtin_name!r}; expected one of {BUILTIN_METHODS}")
    del hardware, results_dir  # accepted for signature consistency

    t0 = time.monotonic()
    bench = open_bench(task_ref, data_root=data_root)
    data = bench.stage(stage)
    probe_target: Any = None
    probe_eq_hist = False
    if builtin_name == "naive":
        regime = "R1_cal_fit"
        evaluation = Evaluation(
            Genome(SUBMISSION, {"label": "naive"}),
            data,
            data.baseline.copy(),
            np.zeros(len(data.cells), dtype=np.int64),
        )
        probe_target = lambda origins, ctx: baseline_values(origins, ctx.task, bench.baselines)  # noqa: E731
    elif builtin_name == "recipe_seed":
        regime = "R1_cal_fit"
        probe_target = bench.preset("recipe_seed")
        evaluation = bench.evaluate(probe_target, stage, equal_history=False)
    elif builtin_name == "recipe_seed_eq":
        regime = "R2_static"
        probe_target = bench.preset("recipe_seed")
        probe_eq_hist = True
        evaluation = bench.evaluate(probe_target, stage, equal_history=True)
    elif builtin_name == "past_only_expert":
        regime = "R1_cal_fit"
        probe_target = bench.preset("past_only_expert")
        evaluation = bench.evaluate(probe_target, stage, equal_history=False)
    elif builtin_name == "past_only_expert_equal_history":
        regime = "R2_static"
        probe_target = bench.preset("past_only_expert")
        probe_eq_hist = True
        evaluation = bench.evaluate(probe_target, stage, equal_history=True)
    elif builtin_name == "expert":
        regime = "R1_cal_fit"
        probe_target = bench.preset("expert")
        evaluation = bench.evaluate(probe_target, stage, equal_history=False)
    elif builtin_name == "expert_equal_history":
        regime = "R2_static"
        probe_target = bench.preset("expert")
        probe_eq_hist = True
        evaluation = bench.evaluate(probe_target, stage, equal_history=True)
    else:
        raise ValueError(f"Unhandled builtin {builtin_name!r}")

    task_extra = copy.deepcopy(dict(extra_meta or {}))
    if max_origins is not None and 0 < int(max_origins) < data.size:
        k = int(max_origins)
        sliced_data = _slice_stage_data(data, k)
        evaluation = Evaluation(
            evaluation.genome,
            sliced_data,
            evaluation.predicted[:, :k].copy(),
            evaluation.clipped.copy(),
            evaluation.fit,
            raw_predicted=evaluation.raw_predicted[:, :k].copy() if evaluation.raw_predicted is not None else None,
        )
        task_extra["max_origins"] = k
        task_extra["smoke_truncated"] = True

    strata_rep: dict[str, Any] | None = None
    diag_rep: dict[str, Any] | None = None
    probe_rep: dict[str, Any] | None = None
    task_extra["probe_sample_size"] = int(probe_sample_size)
    if _should_run_v2_audits(bench, run_v2_audits):
        if bench.task.strata_column:
            strata_rep = bench.evaluate_strata(evaluation)
        if bench.task.diagnostics:
            diag_rep = bench.evaluate_diagnostics(evaluation)
        if bench.task.probes and probe_target is not None:
            eff_sample = min(int(probe_sample_size), int(evaluation.stage.size))
            task_extra["probe_sample_size_effective"] = int(eff_sample)
            probe_rep = bench.run_counterfactual_probe(
                probe_target,
                stage,
                equal_history=probe_eq_hist,
                sample_size=eff_sample,
            )

    wall = time.monotonic() - t0
    task_extra["judge_wall_limit_seconds"] = float(DEFAULT_JUDGE_WALL_LIMIT_SECONDS)
    task_extra["max_seed_wall_seconds"] = round(float(wall), 4)
    task_extra["within_judge_wall_limit"] = bool(float(wall) <= DEFAULT_JUDGE_WALL_LIMIT_SECONDS)
    task_extra["uses_non_judge_online_probe_hook"] = False
    return _evaluation_to_task_result(
        bench,
        evaluation,
        method=builtin_name,
        regime=regime,
        fit_seconds=wall,
        wall_seconds=wall,
        strata=strata_rep,
        probes=probe_rep,
        diagnostics=diag_rep,
        extra=task_extra,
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
    max_origins: int | None = None,
    run_v2_audits: bool | None = None,
    probe_sample_size: int = DEFAULT_PROBE_SAMPLE_SIZE,
    extra_meta: Mapping[str, Any] | None = None,
) -> TaskResult:
    """Evaluate a predictor on one ``ecogym`` task strictly on ``model_selection``.

    Predictor contract:
    - Constructed via ``predictor = make_predictor(spec)`` where ``spec`` is
      ``ecogym.episodes.judge.predictor_spec(bench)``.
    - Fitted once via ``predictor.fit(fit_df)`` (or ``predictor.fit(fit_df, future=fit_future_dict)``
      when the task exposes ``known_future`` covariates and ``fit`` accepts ``future``), where
      ``fit_df`` contains ONLY rows strictly before ``model_selection`` starts (or
      ``calibration_fit`` for ``R1_cal_fit``).
    - May populate ``predictor.runtime_meta`` (dict) during ``fit`` / prediction;
      it is copied per task (never mutating caller's shared ``extra_meta``).
    - Evaluated according to ``regime``:
      * ``R2_static`` (or ``R1_cal_fit``): supports ``predict_causal(batch: CausalBatch)``,
        ``forecast_step(ts, row[, future=...])``, or ``forecast(history_df[, future=...])``.
      * ``R3_online``: exact ``causal_stream/2`` step-by-step streaming over every row
        of ``model_selection`` via ``forecast_step(ts, row[, future=...])``,
        ``forecast(history_df[, future=...])``, or ``predict_online_causal(batch)``.
    - Optional ``predictor.close()`` is called after evaluation and counterfactual probes finish.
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
            max_origins=max_origins,
            run_v2_audits=run_v2_audits,
            probe_sample_size=probe_sample_size,
            extra_meta=extra_meta,
        )

    del hardware, results_dir  # recorded at dataset-level JSON by evaluate_dataset
    set_global_seed(seed)

    bench = open_bench(task_ref, data_root=data_root)
    raw_stream, raw_data = stage_stream(bench, stage)
    stream, data = _slice_stream_and_stage(raw_stream, raw_data, max_origins)
    spec = predictor_spec(bench)
    targets = tuple(bench.task.target_names)
    horizons = tuple(bench.task.horizons)
    fit_df = _fit_frame_for_regime(bench, stream, regime)
    fit_future_dict = _fit_future_for_regime(bench, stream, regime)

    task_extra = copy.deepcopy(dict(extra_meta or {}))
    task_extra["seed"] = int(seed)
    task_extra["probe_sample_size"] = int(probe_sample_size)
    if max_origins is not None and 0 < int(max_origins) < raw_data.size:
        task_extra["max_origins"] = int(max_origins)
        task_extra["smoke_truncated"] = True

    t_start = time.monotonic()
    accepts_seed = False
    try:
        sig = inspect.signature(make_predictor)
        accepts_seed = "seed" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_seed = False
    predictor = make_predictor(spec, seed=int(seed)) if accepts_seed else make_predictor(spec)
    # Isolate predictor.runtime_meta if the predictor didn't create its own fresh dict
    if isinstance(getattr(predictor, "runtime_meta", None), dict) and predictor.runtime_meta is extra_meta:
        predictor.runtime_meta = {}

    try:
        t_fit_start = time.monotonic()
        if fit_future_dict is not None and _accepts_future_arg(predictor.fit, 1):
            predictor.fit(fit_df.copy(), future={k: v.copy() for k, v in fit_future_dict.items()})
        else:
            predictor.fit(fit_df.copy())
        fit_seconds = time.monotonic() - t_fit_start

        has_causal_batch = callable(getattr(predictor, "predict_causal", None))
        has_online_causal = callable(getattr(predictor, "predict_online_causal", None))
        has_online_with_probes = callable(getattr(predictor, "predict_online_with_probes", None))
        has_probe_causal = callable(getattr(predictor, "predict_probe_causal", None))
        has_step = callable(getattr(predictor, "forecast_step", None))
        has_forecast = callable(getattr(predictor, "forecast", None))
        point_in_time_probes = bool(getattr(predictor, "point_in_time_probes", False))

        should_audit = _should_run_v2_audits(bench, run_v2_audits)
        will_run_probes = bool(should_audit and bench.task.probes)
        eff_probe_sample = min(int(probe_sample_size), int(data.size)) if will_run_probes else 0

        def _rebuild_fitted_predictor() -> Any:
            set_global_seed(seed)
            fresh = make_predictor(spec, seed=int(seed)) if accepts_seed else make_predictor(spec)
            if isinstance(getattr(fresh, "runtime_meta", None), dict) and fresh.runtime_meta is extra_meta:
                fresh.runtime_meta = {}
            if fit_future_dict is not None and _accepts_future_arg(fresh.fit, 1):
                fresh.fit(fit_df.copy(), future={k: v.copy() for k, v in fit_future_dict.items()})
            else:
                fresh.fit(fit_df.copy())
            return fresh

        fitted_snapshot: Any = None
        planned_scenarios: list[_PreparedProbeScenario] | None = None
        precomputed_probe_preds: list[np.ndarray] | None = None
        non_judge_online_hooks: list[str] = []

        if will_run_probes:
            task_extra["probe_sample_size_effective"] = int(eff_probe_sample)
            if regime == "R3_online" and not has_online_causal and (has_online_with_probes or has_step or has_forecast):
                planned_origins = _plan_probe_origins(
                    bench,
                    stage,
                    equal_history=(regime != "R1_cal_fit"),
                    sample_size=eff_probe_sample,
                )
                if planned_origins:
                    shared_caches: tuple[dict[Any, Any], dict[Any, Any]] = ({}, {})
                    planned_scenarios = [
                        _prepare_probe_scenario(
                            orig,
                            bench,
                            raw_stream,
                            raw_data,
                            spec,
                            regime,
                            shared_unperturbed_caches=shared_caches,
                        )
                        for orig in planned_origins
                    ]
                    if (not has_online_with_probes) and (not has_probe_causal) and has_step and any(
                        sc.has_history_perturbation for sc in planned_scenarios
                    ):
                        fitted_snapshot = _clone_predictor_or_none(predictor)
            elif (
                regime == "R3_online" and has_online_causal and not (point_in_time_probes and has_probe_causal)
            ) or (regime != "R3_online" and not has_causal_batch and not has_probe_causal and has_step):
                fitted_snapshot = _clone_predictor_or_none(predictor)

        if regime == "R3_online":
            if has_online_causal:
                non_judge_online_hooks.append("predict_online_causal")
                if will_run_probes and has_probe_causal:
                    non_judge_online_hooks.append("predict_probe_causal")
                batch = CausalBatch(bench, stream, data, spec, regime=regime)
                raw = predictor.predict_online_causal(batch)
                predicted = _extract_batch_forecast(raw, targets, horizons, data.size)
            elif has_online_with_probes:
                non_judge_online_hooks.append("predict_online_with_probes")
                predicted, precomputed_probe_preds = predictor.predict_online_with_probes(
                    stream,
                    raw_stream,
                    bench.frame.step,
                    targets,
                    horizons,
                    planned_scenarios or (),
                )
                if not planned_scenarios:
                    precomputed_probe_preds = None
            elif has_step or has_forecast:
                if planned_scenarios:
                    if has_probe_causal:
                        non_judge_online_hooks.append("predict_probe_causal")
                    predicted, precomputed_probe_preds = _run_stream_with_probes(
                        predictor,
                        stream,
                        raw_stream,
                        bench.frame.step,
                        targets,
                        horizons,
                        use_step=has_step,
                        only_asked=False,
                        scenarios=planned_scenarios,
                        has_probe_causal=has_probe_causal,
                        fitted_snapshot=fitted_snapshot,
                        rebuild_fitted=_rebuild_fitted_predictor,
                    )
                else:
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
                raise TypeError(
                    f"Method {method!r} in R3_online must implement forecast_step(ts, row), "
                    "forecast(history_df), or predict_online_causal(batch)."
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

        run = Run(
            predicted=predicted,
            status="ok",
            errors=[],
            fit_seconds=fit_seconds,
            seconds=time.monotonic() - t_start,
            stderr="",
        )
        evaluation = ecogym_score(bench, data, run, label=f"{method}:{regime}")

        strata_rep: dict[str, Any] | None = None
        diag_rep: dict[str, Any] | None = None
        probe_rep: dict[str, Any] | None = None
        if should_audit:
            if bench.task.strata_column:
                strata_rep = bench.evaluate_strata(evaluation)
            if bench.task.diagnostics:
                diag_rep = bench.evaluate_diagnostics(evaluation)
            if bench.task.probes:
                probe_fn = _make_probe_callable(
                    predictor,
                    bench,
                    raw_stream,
                    raw_data,
                    spec,
                    regime,
                    fitted_snapshot=fitted_snapshot,
                    rebuild_fitted=_rebuild_fitted_predictor,
                    precomputed_scenarios=planned_scenarios,
                    precomputed_preds=precomputed_probe_preds,
                )
                probe_rep = bench.run_counterfactual_probe(
                    probe_fn,
                    stage,
                    equal_history=(regime != "R1_cal_fit"),
                    sample_size=eff_probe_sample,
                )

        wall_seconds = time.monotonic() - t_start
        pred_meta = getattr(predictor, "runtime_meta", None)
        if isinstance(pred_meta, Mapping):
            for mk, mv in pred_meta.items():
                task_extra[str(mk)] = copy.deepcopy(mv)
        task_extra["judge_wall_limit_seconds"] = float(DEFAULT_JUDGE_WALL_LIMIT_SECONDS)
        task_extra["max_seed_wall_seconds"] = round(float(wall_seconds), 4)
        task_extra["within_judge_wall_limit"] = bool(float(wall_seconds) <= DEFAULT_JUDGE_WALL_LIMIT_SECONDS)
        unique_hooks = sorted(set(non_judge_online_hooks))
        task_extra["uses_non_judge_online_probe_hook"] = bool(unique_hooks)
        if unique_hooks:
            task_extra["non_judge_online_probe_hooks"] = unique_hooks
    finally:
        close_fn = getattr(predictor, "close", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                close_fn()

    return _evaluation_to_task_result(
        bench,
        evaluation,
        method=method,
        regime=regime,
        fit_seconds=fit_seconds,
        wall_seconds=wall_seconds,
        strata=strata_rep,
        probes=probe_rep,
        diagnostics=diag_rep,
        extra=task_extra,
    )


def _run_stream_with_probes(
    predictor: Any,
    stream: Stream,
    raw_stream: Stream,
    step: str,
    targets: Sequence[str],
    horizons: Sequence[int],
    *,
    use_step: bool,
    only_asked: bool,
    scenarios: Sequence[_PreparedProbeScenario],
    has_probe_causal: bool,
    fitted_snapshot: Any = None,
    rebuild_fitted: Callable[[], Any] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Run strictly causal streaming passive pass while capturing point-in-time counterfactual probes."""
    n_targets = len(targets)
    n_horizons = len(horizons)
    max_h = max(int(h) for h in horizons)
    predicted = np.full((n_targets, n_horizons, stream.ask.size), np.nan, dtype=np.float64)
    scenario_preds = [
        np.full((n_targets, n_horizons, int(sc.ask.size)), np.nan, dtype=np.float64)
        for sc in scenarios
    ]
    asked = {int(pos): idx for idx, pos in enumerate(stream.ask)}
    columns = list(stream.columns)
    stream_times = _steps_to_datetime_index(stream.time, step)
    fcols = tuple(getattr(stream, "future_columns", ()) or ())
    stage_future = getattr(stream, "stage_future", None)
    n_stream = int(stream.time.size)

    inline_indices: list[int] = []
    hist_replay_indices: list[int] = []
    for g_idx, sc in enumerate(scenarios):
        if (not has_probe_causal) and use_step and sc.has_history_perturbation:
            hist_replay_indices.append(g_idx)
        else:
            inline_indices.append(g_idx)

    inline_by_pos: dict[int, list[tuple[int, int]]] = {}
    beyond_stream_by_g: dict[int, list[int]] = {}
    beyond_by_pos: dict[int, list[tuple[int, int]]] = {}
    for g_idx in inline_indices:
        for local_idx, raw_pos in enumerate(scenarios[g_idx].ask):
            pos = int(raw_pos)
            if pos < n_stream:
                inline_by_pos.setdefault(pos, []).append((g_idx, local_idx))
            else:
                beyond_stream_by_g.setdefault(g_idx, []).append(local_idx)
                beyond_by_pos.setdefault(pos, []).append((g_idx, local_idx))

    def _clone_live(obj: Any) -> Any:
        try:
            return copy.deepcopy(obj)
        except Exception as exc:
            raise RuntimeError(
                f"failed to deepcopy R3_online streaming predictor for point-in-time probe evaluation: {exc}"
            ) from exc

    def _clone_fitted() -> Any:
        if fitted_snapshot is not None:
            cloned = _clone_predictor_or_none(fitted_snapshot)
            if cloned is not None:
                return cloned
        if rebuild_fitted is not None:
            return rebuild_fitted()
        raise RuntimeError("failed to clone fitted R3_online streaming predictor for historical probe replay")

    if use_step:
        takes_future = bool(fcols and stage_future is not None) and _accepts_future_arg(predictor.forecast_step, 2)
        for pos in range(n_stream):
            ts = stream_times[pos]
            row_vals = stream.values[pos]
            row_map = {col: float(val) for col, val in zip(columns, row_vals, strict=True)}
            base_fut = _future_df_from_stream(stream, pos, step, max_h) if takes_future else None
            reqs = inline_by_pos.get(pos)

            if (not has_probe_causal) and reqs:
                for g_idx, local_idx in reqs:
                    sc = scenarios[g_idx]
                    if sc.has_future_override:
                        probe_runner = _clone_live(predictor)
                        pert_fut = sc.batch.future_frame(local_idx) if takes_future else None
                        p_res = (
                            probe_runner.forecast_step(ts, row_map, future=pert_fut)
                            if takes_future
                            else probe_runner.forecast_step(ts, row_map)
                        )
                        _extract_step_forecast(p_res, targets, horizons, scenario_preds[g_idx], local_idx)

            if takes_future:
                result = predictor.forecast_step(ts, row_map, future=base_fut)
            else:
                result = predictor.forecast_step(ts, row_map)
            if pos in asked:
                _extract_step_forecast(result, targets, horizons, predicted, asked[pos])

            if reqs:
                if has_probe_causal:
                    for g_idx, local_idx in reqs:
                        sub_batch = scenarios[g_idx].batch.select_origins([local_idx])
                        raw_p = predictor.predict_probe_causal(sub_batch)
                        pred_3d = _extract_batch_forecast(raw_p, targets, horizons, 1)
                        scenario_preds[g_idx][:, :, local_idx] = pred_3d[:, :, 0]
                else:
                    for g_idx, local_idx in reqs:
                        if not scenarios[g_idx].has_future_override:
                            _extract_step_forecast(result, targets, horizons, scenario_preds[g_idx], local_idx)

        if beyond_stream_by_g:
            if has_probe_causal:
                for g_idx, rem_locals in beyond_stream_by_g.items():
                    sub_batch = scenarios[g_idx].batch.select_origins(rem_locals)
                    raw_p = predictor.predict_probe_causal(sub_batch)
                    pred_3d = _extract_batch_forecast(raw_p, targets, horizons, len(rem_locals))
                    for k, loc_i in enumerate(rem_locals):
                        scenario_preds[g_idx][:, :, loc_i] = pred_3d[:, :, k]
            else:
                cont_runner = _clone_live(predictor)
                raw_times = _steps_to_datetime_index(raw_stream.time, step)
                max_beyond = max(beyond_by_pos)
                for pos in range(n_stream, max_beyond + 1):
                    ts = raw_times[pos]
                    row_map = {col: float(val) for col, val in zip(columns, raw_stream.values[pos], strict=True)}
                    base_fut = _future_df_from_stream(raw_stream, pos, step, max_h) if takes_future else None
                    reqs = beyond_by_pos.get(pos)
                    if reqs:
                        for g_idx, local_idx in reqs:
                            sc = scenarios[g_idx]
                            if sc.has_future_override:
                                probe_runner = _clone_live(cont_runner)
                                pert_fut = sc.batch.future_frame(local_idx) if takes_future else None
                                p_res = (
                                    probe_runner.forecast_step(ts, row_map, future=pert_fut)
                                    if takes_future
                                    else probe_runner.forecast_step(ts, row_map)
                                )
                                _extract_step_forecast(p_res, targets, horizons, scenario_preds[g_idx], local_idx)
                    res_c = (
                        cont_runner.forecast_step(ts, row_map, future=base_fut)
                        if takes_future
                        else cont_runner.forecast_step(ts, row_map)
                    )
                    if reqs:
                        for g_idx, local_idx in reqs:
                            if not scenarios[g_idx].has_future_override:
                                _extract_step_forecast(res_c, targets, horizons, scenario_preds[g_idx], local_idx)

        if hist_replay_indices:
            raw_times = _steps_to_datetime_index(raw_stream.time, step)
            for g_idx in hist_replay_indices:
                sc = scenarios[g_idx]
                if sc.ask.size == 0:
                    continue
                ask_map: dict[int, list[int]] = {}
                for local_idx, raw_pos in enumerate(sc.ask):
                    ask_map.setdefault(int(raw_pos), []).append(local_idx)
                replay_runner = _clone_fitted()
                max_g = int(sc.ask.max())
                sc_takes_future = bool(fcols and sc.stream.stage_future is not None) and _accepts_future_arg(
                    replay_runner.forecast_step, 2
                )
                for pos in range(max_g + 1):
                    ts = raw_times[pos]
                    row_map = {col: float(val) for col, val in zip(columns, sc.stream.values[pos], strict=True)}
                    if sc_takes_future:
                        fut_df = _future_df_from_stream(sc.stream, pos, step, max_h)
                        res_h = replay_runner.forecast_step(ts, row_map, future=fut_df)
                    else:
                        res_h = replay_runner.forecast_step(ts, row_map)
                    want = ask_map.get(pos)
                    if want:
                        for local_idx in want:
                            _extract_step_forecast(res_h, targets, horizons, scenario_preds[g_idx], local_idx)
        return predicted, scenario_preds

    # forecast(history_df[, future=...]) streaming path
    takes_future = bool(fcols and stage_future is not None) and _accepts_future_arg(predictor.forecast, 1)
    n_fit = int(stream.fit_time.size)
    all_steps = np.concatenate([stream.fit_time, stream.time]).astype(np.int64)
    all_values = np.vstack([stream.fit_values, stream.values]).astype(np.float64)
    all_times = _steps_to_datetime_index(all_steps, step)

    positions = stream.ask.tolist() if only_asked else list(range(n_stream))
    for pos in positions:
        pos_i = int(pos)
        end = n_fit + pos_i + 1
        hist_df = pd.DataFrame(all_values[:end].copy(), index=all_times[:end], columns=columns)
        base_fut = _future_df_from_stream(stream, pos_i, step, max_h) if takes_future else None
        reqs = inline_by_pos.get(pos_i)

        if (not has_probe_causal) and reqs:
            for g_idx, local_idx in reqs:
                sc = scenarios[g_idx]
                if sc.has_future_override or sc.has_history_perturbation:
                    probe_runner = _clone_live(predictor)
                    pert_hist = sc.batch.window(local_idx)
                    pert_fut = sc.batch.future_frame(local_idx) if takes_future else None
                    p_res = (
                        probe_runner.forecast(pert_hist, future=pert_fut)
                        if takes_future
                        else probe_runner.forecast(pert_hist)
                    )
                    _extract_step_forecast(p_res, targets, horizons, scenario_preds[g_idx], local_idx)

        result = predictor.forecast(hist_df, future=base_fut) if takes_future else predictor.forecast(hist_df)
        if pos_i in asked:
            _extract_step_forecast(result, targets, horizons, predicted, asked[pos_i])

        if reqs:
            if has_probe_causal:
                for g_idx, local_idx in reqs:
                    sub_batch = scenarios[g_idx].batch.select_origins([local_idx])
                    raw_p = predictor.predict_probe_causal(sub_batch)
                    pred_3d = _extract_batch_forecast(raw_p, targets, horizons, 1)
                    scenario_preds[g_idx][:, :, local_idx] = pred_3d[:, :, 0]
            else:
                for g_idx, local_idx in reqs:
                    sc = scenarios[g_idx]
                    if not (sc.has_future_override or sc.has_history_perturbation):
                        _extract_step_forecast(result, targets, horizons, scenario_preds[g_idx], local_idx)

    if beyond_stream_by_g:
        if has_probe_causal:
            for g_idx, rem_locals in beyond_stream_by_g.items():
                sub_batch = scenarios[g_idx].batch.select_origins(rem_locals)
                raw_p = predictor.predict_probe_causal(sub_batch)
                pred_3d = _extract_batch_forecast(raw_p, targets, horizons, len(rem_locals))
                for k, loc_i in enumerate(rem_locals):
                    scenario_preds[g_idx][:, :, loc_i] = pred_3d[:, :, k]
        else:
            cont_runner = _clone_live(predictor)
            raw_all_steps = np.concatenate([raw_stream.fit_time, raw_stream.time]).astype(np.int64)
            raw_all_values = np.vstack([raw_stream.fit_values, raw_stream.values]).astype(np.float64)
            raw_all_times = _steps_to_datetime_index(raw_all_steps, step)
            raw_n_fit = int(raw_stream.fit_time.size)
            max_beyond = max(beyond_by_pos)
            for pos_i in range(n_stream, max_beyond + 1):
                end = raw_n_fit + pos_i + 1
                hist_df = pd.DataFrame(raw_all_values[:end].copy(), index=raw_all_times[:end], columns=columns)
                base_fut = _future_df_from_stream(raw_stream, pos_i, step, max_h) if takes_future else None
                reqs = beyond_by_pos.get(pos_i)
                if reqs:
                    for g_idx, local_idx in reqs:
                        sc = scenarios[g_idx]
                        if sc.has_future_override or sc.has_history_perturbation:
                            probe_runner = _clone_live(cont_runner)
                            pert_hist = sc.batch.window(local_idx)
                            pert_fut = sc.batch.future_frame(local_idx) if takes_future else None
                            p_res = (
                                probe_runner.forecast(pert_hist, future=pert_fut)
                                if takes_future
                                else probe_runner.forecast(pert_hist)
                            )
                            _extract_step_forecast(p_res, targets, horizons, scenario_preds[g_idx], local_idx)
                res_c = (
                    cont_runner.forecast(hist_df, future=base_fut)
                    if takes_future
                    else cont_runner.forecast(hist_df)
                )
                if reqs:
                    for g_idx, local_idx in reqs:
                        sc = scenarios[g_idx]
                        if not (sc.has_future_override or sc.has_history_perturbation):
                            _extract_step_forecast(res_c, targets, horizons, scenario_preds[g_idx], local_idx)

    return predicted, scenario_preds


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
    fcols = tuple(getattr(stream, "future_columns", ()) or ())
    stage_future = getattr(stream, "stage_future", None)
    max_h = max(int(h) for h in horizons)

    if use_step:
        takes_future = bool(fcols and stage_future is not None) and _accepts_future_arg(predictor.forecast_step, 2)
        for pos in range(stream.time.size):
            ts = stream_times[pos]
            row_vals = stream.values[pos]
            row_map = {col: float(val) for col, val in zip(columns, row_vals, strict=True)}
            if takes_future:
                result = predictor.forecast_step(
                    ts, row_map, future=_future_df_from_stream(stream, pos, step, max_h)
                )
            else:
                result = predictor.forecast_step(ts, row_map)
            if pos in asked:
                _extract_step_forecast(result, targets, horizons, predicted, asked[pos])
        return predicted

    # Preallocated history buffer for forecast(history_df[, future=...])
    takes_future = bool(fcols and stage_future is not None) and _accepts_future_arg(predictor.forecast, 1)
    n_fit = int(stream.fit_time.size)
    n_stream = int(stream.time.size)
    all_steps = np.concatenate([stream.fit_time, stream.time]).astype(np.int64)
    all_values = np.vstack([stream.fit_values, stream.values]).astype(np.float64)
    all_times = _steps_to_datetime_index(all_steps, step)

    positions = stream.ask.tolist() if only_asked else list(range(n_stream))
    for pos in positions:
        end = n_fit + int(pos) + 1
        hist_df = pd.DataFrame(all_values[:end].copy(), index=all_times[:end], columns=columns)
        if takes_future:
            result = predictor.forecast(
                hist_df, future=_future_df_from_stream(stream, int(pos), step, max_h)
            )
        else:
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


def _aggregate_task_extras(
    base_extra: Mapping[str, Any] | None,
    task_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Merge dataset-level base metadata with clean aggregations of per-task runtime telemetry."""
    merged = copy.deepcopy(dict(base_extra or {}))
    per_task_extras = [t.get("extra") or {} for t in task_items if isinstance(t.get("extra"), Mapping)]
    if not per_task_extras:
        return merged

    # Aggregate standard audit telemetry safely across tasks instead of overwriting with last task
    max_diffs = [
        float(e["batch_independence_max_diff"])
        for e in per_task_extras
        if isinstance(e.get("batch_independence_max_diff"), (int, float))
        and math.isfinite(float(e["batch_independence_max_diff"]))
    ]
    if max_diffs:
        merged["batch_independence_max_diff"] = max(max_diffs)
        merged["batch_independence_passed"] = all(
            bool(e.get("batch_independence_passed", True))
            for e in per_task_extras
            if "batch_independence_max_diff" in e
        )

    eff_bs = [
        int(e["effective_batch_size"])
        for e in per_task_extras
        if isinstance(e.get("effective_batch_size"), (int, float))
        and not isinstance(e.get("effective_batch_size"), bool)
    ]
    if eff_bs:
        merged["effective_batch_size_min"] = min(eff_bs)
        merged["effective_batch_size_max"] = max(eff_bs)

    for str_key in ("backend_used", "runtime_mode", "mode_used", "autocast_dtype"):
        vals = sorted({str(e[str_key]) for e in per_task_extras if e.get(str_key) is not None})
        if len(vals) == 1:
            merged[str_key] = vals[0]
        elif len(vals) > 1:
            merged[str_key] = vals

    for kw_key in ("cross_learning_kwargs",):
        for e in per_task_extras:
            if isinstance(e.get(kw_key), Mapping):
                merged[kw_key] = dict(e[kw_key])
                break

    for mean_key in ("mean_best_epoch", "y_scale"):
        vals = [
            float(e[mean_key])
            for e in per_task_extras
            if isinstance(e.get(mean_key), (int, float)) and math.isfinite(float(e[mean_key]))
        ]
        if vals:
            merged[f"{mean_key}_mean"] = round(float(np.mean(vals)), 4)

    return merged


def _aggregate_strata_means(task_items: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    buckets: dict[str, list[float]] = {}
    for td in task_items:
        st = td.get("strata")
        if not isinstance(st, Mapping) or not st.get("has_strata"):
            continue
        for s_name, blk in (st.get("strata") or {}).items():
            if not isinstance(blk, Mapping):
                continue
            sc = blk.get("score")
            if isinstance(sc, (int, float)) and not isinstance(sc, bool) and math.isfinite(float(sc)):
                buckets.setdefault(str(s_name), []).append(float(sc))
    return {k: float(np.mean(v)) for k, v in sorted(buckets.items()) if v}


def _extract_active_control_counts(probe_obj: Mapping[str, Any]) -> tuple[int, int] | None:
    """Extract ``(active_control_passed, active_control_total)`` from a task's ``probes`` block.

    Reads ``summary.active_control_passed`` / ``summary.active_control_total`` when emitted by
    ``summarize_probes()``, falling back to counting evaluated non-zero ``expected_sign`` items
    in ``probes`` for backward compatibility with archived schema-v3 JSONs.
    """
    sm = probe_obj.get("summary")
    if isinstance(sm, Mapping) and sm.get("active_control_total") is not None:
        ac_tot = int(sm["active_control_total"])
        ac_pass = int(sm.get("active_control_passed") or 0)
        return ac_pass, ac_tot

    items = probe_obj.get("probes")
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        ac_t = 0
        ac_p = 0
        saw_sign = False
        for item in items:
            if not isinstance(item, Mapping) or item.get("passed") is None:
                continue
            st = str(item.get("status") or "").strip().lower()
            if st.startswith("skipped"):
                continue
            if "expected_sign" not in item or item.get("expected_sign") is None:
                continue
            saw_sign = True
            if int(item["expected_sign"]) != 0:
                ac_t += 1
                if bool(item["passed"]):
                    ac_p += 1
        if saw_sign:
            return ac_p, ac_t
    return None


def _finite_rate_value(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _aggregate_probe_summary(task_items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    evaluated_total = 0
    passed_total = 0
    weighted_passed = 0.0
    failed_total = 0
    skipped_total = 0
    ac_passed_total = 0
    ac_weighted_passed = 0.0
    ac_total = 0
    saw_ac = False
    saw_ac_rate_only = False
    ac_zero_collapse_tasks = 0
    tasks_with_probes = 0
    tasks_all_passed = 0
    per_task_rates: list[float] = []
    per_task_ac_rates: list[float] = []
    failed_names: list[str] = []
    for td in task_items:
        pr = td.get("probes")
        if not isinstance(pr, Mapping):
            continue
        sm = pr.get("summary")
        if not isinstance(sm, Mapping):
            continue
        tasks_with_probes += 1
        ev = int(sm.get("evaluated") or 0)
        pa = int(sm.get("passed_count") or 0)
        fa = int(sm.get("failed_count") or 0)
        sk = int(sm.get("skipped_count") or 0)
        rate = _finite_rate_value(sm.get("probe_pass_rate"))
        if ev > 0 and rate is not None and abs(rate - float(pa) / float(ev)) > 1e-3:
            eff_pa_f = rate * float(ev)
            eff_pa = int(round(eff_pa_f))
            eff_fa = max(0, ev - eff_pa)
        else:
            eff_pa_f = float(pa)
            eff_pa = pa
            eff_fa = fa
        evaluated_total += ev
        passed_total += eff_pa
        weighted_passed += eff_pa_f
        failed_total += eff_fa
        skipped_total += sk
        if sm.get("probe_passed") is True or (ev == 0 and eff_fa == 0):
            tasks_all_passed += 1
        if rate is not None:
            per_task_rates.append(rate)
        elif ev > 0:
            per_task_rates.append(float(eff_pa) / float(ev))

        ac_counts = _extract_active_control_counts(pr)
        raw_ac_rate = _finite_rate_value(sm.get("active_control_pass_rate"))
        if ac_counts is not None:
            saw_ac = True
            ac_p, ac_t = ac_counts
            if ac_t > 0 and raw_ac_rate is not None and abs(raw_ac_rate - float(ac_p) / float(ac_t)) > 1e-3:
                eff_ac_f = raw_ac_rate * float(ac_t)
                eff_ac_p = int(round(eff_ac_f))
                task_ac_rate: float | None = raw_ac_rate
            else:
                eff_ac_f = float(ac_p)
                eff_ac_p = ac_p
                task_ac_rate = (float(ac_p) / float(ac_t)) if ac_t > 0 else None
            ac_passed_total += eff_ac_p
            ac_weighted_passed += eff_ac_f
            ac_total += ac_t
            if ac_t > 0 and task_ac_rate is not None:
                per_task_ac_rates.append(task_ac_rate)
                if task_ac_rate <= 1e-9:
                    ac_zero_collapse_tasks += 1
        elif raw_ac_rate is not None:
            saw_ac_rate_only = True
            per_task_ac_rates.append(raw_ac_rate)
            if raw_ac_rate <= 1e-9:
                ac_zero_collapse_tasks += 1
        for fn in sm.get("failed_probes") or ():
            s_fn = str(fn)
            if s_fn and s_fn not in failed_names:
                failed_names.append(s_fn)
    if tasks_with_probes == 0:
        return None
    agg_passed = (
        max(0, min(evaluated_total, int(round(weighted_passed))))
        if evaluated_total > 0
        else passed_total
    )
    agg_failed = max(0, evaluated_total - agg_passed) if evaluated_total > 0 else failed_total
    out: dict[str, Any] = {
        "tasks_evaluated": tasks_with_probes,
        "tasks_all_passed": tasks_all_passed,
        "evaluated": evaluated_total,
        "passed": agg_passed,
        "failed": agg_failed,
        "skipped": skipped_total,
        "pass_rate": round(weighted_passed / float(evaluated_total), 4) if evaluated_total > 0 else None,
        "mean_task_pass_rate": round(float(np.mean(per_task_rates)), 4) if per_task_rates else None,
        "all_passed": failed_total == 0 and abs(weighted_passed - float(evaluated_total)) <= 1e-6 and evaluated_total > 0,
        "failed_probes": failed_names,
    }
    if saw_ac:
        agg_ac_passed = (
            max(0, min(ac_total, int(round(ac_weighted_passed))))
            if ac_total > 0
            else ac_passed_total
        )
        out["active_control_passed"] = agg_ac_passed
        out["active_control_total"] = ac_total
        out["active_control_pass_rate"] = (
            round(ac_weighted_passed / float(ac_total), 4)
            if ac_total > 0
            else (round(float(np.mean(per_task_ac_rates)), 4) if per_task_ac_rates else None)
        )
        out["mean_task_active_control_pass_rate"] = (
            round(float(np.mean(per_task_ac_rates)), 4) if per_task_ac_rates else None
        )
        out["active_control_zero_collapse_tasks"] = ac_zero_collapse_tasks
    elif saw_ac_rate_only:
        mean_ac = round(float(np.mean(per_task_ac_rates)), 4)
        out["active_control_pass_rate"] = mean_ac
        out["mean_task_active_control_pass_rate"] = mean_ac
        out["active_control_zero_collapse_tasks"] = ac_zero_collapse_tasks
    return out


def evaluate_gate_feasibility(
    probe_summary: Mapping[str, Any] | None,
    diagnostic_summary: Mapping[str, Any] | None,
    *,
    min_probe_pass_rate: float = DEFAULT_MIN_PROBE_PASS_RATE,
    min_active_control_pass_rate: float = DEFAULT_MIN_ACTIVE_CONTROL_PASS_RATE,
    max_diagnostic_violation_rate: float = DEFAULT_MAX_DIAGNOSTIC_VIOLATION_RATE,
) -> dict[str, Any]:
    """Evaluate canonical ecogym v2 causal & physical feasibility gates for a baseline summary."""
    eps = 1e-9
    reasons: list[str] = []

    if not isinstance(probe_summary, Mapping):
        reasons.append("probes_missing")
    else:
        pr = probe_summary.get("pass_rate")
        if not isinstance(pr, (int, float)) or isinstance(pr, bool) or not math.isfinite(float(pr)):
            reasons.append("probe_pass_rate_missing")
        elif float(pr) + eps < float(min_probe_pass_rate):
            reasons.append(f"probe_pass_rate={float(pr):.2f}<{float(min_probe_pass_rate):.2f}")

        ac_tot = probe_summary.get("active_control_total")
        ac_rate = probe_summary.get("active_control_pass_rate")
        if ac_tot is not None and int(ac_tot) > 0:
            if not isinstance(ac_rate, (int, float)) or isinstance(ac_rate, bool) or not math.isfinite(float(ac_rate)):
                reasons.append("active_control_pass_rate_missing")
            elif float(ac_rate) + eps < float(min_active_control_pass_rate):
                reasons.append(
                    f"active_control_pass_rate={float(ac_rate):.2f}<{float(min_active_control_pass_rate):.2f}"
                )
        elif isinstance(ac_rate, (int, float)) and not isinstance(ac_rate, bool) and math.isfinite(float(ac_rate)):
            if float(ac_rate) + eps < float(min_active_control_pass_rate):
                reasons.append(
                    f"active_control_pass_rate={float(ac_rate):.2f}<{float(min_active_control_pass_rate):.2f}"
                )

        if int(probe_summary.get("active_control_zero_collapse_tasks") or 0) > 0:
            reasons.append(
                f"active_control_zero_collapse_tasks={int(probe_summary['active_control_zero_collapse_tasks'])}"
            )

    if isinstance(diagnostic_summary, Mapping):
        vr = diagnostic_summary.get("max_violation_rate")
        if vr is None:
            vr = diagnostic_summary.get("mean_violation_rate")
        if isinstance(vr, (int, float)) and not isinstance(vr, bool) and math.isfinite(float(vr)):
            if float(vr) > float(max_diagnostic_violation_rate) + eps:
                reasons.append(
                    f"pre_clip_violation_rate={float(vr):.4f}>{float(max_diagnostic_violation_rate):.2f}"
                )

    feasible = len(reasons) == 0
    return {
        "gate_feasible": feasible,
        "gate_status": "Gate-Feasible" if feasible else "Infeasible",
        "gate_reasons": reasons,
    }


def _aggregate_diagnostic_summary(task_items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    rates: list[float] = []
    tasks_with_diag = 0
    tasks_passed = 0
    for td in task_items:
        dg = td.get("diagnostics")
        if not isinstance(dg, Mapping):
            continue
        tasks_with_diag += 1
        if dg.get("passed") is True:
            tasks_passed += 1
        vr = dg.get("violation_rate")
        if isinstance(vr, (int, float)) and not isinstance(vr, bool) and math.isfinite(float(vr)):
            rates.append(float(vr))
    if tasks_with_diag == 0:
        return None
    return {
        "tasks_evaluated": tasks_with_diag,
        "tasks_passed": tasks_passed,
        "mean_violation_rate": round(float(np.mean(rates)), 6) if rates else None,
        "max_violation_rate": round(float(np.max(rates)), 6) if rates else None,
    }


def summarize_dataset_results(
    dataset: str,
    task_results: Mapping[str, Mapping[str, Any]],
    *,
    method: str,
    regime: str,
    hardware: str | Mapping[str, Any] | None = None,
    seed: int = 0,
    track: str | None = None,
    tasks_requested: Sequence[str] | None = None,
    max_origins: int | None = None,
    seeds: Sequence[int] | None = None,
    seed_scores: Mapping[str, Mapping[str, float | None]] | None = None,
    seed_task_scores: Mapping[str, Mapping[str, float | None]] | None = None,
    score_std: Mapping[str, float | None] | None = None,
    protocol: str | None = None,
    probe_sample_size: int | None = None,
    judge_wall_limit_seconds: float = DEFAULT_JUDGE_WALL_LIMIT_SECONDS,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized dataset-level result JSON payload from per-task result dicts."""
    info = dataset_info(dataset)
    assert_valid_track(track)
    eff_protocol = assert_dataset_protocol_compatible(
        dataset, protocol if protocol is not None else str(info.get("protocol") or "v1")
    )
    hw = detect_hardware(hardware)
    full_train_refs = tuple(info["train"])
    full_holdout_refs = tuple(info["holdout"])
    full_all_refs = full_train_refs + full_holdout_refs

    req_refs = tuple(tasks_requested) if tasks_requested is not None else full_all_refs
    is_subset = set(req_refs) != set(full_all_refs)
    train_refs = tuple(r for r in req_refs if r in full_train_refs)
    holdout_refs = tuple(r for r in req_refs if r in full_holdout_refs)

    train_items = [task_results[r] for r in train_refs if r in task_results]
    holdout_items = [task_results[r] for r in holdout_refs if r in task_results]
    all_items = [task_results[r] for r in req_refs if r in task_results]

    train_complete = bool(train_refs) and len(train_items) == len(train_refs) and all(
        t.get("status") == "ok" for t in train_items
    )
    holdout_complete = bool(holdout_refs) and len(holdout_items) == len(holdout_refs) and all(
        t.get("status") == "ok" for t in holdout_items
    )
    all_complete = len(all_items) == len(req_refs) and len(req_refs) > 0 and all(
        t.get("status") == "ok" for t in all_items
    )

    train_mean = _mean_or_none([t.get("score") for t in train_items]) if train_complete else None
    holdout_mean = _mean_or_none([t.get("score") for t in holdout_items]) if holdout_complete else None
    all_mean = _mean_or_none([t.get("score") for t in all_items]) if all_complete else None

    coverages = [float(t["coverage"]) for t in all_items if isinstance(t.get("coverage"), (int, float))]
    coverage_min = min(coverages) if coverages else 0.0
    coverage_mean = float(np.mean(coverages)) if coverages else 0.0
    wall_seconds = round(sum(float(t.get("wall_seconds") or 0.0) for t in all_items), 4)
    fit_seconds = round(sum(float(t.get("fit_seconds") or 0.0) for t in all_items), 4)

    errors = [
        f"{r}: {task_results[r].get('error')}"
        for r in req_refs
        if r in task_results and task_results[r].get("error")
    ]
    if all_complete and coverage_min >= 1.0 - 1e-12:
        status = "ok"
    elif any(t.get("status") == "ok" for t in all_items):
        status = "partial"
    else:
        status = "error"

    resolved_track = track if track is not None else default_track_for(method, regime, extra_meta)
    merged_extra = _aggregate_task_extras(extra_meta, all_items)
    if is_subset:
        merged_extra["is_subset"] = True
        merged_extra["requested_tasks"] = list(req_refs)
    if max_origins is not None and int(max_origins) > 0:
        merged_extra["max_origins"] = int(max_origins)
        merged_extra["smoke_truncated"] = True

    n_seeds_eff = max(1, len(seeds)) if seeds else 1
    per_task_max_seed_walls: list[float] = []
    task_probe_sizes: list[int] = []
    uses_non_judge_hook = False
    non_judge_hooks_union: set[str] = set()
    for t_item in all_items:
        t_ex = t_item.get("extra") if isinstance(t_item.get("extra"), Mapping) else {}
        t_msw = t_ex.get("max_seed_wall_seconds")
        if isinstance(t_msw, (int, float)) and not isinstance(t_msw, bool) and math.isfinite(float(t_msw)):
            per_task_max_seed_walls.append(float(t_msw))
        elif isinstance(t_ex.get("seed_wall_seconds"), Mapping) and t_ex["seed_wall_seconds"]:
            sw_vals = [
                float(v)
                for v in t_ex["seed_wall_seconds"].values()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if sw_vals:
                per_task_max_seed_walls.append(max(sw_vals))
        else:
            raw_w = float(t_item.get("wall_seconds") or 0.0)
            per_task_max_seed_walls.append(raw_w / float(n_seeds_eff))
        t_ps = t_ex.get("probe_sample_size")
        if isinstance(t_ps, (int, float)) and not isinstance(t_ps, bool) and int(t_ps) > 0:
            task_probe_sizes.append(int(t_ps))
        if bool(t_ex.get("uses_non_judge_online_probe_hook")):
            uses_non_judge_hook = True
        for hk in t_ex.get("non_judge_online_probe_hooks") or ():
            if hk:
                non_judge_hooks_union.add(str(hk))

    eff_probe_sample_size: int | None = (
        int(probe_sample_size)
        if probe_sample_size is not None
        else (task_probe_sizes[0] if task_probe_sizes else None)
    )
    eff_judge_limit = float(judge_wall_limit_seconds)
    max_seed_wall_seconds = round(max(per_task_max_seed_walls), 4) if per_task_max_seed_walls else 0.0
    within_judge_wall_limit = bool(max_seed_wall_seconds <= eff_judge_limit)

    if eff_probe_sample_size is not None:
        merged_extra["probe_sample_size"] = eff_probe_sample_size
    merged_extra["judge_wall_limit_seconds"] = eff_judge_limit
    merged_extra["max_seed_wall_seconds"] = max_seed_wall_seconds
    merged_extra["within_judge_wall_limit"] = within_judge_wall_limit
    merged_extra["uses_non_judge_online_probe_hook"] = uses_non_judge_hook
    if non_judge_hooks_union:
        merged_extra["non_judge_online_probe_hooks"] = sorted(non_judge_hooks_union)

    schema_ver = RESULT_SCHEMA_VERSION_V3 if is_v2_protocol(eff_protocol) else RESULT_SCHEMA_VERSION
    payload: dict[str, Any] = {
        "schema": schema_ver,
        "protocol": eff_protocol,
        "dataset": dataset,
        "domain": info["domain"],
        "suite": info["suite"],
        **({"isolation_status": info["isolation_status"]} if info.get("isolation_status") else {}),
        "stage": ALLOWED_STAGE,
        "method": method,
        "regime": regime,
        "track": resolved_track,
        "status": status,
        "error": "; ".join(errors) if errors else None,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "seeds": [int(s) for s in seeds] if seeds else [int(seed)],
        "hardware": hw,
        "hardware_label": hw.get("label", "unknown"),
        **({"probe_sample_size": eff_probe_sample_size} if eff_probe_sample_size is not None else {}),
        "judge_wall_limit_seconds": eff_judge_limit,
        "max_seed_wall_seconds": max_seed_wall_seconds,
        "within_judge_wall_limit": within_judge_wall_limit,
        "uses_non_judge_online_probe_hook": uses_non_judge_hook,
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
        "tasks": {r: dict(task_results[r]) for r in req_refs if r in task_results},
        "extra": merged_extra,
    }
    if is_v2_protocol(eff_protocol):
        payload["strata_means"] = {
            "train": _aggregate_strata_means(train_items),
            "holdout": _aggregate_strata_means(holdout_items),
            "all": _aggregate_strata_means(all_items),
        }
        payload["probe_summary"] = {
            "train": _aggregate_probe_summary(train_items),
            "holdout": _aggregate_probe_summary(holdout_items),
            "all": _aggregate_probe_summary(all_items),
        }
        payload["diagnostic_summary"] = {
            "train": _aggregate_diagnostic_summary(train_items),
            "holdout": _aggregate_diagnostic_summary(holdout_items),
            "all": _aggregate_diagnostic_summary(all_items),
        }
        payload["gate_feasibility"] = {
            "train": evaluate_gate_feasibility(
                payload["probe_summary"]["train"], payload["diagnostic_summary"]["train"]
            ),
            "holdout": evaluate_gate_feasibility(
                payload["probe_summary"]["holdout"], payload["diagnostic_summary"]["holdout"]
            ),
            "all": evaluate_gate_feasibility(
                payload["probe_summary"]["all"], payload["diagnostic_summary"]["all"]
            ),
        }
    if seed_scores is not None:
        payload["seed_scores"] = dict(seed_scores)
    if seed_task_scores is not None:
        payload["seed_task_scores"] = {str(sk): dict(sv) for sk, sv in seed_task_scores.items()}
    if score_std is not None:
        payload["score_std"] = dict(score_std)
    return _sanitize_json(payload)


def record_skipped_method(
    dataset: str,
    *,
    method: str,
    regime: str,
    reason: str,
    hardware: str | Mapping[str, Any] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    track: str | None = None,
    protocol: str | None = None,
    probe_sample_size: int | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a transparent ``status='skipped'`` record (e.g. gated HF weights or missing optional pkg)."""
    info = dataset_info(dataset)
    eff_protocol = assert_dataset_protocol_compatible(
        dataset, protocol if protocol is not None else str(info.get("protocol") or "v1")
    )
    assert_valid_regime(regime)
    assert_valid_track(track)
    hw = detect_hardware(hardware)
    resolved_track = track if track is not None else default_track_for(method, regime, extra_meta)
    skip_extra = copy.deepcopy(dict(extra_meta or {}))
    if probe_sample_size is not None:
        skip_extra["probe_sample_size"] = int(probe_sample_size)
    skip_extra["judge_wall_limit_seconds"] = float(DEFAULT_JUDGE_WALL_LIMIT_SECONDS)
    skip_extra["max_seed_wall_seconds"] = 0.0
    skip_extra["within_judge_wall_limit"] = True
    skip_extra["uses_non_judge_online_probe_hook"] = False
    payload = _sanitize_json(
        {
            "schema": RESULT_SCHEMA_VERSION_V3 if is_v2_protocol(eff_protocol) else RESULT_SCHEMA_VERSION,
            "protocol": eff_protocol,
            "dataset": dataset,
            "domain": info["domain"],
            "suite": info["suite"],
            **({"isolation_status": info["isolation_status"]} if info.get("isolation_status") else {}),
            "stage": ALLOWED_STAGE,
            "method": method,
            "regime": regime,
            "track": resolved_track,
            "status": "skipped",
            "error": str(reason),
            "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": None,
            "seeds": [],
            "hardware": hw,
            "hardware_label": hw.get("label", "unknown"),
            **({"probe_sample_size": int(probe_sample_size)} if probe_sample_size is not None else {}),
            "judge_wall_limit_seconds": float(DEFAULT_JUDGE_WALL_LIMIT_SECONDS),
            "max_seed_wall_seconds": 0.0,
            "within_judge_wall_limit": True,
            "uses_non_judge_online_probe_hook": False,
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
            "extra": skip_extra,
        }
    )
    save_result_json(result_path(dataset, method, results_dir), payload)
    return payload


def _load_valid_task_checkpoint(
    ckpt_path: Path,
    *,
    task_ref: str,
    regime: str,
    seed: int,
    max_origins: int | None,
    require_v2_audits: bool = False,
    probe_sample_size: int | None = None,
) -> dict[str, Any] | None:
    if not ckpt_path.is_file():
        return None
    try:
        data = load_result_json(ckpt_path)
    except Exception:
        return None
    if (
        data.get("status") != "ok"
        or data.get("stage") != ALLOWED_STAGE
        or data.get("task") != task_ref
        or data.get("regime") != regime
    ):
        return None
    cov = data.get("coverage")
    if not isinstance(cov, (int, float)) or float(cov) < 1.0 - 1e-12:
        return None
    if require_v2_audits and data.get("probes") is None and data.get("strata") is None:
        return None
    extra = data.get("extra") or {}
    if extra.get("seed") is not None and int(extra["seed"]) != int(seed):
        return None
    ckpt_mo = extra.get("max_origins")
    if (max_origins is None) != (ckpt_mo is None):
        return None
    if max_origins is not None and int(ckpt_mo) != int(max_origins):
        return None
    if require_v2_audits and probe_sample_size is not None:
        ckpt_ps = extra.get("probe_sample_size")
        if ckpt_ps is not None and int(ckpt_ps) != int(probe_sample_size):
            return None
    return data


def _merge_multiseed_task_results(per_seed: Mapping[int, dict[str, Any]]) -> dict[str, Any]:
    """Combine per-seed ``TaskResult`` dicts for one task into a single averaged task dict."""
    seed_list = sorted(per_seed)
    items = [per_seed[s] for s in seed_list]
    base = copy.deepcopy(items[0])
    ok_all = all(it.get("status") == "ok" for it in items)
    scores = [
        float(it["score"])
        for it in items
        if isinstance(it.get("score"), (int, float)) and math.isfinite(it["score"])
    ]
    coverages = [float(it.get("coverage") or 0.0) for it in items]
    base["status"] = "ok" if (ok_all and len(scores) == len(items) and min(coverages) >= 1.0 - 1e-12) else (
        "partial" if any(it.get("status") == "ok" for it in items) else "error"
    )
    errs = [f"seed={s}: {per_seed[s].get('error')}" for s in seed_list if per_seed[s].get("error")]
    base["error"] = "; ".join(errs) if errs else None
    base["score"] = float(np.mean(scores)) if len(scores) == len(items) and scores else None
    base["coverage"] = min(coverages) if coverages else 0.0
    base["clipped"] = int(sum(int(it.get("clipped") or 0) for it in items))
    base["fit_seconds"] = round(sum(float(it.get("fit_seconds") or 0.0) for it in items), 4)
    base["wall_seconds"] = round(sum(float(it.get("wall_seconds") or 0.0) for it in items), 4)
    base["horizons"] = _aggregate_keyed_means(items, "horizons")
    base["targets"] = _aggregate_keyed_means(items, "targets")

    # Average nested rmse & baseline_rmse across all seeds (not seed-0 only)
    for nested_field in ("rmse", "baseline_rmse"):
        merged_nested: dict[str, dict[str, float | None]] = {}
        all_targets = sorted({str(t) for it in items for t in (it.get(nested_field) or {})})
        for t in all_targets:
            all_h = sorted(
                {str(h) for it in items for h in ((it.get(nested_field) or {}).get(t) or {})},
                key=lambda x: (int(x) if x.isdigit() else 999999, x),
            )
            merged_nested[t] = {}
            for h in all_h:
                vals = [
                    float(v)
                    for it in items
                    for v in [((it.get(nested_field) or {}).get(t) or {}).get(h)]
                    if isinstance(v, (int, float)) and math.isfinite(float(v))
                ]
                merged_nested[t][h] = float(np.mean(vals)) if len(vals) == len(items) and vals else None
        base[nested_field] = merged_nested

    # Average per-cell metrics across all seeds (matched by (target, horizon))
    seed_cell_maps = [
        {(str(c.get("target")), int(c.get("horizon", 0))): c for c in (it.get("cells") or []) if isinstance(c, Mapping)}
        for it in items
    ]
    merged_cells: list[dict[str, Any]] = []
    for cell_template in (base.get("cells") or []):
        if not isinstance(cell_template, Mapping):
            continue
        ckey = (str(cell_template.get("target")), int(cell_template.get("horizon", 0)))
        matched = [cm[ckey] for cm in seed_cell_maps if ckey in cm]
        mcell = copy.deepcopy(dict(cell_template))
        for num_k in ("rmse", "baseline_rmse", "skill", "objective", "coverage"):
            vals = [
                float(c[num_k])
                for c in matched
                if isinstance(c.get(num_k), (int, float))
                and not isinstance(c.get(num_k), bool)
                and math.isfinite(float(c[num_k]))
            ]
            if vals:
                mcell[num_k] = float(np.mean(vals)) if len(vals) == len(items) else None
        merged_cells.append(mcell)
    base["cells"] = merged_cells

    # Merge v2 strata, probes, and diagnostics cleanly across seeds
    if isinstance(base.get("strata"), Mapping) and base["strata"].get("has_strata"):
        merged_strata = copy.deepcopy(dict(base["strata"]))
        st_map = merged_strata.get("strata") or {}
        for s_name, s_blk in st_map.items():
            if not isinstance(s_blk, Mapping):
                continue
            for num_k in ("score", "mean_rmse", "mean_skill"):
                vals = [
                    float(v)
                    for it in items
                    for v in [(((it.get("strata") or {}).get("strata") or {}).get(s_name) or {}).get(num_k)]
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                ]
                if vals:
                    s_blk[num_k] = float(np.mean(vals))
        base["strata"] = merged_strata

    if isinstance(base.get("probes"), Mapping):
        pr_items = [it["probes"] for it in items if isinstance(it.get("probes"), Mapping)]
        if pr_items:
            merged_pr = copy.deepcopy(dict(pr_items[0]))
            if isinstance(merged_pr.get("summary"), dict):
                rates: list[float] = []
                for p in pr_items:
                    sm_p = p.get("summary") if isinstance(p.get("summary"), Mapping) else {}
                    rv = _finite_rate_value(sm_p.get("probe_pass_rate"))
                    if rv is None:
                        ev_p = int(sm_p.get("evaluated") or 0)
                        if ev_p > 0:
                            rv = float(int(sm_p.get("passed_count") or 0)) / float(ev_p)
                    if rv is not None:
                        rates.append(rv)
                if rates:
                    mean_r = round(float(np.mean(rates)), 4)
                    merged_pr["summary"]["probe_pass_rate"] = mean_r
                    merged_pr["summary"]["probe_passed"] = all(
                        bool((p.get("summary") or {}).get("probe_passed")) for p in pr_items
                    )
                    ev0 = int(merged_pr["summary"].get("evaluated") or 0)
                    if ev0 > 0:
                        pa_avg = int(round(mean_r * ev0))
                        merged_pr["summary"]["passed_count"] = pa_avg
                        merged_pr["summary"]["failed_count"] = max(0, ev0 - pa_avg)

                ac_rates: list[float] = []
                ac_totals: list[int] = []
                for p in pr_items:
                    sm_p = p.get("summary") if isinstance(p.get("summary"), Mapping) else {}
                    c_ac = _extract_active_control_counts(p)
                    if c_ac is not None:
                        ac_totals.append(c_ac[1])
                    r_ac = _finite_rate_value(sm_p.get("active_control_pass_rate"))
                    if r_ac is None and c_ac is not None and c_ac[1] > 0:
                        r_ac = float(c_ac[0]) / float(c_ac[1])
                    if r_ac is not None:
                        ac_rates.append(r_ac)
                if ac_rates:
                    mean_ac = round(float(np.mean(ac_rates)), 4)
                    merged_pr["summary"]["active_control_pass_rate"] = mean_ac
                    if ac_totals:
                        ac_tot0 = int(max(ac_totals))
                        merged_pr["summary"]["active_control_total"] = ac_tot0
                        merged_pr["summary"]["active_control_passed"] = int(round(mean_ac * ac_tot0))
            base["probes"] = merged_pr

    if isinstance(base.get("diagnostics"), Mapping):
        dg_items = [it["diagnostics"] for it in items if isinstance(it.get("diagnostics"), Mapping)]
        if dg_items:
            merged_dg = copy.deepcopy(dict(dg_items[0]))
            vrs = [
                float(d["violation_rate"])
                for d in dg_items
                if isinstance(d.get("violation_rate"), (int, float)) and math.isfinite(float(d["violation_rate"]))
            ]
            if vrs:
                merged_dg["violation_rate"] = round(float(np.mean(vrs)), 6)
                merged_dg["passed"] = all(bool(d.get("passed")) for d in dg_items)
            base["diagnostics"] = merged_dg

    extra = copy.deepcopy(base.get("extra") or {})
    extra["seeds"] = seed_list
    extra["seed_scores"] = {str(s): per_seed[s].get("score") for s in seed_list}
    extra["score_std"] = float(np.std(scores, ddof=1)) if len(scores) >= 2 else 0.0
    seed_walls = {str(s): round(float(per_seed[s].get("wall_seconds") or 0.0), 4) for s in seed_list}
    max_seed_w = max((float(per_seed[s].get("wall_seconds") or 0.0) for s in seed_list), default=0.0)
    extra["seed_wall_seconds"] = seed_walls
    extra["judge_wall_limit_seconds"] = float(DEFAULT_JUDGE_WALL_LIMIT_SECONDS)
    extra["max_seed_wall_seconds"] = round(max_seed_w, 4)
    extra["within_judge_wall_limit"] = bool(max_seed_w <= DEFAULT_JUDGE_WALL_LIMIT_SECONDS)
    hook_used = any(
        bool((per_seed[s].get("extra") or {}).get("uses_non_judge_online_probe_hook")) for s in seed_list
    )
    extra["uses_non_judge_online_probe_hook"] = hook_used
    hooks_union = sorted(
        {
            str(hk)
            for s in seed_list
            for hk in ((per_seed[s].get("extra") or {}).get("non_judge_online_probe_hooks") or ())
            if hk
        }
    )
    if hooks_union:
        extra["non_judge_online_probe_hooks"] = hooks_union
    base["extra"] = extra
    return base


def _resolve_requested_tasks(dataset: str, tasks: Sequence[str] | None) -> tuple[str, ...]:
    all_refs = dataset_tasks(dataset, split="all")
    if tasks is None:
        return all_refs
    ep_to_ref = {task_episode(r): r for r in all_refs}
    resolved: list[str] = []
    for tok in tasks:
        if tok in all_refs:
            ref = tok
        elif tok in ep_to_ref:
            ref = ep_to_ref[tok]
        else:
            raise KeyError(
                f"Unknown task/episode {tok!r} for dataset {dataset!r}; "
                f"valid episodes: {sorted(ep_to_ref)} or refs: {list(all_refs)}"
            )
        if ref not in resolved:
            resolved.append(ref)
    if not resolved:
        raise ValueError(f"Empty tasks list for dataset {dataset!r}")
    return tuple(resolved)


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
    tasks: Sequence[str] | None = None,
    max_origins: int | None = None,
    checkpoint_tasks: bool = True,
    track: str | None = None,
    seeds: Sequence[int] | None = None,
    protocol: str | None = None,
    run_v2_audits: bool | None = None,
    probe_sample_size: int = DEFAULT_PROBE_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Run ``method`` across train + holdout tasks (or a subset) of ``dataset`` and atomically save JSON.

    Supports atomic per-task checkpointing under ``<results_dir>/<dataset>/.tasks/<method>/``
    for Colab disconnect recovery, optional ``max_origins`` smoke truncation, Four-Track
    tagging via ``track``, and multi-seed averaging via ``seeds``.
    """
    assert_allowed_stage(stage)
    if isinstance(make_predictor, str):
        if make_predictor not in BUILTIN_REGIMES:
            raise ValueError(f"Unknown builtin {make_predictor!r}; expected one of {BUILTIN_METHODS}")
        regime = BUILTIN_REGIMES[make_predictor]
    assert_valid_regime(regime)
    assert_valid_track(track)
    ds_info = dataset_info(dataset)
    eff_protocol = assert_dataset_protocol_compatible(
        dataset, protocol if protocol is not None else str(ds_info.get("protocol") or "v1")
    )
    eff_v2_audits = is_v2_protocol(eff_protocol) if run_v2_audits is None else bool(run_v2_audits)

    req_refs = _resolve_requested_tasks(dataset, tasks)
    seed_list = [int(s) for s in seeds] if (seeds is not None and len(seeds) > 0) else [int(seed)]
    primary_seed = seed_list[0]
    multi_seed = len(seed_list) > 1
    out_file = result_path(dataset, method, results_dir)

    if out_file.is_file() and not force:
        try:
            existing = load_result_json(out_file)
            ex_extra = existing.get("extra") or {}
            ex_mo = ex_extra.get("max_origins")
            mo_match = (max_origins is None and ex_mo is None) or (
                max_origins is not None and ex_mo is not None and int(ex_mo) == int(max_origins)
            )
            ex_seeds = existing.get("seeds") or ([existing.get("seed")] if existing.get("seed") is not None else [])
            is_builtin = isinstance(make_predictor, str)
            seeds_match = (is_builtin and existing.get("seed") is None) or ([int(s) for s in ex_seeds] == seed_list)
            expected_schema = RESULT_SCHEMA_VERSION_V3 if is_v2_protocol(eff_protocol) else RESULT_SCHEMA_VERSION
            schema_match = (existing.get("schema") == expected_schema) or (eff_protocol == "v1")
            proto_match = (eff_protocol == "v1") or (existing.get("protocol") == eff_protocol)
            ex_ps = (
                existing.get("probe_sample_size")
                if existing.get("probe_sample_size") is not None
                else ex_extra.get("probe_sample_size")
            )
            ps_match = (not eff_v2_audits) or (ex_ps is None) or (int(ex_ps) == int(probe_sample_size))
            if (
                existing.get("status") == "ok"
                and existing.get("stage") == ALLOWED_STAGE
                and existing.get("regime") == regime
                and schema_match
                and proto_match
                and mo_match
                and seeds_match
                and ps_match
                and set(req_refs) == set((existing.get("tasks") or {}).keys())
                and all((existing["tasks"][r].get("status") == "ok") for r in req_refs)
            ):
                return existing
        except Exception:
            pass  # Corrupt/incomplete file -> recompute cleanly

    hw = detect_hardware(hardware)
    base_extra = copy.deepcopy(dict(extra_meta or {}))
    per_seed_task_results: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in seed_list}

    for cur_seed in seed_list:
        for task_ref in req_refs:
            ep = task_episode(task_ref)
            ckpt_file = task_checkpoint_path(
                dataset,
                method,
                ep,
                results_dir,
                seed=cur_seed if (multi_seed or cur_seed != 0) else None,
            )
            if checkpoint_tasks and not force:
                cached = _load_valid_task_checkpoint(
                    ckpt_file,
                    task_ref=task_ref,
                    regime=regime,
                    seed=cur_seed,
                    max_origins=max_origins,
                    require_v2_audits=eff_v2_audits,
                    probe_sample_size=probe_sample_size,
                )
                if cached is not None:
                    per_seed_task_results[cur_seed][task_ref] = cached
                    continue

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
                    seed=cur_seed,
                    max_origins=max_origins,
                    run_v2_audits=eff_v2_audits,
                    probe_sample_size=probe_sample_size,
                    extra_meta=base_extra,
                )
                task_dict = res.to_dict()
            except Exception as exc:
                if not catch_errors:
                    raise
                tb = traceback.format_exc(limit=8)
                task_dict = TaskResult(
                    task=task_ref,
                    dataset=dataset,
                    episode=ep,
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
                    extra={"traceback": tb[-2000:], "seed": cur_seed},
                ).to_dict()

            per_seed_task_results[cur_seed][task_ref] = task_dict
            if checkpoint_tasks:
                save_result_json(ckpt_file, task_dict)

    if not multi_seed:
        task_results = per_seed_task_results[primary_seed]
        seed_scores_map = None
        seed_task_scores_map = None
        score_std_map = None
    else:
        task_results = {
            r: _merge_multiseed_task_results({s: per_seed_task_results[s][r] for s in seed_list})
            for r in req_refs
        }
        seed_scores_map = {}
        seed_task_scores_map = {
            str(s): {r: per_seed_task_results[s][r].get("score") for r in req_refs}
            for s in seed_list
        }
        for s in seed_list:
            sub_summary = summarize_dataset_results(
                dataset,
                per_seed_task_results[s],
                method=method,
                regime=regime,
                hardware=hw,
                seed=s,
                track=track,
                tasks_requested=req_refs,
                max_origins=max_origins,
                protocol=eff_protocol,
                probe_sample_size=probe_sample_size,
                extra_meta=base_extra,
            )
            seed_scores_map[str(s)] = {
                "train_mean": sub_summary.get("train_mean"),
                "holdout_mean": sub_summary.get("holdout_mean"),
                "all_mean": sub_summary.get("all_mean"),
            }
        score_std_map = {}
        for split_key in ("train_mean", "holdout_mean", "all_mean"):
            vals = [
                float(seed_scores_map[str(s)][split_key])
                for s in seed_list
                if isinstance(seed_scores_map[str(s)].get(split_key), (int, float))
                and math.isfinite(float(seed_scores_map[str(s)][split_key]))
            ]
            score_std_map[split_key] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else None

    payload = summarize_dataset_results(
        dataset,
        task_results,
        method=method,
        regime=regime,
        hardware=hw,
        seed=primary_seed,
        track=track,
        tasks_requested=req_refs,
        max_origins=max_origins,
        seeds=seed_list,
        seed_scores=seed_scores_map,
        seed_task_scores=seed_task_scores_map,
        score_std=score_std_map,
        protocol=eff_protocol,
        probe_sample_size=probe_sample_size,
        extra_meta=base_extra,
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
        wilcoxon_p = (
            float(wilcoxon(nz, alternative="two-sided", method="exact").pvalue) if nz.size >= 1 else 1.0
        )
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
    "ALLOWED_STAGE",
    "ALL_DATASETS",
    "ALL_DATASETS_V2",
    "ALL_DATASETS_V2_DISJOINT",
    "ALL_DATASET_TASKS",
    "BUILTIN_METHODS",
    "BUILTIN_REGIMES",
    "DATASET_TASKS",
    "DATASET_TASKS_V2",
    "DATASET_TASKS_V2_DISJOINT",
    "DEFAULT_JUDGE_WALL_LIMIT_SECONDS",
    "DEFAULT_MAX_DIAGNOSTIC_VIOLATION_RATE",
    "DEFAULT_MIN_ACTIVE_CONTROL_PASS_RATE",
    "DEFAULT_MIN_PROBE_PASS_RATE",
    "DEFAULT_PROBE_SAMPLE_SIZE",
    "DEFAULT_RESULTS_DIR",
    "DEFAULT_RESULTS_DIR_V2",
    "DEFAULT_RESULTS_DIR_V2_DISJOINT",
    "FORBIDDEN_STAGES",
    "GREENHOUSE_DATASETS",
    "GREENHOUSE_DATASETS_V2",
    "LEGACY_V2_MICROCOSM_WARNING",
    "MICROCOSM_DATASETS",
    "MICROCOSM_DATASETS_V2",
    "MICROCOSM_DATASETS_V2_DISJOINT",
    "RESULT_SCHEMA_VERSION",
    "RESULT_SCHEMA_VERSION_V3",
    "SUITES",
    "SUITES_V2",
    "SUITES_V2_DISJOINT",
    "TRACK_BUILTIN",
    "TRACK_EVO",
    "TRACK_FOUNDATION",
    "TRACK_R2_SCRATCH",
    "TRACK_R3_ONLINE",
    "VALID_PROTOCOLS",
    "VALID_REGIMES",
    "VALID_TRACKS",
    "CausalBatch",
    "CausalWindowView",
    "TaskResult",
    "assert_allowed_stage",
    "assert_dataset_protocol_compatible",
    "assert_valid_protocol",
    "assert_valid_regime",
    "assert_valid_track",
    "clear_accelerator_cache",
    "cuda_compute_capability",
    "dataset_info",
    "dataset_of_task",
    "dataset_tasks",
    "datasets_for_protocol",
    "default_results_dir",
    "default_track_for",
    "detect_hardware",
    "evaluate_builtin",
    "evaluate_dataset",
    "evaluate_gate_feasibility",
    "evaluate_method",
    "get_reference_scores",
    "index_to_unix_steps",
    "is_oom_error",
    "is_v2_dataset",
    "is_v2_protocol",
    "load_result_json",
    "open_bench",
    "paired_task_comparison",
    "perturb_sequence_shape",
    "perturb_tsfm_item",
    "recommended_batch_size",
    "record_skipped_method",
    "resolve_data_root",
    "result_path",
    "run_batched_with_oom_backoff",
    "safe_method_filename",
    "save_result_json",
    "schema_version_for",
    "select_autocast_dtype",
    "select_safe_exog_columns",
    "set_global_seed",
    "split_of_task",
    "steps_to_unix_steps",
    "suite_info",
    "suites_for_protocol",
    "summarize_dataset_results",
    "task_checkpoint_path",
    "task_episode",
    "verify_batch_independence",
]
