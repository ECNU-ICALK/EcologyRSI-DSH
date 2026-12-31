"""Aggregate external baseline JSONs and render BENCHMARK_SUMMARY.md.

Reads all standardized result JSONs under ``benchmarks/external_baselines/results/``
(or any smoke/custom results directory), classifies every method into the
**Four-Track Evaluation Taxonomy**:

- **Track I (`track1_foundation`)**: Pretrained zero-shot / ICL foundation models
  (Chronos-2/3, TimesFM-2.5, TiRex-2, TabICLv2, TabPFN-2.5).
- **Track II (`track2_r2_scratch`)**: Single-task ``R2_static`` from-scratch models
  (linear, statistical, GBDTs, trees, deep RevIN TS, tabular DL, SciML/ODE/EDM).
- **Track III (`track3_r3_online`)**: Causal streaming ``R3_online`` competitors
  (EWMA diurnal, online Ridge/ExtraTrees/CatBoost/TabICLv2, online bias-calibrated TSFM).
- **Track IV (`track4_evo`)**: Cross-task self-evolved harnesses (EcoGym V4/V8/V9/Local).
- **Built-in (`builtin`)**: Reference baselines (`naive`, `recipe_seed_eq`,
  `expert_equal_history`).

Key guarantees:
- Strictly separates **Train** and **Holdout** comparisons (explicitly marking missing
  holdout milestones as ``N/A (train-only)`` instead of mixing them into overall rankings).
- Enforces **regime consistency** across paired datasets within a suite.
- Supports **multi-seed ``mean ± std``** reporting when ``seed_scores`` / ``score_std`` exist.
- Handles **partial / smoke** directories cleanly without crashing and flags synthetic smoke data.

Usage:
    PYTHONPATH=src:. python -m benchmarks.external_baselines.aggregate \\
        --results-dir benchmarks/external_baselines/results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _cand in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

if __package__ in (None, ""):
    from benchmarks.external_baselines import core as _core  # type: ignore[no-redef]
    from benchmarks.external_baselines.core import (
        ALL_DATASETS,
        ALL_DATASETS_V2,
        ALL_DATASET_TASKS,
        ALLOWED_STAGE,
        DATASET_TASKS,
        DEFAULT_RESULTS_DIR,
        GREENHOUSE_DATASETS,
        LEGACY_V2_MICROCOSM_WARNING,
        MICROCOSM_DATASETS,
        MICROCOSM_DATASETS_V2,
        MICROCOSM_DATASETS_V2_DISJOINT,
        RESULT_SCHEMA_VERSION_V3,
        _aggregate_probe_summary,
        dataset_tasks,
        datasets_for_protocol,
        default_results_dir,
        evaluate_gate_feasibility,
        is_v2_protocol,
        load_result_json,
        paired_task_comparison,
        save_result_json,
        suites_for_protocol,
    )
else:
    from . import core as _core
    from .core import (
        ALL_DATASETS,
        ALL_DATASETS_V2,
        ALL_DATASET_TASKS,
        ALLOWED_STAGE,
        DATASET_TASKS,
        DEFAULT_RESULTS_DIR,
        GREENHOUSE_DATASETS,
        LEGACY_V2_MICROCOSM_WARNING,
        MICROCOSM_DATASETS,
        MICROCOSM_DATASETS_V2,
        MICROCOSM_DATASETS_V2_DISJOINT,
        RESULT_SCHEMA_VERSION_V3,
        _aggregate_probe_summary,
        dataset_tasks,
        datasets_for_protocol,
        default_results_dir,
        evaluate_gate_feasibility,
        is_v2_protocol,
        load_result_json,
        paired_task_comparison,
        save_result_json,
        suites_for_protocol,
    )

from ecogym.domains import load_domains as _load_ecogym_domains  # noqa: E402
from ecogym.evaluation.gates import (  # noqa: E402
    AUTO_MIN_GROUP_PROBE_FLOOR,
    GatePolicy,
    evaluate_candidate_gates,
)
from ecogym.task.suite import suite_spec as _ecogym_suite_spec  # noqa: E402

TRACK_BUILTIN: str = getattr(_core, "TRACK_BUILTIN", "builtin")
TRACK_FOUNDATION: str = getattr(_core, "TRACK_FOUNDATION", "track1_foundation")
TRACK_R2_SCRATCH: str = getattr(_core, "TRACK_R2_SCRATCH", "track2_r2_scratch")
TRACK_R3_ONLINE: str = getattr(_core, "TRACK_R3_ONLINE", "track3_r3_online")
TRACK_EVO: str = getattr(_core, "TRACK_EVO", "track4_evo")

JUDGE_WALL_LIMIT_SECONDS: float = 1800.0
TRACK_LABEL_CAUSAL_FM: str = "Track I (Foundation Model — Causal Action-Masked)"

_CAUSAL_FM_METHODS = frozenset(
    {
        "Chronos3_Small_WeatherOnly",
        "Chronos3_Small_ActionMasked",
        "Chronos2_ActionMasked",
    }
)
_ECOGYM_DOMAINS_LOADED: bool = False
_GATE_POLICY_CACHE: dict[str, GatePolicy] = {}

TRACK_LABELS: dict[str, str] = {
    TRACK_FOUNDATION: "Track I · Foundation (Zero-Shot/ICL)",
    TRACK_R2_SCRATCH: "Track II · R2 From-Scratch",
    TRACK_R3_ONLINE: "Track III · R3 Online Causal",
    TRACK_EVO: "Track IV · Cross-Task Evolved",
    TRACK_BUILTIN: "Built-in Reference",
}

TRACK_SHORT: dict[str, str] = {
    TRACK_FOUNDATION: "Track I (Foundation)",
    TRACK_R2_SCRATCH: "Track II (R2 Scratch)",
    TRACK_R3_ONLINE: "Track III (R3 Online)",
    TRACK_EVO: "Track IV (Evo)",
    TRACK_BUILTIN: "Built-in",
}

TRACK_ORDER: tuple[str, ...] = (
    TRACK_FOUNDATION,
    TRACK_R2_SCRATCH,
    TRACK_R3_ONLINE,
    TRACK_EVO,
    TRACK_BUILTIN,
)

DEFAULT_BACKUP_DIR = Path.home() / ".ecogym" / "colab-backups"

# Verified fallback per-task milestones from repo records (used when backup tarball is unavailable locally).
_FALLBACK_V4_G7A_TASKS: dict[str, float] = {
    "greenhouse.agc2018.cucumber.climate@1": 0.16156478124911275,
    "greenhouse.agc2018.cucumber.climate@1:DeepGreens": 0.22031137527116512,
    "greenhouse.agc2018.cucumber.climate@1:Croperators": 0.1702143475996742,
    "greenhouse.agc2018.cucumber.climate@1:iGrow": 0.155821377174366,
    "greenhouse.agc2019.tomato.climate@1": 0.23331680708889174,
    "greenhouse.agc2019.tomato.climate@1:Automatoes": 0.20741894700883123,
    "greenhouse.agc2019.tomato.climate@1:Digilog": 0.25262627310806235,
    "greenhouse.agc2019.tomato.climate@1:TheAutomators": 0.25205027085783566,
}

# Verified V8 microcosm per-task milestones from reports/colab-evolution-review-and-delivery-2026-12-11.md (§2.2).
_V8_MICROCOSM_GEN0_TASKS: dict[str, float] = {
    "microcosm.b1.community@1": 0.3808,
    "microcosm.b1.community@1:B1_T35_L0": 0.2480,
    "microcosm.b1.community@1:B1_T25_L9": 0.4372,
    "microcosm.b2.community@1": 0.3198,
    "microcosm.b2.community@1:B2_RD_N001": 0.2763,
    "microcosm.b2.community@1:B2_BU_N100": 0.2366,
    "microcosm.b2.community@1:B2_RB_N001": 0.4955,
    "microcosm.b2.community@1:B2_WT_L0_L3": 0.4707,
}
_V8_MICROCOSM_G2A_TASKS: dict[str, float] = {
    "microcosm.b1.community@1": 0.3975,
    "microcosm.b1.community@1:B1_T35_L0": 0.2611,
    "microcosm.b1.community@1:B1_T25_L9": 0.5232,
    "microcosm.b2.community@1": 0.3937,
    "microcosm.b2.community@1:B2_RD_N001": 0.3627,
    "microcosm.b2.community@1:B2_BU_N100": 0.2322,
    "microcosm.b2.community@1:B2_RB_N001": 0.4850,
    "microcosm.b2.community@1:B2_WT_L0_L3": 0.5712,
}
_V8_MICROCOSM_G3A_TASKS: dict[str, float] = {
    "microcosm.b1.community@1": 0.4172,
    "microcosm.b1.community@1:B1_T35_L0": 0.2699,
    "microcosm.b1.community@1:B1_T25_L9": 0.5333,
    "microcosm.b2.community@1": 0.4771,
    "microcosm.b2.community@1:B2_RD_N001": 0.3803,
    "microcosm.b2.community@1:B2_BU_N100": 0.2481,
    "microcosm.b2.community@1:B2_RB_N001": 0.5144,
    "microcosm.b2.community@1:B2_WT_L0_L3": 0.5647,
}

_BUILTIN_NAMES = frozenset(
    {
        "naive",
        "recipe_seed",
        "recipe_seed_eq",
        "past_only_expert",
        "past_only_expert_equal_history",
        "expert",
        "expert_equal_history",
    }
)
_FOUNDATION_PREFIXES = ("Chronos", "TimesFM", "TiRex", "TabICL", "TabPFN", "Moirai")


def detect_protocol(results_dir: str | Path, protocol: str = "auto") -> str:
    """Resolve ``'v1'``, ``'v2'``, or ``'v2_disjoint'`` from explicit flag or directory contents."""
    if protocol in ("v1", "v2", "v2_disjoint"):
        return protocol
    root = Path(results_dir)
    if any((root / ds).is_dir() and any((root / ds).glob("*.json")) for ds in MICROCOSM_DATASETS_V2_DISJOINT):
        return "v2_disjoint"
    if any((root / ds).is_dir() and any((root / ds).glob("*.json")) for ds in MICROCOSM_DATASETS_V2):
        return "v2"
    if any((root / ds).is_dir() and any((root / ds).glob("*.json")) for ds in ALL_DATASETS):
        return "v1"
    # Ambiguous (e.g. greenhouse-only v2 dir or custom layout): inspect JSON protocol headers once.
    if root.is_dir():
        saw_v2 = False
        for jf in sorted(root.glob("*/*.json")):
            if jf.name.startswith("_"):
                continue
            try:
                head = json.loads(jf.read_text(encoding="utf-8"))
                p_val = head.get("protocol")
                if p_val == "v2_disjoint":
                    return "v2_disjoint"
                if p_val == "v2" or head.get("schema") == RESULT_SCHEMA_VERSION_V3:
                    saw_v2 = True
            except Exception:
                continue
        if saw_v2:
            return "v2"
    if any((root / ds).is_dir() and any((root / ds).glob("*.json")) for ds in ALL_DATASETS_V2):
        return "v2"
    low_name = root.name.lower()
    if "disjoint" in low_name:
        return "v2_disjoint"
    if "v2" in low_name or "control" in low_name:
        return "v2"
    return "v1"


def is_causal_action_masked_fm(method: str, payload: Mapping[str, Any] | None = None) -> bool:
    """True for causal action-masked / weather-only foundation models (Track I, R2_static)."""
    if method in _CAUSAL_FM_METHODS:
        return True
    low = method.lower()
    if any(method.startswith(pref) for pref in _FOUNDATION_PREFIXES) and (
        "actionmasked" in low or "action_masked" in low or "weatheronly" in low or "weather_only" in low
    ):
        return True
    if payload:
        extra = payload.get("extra") or {}
        if extra.get("causal_action_masked") or extra.get("action_masked") or extra.get("mask_future_actions"):
            return True
    return False


def resolve_track_label(method: str, track: str, payload: Mapping[str, Any] | None = None) -> str:
    """Return human-readable track label, distinguishing causal action-masked FMs under Track I."""
    if track == TRACK_FOUNDATION and is_causal_action_masked_fm(method, payload):
        return TRACK_LABEL_CAUSAL_FM
    return TRACK_SHORT.get(track, track)


def infer_track(method: str, regime: str, payload: Mapping[str, Any] | None = None) -> str:
    """Resolve the canonical Four-Track ID from payload metadata or method/regime conventions."""
    if is_causal_action_masked_fm(method, payload):
        return TRACK_R3_ONLINE if regime == "R3_online" else TRACK_FOUNDATION
    if payload:
        explicit = payload.get("track") or (payload.get("extra") or {}).get("track")
        if isinstance(explicit, str) and explicit in TRACK_LABELS:
            return explicit
        family = str((payload.get("extra") or {}).get("family") or "").lower()
        if family in ("builtin",):
            return TRACK_BUILTIN
        if family in ("tsfm", "tabfm", "foundation", "causal_tsfm"):
            return TRACK_R3_ONLINE if regime == "R3_online" else TRACK_FOUNDATION

    if method in _BUILTIN_NAMES:
        return TRACK_BUILTIN
    if regime == "R3_online" or method.startswith("Online_") or method.endswith("_Online"):
        return TRACK_R3_ONLINE
    if any(method.startswith(pref) for pref in _FOUNDATION_PREFIXES):
        return TRACK_FOUNDATION
    return TRACK_R2_SCRATCH


def _extract_per_seed_task_map(payload: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Extract ``{seed_str: {task_ref: score}}`` from payload ``seed_task_scores`` or task extras."""
    extra = payload.get("extra") or {}
    sts = payload.get("seed_task_scores") or extra.get("seed_task_scores")
    out: dict[str, dict[str, float]] = {}
    if isinstance(sts, Mapping):
        for s_key, task_map in sts.items():
            if not isinstance(task_map, Mapping):
                continue
            cleaned: dict[str, float] = {}
            for ref, val in task_map.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    cleaned[str(ref)] = float(val)
            if cleaned:
                out[str(s_key)] = cleaned
        if out:
            return out

    tasks = payload.get("tasks") or {}
    for ref, row in tasks.items():
        if not isinstance(row, Mapping):
            continue
        t_seeds = row.get("seed_scores") or (row.get("extra") or {}).get("seed_scores")
        if isinstance(t_seeds, Mapping):
            for s_key, val in t_seeds.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    out.setdefault(str(s_key), {})[str(ref)] = float(val)
        elif isinstance(t_seeds, Sequence) and not isinstance(t_seeds, (str, bytes)):
            for idx, val in enumerate(t_seeds):
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    out.setdefault(str(idx), {})[str(ref)] = float(val)
    return out


def _extract_seed_stats(payload: Mapping[str, Any], split: str) -> tuple[float | None, int]:
    """Extract multi-seed standard deviation & seed count when stored in payload or task entries."""
    extra = payload.get("extra") or {}
    split_mean_key = f"{split}_mean"
    # Schema v2.1 stores `score_std` as {"train_mean": ..., "holdout_mean": ..., "all_mean": ...}
    # (also accepts legacy {"train": ..., "holdout": ..., "all": ...}).
    score_std_field = payload.get("score_std")
    direct_std: Any = None
    if isinstance(score_std_field, Mapping):
        direct_std = score_std_field.get(split_mean_key)
        if direct_std is None:
            direct_std = score_std_field.get(split)
    elif isinstance(score_std_field, (int, float)) and not isinstance(score_std_field, bool) and split == "all":
        direct_std = score_std_field

    if direct_std is None:
        std_key = f"{split}_std"
        direct_std = payload.get(std_key) if payload.get(std_key) is not None else extra.get(std_key)
    if direct_std is None and split == "all":
        direct_std = extra.get("score_std")

    seed_scores = payload.get("seed_scores") or extra.get("seed_scores")
    n_seeds = 1
    if isinstance(seed_scores, Mapping):
        n_seeds = max(n_seeds, len(seed_scores))
    elif isinstance(seed_scores, Sequence) and not isinstance(seed_scores, (str, bytes)):
        n_seeds = max(n_seeds, len(seed_scores))
    elif isinstance(payload.get("seeds"), Sequence):
        n_seeds = max(n_seeds, len(payload["seeds"]))

    if isinstance(direct_std, (int, float)) and not isinstance(direct_std, bool) and math.isfinite(float(direct_std)):
        return float(direct_std), max(n_seeds, 2)

    # Fallback 1: compute from payload-level `seed_scores` dict {seed_str: {train_mean, holdout_mean, all_mean}}
    if isinstance(seed_scores, Mapping) and len(seed_scores) >= 2:
        s_vals: list[float] = []
        for entry in seed_scores.values():
            if isinstance(entry, Mapping):
                v = entry.get(split_mean_key)
                if v is None:
                    v = entry.get(split)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    s_vals.append(float(v))
        if len(s_vals) >= 2:
            return float(np.std(s_vals, ddof=1)), len(s_vals)

    # Fallback 2: aggregate from `seed_task_scores` or per-task `seed_scores`
    tasks = payload.get("tasks") or {}
    ds = str(payload.get("dataset") or "")
    refs = dataset_tasks(ds, split) if ds in ALL_DATASET_TASKS else tuple(tasks.keys())
    per_seed_map = _extract_per_seed_task_map(payload)
    if len(per_seed_map) >= 2 and refs:
        seed_means = [
            float(np.mean([task_map[r] for r in refs]))
            for task_map in per_seed_map.values()
            if all(r in task_map for r in refs)
        ]
        if len(seed_means) >= 2:
            return float(np.std(seed_means, ddof=1)), len(seed_means)
    return None, n_seeds


def _compute_multi_dataset_paired_seed_std(
    payloads: Sequence[Mapping[str, Any]],
    ds_tuple: Sequence[str],
    split: str,
    split_refs: Sequence[str],
) -> tuple[float | None, int]:
    """Compute exact paired multi-seed suite std across 2+ datasets: ``std(seed_suite_means, ddof=1)``."""
    if not payloads:
        return None, 1
    maps = [_extract_per_seed_task_map(p) for p in payloads]
    common_task_seeds = sorted(set.intersection(*(set(m) for m in maps))) if maps else []
    if len(common_task_seeds) >= 2 and split_refs:
        suite_means: list[float] = []
        for s_key in common_task_seeds:
            merged: dict[str, float] = {}
            for m in maps:
                merged.update(m[s_key])
            if all(r in merged for r in split_refs):
                suite_means.append(float(np.mean([merged[r] for r in split_refs])))
        if len(suite_means) >= 2:
            return float(np.std(suite_means, ddof=1)), len(suite_means)

    # Priority 2: exact task-count-weighted paired dataset means when split_refs covers exact full dataset splits
    expected_full_refs: set[str] = set()
    ds_counts: list[int] = []
    for ds in ds_tuple:
        ds_refs = dataset_tasks(ds, split)
        expected_full_refs.update(ds_refs)
        ds_counts.append(len(ds_refs))
    if set(split_refs) == expected_full_refs and sum(ds_counts) > 0:
        ss_list = [p.get("seed_scores") or (p.get("extra") or {}).get("seed_scores") for p in payloads]
        if all(isinstance(ss, Mapping) for ss in ss_list):
            common_seeds = sorted(set.intersection(*(set(ss) for ss in ss_list)))
            total_tasks = sum(ds_counts)
            split_mean_key = f"{split}_mean"
            if len(common_seeds) >= 2:
                suite_means = []
                for s_key in common_seeds:
                    weighted = 0.0
                    ok = True
                    for ss, n_t in zip(ss_list, ds_counts, strict=True):
                        entry = ss.get(s_key)
                        if not isinstance(entry, Mapping):
                            ok = False
                            break
                        v = entry.get(split_mean_key) if entry.get(split_mean_key) is not None else entry.get(split)
                        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))):
                            ok = False
                            break
                        weighted += n_t * float(v)
                    if ok:
                        suite_means.append(weighted / total_tasks)
                if len(suite_means) >= 2:
                    return float(np.std(suite_means, ddof=1)), len(suite_means)

    n_seeds_list = [_extract_seed_stats(p, split)[1] for p in payloads]
    return None, min(n_seeds_list) if n_seeds_list else 1


def _compute_suite_paired_seed_std(
    p0: Mapping[str, Any],
    p1: Mapping[str, Any],
    ds_pair: tuple[str, str],
    split: str,
    split_refs: Sequence[str],
) -> tuple[float | None, int]:
    """Backward-compatible 2-dataset wrapper around ``_compute_multi_dataset_paired_seed_std``."""
    return _compute_multi_dataset_paired_seed_std((p0, p1), ds_pair, split, split_refs)


@dataclass(slots=True)
class EvolutionMilestone:
    name: str
    suite: str
    regime: str
    kind: str  # evolution_adopted | evolution_unadopted | evolution_seed | evolution_local
    hardware_label: str
    train_mean: float | None
    holdout_mean: float | None = None
    track: str = TRACK_EVO
    per_task: dict[str, float] = field(default_factory=dict)
    dataset_train_means: dict[str, float] = field(default_factory=dict)
    note: str = ""
    source: str = ""


def _read_evolution_json(archive_or_json: Path) -> dict[str, Any] | None:
    if not archive_or_json.is_file():
        return None
    try:
        if archive_or_json.suffix == ".json":
            return json.loads(archive_or_json.read_text(encoding="utf-8"))
        if archive_or_json.name.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(archive_or_json, "r:*") as tf:
                for member in tf.getmembers():
                    if member.isfile() and Path(member.name).name == "evolution.json":
                        fh = tf.extractfile(member)
                        if fh is not None:
                            return json.loads(fh.read().decode("utf-8"))
    except Exception:
        return None
    return None


def _extract_archive_milestones(archive_path: Path) -> dict[str, dict[str, float]]:
    """Extract Gen 0 seed, peak adopted, and peak unadopted per-task scores from an evolution backup."""
    evo = _read_evolution_json(archive_path)
    if not evo:
        return {}
    out: dict[str, dict[str, float]] = {}
    rounds = evo.get("rounds") or []

    for rnd in rounds:
        if rnd.get("generation") == 0:
            by_task: dict[str, list[float]] = {}
            for ep in rnd.get("episodes") or []:
                if ep.get("role") == "incumbent" and ep.get("score_status") == "ok":
                    sc = ep.get("score")
                    tk = ep.get("task")
                    if tk and isinstance(sc, (int, float)) and math.isfinite(sc):
                        by_task.setdefault(str(tk), []).append(float(sc))
            if by_task:
                out["gen0"] = {tk: float(np.mean(vals)) for tk, vals in by_task.items()}
            break

    best_adopted: tuple[int, dict[str, float]] | None = None
    best_any: tuple[float, int, str, dict[str, float]] | None = None
    for rnd in rounds:
        gen = int(rnd.get("generation") or 0)
        adopted_name = rnd.get("adopted")
        for cand in rnd.get("candidates") or []:
            if not isinstance(cand, Mapping):
                continue
            dec = cand.get("decision") or {}
            tasks = dec.get("tasks") or []
            scores: dict[str, float] = {}
            for row in tasks:
                tk = row.get("task")
                val = row.get("candidate")
                if tk and isinstance(val, (int, float)) and math.isfinite(val):
                    scores[str(tk)] = float(val)
            if not scores:
                continue
            mean_val = float(np.mean(list(scores.values())))
            cname = str(cand.get("name") or "")
            if adopted_name and cname == str(adopted_name):
                best_adopted = (gen, scores)
            if best_any is None or mean_val > best_any[0]:
                best_any = (mean_val, gen, cname, scores)

    if best_adopted is not None:
        out["adopted"] = best_adopted[1]
        out["adopted_gen"] = {"gen": float(best_adopted[0])}
    if best_any is not None:
        out["best_any"] = best_any[3]
        out["best_any_meta"] = {"gen": float(best_any[1])}
    return out


def _dataset_means_from_tasks(per_task: Mapping[str, float], datasets: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for ds in datasets:
        refs = dataset_tasks(ds, "train")
        vals = [per_task[r] for r in refs if r in per_task and math.isfinite(per_task[r])]
        if len(vals) == len(refs) and vals:
            out[ds] = float(np.mean(vals))
    return out


def _find_archive(explicit: Path | None, token: str, search_dirs: Sequence[Path]) -> Path | None:
    if explicit is not None and explicit.is_file():
        return explicit
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for p in sorted(directory.rglob(f"*{token}*")):
            if p.is_file() and (p.name.endswith((".tar.gz", ".tgz", ".json"))):
                return p
    return None


def _display_path(path: Path) -> str:
    """Render repo-relative or home-relative path so reports never leak local usernames."""
    resolved = path.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    try:
        return resolved.relative_to(repo_root).as_posix()
    except Exception:
        pass
    try:
        rel = resolved.relative_to(Path.home().resolve())
        return f"~/{rel.as_posix()}"
    except Exception:
        return str(path)


def load_evolution_milestones(
    *,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    v9_greenhouse_archive: Path | None = None,
    v9_microcosm_archive: Path | None = None,
) -> dict[str, list[EvolutionMilestone]]:
    """Load Track IV evolution benchmarks from local backups (with verified repo fallbacks)."""
    search_dirs = [results_dir / "v9_archives", results_dir, backup_dir]

    # --- Greenhouse milestones ---
    gh_milestones: list[EvolutionMilestone] = []
    v4_path = _find_archive(None, "f517a068ef03", [backup_dir, results_dir])
    v4_data = _extract_archive_milestones(v4_path) if v4_path else {}
    v4_tasks = v4_data.get("adopted") or dict(_FALLBACK_V4_G7A_TASKS)
    v4_ds_means = _dataset_means_from_tasks(v4_tasks, GREENHOUSE_DATASETS)
    gh_milestones.append(
        EvolutionMilestone(
            name="Evo Colab V4 G7a (adopted)",
            suite="greenhouse.wide.climate@2",
            regime="R3_online",
            kind="evolution_adopted",
            hardware_label="Colab CPU (evolution)",
            train_mean=float(np.mean(list(v4_tasks.values()))),
            holdout_mean=None,
            per_task=v4_tasks,
            dataset_train_means=v4_ds_means,
            note="evo:f517a068ef03 G7a (pure template 100% keep, 8/8 wins; train-only)",
            source=_display_path(v4_path) if v4_path else "verified repo record",
        )
    )
    if v4_data.get("gen0"):
        g0_tasks = v4_data["gen0"]
        gh_milestones.append(
            EvolutionMilestone(
                name="Evo Colab V4 Gen 0 (seed)",
                suite="greenhouse.wide.climate@2",
                regime="R3_online",
                kind="evolution_seed",
                hardware_label="Colab CPU (evolution)",
                train_mean=float(np.mean(list(g0_tasks.values()))),
                holdout_mean=None,
                per_task=g0_tasks,
                dataset_train_means=_dataset_means_from_tasks(g0_tasks, GREENHOUSE_DATASETS),
                note="evo:f517a068ef03 Gen 0 pre-evolution seed (train-only)",
                source=_display_path(v4_path),
            )
        )
    else:
        gh_milestones.append(
            EvolutionMilestone(
                name="Evo Colab V4 Gen 0 (seed)",
                suite="greenhouse.wide.climate@2",
                regime="R3_online",
                kind="evolution_seed",
                hardware_label="Colab CPU (evolution)",
                train_mean=0.1602,
                holdout_mean=None,
                dataset_train_means={"agc_cucumber_2018": 0.1390, "agc_tomato_2019": 0.1814},
                note="evo:f517a068ef03 Gen 0 pre-evolution seed (train-only)",
                source="verified repo record",
            )
        )

    v9_gh_path = _find_archive(v9_greenhouse_archive, "b01313f21b48", search_dirs)
    v9_gh_data = _extract_archive_milestones(v9_gh_path) if v9_gh_path else {}
    if v9_gh_data.get("adopted"):
        t = v9_gh_data["adopted"]
        gh_milestones.append(
            EvolutionMilestone(
                name="Evo Colab V9 G6d (adopted)",
                suite="greenhouse.wide.climate@2",
                regime="R3_online",
                kind="evolution_adopted",
                hardware_label="Colab CPU (evolution)",
                train_mean=float(np.mean(list(t.values()))),
                holdout_mean=None,
                per_task=t,
                dataset_train_means=_dataset_means_from_tasks(t, GREENHOUSE_DATASETS),
                note="evo:b01313f21b48 adopted peak (unadopted G9c 0.2037; train-only)",
                source=_display_path(v9_gh_path),
            )
        )
    else:
        gh_milestones.append(
            EvolutionMilestone(
                name="Evo Colab V9 G6d (adopted)",
                suite="greenhouse.wide.climate@2",
                regime="R3_online",
                kind="evolution_adopted",
                hardware_label="Colab CPU (evolution)",
                train_mean=0.2023,
                holdout_mean=None,
                note="evo:b01313f21b48 (unadopted G9c 0.2037; train-only, per-task archive not locally cached)",
                source="verified repo record",
            )
        )

    gh_milestones.append(
        EvolutionMilestone(
            name="Evo Local 4-Run G9",
            suite="greenhouse.wide.climate@2",
            regime="R3_online",
            kind="evolution_local",
            hardware_label="Local CPU (evolution)",
            train_mean=0.2180,
            holdout_mean=0.2160,
            note="4-run local continuation (Run 4 G9 train 0.2180; Run 3 exact 2-holdout 0.2160)",
            source="verified repo record",
        )
    )

    # --- Microcosm milestones ---
    mc_milestones: list[EvolutionMilestone] = []
    v9_mc_path = _find_archive(v9_microcosm_archive, "34c1dafba48d", search_dirs)
    v9_mc_data = _extract_archive_milestones(v9_mc_path) if v9_mc_path else {}
    if v9_mc_data.get("adopted"):
        t = v9_mc_data["adopted"]
        mc_milestones.append(
            EvolutionMilestone(
                name="Evo Colab V9 G7a (adopted)",
                suite="microcosm.community@1",
                regime="R3_online",
                kind="evolution_adopted",
                hardware_label="Colab CPU (evolution)",
                train_mean=float(np.mean(list(t.values()))),
                holdout_mean=None,
                per_task=t,
                dataset_train_means=_dataset_means_from_tasks(t, MICROCOSM_DATASETS),
                note="evo:34c1dafba48d G7a (tpl 0.4938; unadopted G8a 0.4947; train-only)",
                source=_display_path(v9_mc_path),
            )
        )
    else:
        mc_milestones.append(
            EvolutionMilestone(
                name="Evo Colab V9 G7a (adopted)",
                suite="microcosm.community@1",
                regime="R3_online",
                kind="evolution_adopted",
                hardware_label="Colab CPU (evolution)",
                train_mean=0.4923,
                holdout_mean=None,
                note="evo:34c1dafba48d G7a 0.4923 (tpl 0.4938; unadopted G8a 0.4947; train-only)",
                source="verified repo record",
            )
        )

    mc_milestones.append(
        EvolutionMilestone(
            name="Evo Colab V8 G3a (unadopted)",
            suite="microcosm.community@1",
            regime="R3_online",
            kind="evolution_unadopted",
            hardware_label="Colab CPU (evolution)",
            train_mean=float(np.mean(list(_V8_MICROCOSM_G3A_TASKS.values()))),
            holdout_mean=None,
            per_task=dict(_V8_MICROCOSM_G3A_TASKS),
            dataset_train_means=_dataset_means_from_tasks(_V8_MICROCOSM_G3A_TASKS, MICROCOSM_DATASETS),
            note="evo:0ecf11c10dd9 G3a (tpl 0.4186; phosphorus unlocked; train-only)",
            source="reports/colab-evolution-review-and-delivery-2026-12-11.md",
        )
    )
    mc_milestones.append(
        EvolutionMilestone(
            name="Evo Colab V8 G2a (adopted)",
            suite="microcosm.community@1",
            regime="R3_online",
            kind="evolution_adopted",
            hardware_label="Colab CPU (evolution)",
            train_mean=float(np.mean(list(_V8_MICROCOSM_G2A_TASKS.values()))),
            holdout_mean=None,
            per_task=dict(_V8_MICROCOSM_G2A_TASKS),
            dataset_train_means=_dataset_means_from_tasks(_V8_MICROCOSM_G2A_TASKS, MICROCOSM_DATASETS),
            note="evo:0ecf11c10dd9 G2a (tpl 0.3951; train-only)",
            source="reports/colab-evolution-review-and-delivery-2026-12-11.md",
        )
    )
    mc_milestones.append(
        EvolutionMilestone(
            name="Evo Colab V8 Gen 0 (seed)",
            suite="microcosm.community@1",
            regime="R3_online",
            kind="evolution_seed",
            hardware_label="Colab CPU (evolution)",
            train_mean=float(np.mean(list(_V8_MICROCOSM_GEN0_TASKS.values()))),
            holdout_mean=None,
            per_task=dict(_V8_MICROCOSM_GEN0_TASKS),
            dataset_train_means=_dataset_means_from_tasks(_V8_MICROCOSM_GEN0_TASKS, MICROCOSM_DATASETS),
            note="evo:0ecf11c10dd9 Gen 0 pre-evolution seed (train-only)",
            source="reports/colab-evolution-review-and-delivery-2026-12-11.md",
        )
    )

    return {
        "greenhouse.wide.climate@2": gh_milestones,
        "microcosm.community@1": mc_milestones,
    }


def load_all_results(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    datasets: Sequence[str] | None = None,
    protocol: str = "auto",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load all ``<results_dir>/<dataset>/<method>.json`` files across target datasets."""
    root = Path(results_dir)
    if datasets is None:
        eff_proto = detect_protocol(root, protocol)
        target_datasets: tuple[str, ...] = datasets_for_protocol(eff_proto)
    else:
        target_datasets = tuple(datasets)
    loaded: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in target_datasets}
    for ds in target_datasets:
        ds_dir = root / ds
        if not ds_dir.is_dir():
            continue
        for json_file in sorted(ds_dir.glob("*.json")):
            if json_file.name.startswith("_"):
                continue
            try:
                payload = load_result_json(json_file)
            except Exception as exc:
                loaded[ds][json_file.stem] = {
                    "dataset": ds,
                    "method": json_file.stem,
                    "stage": None,
                    "regime": "unknown",
                    "status": "error",
                    "error": f"Failed to parse JSON {json_file.name}: {exc}",
                    "hardware_label": "unknown",
                    "coverage_min": 0.0,
                    "tasks": {},
                }
                continue
            method = str(payload.get("method") or json_file.stem)
            loaded[ds][method] = payload
    return loaded


def _is_valid_complete(payload: Mapping[str, Any], dataset: str) -> bool:
    if payload.get("status") != "ok":
        return False
    if payload.get("stage") != ALLOWED_STAGE:
        return False
    extra = payload.get("extra") or {}
    if extra.get("smoke_truncated") or extra.get("is_subset"):
        return False
    cov = payload.get("coverage_min")
    if not isinstance(cov, (int, float)) or cov < 1.0 - 1e-12:
        return False
    tasks = payload.get("tasks") or {}
    expected = dataset_tasks(dataset, "all")
    return all(
        ref in tasks
        and tasks[ref].get("status") == "ok"
        and isinstance(tasks[ref].get("score"), (int, float))
        and math.isfinite(float(tasks[ref]["score"]))
        and isinstance(tasks[ref].get("coverage"), (int, float))
        and float(tasks[ref]["coverage"]) >= 1.0 - 1e-12
        for ref in expected
    )


def _is_valid_partial_or_smoke(payload: Mapping[str, Any], dataset: str) -> bool:
    """True when a smoke/subset run has >=1 valid ok task with 100% coverage on ``model_selection``."""
    if payload.get("stage") != ALLOWED_STAGE:
        return False
    if payload.get("status") not in ("ok", "partial"):
        return False
    tasks = payload.get("tasks") or {}
    if not tasks:
        return False
    expected = set(dataset_tasks(dataset, "all"))
    valid_refs = [
        ref
        for ref, row in tasks.items()
        if ref in expected
        and row.get("status") == "ok"
        and isinstance(row.get("score"), (int, float))
        and math.isfinite(float(row["score"]))
        and isinstance(row.get("coverage"), (int, float))
        and float(row["coverage"]) >= 1.0 - 1e-12
    ]
    return len(valid_refs) > 0


def _task_scores(payload: Mapping[str, Any], refs: Sequence[str]) -> dict[str, float]:
    tasks = payload.get("tasks") or {}
    out: dict[str, float] = {}
    for r in refs:
        row = tasks.get(r)
        if row and row.get("status") == "ok" and isinstance(row.get("score"), (int, float)):
            val = float(row["score"])
            if math.isfinite(val):
                out[r] = val
    return out


def _fmt_score(val: float | None, *, signed: bool = False, missing: str = "—") -> str:
    if val is None or not math.isfinite(val):
        return missing
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _fmt_score_pm(
    val: float | None,
    std: float | None = None,
    *,
    signed: bool = False,
    missing: str = "—",
) -> str:
    base = _fmt_score(val, signed=signed, missing=missing)
    if base == missing:
        return base
    if std is not None and math.isfinite(std):
        return f"{base} ± {std:.4f}"
    return base


def _fmt_ci(ci: Sequence[float] | None) -> str:
    if not ci or len(ci) != 2 or not (math.isfinite(ci[0]) and math.isfinite(ci[1])):
        return "—"
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _fmt_p(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return "—"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def _fmt_horizons(horizon_map: Mapping[str, Any], horizons: Sequence[int]) -> str:
    parts = []
    for h in horizons:
        val = horizon_map.get(str(h))
        parts.append(_fmt_score(float(val)) if isinstance(val, (int, float)) and math.isfinite(val) else "—")
    return " / ".join(parts)


def _fmt_sec(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if val < 10.0:
        return f"{val:.2f}s"
    return f"{val:.1f}s"


def _task_dicts_for_refs(
    payloads: Sequence[Mapping[str, Any]],
    refs: Sequence[str],
) -> list[Mapping[str, Any]]:
    merged: dict[str, Mapping[str, Any]] = {}
    for p in payloads:
        for ref, td in (p.get("tasks") or {}).items():
            if isinstance(td, Mapping):
                merged[str(ref)] = td
    return [merged[r] for r in refs if r in merged]


def _task_entries_for_refs(
    payloads: Sequence[Mapping[str, Any]],
    refs: Sequence[str],
) -> dict[str, tuple[str, Mapping[str, Any]]]:
    """Map ``task_ref -> (dataset_group, task_dict)`` in ``refs`` order for exact ``ecogym`` gate evaluation."""
    merged: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for p in payloads:
        p_ds = str(p.get("dataset") or "")
        for ref, td in (p.get("tasks") or {}).items():
            if isinstance(td, Mapping):
                ds_grp = str(td.get("dataset") or p_ds)
                merged[str(ref)] = (ds_grp, td)
    return {r: merged[r] for r in refs if r in merged}


def resolve_ecogym_gate_policy(suite_id: str | None) -> GatePolicy:
    """Resolve the exact ``ecogym.evaluation.gates.GatePolicy`` from the registered suite TOML."""
    global _ECOGYM_DOMAINS_LOADED
    key = str(suite_id or "__default_v2__")
    cached = _GATE_POLICY_CACHE.get(key)
    if cached is not None:
        return cached
    if suite_id:
        try:
            if not _ECOGYM_DOMAINS_LOADED:
                _load_ecogym_domains()
                _ECOGYM_DOMAINS_LOADED = True
            sp = _ecogym_suite_spec(suite_id)
            policy = GatePolicy.from_suite_gates(sp.gates)
            _GATE_POLICY_CACHE[key] = policy
            return policy
        except Exception:
            pass
    fallback = GatePolicy(
        require_probes=True,
        min_probe_pass_rate=0.70,
        max_diagnostic_violation_rate=0.05,
        probe_regression_tol=0.02,
    )
    _GATE_POLICY_CACHE[key] = fallback
    return fallback


def evaluate_ecogym_gates_for_tasks(
    task_entries: Mapping[str, tuple[str, Mapping[str, Any]]],
    *,
    suite_id: str | None = None,
    min_active_control_pass_rate: float | None = None,
) -> dict[str, Any]:
    """Evaluate exact ``ecogym.evaluation.gates.evaluate_candidate_gates`` parity on a split's tasks.

    Uses ``GatePolicy.from_suite_gates(...)`` with ``incumbent_is_naive_template=True`` (enforcing
    unweighted per-task probe averaging, ``AUTO_MIN_GROUP_PROBE_FLOOR=0.50`` across dataset groups,
    zero-task active-control collapse veto, and pre-clip diagnostic cap ``<= 5%``), plus the
    benchmark active-control protocol floor (``active_control_pass_rate >= min_probe_pass_rate``,
    default ``0.70``) so invariance probes cannot mask active-control failure (e.g., ``AC=61.9%``).
    """
    policy = resolve_ecogym_gate_policy(suite_id)
    eff_min_ac = (
        float(min_active_control_pass_rate)
        if min_active_control_pass_rate is not None
        else (float(policy.min_probe_pass_rate) if policy.min_probe_pass_rate is not None else 0.70)
    )
    eps = 1e-9

    task_probes: dict[str, dict[str, Any]] = {}
    task_diagnostics: dict[str, Mapping[str, Any]] = {}
    task_groups: dict[str, str] = {}

    for tid, (ds_grp, td) in task_entries.items():
        if ds_grp:
            task_groups[tid] = ds_grp
        raw_pr = td.get("probes")
        if isinstance(raw_pr, Mapping):
            sm = raw_pr.get("summary")
            if isinstance(sm, Mapping):
                entry = dict(sm)
                if isinstance(raw_pr.get("probes"), Sequence) and not isinstance(raw_pr.get("probes"), (str, bytes)):
                    entry["probes"] = list(raw_pr["probes"])
                task_probes[tid] = entry
            else:
                task_probes[tid] = dict(raw_pr)
        raw_dg = td.get("diagnostics")
        if isinstance(raw_dg, Mapping):
            task_diagnostics[tid] = raw_dg

    verdict = evaluate_candidate_gates(
        task_probes,
        task_diagnostics,
        policy,
        task_groups=task_groups or None,
        incumbent_is_naive_template=True,
        mode="outer",
    )

    reasons: list[str] = list(verdict.blockers)
    if policy.require_probes and (not task_probes or verdict.probe_pass_rate is None):
        if "probes_missing" not in reasons:
            reasons.append("probes_missing")

    ac_rate = verdict.active_control_pass_rate
    ac_floor_ok = True
    if policy.require_probes and ac_rate is not None and (float(ac_rate) + eps < eff_min_ac):
        ac_floor_ok = False
        ac_reason = f"active_control_floor_failed:{float(ac_rate):.2f}<{eff_min_ac:.2f}"
        if ac_reason not in reasons:
            reasons.append(ac_reason)

    feasible = bool(verdict.ok) and ac_floor_ok and (not policy.require_probes or (bool(task_probes) and verdict.probe_pass_rate is not None))
    return {
        "gate_feasible": feasible,
        "gate_status": "Gate-Feasible" if feasible else "Infeasible",
        "gate_reasons": reasons,
        "ecogym_gate_ok": bool(verdict.ok),
        "ecogym_blockers": list(verdict.blockers),
        "ecogym_warnings": list(verdict.warnings),
        "task_avg_probe_pass_rate": verdict.probe_pass_rate,
        "task_avg_active_control_pass_rate": verdict.active_control_pass_rate,
        "required_probe_pass_rate": verdict.required_probe_pass_rate,
        "required_active_control_pass_rate": round(eff_min_ac, 4),
        "min_group_probe_pass_rate": verdict.min_group_probe_pass_rate,
        "required_group_probe_floor": AUTO_MIN_GROUP_PROBE_FLOOR if len(verdict.group_probe_pass_rates) >= 2 else None,
        "group_probe_pass_rates": dict(verdict.group_probe_pass_rates),
        "min_group_active_control_pass_rate": verdict.min_group_active_control_pass_rate,
        "group_active_control_pass_rates": dict(verdict.group_active_control_pass_rates),
        "diag_passed": bool(verdict.diag_passed),
        "max_diagnostic_violation_rate": verdict.max_diagnostic_violation_rate,
    }


def _extract_compliance_metadata(
    payloads: Sequence[Mapping[str, Any]],
    task_refs: Sequence[str],
) -> dict[str, Any]:
    """Extract judge wall-time limit compliance (<=1800s/seed), probe_sample_size, and online-probe hook flags."""
    max_seed_wall: float | None = None
    max_seed_wall_task: str | None = None
    used_cached_base = False
    explicit_wall_limit_fail = False
    explicit_wall_limit: float = JUDGE_WALL_LIMIT_SECONDS
    explicit_probe_sizes: set[int] = set()
    inferred_probe_sizes: set[int] = set()
    uses_non_judge_hook = False

    ref_set = set(task_refs)
    for p in payloads:
        p_extra = p.get("extra") or {}
        if isinstance(p.get("judge_wall_limit_seconds"), (int, float)) and math.isfinite(float(p["judge_wall_limit_seconds"])):
            explicit_wall_limit = float(p["judge_wall_limit_seconds"])
        elif isinstance(p_extra.get("judge_wall_limit_seconds"), (int, float)) and math.isfinite(float(p_extra["judge_wall_limit_seconds"])):
            explicit_wall_limit = float(p_extra["judge_wall_limit_seconds"])

        if p.get("within_judge_wall_limit") is False or p_extra.get("within_judge_wall_limit") is False:
            explicit_wall_limit_fail = True

        for hook_k in ("uses_non_judge_online_probe_hook", "used_online_probe_hook"):
            if p.get(hook_k) is True or p_extra.get(hook_k) is True:
                uses_non_judge_hook = True

        for ps_src in (p.get("probe_sample_size"), p_extra.get("probe_sample_size")):
            if isinstance(ps_src, (int, float)) and not isinstance(ps_src, bool) and int(ps_src) > 0:
                explicit_probe_sizes.add(int(ps_src))

        p_seeds = p.get("seeds")
        n_payload_seeds = len(p_seeds) if isinstance(p_seeds, Sequence) and not isinstance(p_seeds, (str, bytes)) and len(p_seeds) > 0 else 1

        tasks_map = p.get("tasks") or {}
        for ref, td in tasks_map.items():
            if ref_set and str(ref) not in ref_set:
                continue
            if not isinstance(td, Mapping):
                continue
            t_extra = td.get("extra") or {}

            for hook_k in ("uses_non_judge_online_probe_hook", "used_online_probe_hook"):
                if td.get(hook_k) is True or t_extra.get(hook_k) is True:
                    uses_non_judge_hook = True

            for ps_src in (td.get("probe_sample_size"), t_extra.get("probe_sample_size")):
                if isinstance(ps_src, (int, float)) and not isinstance(ps_src, bool) and int(ps_src) > 0:
                    explicit_probe_sizes.add(int(ps_src))

            # Infer legacy probe_sample_size from probe n_total / n_horizons when not explicitly recorded
            if not explicit_probe_sizes:
                pr_obj = td.get("probes")
                if isinstance(pr_obj, Mapping):
                    p_list = pr_obj.get("probes")
                    hz_map = td.get("horizons")
                    n_hz = len(hz_map) if isinstance(hz_map, Mapping) and len(hz_map) > 0 else 3
                    if isinstance(p_list, Sequence) and not isinstance(p_list, (str, bytes)):
                        max_origins = 0
                        for item in p_list:
                            if not isinstance(item, Mapping):
                                continue
                            nt = item.get("n_total")
                            if isinstance(nt, (int, float)) and not isinstance(nt, bool) and nt > 0:
                                max_origins = max(max_origins, int(round(float(nt) / float(n_hz))))
                        if max_origins > 0:
                            if max_origins > 32:
                                inferred_probe_sizes.add(64 if max_origins <= 64 else max_origins)
                            elif max_origins == 32:
                                inferred_probe_sizes.add(32)

            # Determine max single-seed wall time for this task
            task_seed_wall: float | None = None
            per_seed_w = t_extra.get("per_seed_wall_seconds") or td.get("per_seed_wall_seconds")
            if isinstance(per_seed_w, Mapping):
                vals = [
                    float(v)
                    for v in per_seed_w.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                ]
                if vals:
                    task_seed_wall = max(vals)
            elif isinstance(per_seed_w, Sequence) and not isinstance(per_seed_w, (str, bytes)):
                vals = [
                    float(v)
                    for v in per_seed_w
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                ]
                if vals:
                    task_seed_wall = max(vals)

            if task_seed_wall is None:
                direct_max = t_extra.get("max_seed_wall_seconds")
                if direct_max is None:
                    direct_max = td.get("max_seed_wall_seconds")
                if isinstance(direct_max, (int, float)) and not isinstance(direct_max, bool) and math.isfinite(float(direct_max)):
                    task_seed_wall = float(direct_max)

            if task_seed_wall is None:
                raw_w = td.get("wall_seconds")
                if isinstance(raw_w, (int, float)) and not isinstance(raw_w, bool) and math.isfinite(float(raw_w)):
                    t_seeds = t_extra.get("seeds")
                    if isinstance(t_seeds, Sequence) and not isinstance(t_seeds, (str, bytes)) and len(t_seeds) > 0:
                        n_s = len(t_seeds)
                    elif isinstance(t_extra.get("seed_scores"), Mapping) and len(t_extra["seed_scores"]) > 0:
                        n_s = len(t_extra["seed_scores"])
                    else:
                        n_s = n_payload_seeds
                    task_seed_wall = float(raw_w) / float(max(1, n_s))

            # If a model reused a cached upstream TSFM base (e.g. Chronos3_Small_ActionMasked or
            # Online_Chronos2_Future_BiasCal), report honest unamortized single-seed wall time.
            if t_extra.get("upstream_base_cache_reused") is True:
                used_cached_base = True
                est_unam = t_extra.get("estimated_unamortized_wall_seconds")
                if isinstance(est_unam, (int, float)) and not isinstance(est_unam, bool) and math.isfinite(float(est_unam)):
                    task_seed_wall = max(float(task_seed_wall or 0.0), float(est_unam))
                else:
                    reused_s = t_extra.get("upstream_base_reused_seconds")
                    if isinstance(reused_s, (int, float)) and not isinstance(reused_s, bool) and math.isfinite(float(reused_s)):
                        task_seed_wall = float(task_seed_wall or 0.0) + float(reused_s)

            if task_seed_wall is not None and (max_seed_wall is None or task_seed_wall > max_seed_wall):
                max_seed_wall = round(task_seed_wall, 4)
                max_seed_wall_task = str(ref)

        # Also check payload-level max_seed_wall_seconds if task-level wasn't larger (or tasks empty)
        for p_max in (p.get("max_seed_wall_seconds"), p_extra.get("max_seed_wall_seconds")):
            if isinstance(p_max, (int, float)) and not isinstance(p_max, bool) and math.isfinite(float(p_max)):
                pv = round(float(p_max), 4)
                if max_seed_wall is None or pv > max_seed_wall:
                    max_seed_wall = pv

    within_limit = (not explicit_wall_limit_fail) and (
        max_seed_wall is None or max_seed_wall <= explicit_wall_limit + 1e-9
    )

    if explicit_probe_sizes:
        probe_ss: int | str | None = (
            next(iter(explicit_probe_sizes))
            if len(explicit_probe_sizes) == 1
            else "/".join(str(x) for x in sorted(explicit_probe_sizes))
        )
        probe_ss_source = "explicit"
    elif inferred_probe_sizes:
        # Since n_total per task is capped by min(sample_size, n_eligible_origins), the suite cap is max().
        probe_ss = max(inferred_probe_sizes)
        probe_ss_source = "inferred_legacy"
    else:
        probe_ss = None
        probe_ss_source = "unknown"

    return {
        "judge_wall_limit_seconds": round(explicit_wall_limit, 1),
        "max_single_seed_wall_seconds": max_seed_wall,
        "max_single_seed_wall_task": max_seed_wall_task,
        "used_cached_base": bool(used_cached_base),
        "within_judge_wall_limit": bool(within_limit),
        "probe_sample_size": probe_ss,
        "probe_sample_size_source": probe_ss_source,
        "uses_non_judge_online_probe_hook": bool(uses_non_judge_hook),
    }


def _classify_tier(regime: str, gate_feasible: bool | None, within_wall_limit: bool) -> str:
    """Classify a v2 method into Tier 1 (R2_static Feasible), Tier 2 (R3_online TTA), or Tier 3 (Infeasible)."""
    if regime == "R3_online":
        return "tier2_r3_online_tta"
    if gate_feasible is True and within_wall_limit:
        return "tier1_r2_static_feasible"
    return "tier3_gate_infeasible"


def _aggregate_strata_from_tasks(task_items: Sequence[Mapping[str, Any]]) -> dict[str, float]:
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
    return {k: round(float(np.mean(v)), 6) for k, v in sorted(buckets.items()) if v}


def _aggregate_probes_from_tasks(task_items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    return _aggregate_probe_summary(task_items)


def _aggregate_diagnostics_from_tasks(task_items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    rates: list[float] = []
    tasks_evaluated = 0
    tasks_passed = 0
    for td in task_items:
        dg = td.get("diagnostics")
        if not isinstance(dg, Mapping):
            continue
        tasks_evaluated += 1
        if dg.get("passed") is True:
            tasks_passed += 1
        vr = dg.get("violation_rate")
        if isinstance(vr, (int, float)) and not isinstance(vr, bool) and math.isfinite(float(vr)):
            rates.append(float(vr))
    if tasks_evaluated == 0:
        return None
    return {
        "tasks_evaluated": tasks_evaluated,
        "tasks_passed": tasks_passed,
        "mean_violation_rate": round(float(np.mean(rates)), 6) if rates else None,
        "max_violation_rate": round(float(np.max(rates)), 6) if rates else None,
    }


def _fmt_pct(val: float | None, *, missing: str = "—") -> str:
    if val is None or not math.isfinite(val):
        return missing
    return f"{100.0 * val:.1f}%"


def _fmt_probe_cell(probe_obj: Mapping[str, Any] | None) -> str:
    if not isinstance(probe_obj, Mapping):
        return "—"
    ev = int(probe_obj.get("evaluated") or 0)
    pa = int(probe_obj.get("passed") or 0)
    rate = probe_obj.get("pass_rate")
    if ev <= 0 or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)):
        return "—"
    return f"{100.0 * float(rate):.0f}% ({pa}/{ev})"


def _fmt_active_control_cell(probe_obj: Mapping[str, Any] | None) -> str:
    if not isinstance(probe_obj, Mapping):
        return "—"
    tot = probe_obj.get("active_control_total")
    pa = probe_obj.get("active_control_passed")
    rate = probe_obj.get("active_control_pass_rate")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not math.isfinite(float(rate)):
        return "—"
    if tot is not None and int(tot) > 0:
        return f"{100.0 * float(rate):.0f}% ({int(pa or 0)}/{int(tot)})"
    return f"{100.0 * float(rate):.0f}%"


def _fmt_regime_cell(regime: str) -> str:
    if regime == "R3_online":
        return "`R3_online` *(TTA)*"
    return f"`{regime}`"


def _fmt_gate_cell(row: Mapping[str, Any], *, split: str = "all") -> str:
    if split == "holdout":
        feasible = row.get("gate_feasible_holdout")
    elif split == "train":
        feasible = row.get("gate_feasible_train")
    else:
        feasible = row.get("gate_feasible")
    within_wall = row.get("within_judge_wall_limit", True)
    if feasible is True:
        if within_wall is False:
            return "`Wall>1800s`"
        return "**Gate-Feasible**"
    if within_wall is False:
        return "`Infeasible · >1800s`"
    return "`Infeasible`"


def _fmt_split_gates_cell(row: Mapping[str, Any]) -> str:
    """Compact `Tr:✓ / HO:✗ / All:✓` split gate status badge."""
    def _mark(flag: Any) -> str:
        if flag is True:
            return "✓"
        if flag is False:
            return "✗"
        return "—"

    return f"Tr:{_mark(row.get('gate_feasible_train'))} / HO:{_mark(row.get('gate_feasible_holdout'))} / All:{_mark(row.get('gate_feasible'))}"


def _fmt_wall_limit_cell(row: Mapping[str, Any]) -> str:
    w = row.get("max_single_seed_wall_seconds")
    if not isinstance(w, (int, float)) or not math.isfinite(float(w)):
        return _fmt_sec(row.get("wall_seconds"))
    base = _fmt_sec(float(w))
    if row.get("within_judge_wall_limit") is False:
        return f"**{base} (>1800s)**"
    if row.get("used_cached_base") is True:
        return f"{base} *(cached base)*"
    return base


def _fmt_probe_n_cell(row: Mapping[str, Any]) -> str:
    ps = row.get("probe_sample_size")
    if ps is None:
        return "—"
    src = row.get("probe_sample_size_source")
    if src == "inferred_legacy":
        return f"`{ps}` *(legacy)*"
    return f"`{ps}`"


def _fmt_gate_reasons_cell(reasons: Sequence[str] | None, *, max_len: int = 120) -> str:
    if not reasons:
        return "—"
    cleaned: list[str] = []
    for raw in reasons:
        txt = str(raw).strip()
        if not txt:
            continue
        # Compact verbose task prefixes so table rows remain readable
        if txt.startswith("probe_gate_failed:"):
            tids = [t.split(":")[-1] for t in txt.split(":", 1)[1].split(",") if t]
            if len(tids) > 3:
                txt = f"probe_gate_failed:{','.join(tids[:3])}(+{len(tids) - 3})"
            else:
                txt = f"probe_gate_failed:{','.join(tids)}"
        cleaned.append(txt)
    joined = "; ".join(cleaned).replace("|", "\\|")
    if len(joined) > max_len:
        return f"`{joined[: max_len - 1]}…`"
    return f"`{joined}`"


def _fmt_tier_cell(row: Mapping[str, Any], *, split: str = "all") -> str:
    tier = row.get("holdout_tier") if split == "holdout" else row.get("tier")
    if tier == "tier1_r2_static_feasible":
        return "**Tier 1 · R2 Feasible**"
    if tier == "tier2_r3_online_tta":
        return "`Tier 2 · R3 TTA`"
    return "`Tier 3 · Infeasible`"


def _fmt_viol_cell(diag_obj: Mapping[str, Any] | None) -> str:
    if not isinstance(diag_obj, Mapping):
        return "—"
    vr = diag_obj.get("mean_violation_rate")
    max_vr = diag_obj.get("max_violation_rate")
    has_mean = isinstance(vr, (int, float)) and not isinstance(vr, bool) and math.isfinite(float(vr))
    has_max = isinstance(max_vr, (int, float)) and not isinstance(max_vr, bool) and math.isfinite(float(max_vr))
    if not has_mean and not has_max:
        return "—"
    if has_mean and has_max:
        m_val = float(vr)
        mx_val = float(max_vr)
        if mx_val > 0.05 + 1e-9 and mx_val - m_val >= 0.005:
            return f"{100.0 * m_val:.2f}% (max {100.0 * mx_val:.2f}%)"
        return f"{100.0 * m_val:.2f}%"
    val = float(vr) if has_mean else float(max_vr)
    return f"{100.0 * val:.2f}%"


def build_summary(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    protocol: str = "auto",
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    v9_greenhouse_archive: Path | None = None,
    v9_microcosm_archive: Path | None = None,
    strict_regime: bool = False,
) -> dict[str, Any]:
    """Compute complete dataset, suite, Four-Track, partial/smoke, and paired statistical summaries."""
    res_dir = Path(results_dir)
    eff_protocol = detect_protocol(res_dir, protocol)
    is_v2 = is_v2_protocol(eff_protocol)
    active_datasets: tuple[str, ...] = datasets_for_protocol(eff_protocol)
    active_suites: dict[str, dict[str, Any]] = suites_for_protocol(eff_protocol)

    raw = load_all_results(res_dir, datasets=active_datasets, protocol=eff_protocol)
    milestones = (
        load_evolution_milestones(
            backup_dir=backup_dir,
            results_dir=res_dir,
            v9_greenhouse_archive=v9_greenhouse_archive,
            v9_microcosm_archive=v9_microcosm_archive,
        )
        if eff_protocol == "v1"
        else {}
    )

    valid_by_ds: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in active_datasets}
    partial_by_ds: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in active_datasets}
    issues: list[dict[str, Any]] = []
    hardware_seen: set[str] = set()
    stage_violations: list[str] = []
    regime_mismatches: list[str] = []
    synthetic_smoke_detected = (res_dir / ".synthetic_smoke_run.json").is_file()

    for ds in active_datasets:
        for method, payload in sorted(raw[ds].items()):
            extra = payload.get("extra") or {}
            if payload.get("synthetic_smoke") or extra.get("synthetic_smoke"):
                synthetic_smoke_detected = True
            hw_label = str(payload.get("hardware_label") or (payload.get("hardware") or {}).get("label") or "unknown")
            if hw_label != "unknown":
                hardware_seen.add(hw_label)
            if payload.get("stage") not in (ALLOWED_STAGE, None):
                stage_violations.append(f"{ds}/{method}: stage={payload.get('stage')!r}")

            if _is_valid_complete(payload, ds):
                valid_by_ds[ds][method] = payload
            elif _is_valid_partial_or_smoke(payload, ds):
                partial_by_ds[ds][method] = payload
                issues.append(
                    {
                        "dataset": ds,
                        "method": method,
                        "regime": payload.get("regime", "unknown"),
                        "track": infer_track(method, str(payload.get("regime", "unknown")), payload),
                        "hardware_label": hw_label,
                        "status": "smoke/partial",
                        "coverage_min": payload.get("coverage_min"),
                        "error": f"Subset run ({len(_task_scores(payload, dataset_tasks(ds, 'all')))}/{len(dataset_tasks(ds, 'all'))} tasks complete)",
                    }
                )
            else:
                issues.append(
                    {
                        "dataset": ds,
                        "method": method,
                        "regime": payload.get("regime", "unknown"),
                        "track": infer_track(method, str(payload.get("regime", "unknown")), payload),
                        "hardware_label": hw_label,
                        "status": payload.get("status", "error"),
                        "coverage_min": payload.get("coverage_min"),
                        "error": payload.get("error") or "Incomplete tasks or coverage < 1.0",
                    }
                )

    # Suite-level aggregations (methods valid across ALL datasets of the suite with identical regime)
    suite_summaries: dict[str, dict[str, Any]] = {}
    for suite_id, sinfo in active_suites.items():
        ds_tuple = tuple(sinfo["datasets"])
        train_refs = tuple(sinfo["train"])
        holdout_refs = tuple(sinfo["holdout"])
        all_refs = train_refs + holdout_refs

        common_methods = (
            sorted(set.intersection(*(set(valid_by_ds[ds]) for ds in ds_tuple))) if ds_tuple else []
        )
        rows: list[dict[str, Any]] = []
        method_all_tasks: dict[str, dict[str, float]] = {}
        method_train_tasks: dict[str, dict[str, float]] = {}
        method_holdout_tasks: dict[str, dict[str, float]] = {}

        for method in common_methods:
            payloads = [valid_by_ds[ds][method] for ds in ds_tuple]
            regimes = [str(p.get("regime") or "unknown") for p in payloads]
            if len(set(regimes)) > 1:
                reg_detail = ", ".join(f"{ds}={r!r}" for ds, r in zip(ds_tuple, regimes, strict=True))
                msg = f"{suite_id}/{method}: regime mismatch ({reg_detail})"
                regime_mismatches.append(msg)
                if strict_regime:
                    raise ValueError(msg)
                issues.append(
                    {
                        "dataset": suite_id,
                        "method": method,
                        "regime": " != ".join(sorted(set(regimes))),
                        "track": infer_track(method, regimes[0], payloads[0]),
                        "hardware_label": str(payloads[0].get("hardware_label") or "unknown"),
                        "status": "error",
                        "coverage_min": min(float(p.get("coverage_min") or 0.0) for p in payloads),
                        "error": msg,
                    }
                )
                continue

            r0 = regimes[0]
            per_task_all_avail: dict[str, float] = {}
            for ds, p in zip(ds_tuple, payloads, strict=True):
                per_task_all_avail.update(_task_scores(p, dataset_tasks(ds, "all")))
            per_task = {r: per_task_all_avail[r] for r in all_refs if r in per_task_all_avail}
            tr_scores = {r: per_task[r] for r in train_refs if r in per_task}
            ho_scores = {r: per_task[r] for r in holdout_refs if r in per_task}
            method_all_tasks[method] = per_task
            method_train_tasks[method] = tr_scores
            method_holdout_tasks[method] = ho_scores

            hws = []
            for p in payloads:
                h = str(p.get("hardware_label") or "unknown")
                if h not in hws:
                    hws.append(h)
            hw_combined = " / ".join(hws) if hws else "unknown"
            track = infer_track(method, r0, payloads[0])

            train_std, n_seeds_tr = _compute_multi_dataset_paired_seed_std(payloads, ds_tuple, "train", train_refs)
            holdout_std, n_seeds_ho = _compute_multi_dataset_paired_seed_std(
                payloads, ds_tuple, "holdout", holdout_refs
            )
            all_std, _ = _compute_multi_dataset_paired_seed_std(payloads, ds_tuple, "all", all_refs)
            n_seeds_eff = max(1, min(n_seeds_tr, n_seeds_ho))

            # Dataset-level means restricted to this suite's refs (important for compact / cross-domain suites)
            ds_tr_means: dict[str, float | None] = {}
            ds_ho_means: dict[str, float | None] = {}
            ds_all_means: dict[str, float | None] = {}
            for ds, p in zip(ds_tuple, payloads, strict=True):
                ds_tr_refs = [r for r in train_refs if r in set(dataset_tasks(ds, "all"))]
                ds_ho_refs = [r for r in holdout_refs if r in set(dataset_tasks(ds, "all"))]
                ds_all_refs_suite = ds_tr_refs + ds_ho_refs
                ds_tr_vals = [per_task[r] for r in ds_tr_refs if r in per_task]
                ds_ho_vals = [per_task[r] for r in ds_ho_refs if r in per_task]
                ds_all_vals = [per_task[r] for r in ds_all_refs_suite if r in per_task]
                ds_tr_means[ds] = float(np.mean(ds_tr_vals)) if ds_tr_vals else p.get("train_mean")
                ds_ho_means[ds] = float(np.mean(ds_ho_vals)) if ds_ho_vals else p.get("holdout_mean")
                ds_all_means[ds] = float(np.mean(ds_all_vals)) if ds_all_vals else p.get("all_mean")

            # Wall seconds summed over tasks included in this suite (exact for compact/cross-domain)
            suite_task_dicts = _task_dicts_for_refs(payloads, all_refs)
            if len(suite_task_dicts) == len(all_refs):
                wall_sec = round(sum(float(td.get("wall_seconds") or 0.0) for td in suite_task_dicts), 4)
            else:
                wall_sec = round(sum(float(p.get("wall_seconds") or 0.0) for p in payloads), 4)

            compliance = _extract_compliance_metadata(payloads, all_refs)
            track_label = resolve_track_label(method, track, payloads[0])

            row_obj: dict[str, Any] = {
                "method": method,
                "regime": r0,
                "track": track,
                "track_label": track_label,
                "is_causal_action_masked_fm": is_causal_action_masked_fm(method, payloads[0]),
                "hardware_label": hw_combined,
                "train_mean": float(np.mean(list(tr_scores.values()))) if len(tr_scores) == len(train_refs) else None,
                "train_std": train_std,
                "holdout_mean": float(np.mean(list(ho_scores.values())))
                if len(ho_scores) == len(holdout_refs)
                else None,
                "holdout_std": holdout_std,
                "all_mean": float(np.mean(list(per_task.values()))) if len(per_task) == len(all_refs) else None,
                "all_std": all_std,
                "n_seeds": n_seeds_eff,
                "dataset_train_means": ds_tr_means,
                "dataset_holdout_means": ds_ho_means,
                "dataset_all_means": ds_all_means,
                "wall_seconds": wall_sec,
                "coverage_min": min(float(p.get("coverage_min") or 0.0) for p in payloads),
                "is_online_tta": r0 == "R3_online",
                **compliance,
            }
            if is_v2:
                tr_tds = _task_dicts_for_refs(payloads, train_refs)
                ho_tds = _task_dicts_for_refs(payloads, holdout_refs)
                all_entries = _task_entries_for_refs(payloads, all_refs)
                tr_entries = _task_entries_for_refs(payloads, train_refs)
                ho_entries = _task_entries_for_refs(payloads, holdout_refs)

                pr_all = _aggregate_probes_from_tasks(suite_task_dicts)
                pr_tr = _aggregate_probes_from_tasks(tr_tds)
                pr_ho = _aggregate_probes_from_tasks(ho_tds)
                dg_all = _aggregate_diagnostics_from_tasks(suite_task_dicts)
                dg_tr = _aggregate_diagnostics_from_tasks(tr_tds)
                dg_ho = _aggregate_diagnostics_from_tasks(ho_tds)

                gate_all = evaluate_ecogym_gates_for_tasks(all_entries, suite_id=suite_id)
                gate_tr = evaluate_ecogym_gates_for_tasks(tr_entries, suite_id=suite_id)
                gate_ho = evaluate_ecogym_gates_for_tasks(ho_entries, suite_id=suite_id)
                within_wall = bool(compliance["within_judge_wall_limit"])

                row_obj["strata_train"] = _aggregate_strata_from_tasks(tr_tds)
                row_obj["strata_holdout"] = _aggregate_strata_from_tasks(ho_tds)
                row_obj["strata_all"] = _aggregate_strata_from_tasks(suite_task_dicts)
                row_obj["probes_all"] = pr_all
                row_obj["probes_train"] = pr_tr
                row_obj["probes_holdout"] = pr_ho
                row_obj["probe_pass_rate"] = pr_all.get("pass_rate") if isinstance(pr_all, Mapping) else None
                row_obj["probe_pass_rate_train"] = pr_tr.get("pass_rate") if isinstance(pr_tr, Mapping) else None
                row_obj["probe_pass_rate_holdout"] = pr_ho.get("pass_rate") if isinstance(pr_ho, Mapping) else None
                row_obj["task_avg_probe_pass_rate"] = gate_all["task_avg_probe_pass_rate"]
                row_obj["task_avg_probe_pass_rate_train"] = gate_tr["task_avg_probe_pass_rate"]
                row_obj["task_avg_probe_pass_rate_holdout"] = gate_ho["task_avg_probe_pass_rate"]
                row_obj["active_control_passed"] = (
                    pr_all.get("active_control_passed") if isinstance(pr_all, Mapping) else None
                )
                row_obj["active_control_total"] = (
                    pr_all.get("active_control_total") if isinstance(pr_all, Mapping) else None
                )
                row_obj["active_control_pass_rate"] = (
                    pr_all.get("active_control_pass_rate") if isinstance(pr_all, Mapping) else None
                )
                row_obj["active_control_pass_rate_train"] = (
                    pr_tr.get("active_control_pass_rate") if isinstance(pr_tr, Mapping) else None
                )
                row_obj["active_control_pass_rate_holdout"] = (
                    pr_ho.get("active_control_pass_rate") if isinstance(pr_ho, Mapping) else None
                )
                row_obj["task_avg_active_control_pass_rate"] = gate_all["task_avg_active_control_pass_rate"]
                row_obj["task_avg_active_control_pass_rate_train"] = gate_tr["task_avg_active_control_pass_rate"]
                row_obj["task_avg_active_control_pass_rate_holdout"] = gate_ho["task_avg_active_control_pass_rate"]
                row_obj["diagnostics_all"] = dg_all
                row_obj["diagnostics_train"] = dg_tr
                row_obj["diagnostics_holdout"] = dg_ho
                row_obj["diagnostic_violation_rate"] = (
                    dg_all.get("mean_violation_rate") if isinstance(dg_all, Mapping) else None
                )
                row_obj["diagnostic_max_violation_rate"] = (
                    dg_all.get("max_violation_rate") if isinstance(dg_all, Mapping) else None
                )
                row_obj["gate_all"] = gate_all
                row_obj["gate_train"] = gate_tr
                row_obj["gate_holdout"] = gate_ho
                row_obj["gate_feasible"] = gate_all["gate_feasible"]
                row_obj["gate_status"] = gate_all["gate_status"]
                row_obj["gate_reasons"] = gate_all["gate_reasons"]
                row_obj["gate_feasible_train"] = gate_tr["gate_feasible"]
                row_obj["gate_status_train"] = gate_tr["gate_status"]
                row_obj["gate_reasons_train"] = gate_tr["gate_reasons"]
                row_obj["gate_feasible_holdout"] = gate_ho["gate_feasible"]
                row_obj["gate_status_holdout"] = gate_ho["gate_status"]
                row_obj["gate_reasons_holdout"] = gate_ho["gate_reasons"]
                row_obj["gate_feasible_both_splits"] = bool(
                    gate_tr["gate_feasible"] and gate_ho["gate_feasible"] and gate_all["gate_feasible"]
                )
                row_obj["tier"] = _classify_tier(r0, gate_all["gate_feasible"], within_wall)
                row_obj["holdout_tier"] = _classify_tier(r0, gate_ho["gate_feasible"], within_wall)
            rows.append(row_obj)

        rows.sort(key=lambda r: (r["train_mean"] if r["train_mean"] is not None else -999.0), reverse=True)

        # Attach conditioning lift vs past_only_expert_equal_history and delta vs expert_equal_history
        past_ref = next((r for r in rows if r["method"] == "past_only_expert_equal_history"), None)
        exp_ref = next((r for r in rows if r["method"] == "expert_equal_history"), None)
        if is_v2:
            for r in rows:
                for split_k in ("train", "holdout", "all"):
                    mv = r.get(f"{split_k}_mean")
                    pv = past_ref.get(f"{split_k}_mean") if past_ref else None
                    ev = exp_ref.get(f"{split_k}_mean") if exp_ref else None
                    r[f"delta_vs_past_only_{split_k}"] = (
                        round(float(mv) - float(pv), 6) if mv is not None and pv is not None else None
                    )
                    r[f"delta_vs_expert_{split_k}"] = (
                        round(float(mv) - float(ev), 6) if mv is not None and ev is not None else None
                    )

        # Group by Four-Track taxonomy
        tracks_breakdown: dict[str, list[dict[str, Any]]] = {t: [] for t in TRACK_ORDER}
        for r in rows:
            tracks_breakdown.setdefault(r["track"], []).append(r)

        exp_all = method_all_tasks.get("expert_equal_history")
        exp_train = method_train_tasks.get("expert_equal_history")
        past_all = method_all_tasks.get("past_only_expert_equal_history")
        past_train = method_train_tasks.get("past_only_expert_equal_history")
        vs_expert_all: dict[str, dict[str, Any]] = {}
        vs_expert_train: dict[str, dict[str, Any]] = {}
        vs_past_only_all: dict[str, dict[str, Any]] = {}
        vs_past_only_train: dict[str, dict[str, Any]] = {}
        vs_milestones: dict[str, dict[str, dict[str, Any]]] = {}

        for row in rows:
            m = row["method"]
            if exp_all and m != "expert_equal_history":
                vs_expert_all[m] = paired_task_comparison(method_all_tasks[m], exp_all)
            if exp_train and m != "expert_equal_history":
                vs_expert_train[m] = paired_task_comparison(method_train_tasks[m], exp_train)
            if past_all and m != "past_only_expert_equal_history":
                vs_past_only_all[m] = paired_task_comparison(method_all_tasks[m], past_all)
            if past_train and m != "past_only_expert_equal_history":
                vs_past_only_train[m] = paired_task_comparison(method_train_tasks[m], past_train)

        for ms in milestones.get(suite_id, []):
            if ms.per_task:
                comp_map: dict[str, dict[str, Any]] = {}
                for row in rows:
                    m = row["method"]
                    comp_map[m] = paired_task_comparison(method_train_tasks[m], ms.per_task)
                vs_milestones[ms.name] = comp_map

        suite_blk: dict[str, Any] = {
            "suite": suite_id,
            "domain": sinfo["domain"],
            **({"isolation_status": sinfo["isolation_status"]} if sinfo.get("isolation_status") else {}),
            "datasets": list(ds_tuple),
            "n_train": len(train_refs),
            "n_holdout": len(holdout_refs),
            "methods": rows,
            "tracks": {t: tracks_breakdown.get(t, []) for t in TRACK_ORDER},
            "milestones": [asdict(ms) for ms in milestones.get(suite_id, [])],
            "vs_expert_all": vs_expert_all,
            "vs_expert_train": vs_expert_train,
            "vs_milestones": vs_milestones,
        }
        if is_v2:
            suite_blk["vs_past_only_all"] = vs_past_only_all
            suite_blk["vs_past_only_train"] = vs_past_only_train
            suite_blk["gate_feasible_methods"] = sorted(
                [r for r in rows if r.get("gate_feasible") is True],
                key=lambda r: (r["all_mean"] if r.get("all_mean") is not None else -999.0),
                reverse=True,
            )
            suite_blk["tier1_r2_static_gate_feasible"] = sorted(
                [r for r in rows if r.get("tier") == "tier1_r2_static_feasible"],
                key=lambda r: (r["all_mean"] if r.get("all_mean") is not None else -999.0),
                reverse=True,
            )
            suite_blk["tier2_r3_online_tta"] = sorted(
                [r for r in rows if r.get("tier") == "tier2_r3_online_tta"],
                key=lambda r: (r["all_mean"] if r.get("all_mean") is not None else -999.0),
                reverse=True,
            )
            suite_blk["tier3_gate_infeasible"] = sorted(
                [r for r in rows if r.get("tier") == "tier3_gate_infeasible"],
                key=lambda r: (r["all_mean"] if r.get("all_mean") is not None else -999.0),
                reverse=True,
            )
            suite_blk["tier1_r2_static_holdout_gate_feasible"] = sorted(
                [r for r in rows if r.get("holdout_tier") == "tier1_r2_static_feasible" and r.get("holdout_mean") is not None],
                key=lambda r: float(r["holdout_mean"]),
                reverse=True,
            )
        suite_summaries[suite_id] = suite_blk

    # Per-dataset tables (full complete + partial/smoke subset rows)
    dataset_summaries: dict[str, dict[str, Any]] = {}
    for ds in active_datasets:
        dinfo = ALL_DATASET_TASKS[ds]
        exp_payload = valid_by_ds[ds].get("expert_equal_history")
        exp_all_mean = exp_payload.get("all_mean") if exp_payload else None
        exp_train_mean = exp_payload.get("train_mean") if exp_payload else None
        past_payload = valid_by_ds[ds].get("past_only_expert_equal_history")
        past_all_mean = past_payload.get("all_mean") if past_payload else None

        def _row_from_payload(method: str, payload: Mapping[str, Any], *, partial: bool) -> dict[str, Any]:
            all_refs = dataset_tasks(ds, "all")
            ts = _task_scores(payload, all_refs)
            tr_refs = dataset_tasks(ds, "train")
            ho_refs = dataset_tasks(ds, "holdout")
            tr_vals = [ts[r] for r in tr_refs if r in ts]
            ho_vals = [ts[r] for r in ho_refs if r in ts]
            all_vals = [ts[r] for r in all_refs if r in ts]

            all_mean = payload.get("all_mean") if not partial else (float(np.mean(all_vals)) if all_vals else None)
            train_mean = payload.get("train_mean") if not partial else (float(np.mean(tr_vals)) if tr_vals else None)
            holdout_mean = payload.get("holdout_mean") if not partial else (float(np.mean(ho_vals)) if ho_vals else None)
            reg = str(payload.get("regime") or "unknown")
            tr_std, n_seeds = _extract_seed_stats(payload, "train")
            ho_std, _ = _extract_seed_stats(payload, "holdout")
            all_std, _ = _extract_seed_stats(payload, "all")
            ds_track = infer_track(method, reg, payload)
            ds_compliance = _extract_compliance_metadata([payload], list(ts.keys()))
            row_dict: dict[str, Any] = {
                "method": method,
                "regime": reg,
                "track": ds_track,
                "track_label": resolve_track_label(method, ds_track, payload),
                "is_causal_action_masked_fm": is_causal_action_masked_fm(method, payload),
                "hardware_label": payload.get("hardware_label", "unknown"),
                "train_mean": train_mean,
                "train_std": tr_std,
                "holdout_mean": holdout_mean,
                "holdout_std": ho_std,
                "all_mean": all_mean,
                "all_std": all_std,
                "n_seeds": n_seeds,
                "n_tasks_ok": len(ts),
                "n_tasks_total": len(all_refs),
                "partial": partial,
                "delta_vs_expert_all": (
                    float(all_mean) - float(exp_all_mean)
                    if all_mean is not None and exp_all_mean is not None
                    else None
                ),
                "delta_vs_expert_train": (
                    float(train_mean) - float(exp_train_mean)
                    if train_mean is not None and exp_train_mean is not None
                    else None
                ),
                "horizons_all": (payload.get("horizon_means") or {}).get("all") or {},
                "targets_all": (payload.get("target_means") or {}).get("all") or {},
                "coverage_min": payload.get("coverage_min"),
                "wall_seconds": payload.get("wall_seconds"),
                "task_scores": ts,
                "is_online_tta": reg == "R3_online",
                **ds_compliance,
            }
            if is_v2:
                tds_all = _task_dicts_for_refs([payload], list(ts.keys()))
                tr_ok_refs = [r for r in tr_refs if r in ts]
                ho_ok_refs = [r for r in ho_refs if r in ts]
                tds_tr = _task_dicts_for_refs([payload], tr_ok_refs)
                tds_ho = _task_dicts_for_refs([payload], ho_ok_refs)
                entries_all = _task_entries_for_refs([payload], list(ts.keys()))
                entries_tr = _task_entries_for_refs([payload], tr_ok_refs)
                entries_ho = _task_entries_for_refs([payload], ho_ok_refs)

                pr_cached = (payload.get("probe_summary") or {}).get("all")
                pr_all = _aggregate_probes_from_tasks(tds_all) or pr_cached
                pr_tr = _aggregate_probes_from_tasks(tds_tr) if tds_tr else None
                pr_ho = _aggregate_probes_from_tasks(tds_ho) if tds_ho else None
                dg_all = _aggregate_diagnostics_from_tasks(tds_all) or (payload.get("diagnostic_summary") or {}).get(
                    "all"
                )
                dg_tr = _aggregate_diagnostics_from_tasks(tds_tr) if tds_tr else None
                dg_ho = _aggregate_diagnostics_from_tasks(tds_ho) if tds_ho else None

                ds_suite_id = str(dinfo.get("suite") or "")
                gate_all = (
                    evaluate_ecogym_gates_for_tasks(entries_all, suite_id=ds_suite_id)
                    if entries_all
                    else evaluate_gate_feasibility(pr_all, dg_all)
                )
                gate_tr = evaluate_ecogym_gates_for_tasks(entries_tr, suite_id=ds_suite_id) if entries_tr else None
                gate_ho = evaluate_ecogym_gates_for_tasks(entries_ho, suite_id=ds_suite_id) if entries_ho else None
                within_wall = bool(ds_compliance["within_judge_wall_limit"])

                row_dict["strata_all"] = (payload.get("strata_means") or {}).get("all") or _aggregate_strata_from_tasks(
                    tds_all
                )
                row_dict["probes_all"] = pr_all
                row_dict["probes_train"] = pr_tr
                row_dict["probes_holdout"] = pr_ho
                row_dict["probe_pass_rate"] = pr_all.get("pass_rate") if isinstance(pr_all, Mapping) else None
                row_dict["task_avg_probe_pass_rate"] = gate_all.get("task_avg_probe_pass_rate")
                row_dict["active_control_passed"] = (
                    pr_all.get("active_control_passed") if isinstance(pr_all, Mapping) else None
                )
                row_dict["active_control_total"] = (
                    pr_all.get("active_control_total") if isinstance(pr_all, Mapping) else None
                )
                row_dict["active_control_pass_rate"] = (
                    pr_all.get("active_control_pass_rate") if isinstance(pr_all, Mapping) else None
                )
                row_dict["task_avg_active_control_pass_rate"] = gate_all.get("task_avg_active_control_pass_rate")
                row_dict["diagnostics_all"] = dg_all
                row_dict["diagnostics_train"] = dg_tr
                row_dict["diagnostics_holdout"] = dg_ho
                row_dict["diagnostic_violation_rate"] = (
                    dg_all.get("mean_violation_rate") if isinstance(dg_all, Mapping) else None
                )
                row_dict["diagnostic_max_violation_rate"] = (
                    dg_all.get("max_violation_rate") if isinstance(dg_all, Mapping) else None
                )
                row_dict["gate_all"] = gate_all
                row_dict["gate_train"] = gate_tr
                row_dict["gate_holdout"] = gate_ho
                row_dict["gate_feasible"] = gate_all["gate_feasible"]
                row_dict["gate_status"] = gate_all["gate_status"]
                row_dict["gate_reasons"] = gate_all["gate_reasons"]
                row_dict["gate_feasible_train"] = gate_tr["gate_feasible"] if gate_tr else None
                row_dict["gate_feasible_holdout"] = gate_ho["gate_feasible"] if gate_ho else None
                row_dict["tier"] = _classify_tier(reg, gate_all["gate_feasible"], within_wall)
                row_dict["holdout_tier"] = (
                    _classify_tier(reg, gate_ho["gate_feasible"], within_wall) if gate_ho else None
                )
                row_dict["delta_vs_past_only_all"] = (
                    float(all_mean) - float(past_all_mean)
                    if all_mean is not None and past_all_mean is not None
                    else None
                )
            return row_dict

        rows = [_row_from_payload(m, p, partial=False) for m, p in valid_by_ds[ds].items()]
        rows.sort(key=lambda r: (r["all_mean"] if r["all_mean"] is not None else -999.0), reverse=True)

        partial_rows = [_row_from_payload(m, p, partial=True) for m, p in partial_by_ds[ds].items()]
        partial_rows.sort(key=lambda r: (r["all_mean"] if r["all_mean"] is not None else -999.0), reverse=True)

        dataset_summaries[ds] = {
            "dataset": ds,
            "domain": dinfo["domain"],
            "suite": dinfo["suite"],
            "step": dinfo["step"],
            "horizons": list(dinfo["horizons"]),
            "targets": list(dinfo["targets"]),
            "train_tasks": list(dinfo["train"]),
            "holdout_tasks": list(dinfo["holdout"]),
            "methods": rows,
            "partial_methods": partial_rows,
        }

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": eff_protocol,
        "isolation_status": (
            "physically_well_disjoint"
            if eff_protocol == "v2_disjoint"
            else ("legacy_leaked_ood" if eff_protocol == "v2" else "v1_historical")
        ),
        "schema": RESULT_SCHEMA_VERSION_V3 if is_v2 else "ecogym.external_baseline/2",
        "stage": ALLOWED_STAGE,
        "results_dir": _display_path(res_dir),
        "synthetic_smoke": synthetic_smoke_detected,
        "stage_violations": stage_violations,
        "regime_mismatches": regime_mismatches,
        "hardware_seen": sorted(hardware_seen),
        "counts": {
            ds: {
                "total": len(raw[ds]),
                "valid_ok": len(valid_by_ds[ds]),
                "partial_ok": len(partial_by_ds[ds]),
                "non_ok": max(0, len(raw[ds]) - len(valid_by_ds[ds]) - len(partial_by_ds[ds])),
            }
            for ds in active_datasets
        },
        "suites": suite_summaries,
        "datasets": dataset_summaries,
        "issues": issues,
    }


def _short_ep(task_ref: str) -> str:
    if ":" in task_ref:
        return task_ref.split(":", 1)[1]
    defaults = {
        "greenhouse.agc2018.cucumber.climate@1": "AiCU",
        "greenhouse.agc2019.tomato.climate@1": "AICU",
        "microcosm.b1.community@1": "B1_T25_L0",
        "microcosm.b2.community@1": "B2_RD_N100",
        "greenhouse.agc2018.cucumber.control_climate@1": "AiCU",
        "greenhouse.agc2019.tomato.control_climate@1": "AICU",
        "microcosm.b1.control@1": "B1_MIXED",
        "microcosm.b2.control@1": "B2_MIXED",
        "microcosm.b1.control@2": "B1_POOLED",
        "microcosm.b2.control@2": "B2_POOLED",
    }
    return defaults.get(task_ref, task_ref)


def _render_markdown_v2(summary: Mapping[str, Any]) -> str:
    """Render Control World Model (``v2`` legacy ``@1`` & ``v2_disjoint`` ``@2`` / Schema v3) summary."""
    proto = str(summary.get("protocol") or "v2")
    is_disjoint = proto == "v2_disjoint"
    active_datasets = list((summary.get("datasets") or {}).keys()) or list(datasets_for_protocol(proto))
    active_suites_map = summary.get("suites") or {}

    lines: list[str] = []
    if is_disjoint:
        lines.append(
            "# EcologyRSI-DSH External Baselines — Control World Model @2 Physically Well-Disjoint (`v2_disjoint` / Schema v3) Summary"
        )
    else:
        lines.append("# EcologyRSI-DSH External Baselines — Control World Model (v2 / Schema v3 · Legacy `@1`) Summary")
    lines.append("")
    lines.append(
        f"> **Generated (UTC)**: `{summary['generated_utc']}` | "
        f"**Protocol**: `{proto}` (`{summary.get('schema', RESULT_SCHEMA_VERSION_V3)}`, "
        f"`isolation_status={summary.get('isolation_status', 'unknown')}`) | "
        f"**Stage**: `{summary['stage']}` (strict zero-leakage; sealed `validation` / `final_test` untouched) | "
        f"**Hardware observed**: {', '.join(summary.get('hardware_seen') or ['none'])}"
    )
    lines.append("")

    if not is_disjoint:
        lines.append("> [!WARNING]")
        lines.append(f"> **LEGACY `@1` MICROCOSM SPLIT (`legacy_leaked_ood`)**: {LEGACY_V2_MICROCOSM_WARNING}")
        lines.append("")

    if summary.get("synthetic_smoke"):
        lines.append("> [!WARNING]")
        lines.append(
            "> **SYNTHETIC SMOKE DATA DETECTED**: Results in this directory include Tier-3 synthetic smoke fixtures for pipeline verification ONLY."
        )
        lines.append("")

    if summary.get("stage_violations"):
        lines.append("> [!CAUTION]")
        lines.append(f"> Stage violations detected: {', '.join(summary['stage_violations'])}")
        lines.append("")

    if summary.get("regime_mismatches"):
        lines.append("> [!CAUTION]")
        lines.append(
            f"> Cross-dataset regime mismatches excluded from suite tables: {'; '.join(summary['regime_mismatches'])}"
        )
        lines.append("")

    # Section 1: Inventory
    lines.append("## 1. Result Inventory & Coverage Audit (Control World Model)")
    lines.append("")
    lines.append(
        "| Dataset | Primary Suite | Isolation | Full Valid (`ok`, 100% cov) | Smoke / Partial (`ok` subset) | Skipped / Error | Total JSONs |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for ds in active_datasets:
        c = summary["counts"][ds]
        err_skip = max(0, c["total"] - c["valid_ok"] - c.get("partial_ok", 0))
        iso = ALL_DATASET_TASKS[ds].get("isolation_status") or "compartment_disjoint"
        lines.append(
            f"| `{ds}` | `{ALL_DATASET_TASKS[ds]['suite']}` | `{iso}` | {c['valid_ok']} | {c.get('partial_ok', 0)} | {err_skip} | {c['total']} |"
        )
    lines.append("")

    # Section 2: Control World Model Suite Leaderboards
    lines.append("## 2. Control World Model Suite Leaderboards (3-Tier Exact `ecogym` GatePolicy Parity)")
    lines.append("")
    lines.append(
        "> **Exact `ecogym` GatePolicy & 3-Tier Evaluation Protocol**: "
        "Every suite and split (**Train**, **Holdout**, **All**) is gated separately using "
        "`ecogym.evaluation.gates.evaluate_candidate_gates(GatePolicy.from_suite_gates(...), incumbent_is_naive_template=True)` "
        "(unweighted per-task `probe_pass_rate >= 70%`, automatic `50%` per-dataset-group floor when `>= 2` groups exist, "
        "zero-task active-control collapse veto, and `max pre-clip violation <= 5%`), plus the `70%` Active-Control protocol floor "
        "(`active_control_pass_rate >= 70%`) and `judge.Limits.total_seconds <= 1800s` per task per seed. "
        "Leaderboards are strictly separated into **Tier 1 (`R2_static` Gate-Feasible)**, "
        "**Tier 2 (`R3_online` TTA / test-time refitting)**, and **Tier 3 (Gate-Infeasible passive-only reference)**."
    )
    lines.append("")

    suite_order = (
        (
            "greenhouse.control.climate@1",
            "greenhouse.control.compact@1",
            "microcosm.control.world_model@2",
            "ecology.control.cross_domain@2",
        )
        if is_disjoint
        else (
            "greenhouse.control.climate@1",
            "greenhouse.control.compact@1",
            "microcosm.control.world_model@1",
            "ecology.control.cross_domain@1",
        )
    )
    for idx_num, suite_id in enumerate(suite_order, start=1):
        s = active_suites_map.get(suite_id)
        if not s:
            continue
        iso_badge = f" · `{s['isolation_status']}`" if s.get("isolation_status") else ""
        lines.append(f"### 2.{idx_num} Suite `{suite_id}` ({s['n_train']} train + {s['n_holdout']} holdout{iso_badge})")
        lines.append("")
        if not s["methods"]:
            lines.append("*No complete cross-dataset methods yet for this suite (see Section 4 for per-dataset results).*")
            lines.append("")
            continue

        is_gh = "greenhouse" in suite_id
        is_mc = "microcosm" in suite_id
        sorted_all = sorted(
            s["methods"],
            key=lambda r: (r["all_mean"] if r.get("all_mean") is not None else -999.0),
            reverse=True,
        )
        tier1_rows = list(s.get("tier1_r2_static_gate_feasible") or [])
        tier2_rows = list(s.get("tier2_r3_online_tta") or [])
        tier3_rows = list(s.get("tier3_gate_infeasible") or [])
        if not tier1_rows and not tier2_rows and not tier3_rows:
            tier1_rows = [
                r
                for r in sorted_all
                if r.get("regime") != "R3_online" and r.get("gate_feasible") is True and r.get("within_judge_wall_limit", True)
            ]
            tier2_rows = [r for r in sorted_all if r.get("regime") == "R3_online"]
            tier3_rows = [
                r
                for r in sorted_all
                if r.get("regime") != "R3_online" and not (r.get("gate_feasible") is True and r.get("within_judge_wall_limit", True))
            ]

        if is_gh:
            stratum_hdr = "Routine / Override"
            s_keys = ("routine", "override")
        elif is_mc:
            stratum_hdr = "Routine / Dilution Shock"
            s_keys = ("routine", "override")
        else:
            stratum_hdr = "Routine / Override-Shock"
            s_keys = ("routine", "override")

        # 2.x.A: Tier 1 — R2_static Gate-Feasible Leaderboard (Primary Apples-to-Apples)
        lines.append(
            f"#### 2.{idx_num}.A Tier 1 · `R2_static` Gate-Feasible Leaderboard — Primary Apples-to-Apples "
            f"({len(tier1_rows)}/{len(sorted_all)} static models pass exact `ecogym` GatePolicy, AC >= 70%, Wall <= 1800s)"
        )
        lines.append("")
        if tier1_rows:
            lines.append(
                f"| # | Method | Track | Regime | Train ({s['n_train']}) | Holdout ({s['n_holdout']}) | All | "
                f"Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Probe N |"
            )
            lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|")
            for rank, row in enumerate(tier1_rows, start=1):
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | {_fmt_regime_cell(str(row['regime']))} | "
                    f"{_fmt_score_pm(row.get('train_mean'), row.get('train_std'))} | "
                    f"{_fmt_score_pm(row.get('holdout_mean'), row.get('holdout_std'))} | "
                    f"{_fmt_score_pm(row.get('all_mean'), row.get('all_std'))} | "
                    f"{_fmt_score(row.get('delta_vs_past_only_all'), signed=True)} | "
                    f"{_fmt_probe_cell(row.get('probes_all'))} | "
                    f"{_fmt_active_control_cell(row.get('probes_all'))} | "
                    f"{_fmt_viol_cell(row.get('diagnostics_all'))} | {_fmt_gate_cell(row)} | "
                    f"{_fmt_split_gates_cell(row)} | {_fmt_wall_limit_cell(row)} | {_fmt_probe_n_cell(row)} |"
                )
            ho_fail_t1 = [r for r in tier1_rows if r.get("gate_feasible_holdout") is False]
            if ho_fail_t1:
                names_txt = ", ".join(
                    f"`{r['method']}` ({_fmt_gate_reasons_cell(r.get('gate_reasons_holdout'), max_len=70)})"
                    for r in ho_fail_t1
                )
                lines.append("")
                lines.append(
                    f"> [!NOTE]\n"
                    f"> **Holdout Gate Caveat**: Among Tier 1 All-task feasible models above, {names_txt} "
                    f"**FAIL** exact `ecogym` Holdout-only gates (`HO:✗`; see Table `2.{idx_num}.D` for strict Holdout-split gating)."
                )
        else:
            lines.append("*No `R2_static` methods satisfied exact `ecogym` causal, physical, and wall-time gates on this suite.*")
        lines.append("")

        # 2.x.B: Tier 2 — R3_online (Test-Time Adaptation / Refitting)
        lines.append(
            f"#### 2.{idx_num}.B Tier 2 · `R3_online` Test-Time Adaptation / Refitting — Separate Protocol ({len(tier2_rows)} methods)"
        )
        lines.append("")
        if is_mc and is_disjoint:
            lines.append(
                "> [!WARNING]\n"
                "> **Microcosm `@2` Online TTA Well-Ordering & Wall-Time Disclosure**: In `control_loader.py` (`ms_pairs`), "
                "the first `4/20` (B1) and `8/40` (B2) evaluation wells already cover `100%` of the unseen test environments, "
                "so `R3_online` test-time refitting converts the remaining **80% of OOD test wells into in-distribution data**. "
                "Moreover, single-seed wall times exceeding `judge.Limits.total_seconds = 1800s` (e.g., `TabICLv2_Online` up to `1888s/seed`) "
                "are non-compliant with the `ecogym` judge budget."
            )
            lines.append("")
        if tier2_rows:
            lines.append(
                f"| # | Method | Track | Regime | Train ({s['n_train']}) | Holdout ({s['n_holdout']}) | All | "
                f"Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Online Hook | Gate Failure Reason(s) |"
            )
            lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|")
            for rank, row in enumerate(tier2_rows, start=1):
                hook_txt = "`non-judge`" if row.get("uses_non_judge_online_probe_hook") else "`stream`"
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | {_fmt_regime_cell(str(row['regime']))} | "
                    f"{_fmt_score_pm(row.get('train_mean'), row.get('train_std'))} | "
                    f"{_fmt_score_pm(row.get('holdout_mean'), row.get('holdout_std'))} | "
                    f"{_fmt_score_pm(row.get('all_mean'), row.get('all_std'))} | "
                    f"{_fmt_probe_cell(row.get('probes_all'))} | "
                    f"{_fmt_active_control_cell(row.get('probes_all'))} | "
                    f"{_fmt_viol_cell(row.get('diagnostics_all'))} | {_fmt_gate_cell(row)} | "
                    f"{_fmt_split_gates_cell(row)} | {_fmt_wall_limit_cell(row)} | {hook_txt} | "
                    f"{_fmt_gate_reasons_cell(row.get('gate_reasons'))} |"
                )
        else:
            lines.append("*No `R3_online` (TTA) methods evaluated on this suite.*")
        lines.append("")

        # 2.x.C: Tier 3 — Gate-Infeasible (Passive-Only Upper Reference)
        lines.append(
            f"#### 2.{idx_num}.C Tier 3 · Gate-Infeasible — Passive-Only Upper Reference ({len(tier3_rows)} disqualified static methods)"
        )
        lines.append("")
        if tier3_rows:
            lines.append(
                f"| # | Method | Track | Regime | Train ({s['n_train']}) | Holdout ({s['n_holdout']}) | All | "
                f"{stratum_hdr} | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Max 1-Seed Wall | Gate Failure Reason(s) |"
            )
            lines.append("|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|")
            for rank, row in enumerate(tier3_rows, start=1):
                st_all = row.get("strata_all") or {}
                st_txt = f"{_fmt_score(st_all.get(s_keys[0]))} / {_fmt_score(st_all.get(s_keys[1]))}"
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | {_fmt_regime_cell(str(row['regime']))} | "
                    f"{_fmt_score_pm(row.get('train_mean'), row.get('train_std'))} | "
                    f"{_fmt_score_pm(row.get('holdout_mean'), row.get('holdout_std'))} | "
                    f"{_fmt_score_pm(row.get('all_mean'), row.get('all_std'))} | "
                    f"{st_txt} | {_fmt_probe_cell(row.get('probes_all'))} | "
                    f"{_fmt_active_control_cell(row.get('probes_all'))} | "
                    f"{_fmt_viol_cell(row.get('diagnostics_all'))} | {_fmt_gate_cell(row)} | "
                    f"{_fmt_wall_limit_cell(row)} | {_fmt_gate_reasons_cell(row.get('gate_reasons'))} |"
                )
        else:
            lines.append("*No gate-infeasible static methods on this suite.*")
        lines.append("")

        # 2.x.D: Unseen Holdout Ranking (STRICT Holdout-only probes, Active Ctrl, Viol & exact ecogym Holdout Gate)
        ho_rows = sorted(
            [r for r in s["methods"] if r.get("holdout_mean") is not None],
            key=lambda r: float(r["holdout_mean"]),
            reverse=True,
        )
        if ho_rows:
            ho_t1 = [r for r in ho_rows if r.get("holdout_tier") == "tier1_r2_static_feasible"]
            lines.append(
                f"#### 2.{idx_num}.D Unseen Holdout Ranking ({s['n_holdout']} holdout tasks · Strict Holdout-Split `ecogym` Gate; "
                f"{len(ho_t1)}/{len(ho_rows)} `R2_static` Holdout-Feasible)"
            )
            lines.append("")
            lines.append(
                "| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (HO) | Δ vs `expert_eq` (HO) | "
                "Probes (HO) | Active Ctrl (HO) | Pre-Clip Viol (HO) | Gate Status (HO) | Tier (HO) | Holdout Failure Reason(s) |"
            )
            lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|")
            for rank, row in enumerate(ho_rows, start=1):
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | {_fmt_regime_cell(str(row['regime']))} | "
                    f"{_fmt_score_pm(row.get('holdout_mean'), row.get('holdout_std'))} | "
                    f"{_fmt_score(row.get('delta_vs_past_only_holdout'), signed=True)} | "
                    f"{_fmt_score(row.get('delta_vs_expert_holdout'), signed=True)} | "
                    f"{_fmt_probe_cell(row.get('probes_holdout'))} | {_fmt_active_control_cell(row.get('probes_holdout'))} | "
                    f"{_fmt_viol_cell(row.get('diagnostics_holdout'))} | {_fmt_gate_cell(row, split='holdout')} | "
                    f"{_fmt_tier_cell(row, split='holdout')} | {_fmt_gate_reasons_cell(row.get('gate_reasons_holdout'))} |"
                )
            lines.append("")

        # 2.x.E: Track champions
        lines.append(f"#### 2.{idx_num}.E Best Method per Evaluation Track")
        lines.append("")
        lines.append(
            "| Evaluation Track | Best Gate-Feasible (All, <=1800s) | Best Holdout Gate-Feasible (HO, <=1800s) | Best Overall Passive (All) | Best Active Control Probes (All) |"
        )
        lines.append("|---|---|---|---|---|")
        for t_id in (TRACK_FOUNDATION, TRACK_R2_SCRATCH, TRACK_R3_ONLINE, TRACK_BUILTIN):
            t_rows = list((s.get("tracks") or {}).get(t_id) or [])
            if not t_rows:
                lines.append(f"| {TRACK_LABELS[t_id]} | — | — | — | — |")
                continue
            gf_t = [r for r in t_rows if r.get("gate_feasible") is True and r.get("within_judge_wall_limit", True)]
            gf_ho_t = [
                r
                for r in t_rows
                if r.get("gate_feasible_holdout") is True
                and r.get("within_judge_wall_limit", True)
                and r.get("holdout_mean") is not None
            ]
            b_gf = (
                max(gf_t, key=lambda r: float(r["all_mean"]) if r.get("all_mean") is not None else -999.0)
                if gf_t
                else None
            )
            b_gf_ho = max(gf_ho_t, key=lambda r: float(r["holdout_mean"])) if gf_ho_t else None
            b_all = max(t_rows, key=lambda r: float(r["all_mean"]) if r.get("all_mean") is not None else -999.0)
            ac_candidates = [r for r in t_rows if isinstance(r.get("active_control_pass_rate"), (int, float))]
            if ac_candidates:
                b_pr = max(
                    ac_candidates,
                    key=lambda r: (
                        float(r["active_control_pass_rate"]),
                        float(r.get("probe_pass_rate") or -1.0),
                        float(r.get("all_mean") or -999.0),
                    ),
                )
                pr_txt = f"`{b_pr['method']}` ({_fmt_active_control_cell(b_pr.get('probes_all'))})"
            else:
                pr_candidates = [r for r in t_rows if isinstance(r.get("probe_pass_rate"), (int, float))]
                b_pr = (
                    max(
                        pr_candidates,
                        key=lambda r: (float(r["probe_pass_rate"]), float(r.get("all_mean") or -999.0)),
                    )
                    if pr_candidates
                    else None
                )
                pr_txt = f"`{b_pr['method']}` ({_fmt_probe_cell(b_pr.get('probes_all'))})" if b_pr else "—"
            gf_txt = (
                f"`{b_gf['method']}` (`{_fmt_score_pm(b_gf.get('all_mean'), b_gf.get('all_std'))}`)"
                if b_gf
                else "*None feasible*"
            )
            gf_ho_txt = (
                f"`{b_gf_ho['method']}` (`{_fmt_score_pm(b_gf_ho.get('holdout_mean'), b_gf_ho.get('holdout_std'))}`)"
                if b_gf_ho
                else "*None feasible*"
            )
            lines.append(
                f"| {TRACK_LABELS[t_id]} | {gf_txt} | {gf_ho_txt} | "
                f"`{b_all['method']}` (`{_fmt_score_pm(b_all.get('all_mean'), b_all.get('all_std'))}`) | {pr_txt} |"
            )
        lines.append("")

    # Section 3: Paired Statistical Comparisons
    lines.append("## 3. Paired Statistical Comparisons (Known-Future Lift & Expert Comparison)")
    lines.append("")
    paired_suites = (
        ("greenhouse.control.climate@1", "microcosm.control.world_model@2", "ecology.control.cross_domain@2")
        if is_disjoint
        else ("greenhouse.control.climate@1", "microcosm.control.world_model@1", "ecology.control.cross_domain@1")
    )
    for idx_num, suite_id in enumerate(paired_suites, start=1):
        s = active_suites_map.get(suite_id)
        if not s or not s["methods"]:
            continue
        lines.append(f"### 3.{idx_num} `{suite_id}`")
        lines.append("")
        for ref_label, key in (
            ("`past_only_expert_equal_history` (Known-Future Conditioning Lift)", "vs_past_only_all"),
            ("`expert_equal_history` (Control-Aware Expert Reference)", "vs_expert_all"),
        ):
            comp = s.get(key) or {}
            if not comp:
                continue
            lines.append(f"#### Paired vs {ref_label} (all {s['n_train'] + s['n_holdout']} tasks)")
            lines.append("")
            lines.append("| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |")
            lines.append("|---|---|---|---:|---:|---:|---|---|---:|---:|")
            for row in sorted(
                s["methods"],
                key=lambda r: (r["all_mean"] if r.get("all_mean") is not None else -999.0),
                reverse=True,
            ):
                m = row["method"]
                if m not in comp:
                    continue
                st = comp[m]
                lines.append(
                    f"| `{m}` | {row.get('track_label', '—')} | {_fmt_gate_cell(row)} | {st['n']} | {_fmt_score(st['mean_delta'], signed=True)} | "
                    f"{_fmt_score(st['hl_delta'], signed=True)} | {_fmt_ci(st.get('signed_rank_ci'))} | "
                    f"{_fmt_ci(st.get('t_ci'))} | {_fmt_p(st.get('wilcoxon_p'))} | "
                    f"{st['wins']}/{st['losses']}/{st['ties']} |"
                )
            lines.append("")

    # Section 4: Per-Dataset Detailed Leaderboards
    lines.append("## 4. Per-Dataset Detailed Leaderboards (Control World Model Datasets)")
    lines.append("")
    for idx, ds in enumerate(active_datasets, start=1):
        d = summary["datasets"][ds]
        horizons = d["horizons"]
        unit = "h" if d["step"] == "1h" else "d"
        h_label = "/".join(f"{h}{unit}" for h in horizons)
        lines.append(f"### 4.{idx} `{ds}` ({len(d['train_tasks'])} train + {len(d['holdout_tasks'])} holdout)")
        lines.append("")
        if d["methods"]:
            s_keys = ("routine", "override")
            s_hdr = "Routine / Override" if d["domain"] == "greenhouse" else "Routine / Dilution"
            lines.append(
                f"| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | {s_hdr} | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Horizons ({h_label}) | Max 1-Seed Wall | Probe N |"
            )
            lines.append("|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|---|")
            for rank, row in enumerate(d["methods"], start=1):
                st_all = row.get("strata_all") or {}
                st_txt = f"{_fmt_score(st_all.get(s_keys[0]))} / {_fmt_score(st_all.get(s_keys[1]))}"
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | {_fmt_regime_cell(str(row['regime']))} | "
                    f"{_fmt_score_pm(row['train_mean'], row.get('train_std'))} | "
                    f"{_fmt_score_pm(row['holdout_mean'], row.get('holdout_std'))} | "
                    f"{_fmt_score_pm(row['all_mean'], row.get('all_std'))} | "
                    f"{_fmt_score(row.get('delta_vs_past_only_all'), signed=True)} | "
                    f"{st_txt} | {_fmt_probe_cell(row.get('probes_all'))} | "
                    f"{_fmt_active_control_cell(row.get('probes_all'))} | "
                    f"{_fmt_viol_cell(row.get('diagnostics_all'))} | {_fmt_gate_cell(row)} | "
                    f"{_fmt_split_gates_cell(row)} | {_fmt_horizons(row['horizons_all'], horizons)} | "
                    f"{_fmt_wall_limit_cell(row)} | {_fmt_probe_n_cell(row)} |"
                )
            lines.append("")

            all_refs = d["train_tasks"] + d["holdout_tasks"]
            ep_headers = [f"{_short_ep(r)}*" if r in d["holdout_tasks"] else _short_ep(r) for r in all_refs]
            lines.append("#### Per-Episode Scores (`*` = holdout)")
            lines.append("")
            lines.append("| Method | " + " | ".join(ep_headers) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(ep_headers)) + "|")
            for row in d["methods"]:
                ts = row["task_scores"]
                vals = [_fmt_score(ts.get(r)) for r in all_refs]
                lines.append(f"| `{row['method']}` | " + " | ".join(vals) + " |")
            lines.append("")
        elif d.get("partial_methods"):
            lines.append("#### Smoke / Subset Evaluation Results (partial task coverage)")
            lines.append("")
            lines.append("| # | Method | Track | Regime | Tasks OK | Mean Score | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Cov | Wall |")
            lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
            for rank, row in enumerate(d["partial_methods"], start=1):
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | {_fmt_regime_cell(str(row['regime']))} | "
                    f"{row['n_tasks_ok']}/{row['n_tasks_total']} | {_fmt_score_pm(row['all_mean'], row.get('all_std'))} | "
                    f"{_fmt_probe_cell(row.get('probes_all'))} | {_fmt_active_control_cell(row.get('probes_all'))} | "
                    f"{_fmt_viol_cell(row.get('diagnostics_all'))} | {_fmt_gate_cell(row)} | "
                    f"{row['coverage_min']:.3f} | {_fmt_sec(row['wall_seconds'])} |"
                )
            lines.append("")
        else:
            lines.append('*No complete or partial valid (`status == "ok"`, 100% coverage) method results yet.*')
            lines.append("")

    # Section 5: Audit
    lines.append("## 5. Skipped, Partial, or Failed Methods Audit")
    lines.append("")
    issues = summary.get("issues") or []
    if not issues:
        lines.append('All recorded result JSONs completed with `status == "ok"` and `100%` coverage.')
    else:
        lines.append("| Dataset | Method | Track | Regime | Hardware | Status | Min Cov | Reason / Error |")
        lines.append("|---|---|---|---|---|---|---:|---|")
        for item in issues:
            cov = item.get("coverage_min")
            cov_str = f"{cov:.3f}" if isinstance(cov, (int, float)) else "—"
            err = str(item.get("error") or "").replace("\n", " ").replace("|", "\\|")[:220]
            lines.append(
                f"| `{item['dataset']}` | `{item['method']}` | {TRACK_SHORT.get(item.get('track', ''), '—')} | "
                f"`{item['regime']}` | {item['hardware_label']} | `{item['status']}` | {cov_str} | {err} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_markdown(summary: Mapping[str, Any]) -> str:
    """Render ``BENCHMARK_SUMMARY.md`` with Four-Track taxonomy and strict Train/Holdout separation."""
    if is_v2_protocol(str(summary.get("protocol") or "v1")):
        return _render_markdown_v2(summary)
    lines: list[str] = []
    lines.append("# EcologyRSI-DSH External Baselines Benchmark Summary")
    lines.append("")
    lines.append(
        f"> **Generated (UTC)**: `{summary['generated_utc']}` | "
        f"**Stage**: `{summary['stage']}` (strict zero-leakage; sealed `validation` / `final_test` untouched) | "
        f"**Hardware observed**: {', '.join(summary.get('hardware_seen') or ['none'])}"
    )
    lines.append("")

    if summary.get("synthetic_smoke"):
        lines.append("> [!WARNING]")
        lines.append("> **SYNTHETIC SMOKE DATA DETECTED**: Results in this directory include Tier-3 synthetic smoke fixtures for pipeline verification ONLY. Do NOT compare against real AGC benchmark scores.")
        lines.append("")

    if summary.get("stage_violations"):
        lines.append("> [!CAUTION]")
        lines.append(f"> Stage violations detected: {', '.join(summary['stage_violations'])}")
        lines.append("")

    if summary.get("regime_mismatches"):
        lines.append("> [!CAUTION]")
        lines.append(f"> Cross-dataset regime mismatches excluded from suite tables: {'; '.join(summary['regime_mismatches'])}")
        lines.append("")

    # Section 1: Inventory
    lines.append("## 1. Result Inventory & Coverage Audit")
    lines.append("")
    lines.append("| Dataset | Suite | Full Valid (`ok`, 100% cov) | Smoke / Partial (`ok` subset) | Skipped / Error | Total JSONs |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for ds in ALL_DATASETS:
        c = summary["counts"][ds]
        err_skip = max(0, c["total"] - c["valid_ok"] - c.get("partial_ok", 0))
        lines.append(
            f"| `{ds}` | `{DATASET_TASKS[ds]['suite']}` | {c['valid_ok']} | {c.get('partial_ok', 0)} | {err_skip} | {c['total']} |"
        )
    lines.append("")

    # Section 2: Four-Track Suite-Level Leaderboards (Train vs Holdout strictly separated)
    lines.append("## 2. Four-Track Suite Leaderboards (Strict Train vs Holdout Separation)")
    lines.append("")
    lines.append(
        "> **Four-Track Taxonomy**: "
        "**Track I** = Pretrained Zero-Shot/ICL Foundation Models · "
        "**Track II** = Single-Task `R2_static` From-Scratch · "
        "**Track III** = Causal Streaming `R3_online` · "
        "**Track IV** = Cross-Task Self-Evolved Harness. "
        "Milestones without holdout evaluation are explicitly marked `N/A (train-only)`."
    )
    lines.append("")

    for suite_id in ("greenhouse.wide.climate@2", "microcosm.community@1"):
        s = summary["suites"][suite_id]
        ds0, ds1 = s["datasets"]
        ds0_short = "2018 (4 tr)" if ds0 == "agc_cucumber_2018" else "B1 (3 tr)"
        ds1_short = "2019 (4 tr)" if ds1 == "agc_tomato_2019" else "B2 (5 tr)"
        idx_num = 1 if "greenhouse" in suite_id else 2
        lines.append(f"### 2.{idx_num} Suite `{suite_id}` ({s['n_train']} train + {s['n_holdout']} holdout)")
        lines.append("")

        if not s["methods"]:
            lines.append("*No complete two-dataset methods yet for this suite (see Section 4 for single-dataset or smoke/partial results).*")
            lines.append("")
            continue

        exp_row = next((r for r in s["methods"] if r["method"] == "expert_equal_history"), None)
        exp_tr = exp_row["train_mean"] if exp_row else None
        exp_ho = exp_row["holdout_mean"] if exp_row else None

        # 2.x.A: Train Split Leaderboard (same N train tasks across all 4 tracks)
        lines.append(f"#### 2.{idx_num}.A Train Split Leaderboard ({s['n_train']} train tasks)")
        lines.append("")
        combined_train: list[dict[str, Any]] = []
        for ms in s["milestones"]:
            combined_train.append(
                {
                    "method": f"**{ms['name']}**",
                    "track": TRACK_SHORT[TRACK_EVO],
                    "regime": ms["regime"],
                    "hardware": ms["hardware_label"],
                    "train": ms["train_mean"],
                    "train_std": None,
                    "holdout": ms.get("holdout_mean"),
                    "holdout_std": None,
                    "d0": (ms.get("dataset_train_means") or {}).get(ds0),
                    "d1": (ms.get("dataset_train_means") or {}).get(ds1),
                    "wall": None,
                    "is_evo": True,
                }
            )
        for row in s["methods"]:
            combined_train.append(
                {
                    "method": f"`{row['method']}`",
                    "track": row.get("track_label", TRACK_SHORT.get(row.get("track", ""), row.get("regime", ""))),
                    "regime": row["regime"],
                    "hardware": row["hardware_label"],
                    "train": row["train_mean"],
                    "train_std": row.get("train_std"),
                    "holdout": row["holdout_mean"],
                    "holdout_std": row.get("holdout_std"),
                    "d0": (row.get("dataset_train_means") or {}).get(ds0),
                    "d1": (row.get("dataset_train_means") or {}).get(ds1),
                    "wall": row["wall_seconds"],
                    "is_evo": False,
                }
            )
        combined_train.sort(key=lambda x: (x["train"] if x["train"] is not None else -999.0), reverse=True)

        lines.append(
            f"| Method | Track | Regime | Hardware | Train ({s['n_train']}) | {ds0_short} | {ds1_short} | "
            f"Δ vs `expert_eq` (tr) | Holdout ({s['n_holdout']}) | Wall |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for item in combined_train:
            delta_exp = (
                float(item["train"]) - float(exp_tr)
                if item["train"] is not None and exp_tr is not None
                else None
            )
            ho_missing = "N/A (train-only)" if item["is_evo"] else "—"
            lines.append(
                f"| {item['method']} | {item['track']} | `{item['regime']}` | {item['hardware']} | "
                f"{_fmt_score_pm(item['train'], item['train_std'])} | {_fmt_score(item['d0'])} | {_fmt_score(item['d1'])} | "
                f"{_fmt_score(delta_exp, signed=True)} | "
                f"{_fmt_score_pm(item['holdout'], item['holdout_std'], missing=ho_missing)} | {_fmt_sec(item['wall'])} |"
            )
        lines.append("")

        # 2.x.B: Holdout-Only Leaderboard (strictly methods with actual holdout evaluation)
        ho_items = [it for it in combined_train if it["holdout"] is not None]
        if ho_items:
            ho_items.sort(key=lambda x: float(x["holdout"]), reverse=True)
            lines.append(f"#### 2.{idx_num}.B Holdout Split Leaderboard ({s['n_holdout']} unseen holdout tasks — train-only milestones excluded)")
            lines.append("")
            lines.append(f"| Rank | Method | Track | Regime | Holdout ({s['n_holdout']}) | Δ vs `expert_eq` (ho) | Train ({s['n_train']}) |")
            lines.append("|---:|---|---|---|---:|---:|---:|")
            for rank, item in enumerate(ho_items, start=1):
                d_ho = (
                    float(item["holdout"]) - float(exp_ho)
                    if item["holdout"] is not None and exp_ho is not None
                    else None
                )
                lines.append(
                    f"| {rank} | {item['method']} | {item['track']} | `{item['regime']}` | "
                    f"{_fmt_score_pm(item['holdout'], item['holdout_std'])} | {_fmt_score(d_ho, signed=True)} | "
                    f"{_fmt_score_pm(item['train'], item['train_std'])} |"
                )
            lines.append("")

        # 2.x.C: Track Champions Summary
        lines.append(f"#### 2.{idx_num}.C Best Method per Evaluation Track")
        lines.append("")
        lines.append(f"| Evaluation Track | Best on Train ({s['n_train']}) | Best on Holdout ({s['n_holdout']}) |")
        lines.append("|---|---|---|")
        for t_id in TRACK_ORDER:
            t_rows = list((s.get("tracks") or {}).get(t_id) or [])
            if t_id == TRACK_EVO:
                ms_tr = [m for m in s["milestones"] if m.get("train_mean") is not None]
                ms_ho = [m for m in s["milestones"] if m.get("holdout_mean") is not None]
                b_tr = max(ms_tr, key=lambda m: float(m["train_mean"])) if ms_tr else None
                b_ho = max(ms_ho, key=lambda m: float(m["holdout_mean"])) if ms_ho else None
                tr_txt = f"**{b_tr['name']}** (`{b_tr['train_mean']:.4f}`)" if b_tr else "—"
                ho_txt = f"**{b_ho['name']}** (`{b_ho['holdout_mean']:.4f}`)" if b_ho else "N/A (train-only)"
                lines.append(f"| {TRACK_LABELS[t_id]} | {tr_txt} | {ho_txt} |")
                continue
            if not t_rows:
                lines.append(f"| {TRACK_LABELS[t_id]} | — | — |")
                continue
            b_tr = max(t_rows, key=lambda r: float(r["train_mean"]) if r["train_mean"] is not None else -999.0)
            b_ho = max(t_rows, key=lambda r: float(r["holdout_mean"]) if r["holdout_mean"] is not None else -999.0)
            lines.append(
                f"| {TRACK_LABELS[t_id]} | `{b_tr['method']}` (`{_fmt_score_pm(b_tr['train_mean'], b_tr.get('train_std'))}`) | "
                f"`{b_ho['method']}` (`{_fmt_score_pm(b_ho['holdout_mean'], b_ho.get('holdout_std'))}`) |"
            )
        lines.append("")

        for ms in s["milestones"]:
            if ms.get("note"):
                lines.append(f"- **{ms['name']}**: {ms['note']} *(source: `{ms['source']}`)*")
        lines.append("")

    # Section 3: Paired Statistical Comparisons
    lines.append("## 3. Paired Statistical Comparisons (`ecogym.evaluation.suite` Wilcoxon / Hodges-Lehmann / Paired-t)")
    lines.append("")
    for suite_id in ("greenhouse.wide.climate@2", "microcosm.community@1"):
        s = summary["suites"][suite_id]
        lines.append(f"### 3.{1 if 'greenhouse' in suite_id else 2} `{suite_id}`")
        lines.append("")
        if not s["methods"]:
            lines.append("*Paired statistical tests require complete two-dataset suite results.*")
            lines.append("")
            continue

        vs_exp = s.get("vs_expert_all") or {}
        if vs_exp:
            lines.append(f"#### Paired vs `expert_equal_history` (all {s['n_train'] + s['n_holdout']} tasks)")
            lines.append("")
            lines.append("| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |")
            lines.append("|---|---|---:|---:|---:|---|---|---:|---:|")
            for row in s["methods"]:
                m = row["method"]
                if m not in vs_exp:
                    continue
                st = vs_exp[m]
                lines.append(
                    f"| `{m}` | {row.get('track_label', '—')} | {st['n']} | {_fmt_score(st['mean_delta'], signed=True)} | "
                    f"{_fmt_score(st['hl_delta'], signed=True)} | {_fmt_ci(st.get('signed_rank_ci'))} | "
                    f"{_fmt_ci(st.get('t_ci'))} | {_fmt_p(st.get('wilcoxon_p'))} | "
                    f"{st['wins']}/{st['losses']}/{st['ties']} |"
                )
            lines.append("")

        vs_ms = s.get("vs_milestones") or {}
        for ms_name, comp_map in vs_ms.items():
            if not comp_map or "Gen 0" in ms_name:
                continue
            lines.append(f"#### Paired vs `{ms_name}` ({s['n_train']} training tasks; negative Δ = evolution leads)")
            lines.append("")
            lines.append("| External Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |")
            lines.append("|---|---|---:|---:|---:|---|---|---:|---:|")
            for row in s["methods"]:
                m = row["method"]
                if m not in comp_map:
                    continue
                st = comp_map[m]
                lines.append(
                    f"| `{m}` | {row.get('track_label', '—')} | {st['n']} | {_fmt_score(st['mean_delta'], signed=True)} | "
                    f"{_fmt_score(st['hl_delta'], signed=True)} | {_fmt_ci(st.get('signed_rank_ci'))} | "
                    f"{_fmt_ci(st.get('t_ci'))} | {_fmt_p(st.get('wilcoxon_p'))} | "
                    f"{st['wins']}/{st['losses']}/{st['ties']} |"
                )
            lines.append("")

    # Section 4: Per-Dataset Leaderboards & Smoke/Partial Subset Results
    lines.append("## 4. Per-Dataset Detailed Leaderboards")
    lines.append("")
    for idx, ds in enumerate(ALL_DATASETS, start=1):
        d = summary["datasets"][ds]
        horizons = d["horizons"]
        unit = "h" if d["step"] == "1h" else "d"
        h_label = "/".join(f"{h}{unit}" for h in horizons)
        lines.append(f"### 4.{idx} `{ds}` ({len(d['train_tasks'])} train + {len(d['holdout_tasks'])} holdout)")
        lines.append("")
        if d["methods"]:
            lines.append(
                f"| # | Method | Track | Regime | Hardware | Train | Holdout | All | Horizons ({h_label}) | Cov | Wall | Δ vs `expert_eq` |"
            )
            lines.append("|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|")
            for rank, row in enumerate(d["methods"], start=1):
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | `{row['regime']}` | {row['hardware_label']} | "
                    f"{_fmt_score_pm(row['train_mean'], row.get('train_std'))} | "
                    f"{_fmt_score_pm(row['holdout_mean'], row.get('holdout_std'))} | "
                    f"{_fmt_score_pm(row['all_mean'], row.get('all_std'))} | "
                    f"{_fmt_horizons(row['horizons_all'], horizons)} | {row['coverage_min']:.3f} | "
                    f"{_fmt_sec(row['wall_seconds'])} | {_fmt_score(row['delta_vs_expert_all'], signed=True)} |"
                )
            lines.append("")

            all_refs = d["train_tasks"] + d["holdout_tasks"]
            ep_headers = [
                f"{_short_ep(r)}*" if r in d["holdout_tasks"] else _short_ep(r) for r in all_refs
            ]
            lines.append("#### Per-Episode Scores (`*` = holdout)")
            lines.append("")
            lines.append("| Method | " + " | ".join(ep_headers) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(ep_headers)) + "|")
            for row in d["methods"]:
                ts = row["task_scores"]
                vals = [_fmt_score(ts.get(r)) for r in all_refs]
                lines.append(f"| `{row['method']}` | " + " | ".join(vals) + " |")
            lines.append("")
        elif d.get("partial_methods"):
            lines.append("#### Smoke / Subset Evaluation Results (partial task coverage)")
            lines.append("")
            lines.append("| # | Method | Track | Regime | Tasks OK | Mean Score | Cov | Wall |")
            lines.append("|---:|---|---|---|---:|---:|---:|---:|")
            for rank, row in enumerate(d["partial_methods"], start=1):
                lines.append(
                    f"| {rank} | `{row['method']}` | {row.get('track_label', '—')} | `{row['regime']}` | "
                    f"{row['n_tasks_ok']}/{row['n_tasks_total']} | {_fmt_score_pm(row['all_mean'], row.get('all_std'))} | "
                    f"{row['coverage_min']:.3f} | {_fmt_sec(row['wall_seconds'])} |"
                )
            lines.append("")
        else:
            lines.append('*No complete or partial valid (`status == "ok"`, 100% coverage) method results yet.*')
            lines.append("")

    # Section 5: Skipped / Partial / Failed Audit
    lines.append("## 5. Skipped, Partial, or Failed Methods Audit")
    lines.append("")
    issues = summary.get("issues") or []
    if not issues:
        lines.append('All recorded result JSONs completed with `status == "ok"` and `100%` coverage.')
    else:
        lines.append("| Dataset | Method | Track | Regime | Hardware | Status | Min Cov | Reason / Error |")
        lines.append("|---|---|---|---|---|---|---:|---|")
        for item in issues:
            cov = item.get("coverage_min")
            cov_str = f"{cov:.3f}" if isinstance(cov, (int, float)) else "—"
            err = str(item.get("error") or "").replace("\n", " ").replace("|", "\\|")[:220]
            lines.append(
                f"| `{item['dataset']}` | `{item['method']}` | {TRACK_SHORT.get(item.get('track', ''), '—')} | "
                f"`{item['regime']}` | {item['hardware_label']} | `{item['status']}` | {cov_str} | {err} |"
            )
    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def aggregate_and_write(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    protocol: str = "auto",
    output_md: str | Path | None = None,
    output_json: str | Path | None = None,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    v9_greenhouse_archive: Path | None = None,
    v9_microcosm_archive: Path | None = None,
    strict_regime: bool = False,
) -> dict[str, Any]:
    res_dir = Path(results_dir)
    summary = build_summary(
        res_dir,
        protocol=protocol,
        backup_dir=backup_dir,
        v9_greenhouse_archive=v9_greenhouse_archive,
        v9_microcosm_archive=v9_microcosm_archive,
        strict_regime=strict_regime,
    )
    md = render_markdown(summary)
    md_path = Path(output_md) if output_md is not None else res_dir / "BENCHMARK_SUMMARY.md"
    json_path = Path(output_json) if output_json is not None else res_dir / "benchmark_summary.json"
    _atomic_write_text(md_path, md)
    save_result_json(json_path, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate external baseline JSONs into Four-Track BENCHMARK_SUMMARY.md.")
    parser.add_argument(
        "--protocol",
        choices=("auto", "v1", "v2", "v2_disjoint"),
        default="auto",
        help=(
            "auto (detect from results dir), v1 (historical), "
            "v2 (legacy @1 Control World Model), or v2_disjoint (@2 physically well-disjoint)."
        ),
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--v9-greenhouse-archive", type=Path, default=None)
    parser.add_argument("--v9-microcosm-archive", type=Path, default=None)
    parser.add_argument("--strict-regime", action="store_true", help="Raise error on cross-dataset regime mismatch.")
    args = parser.parse_args(argv)

    res_dir = args.results_dir
    if res_dir is None:
        res_dir = default_results_dir(args.protocol) if args.protocol in ("v1", "v2", "v2_disjoint") else DEFAULT_RESULTS_DIR

    summary = aggregate_and_write(
        res_dir,
        protocol=args.protocol,
        output_md=args.output_md,
        output_json=args.output_json,
        backup_dir=args.backup_dir,
        v9_greenhouse_archive=args.v9_greenhouse_archive,
        v9_microcosm_archive=args.v9_microcosm_archive,
        strict_regime=args.strict_regime,
    )
    md_path = args.output_md or (res_dir / "BENCHMARK_SUMMARY.md")
    print(f"Wrote {md_path} [protocol={summary.get('protocol')}] ({json.dumps(summary['counts'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
