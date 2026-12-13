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
        ALLOWED_STAGE,
        DATASET_TASKS,
        DEFAULT_RESULTS_DIR,
        GREENHOUSE_DATASETS,
        MICROCOSM_DATASETS,
        SUITES,
        dataset_tasks,
        load_result_json,
        paired_task_comparison,
        save_result_json,
    )
else:
    from . import core as _core
    from .core import (
        ALL_DATASETS,
        ALLOWED_STAGE,
        DATASET_TASKS,
        DEFAULT_RESULTS_DIR,
        GREENHOUSE_DATASETS,
        MICROCOSM_DATASETS,
        SUITES,
        dataset_tasks,
        load_result_json,
        paired_task_comparison,
        save_result_json,
    )

TRACK_BUILTIN: str = getattr(_core, "TRACK_BUILTIN", "builtin")
TRACK_FOUNDATION: str = getattr(_core, "TRACK_FOUNDATION", "track1_foundation")
TRACK_R2_SCRATCH: str = getattr(_core, "TRACK_R2_SCRATCH", "track2_r2_scratch")
TRACK_R3_ONLINE: str = getattr(_core, "TRACK_R3_ONLINE", "track3_r3_online")
TRACK_EVO: str = getattr(_core, "TRACK_EVO", "track4_evo")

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

_BUILTIN_NAMES = frozenset({"naive", "recipe_seed", "recipe_seed_eq", "expert", "expert_equal_history"})
_FOUNDATION_PREFIXES = ("Chronos", "TimesFM", "TiRex", "TabICL", "TabPFN", "Moirai")


def infer_track(method: str, regime: str, payload: Mapping[str, Any] | None = None) -> str:
    """Resolve the canonical Four-Track ID from payload metadata or method/regime conventions."""
    if payload:
        explicit = payload.get("track") or (payload.get("extra") or {}).get("track")
        if isinstance(explicit, str) and explicit in TRACK_LABELS:
            return explicit
        family = str((payload.get("extra") or {}).get("family") or "").lower()
        if family in ("builtin",):
            return TRACK_BUILTIN
        if family in ("tsfm", "tabfm", "foundation"):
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
    refs = dataset_tasks(ds, split) if ds in DATASET_TASKS else tuple(tasks.keys())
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


def _compute_suite_paired_seed_std(
    p0: Mapping[str, Any],
    p1: Mapping[str, Any],
    ds_pair: tuple[str, str],
    split: str,
    split_refs: Sequence[str],
) -> tuple[float | None, int]:
    """Compute exact paired multi-seed suite std: ``std(seed_suite_means, ddof=1)``.

    Uses exact per-seed task scores across both datasets (``seed_task_scores`` / task extras),
    or exact task-count-weighted dataset means from ``seed_scores`` across common seeds.
    Never approximates with ``sqrt(0.5 * (s0^2 + s1^2))``.
    """
    # Priority 1: exact per-seed task score maps across all split_refs
    m0 = _extract_per_seed_task_map(p0)
    m1 = _extract_per_seed_task_map(p1)
    common_task_seeds = sorted(set(m0).intersection(m1))
    if len(common_task_seeds) >= 2 and split_refs:
        suite_means: list[float] = []
        for s_key in common_task_seeds:
            merged = {**m0[s_key], **m1[s_key]}
            if all(r in merged for r in split_refs):
                suite_means.append(float(np.mean([merged[r] for r in split_refs])))
        if len(suite_means) >= 2:
            return float(np.std(suite_means, ddof=1)), len(suite_means)

    # Priority 2: exact task-count-weighted paired dataset means per common seed
    ss0 = p0.get("seed_scores") or (p0.get("extra") or {}).get("seed_scores")
    ss1 = p1.get("seed_scores") or (p1.get("extra") or {}).get("seed_scores")
    if isinstance(ss0, Mapping) and isinstance(ss1, Mapping):
        common_seeds = sorted(set(ss0).intersection(ss1))
        n0_tasks = len(dataset_tasks(ds_pair[0], split))
        n1_tasks = len(dataset_tasks(ds_pair[1], split))
        total_tasks = n0_tasks + n1_tasks
        split_mean_key = f"{split}_mean"
        if len(common_seeds) >= 2 and total_tasks > 0:
            suite_means = []
            for s_key in common_seeds:
                e0 = ss0.get(s_key)
                e1 = ss1.get(s_key)
                if not (isinstance(e0, Mapping) and isinstance(e1, Mapping)):
                    continue
                v0 = e0.get(split_mean_key) if e0.get(split_mean_key) is not None else e0.get(split)
                v1 = e1.get(split_mean_key) if e1.get(split_mean_key) is not None else e1.get(split)
                if (
                    isinstance(v0, (int, float))
                    and not isinstance(v0, bool)
                    and math.isfinite(float(v0))
                    and isinstance(v1, (int, float))
                    and not isinstance(v1, bool)
                    and math.isfinite(float(v1))
                ):
                    suite_means.append((n0_tasks * float(v0) + n1_tasks * float(v1)) / total_tasks)
            if len(suite_means) >= 2:
                return float(np.std(suite_means, ddof=1)), len(suite_means)

    _, n0 = _extract_seed_stats(p0, split)
    _, n1 = _extract_seed_stats(p1, split)
    return None, min(n0, n1)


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


def load_all_results(results_dir: str | Path = DEFAULT_RESULTS_DIR) -> dict[str, dict[str, dict[str, Any]]]:
    """Load all ``<results_dir>/<dataset>/<method>.json`` files across the 4 datasets."""
    root = Path(results_dir)
    loaded: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in ALL_DATASETS}
    for ds in ALL_DATASETS:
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


def build_summary(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    v9_greenhouse_archive: Path | None = None,
    v9_microcosm_archive: Path | None = None,
    strict_regime: bool = False,
) -> dict[str, Any]:
    """Compute complete dataset, suite, Four-Track, partial/smoke, and paired statistical summaries."""
    res_dir = Path(results_dir)
    raw = load_all_results(res_dir)
    milestones = load_evolution_milestones(
        backup_dir=backup_dir,
        results_dir=res_dir,
        v9_greenhouse_archive=v9_greenhouse_archive,
        v9_microcosm_archive=v9_microcosm_archive,
    )

    valid_by_ds: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in ALL_DATASETS}
    partial_by_ds: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in ALL_DATASETS}
    issues: list[dict[str, Any]] = []
    hardware_seen: set[str] = set()
    stage_violations: list[str] = []
    regime_mismatches: list[str] = []
    synthetic_smoke_detected = (res_dir / ".synthetic_smoke_run.json").is_file()

    for ds in ALL_DATASETS:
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

    # Suite-level aggregations (methods valid across BOTH datasets of the suite with identical regime)
    suite_summaries: dict[str, dict[str, Any]] = {}
    for suite_id, sinfo in SUITES.items():
        ds_pair = tuple(sinfo["datasets"])
        train_refs = tuple(sinfo["train"])
        holdout_refs = tuple(sinfo["holdout"])
        all_refs = train_refs + holdout_refs

        common_methods = sorted(set(valid_by_ds[ds_pair[0]]).intersection(valid_by_ds[ds_pair[1]]))
        rows: list[dict[str, Any]] = []
        method_all_tasks: dict[str, dict[str, float]] = {}
        method_train_tasks: dict[str, dict[str, float]] = {}

        for method in common_methods:
            p0 = valid_by_ds[ds_pair[0]][method]
            p1 = valid_by_ds[ds_pair[1]][method]
            r0 = str(p0.get("regime") or "unknown")
            r1 = str(p1.get("regime") or "unknown")
            if r0 != r1:
                msg = f"{suite_id}/{method}: regime mismatch ({ds_pair[0]}={r0!r} vs {ds_pair[1]}={r1!r})"
                regime_mismatches.append(msg)
                if strict_regime:
                    raise ValueError(msg)
                issues.append(
                    {
                        "dataset": suite_id,
                        "method": method,
                        "regime": f"{r0} != {r1}",
                        "track": infer_track(method, r0, p0),
                        "hardware_label": str(p0.get("hardware_label") or "unknown"),
                        "status": "error",
                        "coverage_min": min(float(p0.get("coverage_min") or 0.0), float(p1.get("coverage_min") or 0.0)),
                        "error": msg,
                    }
                )
                continue

            per_task = {
                **_task_scores(p0, dataset_tasks(ds_pair[0], "all")),
                **_task_scores(p1, dataset_tasks(ds_pair[1], "all")),
            }
            tr_scores = {r: per_task[r] for r in train_refs if r in per_task}
            ho_scores = {r: per_task[r] for r in holdout_refs if r in per_task}
            method_all_tasks[method] = per_task
            method_train_tasks[method] = tr_scores
            hw0 = str(p0.get("hardware_label") or "unknown")
            hw1 = str(p1.get("hardware_label") or "unknown")
            hw_combined = hw0 if hw0 == hw1 else f"{hw0} / {hw1}"
            track = infer_track(method, r0, p0)

            train_std, n_seeds_tr = _compute_suite_paired_seed_std(p0, p1, ds_pair, "train", train_refs)
            holdout_std, n_seeds_ho = _compute_suite_paired_seed_std(p0, p1, ds_pair, "holdout", holdout_refs)
            all_std, _ = _compute_suite_paired_seed_std(p0, p1, ds_pair, "all", all_refs)
            n_seeds_eff = max(1, min(n_seeds_tr, n_seeds_ho))

            rows.append(
                {
                    "method": method,
                    "regime": r0,
                    "track": track,
                    "track_label": TRACK_SHORT.get(track, track),
                    "hardware_label": hw_combined,
                    "train_mean": float(np.mean(list(tr_scores.values()))) if len(tr_scores) == len(train_refs) else None,
                    "train_std": train_std,
                    "holdout_mean": float(np.mean(list(ho_scores.values()))) if len(ho_scores) == len(holdout_refs) else None,
                    "holdout_std": holdout_std,
                    "all_mean": float(np.mean(list(per_task.values()))) if len(per_task) == len(all_refs) else None,
                    "all_std": all_std,
                    "n_seeds": n_seeds_eff,
                    "dataset_train_means": {
                        ds_pair[0]: p0.get("train_mean"),
                        ds_pair[1]: p1.get("train_mean"),
                    },
                    "dataset_holdout_means": {
                        ds_pair[0]: p0.get("holdout_mean"),
                        ds_pair[1]: p1.get("holdout_mean"),
                    },
                    "dataset_all_means": {
                        ds_pair[0]: p0.get("all_mean"),
                        ds_pair[1]: p1.get("all_mean"),
                    },
                    "wall_seconds": round(float(p0.get("wall_seconds") or 0.0) + float(p1.get("wall_seconds") or 0.0), 4),
                    "coverage_min": min(float(p0.get("coverage_min") or 0.0), float(p1.get("coverage_min") or 0.0)),
                }
            )
        rows.sort(key=lambda r: (r["train_mean"] if r["train_mean"] is not None else -999.0), reverse=True)

        # Group by Four-Track taxonomy
        tracks_breakdown: dict[str, list[dict[str, Any]]] = {t: [] for t in TRACK_ORDER}
        for r in rows:
            tracks_breakdown.setdefault(r["track"], []).append(r)

        exp_all = method_all_tasks.get("expert_equal_history")
        exp_train = method_train_tasks.get("expert_equal_history")
        vs_expert_all: dict[str, dict[str, Any]] = {}
        vs_expert_train: dict[str, dict[str, Any]] = {}
        vs_milestones: dict[str, dict[str, dict[str, Any]]] = {}

        for row in rows:
            m = row["method"]
            if exp_all and m != "expert_equal_history":
                vs_expert_all[m] = paired_task_comparison(method_all_tasks[m], exp_all)
            if exp_train and m != "expert_equal_history":
                vs_expert_train[m] = paired_task_comparison(method_train_tasks[m], exp_train)

        for ms in milestones.get(suite_id, []):
            if ms.per_task:
                comp_map: dict[str, dict[str, Any]] = {}
                for row in rows:
                    m = row["method"]
                    comp_map[m] = paired_task_comparison(method_train_tasks[m], ms.per_task)
                vs_milestones[ms.name] = comp_map

        suite_summaries[suite_id] = {
            "suite": suite_id,
            "domain": sinfo["domain"],
            "datasets": list(ds_pair),
            "n_train": len(train_refs),
            "n_holdout": len(holdout_refs),
            "methods": rows,
            "tracks": {t: tracks_breakdown.get(t, []) for t in TRACK_ORDER},
            "milestones": [asdict(ms) for ms in milestones.get(suite_id, [])],
            "vs_expert_all": vs_expert_all,
            "vs_expert_train": vs_expert_train,
            "vs_milestones": vs_milestones,
        }

    # Per-dataset tables (full complete + partial/smoke subset rows)
    dataset_summaries: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        dinfo = DATASET_TASKS[ds]
        exp_payload = valid_by_ds[ds].get("expert_equal_history")
        exp_all_mean = exp_payload.get("all_mean") if exp_payload else None
        exp_train_mean = exp_payload.get("train_mean") if exp_payload else None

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
            return {
                "method": method,
                "regime": reg,
                "track": infer_track(method, reg, payload),
                "track_label": TRACK_SHORT.get(infer_track(method, reg, payload), reg),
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
            }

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
            for ds in ALL_DATASETS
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
    }
    return defaults.get(task_ref, task_ref)


def render_markdown(summary: Mapping[str, Any]) -> str:
    """Render ``BENCHMARK_SUMMARY.md`` with Four-Track taxonomy and strict Train/Holdout separation."""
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
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def aggregate_and_write(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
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
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--v9-greenhouse-archive", type=Path, default=None)
    parser.add_argument("--v9-microcosm-archive", type=Path, default=None)
    parser.add_argument("--strict-regime", action="store_true", help="Raise error on cross-dataset regime mismatch.")
    args = parser.parse_args(argv)

    summary = aggregate_and_write(
        args.results_dir,
        output_md=args.output_md,
        output_json=args.output_json,
        backup_dir=args.backup_dir,
        v9_greenhouse_archive=args.v9_greenhouse_archive,
        v9_microcosm_archive=args.v9_microcosm_archive,
        strict_regime=args.strict_regime,
    )
    md_path = args.output_md or (args.results_dir / "BENCHMARK_SUMMARY.md")
    print(f"Wrote {md_path} ({json.dumps(summary['counts'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
