"""Aggregate external baseline JSONs and render BENCHMARK_SUMMARY.md.

Reads all standardized result JSONs under ``benchmarks/external_baselines/results/``,
computes per-dataset and per-suite summaries (train / holdout / all, per-horizon,
hardware, regime, wall time), runs paired statistical comparisons via
``ecogym.evaluation.suite`` primitives against ``expert_equal_history`` and
EcologyRSI-DSH evolution milestones (Colab V4, V8, V9, Local 4-run), and writes
``BENCHMARK_SUMMARY.md`` (+ machine-readable ``benchmark_summary.json``).

Usage:
    PYTHONPATH=src:. python -m benchmarks.external_baselines.aggregate \\
        --results-dir benchmarks/external_baselines/results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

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


@dataclass(slots=True)
class EvolutionMilestone:
    name: str
    suite: str
    regime: str
    kind: str  # evolution_adopted | evolution_unadopted | evolution_seed | evolution_local
    hardware_label: str
    train_mean: float | None
    holdout_mean: float | None = None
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

    # Gen 0 seed incumbent average across replicates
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

    # Latest adopted candidate and highest overall candidate with full decision tasks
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
    """Load evolution benchmarks from local backups (with verified repo fallbacks)."""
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
            per_task=v4_tasks,
            dataset_train_means=v4_ds_means,
            note="evo:f517a068ef03 G7a (pure template 100% keep, 8/8 wins)",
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
                per_task=g0_tasks,
                dataset_train_means=_dataset_means_from_tasks(g0_tasks, GREENHOUSE_DATASETS),
                note="evo:f517a068ef03 Gen 0 pre-evolution seed",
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
                dataset_train_means={"agc_cucumber_2018": 0.1390, "agc_tomato_2019": 0.1814},
                note="evo:f517a068ef03 Gen 0 pre-evolution seed",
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
                per_task=t,
                dataset_train_means=_dataset_means_from_tasks(t, GREENHOUSE_DATASETS),
                note="evo:b01313f21b48 adopted peak (unadopted G9c 0.2037)",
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
                note="evo:b01313f21b48 (unadopted G9c 0.2037; per-task archive not locally cached)",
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
            note="4-run local continuation (Run 4 G9 train 0.218; Run 3 2-holdout 0.216)",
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
                per_task=t,
                dataset_train_means=_dataset_means_from_tasks(t, MICROCOSM_DATASETS),
                note="evo:34c1dafba48d G7a (tpl 0.4938; unadopted G8a 0.4947)",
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
                note="evo:34c1dafba48d G7a 0.4923 (tpl 0.4938; unadopted G8a 0.4947; per-task archive not locally cached)",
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
            per_task=dict(_V8_MICROCOSM_G3A_TASKS),
            dataset_train_means=_dataset_means_from_tasks(_V8_MICROCOSM_G3A_TASKS, MICROCOSM_DATASETS),
            note="evo:0ecf11c10dd9 G3a (tpl 0.4186; phosphorus unlocked)",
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
            per_task=dict(_V8_MICROCOSM_G2A_TASKS),
            dataset_train_means=_dataset_means_from_tasks(_V8_MICROCOSM_G2A_TASKS, MICROCOSM_DATASETS),
            note="evo:0ecf11c10dd9 G2a (tpl 0.3951)",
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
            per_task=dict(_V8_MICROCOSM_GEN0_TASKS),
            dataset_train_means=_dataset_means_from_tasks(_V8_MICROCOSM_GEN0_TASKS, MICROCOSM_DATASETS),
            note="evo:0ecf11c10dd9 Gen 0 pre-evolution seed",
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


def _fmt_score(val: float | None, *, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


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
) -> dict[str, Any]:
    """Compute complete dataset, suite, and paired statistical summaries."""
    res_dir = Path(results_dir)
    raw = load_all_results(res_dir)
    milestones = load_evolution_milestones(
        backup_dir=backup_dir,
        results_dir=res_dir,
        v9_greenhouse_archive=v9_greenhouse_archive,
        v9_microcosm_archive=v9_microcosm_archive,
    )

    valid_by_ds: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in ALL_DATASETS}
    issues: list[dict[str, Any]] = []
    hardware_seen: set[str] = set()
    stage_violations: list[str] = []

    for ds in ALL_DATASETS:
        for method, payload in sorted(raw[ds].items()):
            hw_label = str(payload.get("hardware_label") or (payload.get("hardware") or {}).get("label") or "unknown")
            if hw_label != "unknown":
                hardware_seen.add(hw_label)
            if payload.get("stage") not in (ALLOWED_STAGE, None):
                stage_violations.append(f"{ds}/{method}: stage={payload.get('stage')!r}")
            if _is_valid_complete(payload, ds):
                valid_by_ds[ds][method] = payload
            else:
                issues.append(
                    {
                        "dataset": ds,
                        "method": method,
                        "regime": payload.get("regime", "unknown"),
                        "hardware_label": hw_label,
                        "status": payload.get("status", "error"),
                        "coverage_min": payload.get("coverage_min"),
                        "error": payload.get("error") or "Incomplete tasks or coverage < 1.0",
                    }
                )

    # Suite-level aggregations (methods valid across BOTH datasets of the suite)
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
            per_task = {**_task_scores(p0, dataset_tasks(ds_pair[0], "all")), **_task_scores(p1, dataset_tasks(ds_pair[1], "all"))}
            tr_scores = {r: per_task[r] for r in train_refs if r in per_task}
            ho_scores = {r: per_task[r] for r in holdout_refs if r in per_task}
            method_all_tasks[method] = per_task
            method_train_tasks[method] = tr_scores
            hw0 = str(p0.get("hardware_label") or "unknown")
            hw1 = str(p1.get("hardware_label") or "unknown")
            hw_combined = hw0 if hw0 == hw1 else f"{hw0} / {hw1}"
            rows.append(
                {
                    "method": method,
                    "regime": p0.get("regime", "unknown"),
                    "hardware_label": hw_combined,
                    "train_mean": float(np.mean(list(tr_scores.values()))) if len(tr_scores) == len(train_refs) else None,
                    "holdout_mean": float(np.mean(list(ho_scores.values()))) if len(ho_scores) == len(holdout_refs) else None,
                    "all_mean": float(np.mean(list(per_task.values()))) if len(per_task) == len(all_refs) else None,
                    "dataset_train_means": {
                        ds_pair[0]: p0.get("train_mean"),
                        ds_pair[1]: p1.get("train_mean"),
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

        # Paired comparisons vs expert_equal_history (all tasks & train tasks) and evolution milestones (train tasks)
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
            "milestones": [asdict(ms) for ms in milestones.get(suite_id, [])],
            "vs_expert_all": vs_expert_all,
            "vs_expert_train": vs_expert_train,
            "vs_milestones": vs_milestones,
        }

    # Per-dataset tables
    dataset_summaries: dict[str, dict[str, Any]] = {}
    for ds in ALL_DATASETS:
        dinfo = DATASET_TASKS[ds]
        exp_payload = valid_by_ds[ds].get("expert_equal_history")
        exp_all_mean = exp_payload.get("all_mean") if exp_payload else None
        exp_train_mean = exp_payload.get("train_mean") if exp_payload else None
        rows = []
        for method, payload in valid_by_ds[ds].items():
            all_mean = payload.get("all_mean")
            train_mean = payload.get("train_mean")
            rows.append(
                {
                    "method": method,
                    "regime": payload.get("regime", "unknown"),
                    "hardware_label": payload.get("hardware_label", "unknown"),
                    "train_mean": train_mean,
                    "holdout_mean": payload.get("holdout_mean"),
                    "all_mean": all_mean,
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
                    "task_scores": _task_scores(payload, dataset_tasks(ds, "all")),
                }
            )
        rows.sort(key=lambda r: (r["all_mean"] if r["all_mean"] is not None else -999.0), reverse=True)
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
        }

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage": ALLOWED_STAGE,
        "results_dir": _display_path(res_dir),
        "stage_violations": stage_violations,
        "hardware_seen": sorted(hardware_seen),
        "counts": {
            ds: {
                "total": len(raw[ds]),
                "valid_ok": len(valid_by_ds[ds]),
                "non_ok": len(raw[ds]) - len(valid_by_ds[ds]),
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
    """Render ``BENCHMARK_SUMMARY.md`` from ``build_summary()`` output."""
    lines: list[str] = []
    lines.append("# EcologyRSI-DSH External Baselines Benchmark Summary")
    lines.append("")
    lines.append(
        f"> **Generated (UTC)**: `{summary['generated_utc']}` | "
        f"**Stage**: `{summary['stage']}` (strict zero-leakage; sealed `validation` / `final_test` untouched) | "
        f"**Hardware observed**: {', '.join(summary.get('hardware_seen') or ['none'])}"
    )
    lines.append("")

    if summary.get("stage_violations"):
        lines.append("> [!CAUTION]")
        lines.append(f"> Stage violations detected: {', '.join(summary['stage_violations'])}")
        lines.append("")

    # Section 1: Inventory
    lines.append("## 1. Result Inventory & Coverage Audit")
    lines.append("")
    lines.append("| Dataset | Suite | Valid (`ok`, 100% cov) | Skipped / Partial / Error | Total JSONs |")
    lines.append("|---|---|---:|---:|---:|")
    for ds in ALL_DATASETS:
        c = summary["counts"][ds]
        lines.append(
            f"| `{ds}` | `{DATASET_TASKS[ds]['suite']}` | {c['valid_ok']} | {c['non_ok']} | {c['total']} |"
        )
    lines.append("")

    # Section 2: Suite-Level Leaderboards
    lines.append("## 2. Suite-Level Leaderboards (External Baselines vs Evolution Milestones)")
    lines.append("")
    for suite_id in ("greenhouse.wide.climate@2", "microcosm.community@1"):
        s = summary["suites"][suite_id]
        ds0, ds1 = s["datasets"]
        ds0_short = "2018 (4 tr)" if ds0 == "agc_cucumber_2018" else "B1 (3 tr)"
        ds1_short = "2019 (4 tr)" if ds1 == "agc_tomato_2019" else "B2 (5 tr)"
        lines.append(f"### 2.{1 if 'greenhouse' in suite_id else 2} Suite `{suite_id}` ({s['n_train']} train + {s['n_holdout']} holdout)")
        lines.append("")

        # Combined leaderboard sorted by train_mean so evolution milestones align directly with baselines
        combined: list[dict[str, Any]] = []
        for ms in s["milestones"]:
            combined.append(
                {
                    "is_evo": True,
                    "method": f"**{ms['name']}**",
                    "regime": ms["regime"],
                    "hardware": ms["hardware_label"],
                    "train": ms["train_mean"],
                    "holdout": ms.get("holdout_mean"),
                    "all": None,
                    "d0": (ms.get("dataset_train_means") or {}).get(ds0),
                    "d1": (ms.get("dataset_train_means") or {}).get(ds1),
                    "wall": None,
                    "note": ms.get("note", ""),
                }
            )
        for row in s["methods"]:
            combined.append(
                {
                    "is_evo": False,
                    "method": f"`{row['method']}`",
                    "regime": row["regime"],
                    "hardware": row["hardware_label"],
                    "train": row["train_mean"],
                    "holdout": row["holdout_mean"],
                    "all": row["all_mean"],
                    "d0": (row.get("dataset_train_means") or {}).get(ds0),
                    "d1": (row.get("dataset_train_means") or {}).get(ds1),
                    "wall": row["wall_seconds"],
                    "note": "",
                }
            )
        combined.sort(key=lambda x: (x["train"] if x["train"] is not None else -999.0), reverse=True)

        exp_row = next((r for r in s["methods"] if r["method"] == "expert_equal_history"), None)
        exp_tr = exp_row["train_mean"] if exp_row else None

        lines.append(
            f"| Method | Regime | Hardware | Train ({s['n_train']}) | Holdout ({s['n_holdout']}) | "
            f"All ({s['n_train'] + s['n_holdout']}) | {ds0_short} | {ds1_short} | Δ vs `expert_eq` (tr) | Wall |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for item in combined:
            delta_exp = (
                float(item["train"]) - float(exp_tr)
                if item["train"] is not None and exp_tr is not None
                else None
            )
            lines.append(
                f"| {item['method']} | `{item['regime']}` | {item['hardware']} | "
                f"{_fmt_score(item['train'])} | {_fmt_score(item['holdout'])} | {_fmt_score(item['all'])} | "
                f"{_fmt_score(item['d0'])} | {_fmt_score(item['d1'])} | "
                f"{_fmt_score(delta_exp, signed=True)} | {_fmt_sec(item['wall'])} |"
            )
        lines.append("")

        # Notes for evolution milestones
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

        vs_exp = s.get("vs_expert_all") or {}
        if vs_exp:
            lines.append(f"#### Paired vs `expert_equal_history` (all {s['n_train'] + s['n_holdout']} tasks)")
            lines.append("")
            lines.append("| Method | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |")
            lines.append("|---|---:|---:|---:|---|---|---:|---:|")
            for row in s["methods"]:
                m = row["method"]
                if m not in vs_exp:
                    continue
                st = vs_exp[m]
                lines.append(
                    f"| `{m}` | {st['n']} | {_fmt_score(st['mean_delta'], signed=True)} | "
                    f"{_fmt_score(st['hl_delta'], signed=True)} | {_fmt_ci(st.get('signed_rank_ci'))} | "
                    f"{_fmt_ci(st.get('t_ci'))} | {_fmt_p(st.get('wilcoxon_p'))} | "
                    f"{st['wins']}/{st['losses']}/{st['ties']} |"
                )
            lines.append("")

        # Paired vs top evolution milestones that have per-task scores
        vs_ms = s.get("vs_milestones") or {}
        for ms_name, comp_map in vs_ms.items():
            if not comp_map or "Gen 0" in ms_name:
                continue
            lines.append(f"#### Paired vs `{ms_name}` ({s['n_train']} training tasks; negative Δ = evolution leads)")
            lines.append("")
            lines.append("| External Method | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |")
            lines.append("|---|---:|---:|---:|---|---|---:|---:|")
            for row in s["methods"]:
                m = row["method"]
                if m not in comp_map:
                    continue
                st = comp_map[m]
                lines.append(
                    f"| `{m}` | {st['n']} | {_fmt_score(st['mean_delta'], signed=True)} | "
                    f"{_fmt_score(st['hl_delta'], signed=True)} | {_fmt_ci(st.get('signed_rank_ci'))} | "
                    f"{_fmt_ci(st.get('t_ci'))} | {_fmt_p(st.get('wilcoxon_p'))} | "
                    f"{st['wins']}/{st['losses']}/{st['ties']} |"
                )
            lines.append("")

        # If V9 doesn't have per-task archive yet, show explicit suite-level delta vs V9
        for ms in s["milestones"]:
            if "V9" in ms["name"] and not ms.get("per_task") and s["methods"]:
                lines.append(f"#### Suite-Level Δ vs `{ms['name']}` (`{ms['train_mean']:.4f}` on {s['n_train']} train tasks; per-task V9 archive pending)")
                lines.append("")
                lines.append("| External Method | Regime | Train Mean | Δ vs V9 (`method − V9`) |")
                lines.append("|---|---|---:|---:|")
                for row in s["methods"][:12]:
                    tr = row["train_mean"]
                    d = float(tr) - float(ms["train_mean"]) if tr is not None else None
                    lines.append(
                        f"| `{row['method']}` | `{row['regime']}` | {_fmt_score(tr)} | {_fmt_score(d, signed=True)} |"
                    )
                lines.append("")

    # Section 4: Per-Dataset Leaderboards & Episode Breakdown
    lines.append("## 4. Per-Dataset Detailed Leaderboards")
    lines.append("")
    for idx, ds in enumerate(ALL_DATASETS, start=1):
        d = summary["datasets"][ds]
        horizons = d["horizons"]
        unit = "h" if d["step"] == "1h" else "d"
        h_label = "/".join(f"{h}{unit}" for h in horizons)
        lines.append(f"### 4.{idx} `{ds}` ({len(d['train_tasks'])} train + {len(d['holdout_tasks'])} holdout)")
        lines.append("")
        if not d["methods"]:
            lines.append("*No complete valid (`status == \"ok\"`, 100% coverage) method results yet.*")
            lines.append("")
            continue
        lines.append(
            f"| # | Method | Regime | Hardware | Train | Holdout | All | Horizons ({h_label}) | Cov | Wall | Δ vs `expert_eq` |"
        )
        lines.append("|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|")
        for rank, row in enumerate(d["methods"], start=1):
            lines.append(
                f"| {rank} | `{row['method']}` | `{row['regime']}` | {row['hardware_label']} | "
                f"{_fmt_score(row['train_mean'])} | {_fmt_score(row['holdout_mean'])} | {_fmt_score(row['all_mean'])} | "
                f"{_fmt_horizons(row['horizons_all'], horizons)} | {row['coverage_min']:.3f} | "
                f"{_fmt_sec(row['wall_seconds'])} | {_fmt_score(row['delta_vs_expert_all'], signed=True)} |"
            )
        lines.append("")

        # Compact per-episode breakdown matrix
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

    # Section 5: Skipped / Partial / Failed Audit
    lines.append("## 5. Skipped, Partial, or Failed Methods Audit")
    lines.append("")
    issues = summary.get("issues") or []
    if not issues:
        lines.append("All recorded result JSONs completed with `status == \"ok\"` and `100%` coverage.")
    else:
        lines.append("| Dataset | Method | Regime | Hardware | Status | Min Cov | Reason / Error |")
        lines.append("|---|---|---|---|---|---:|---|")
        for item in issues:
            cov = item.get("coverage_min")
            cov_str = f"{cov:.3f}" if isinstance(cov, (int, float)) else "—"
            err = str(item.get("error") or "").replace("\n", " ").replace("|", "\\|")[:220]
            lines.append(
                f"| `{item['dataset']}` | `{item['method']}` | `{item['regime']}` | "
                f"{item['hardware_label']} | `{item['status']}` | {cov_str} | {err} |"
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
) -> dict[str, Any]:
    res_dir = Path(results_dir)
    summary = build_summary(
        res_dir,
        backup_dir=backup_dir,
        v9_greenhouse_archive=v9_greenhouse_archive,
        v9_microcosm_archive=v9_microcosm_archive,
    )
    md = render_markdown(summary)
    md_path = Path(output_md) if output_md is not None else res_dir / "BENCHMARK_SUMMARY.md"
    json_path = Path(output_json) if output_json is not None else res_dir / "benchmark_summary.json"
    _atomic_write_text(md_path, md)
    save_result_json(json_path, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate external baseline JSONs into BENCHMARK_SUMMARY.md.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--v9-greenhouse-archive", type=Path, default=None)
    parser.add_argument("--v9-microcosm-archive", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = aggregate_and_write(
        args.results_dir,
        output_md=args.output_md,
        output_json=args.output_json,
        backup_dir=args.backup_dir,
        v9_greenhouse_archive=args.v9_greenhouse_archive,
        v9_microcosm_archive=args.v9_microcosm_archive,
    )
    md_path = args.output_md or (args.results_dir / "BENCHMARK_SUMMARY.md")
    print(f"Wrote {md_path} ({json.dumps(summary['counts'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
