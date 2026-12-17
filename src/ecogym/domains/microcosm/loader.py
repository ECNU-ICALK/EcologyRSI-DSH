"""Panel-trajectory loader for the 5-species freshwater microalgae microcosm dataset.

Each experimental block is assembled into a ``Frame`` whose episodes are environmental regimes
(pairs of factorial treatments sharing temperature/light or light-color/nitrogen settings).
Within each episode, 12-day community trajectories are sequenced in a deterministic species-
and richness-balanced order with a 3-day NaN barrier between trajectories (15-day slots,
aligned to 5-day pre-dilution and dilution-recovery blocks). No history read or forecast
horizon can ever cross from one community well into another.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ...data.frame import Frame
from ...data.loaders import register_loader
from ...data.spec import DatasetSpec

# 1899-12-30 + 46020 days = 2025-12-29; divisible by both 15 (slot length) and 5 (half-trajectory block).
BASE_DAY = 46020
ACTIVE_DAYS = 12
SLOT_DAYS = 15

SPECIES_BY_ID: dict[int, str] = {
    1: "synwsp",  # Synechococcus sp. (cyanobacterium)
    2: "chlre",   # Chlamydomonas reinhardtii
    3: "gollo",   # Golenkinia longispicula
    4: "scesp",   # Scenedesmus sp.
    5: "chlvu",   # Chlorella vulgaris
}

ND_FILTER_LEVEL: dict[str, float] = {
    "none": 0.0,
    "3nd": 3.0,
    "6nd": 6.0,
    "9nd": 9.0,
}

LIGHT_COLOR_FLAGS: dict[str, tuple[float, float, float, float]] = {
    # (light_white, light_red, light_blue, light_red_blue)
    "白光": (1.0, 0.0, 0.0, 0.0),
    "红": (0.0, 1.0, 0.0, 0.0),
    "蓝": (0.0, 0.0, 1.0, 0.0),
    "红+蓝": (0.0, 0.0, 0.0, 1.0),
}

# Deterministic community sequence balancing 5-species presence and richness strata (1, 2, 4, 5)
# in Block 1 across the 5/3/6/4/3 stage slots (10/6/12/8/6 complete wells).
BALANCED_COMMUNITIES: tuple[int, ...] = (
    1, 12, 13, 18, 10,
    21, 4, 9,
    6, 19, 2, 14, 8, 17,
    5, 11, 16, 7,
    3, 15, 20,
)

# Deterministic community sequence for 4-species Block 2 (S3 excluded -> 20 active communities:
# 8 monocultures, 6 pairs, 4 triples, 2 quads; overall mean richness = 2.00, 10 occurrences per species).
# Balanced purely from initial_community.csv across the 5/4/4/4/3 stage slots (10/8/8/8/6 complete wells):
#   - calibration_fit (5): (17, 4, 12, 1, 18) -> richness {1, 2, 3, 4} (internal pre-split sees all 4 species)
#   - calibration_uq  (4): (5, 6, 8, 20)      -> richness {1, 2, 3}, exact 50% presence for all 4 species
#   - model_selection (4): (7, 14, 11, 21)    -> richness {1, 2, 4}, exact 50% presence for all 4 species
#   - validation      (4): (2, 13, 9, 16)     -> richness {1, 2, 3}, all 4 species represented
#   - final_test      (3): (10, 15, 19)       -> richness {1, 2, 3}, all 4 species represented
BALANCED_COMMUNITIES_B2: tuple[int, ...] = (
    17, 4, 12, 1, 18,
    5, 6, 8, 20,
    7, 14, 11, 21,
    2, 13, 9, 16,
    10, 15, 19,
)

BLOCK_CONFIG: dict[str, dict] = {
    "block1_data.csv": {
        "block": 1,
        "species": (1, 2, 3, 4, 5),
        "communities": BALANCED_COMMUNITIES,
        "exclude_communities": frozenset(),
        "failed_snapshot_is_missing": False,
        "episodes": (
            ("B1_T25_L0", (1, 2)),
            ("B1_T25_L9", (3, 4)),
            ("B1_T35_L0", (5, 6)),
            ("B1_T35_L9", (7, 8)),
        ),
    },
    "block2_data.csv": {
        "block": 2,
        # S3 (GOLLO) failed to grow in Block 2 and the 4-class YOLO model outputs 0 for all S3 rows;
        # community 3 (S3 monoculture) is structurally empty across all 16 environments.
        "species": (1, 2, 4, 5),
        "communities": BALANCED_COMMUNITIES_B2,
        "exclude_communities": frozenset({3}),
        "failed_snapshot_is_missing": True,
        "episodes": (
            ("B2_RD_N001", (9, 10)),
            ("B2_RD_N100", (11, 12)),
            ("B2_BU_N001", (13, 14)),
            ("B2_BU_N100", (15, 16)),
            ("B2_RB_N001", (17, 18)),
            ("B2_RB_N100", (19, 20)),
            ("B2_WT_L0_L3", (2, 21)),
            ("B2_WT_L6_L9", (22, 4)),
        ),
    },
}


def _block_config(spec: DatasetSpec) -> dict:
    config = BLOCK_CONFIG.get(spec.episodes)
    if config is None:
        raise ValueError(f"{spec.id}: unsupported microcosm data table {spec.episodes!r}")
    return config


def _read_environments(path: Path) -> dict[tuple[int, int], dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {(int(row["block"]), int(row["env_id"])): row for row in csv.DictReader(stream)}


def _read_communities(path: Path) -> dict[int, dict[int, float]]:
    volumes: dict[int, dict[int, float]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            community = int(row["community"])
            if community not in volumes:
                volumes[community] = {
                    sp_id: float(row[f"S{sp_id}_volume_uL"]) for sp_id in SPECIES_BY_ID
                }
    return volumes


def _read_observations(
    path: Path, active_species: tuple[int, ...], exclude: frozenset[int]
) -> dict[tuple[int, int, int], dict[int, tuple[float, int]]]:
    allowed = set(active_species)
    grid: dict[tuple[int, int, int], dict[int, tuple[float, int]]] = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            community = int(row["community"])
            sp_id = int(row["species_id"])
            if community in exclude or sp_id not in allowed:
                continue
            key = (int(row["env_id"]), community, int(row["day"]))
            grid[key][sp_id] = (float(row["density"]), int(row["detected"]))
    return grid


def _order_trajectories(
    env_ids: tuple[int, int],
    exclude: frozenset[int],
    community_order: tuple[int, ...] = BALANCED_COMMUNITIES,
) -> list[tuple[int, int]]:
    communities = [c for c in community_order if c not in exclude]
    pairs: list[tuple[int, int]] = []
    for index, community in enumerate(communities):
        first, second = (env_ids[0], env_ids[1]) if index % 2 == 0 else (env_ids[1], env_ids[0])
        pairs.append((first, community))
        pairs.append((second, community))
    return pairs


def microcosm_source_files(spec: DatasetSpec, root: Path) -> list[Path]:
    files = [
        root / "initial_environment.csv",
        root / "initial_community.csv",
        root / spec.episodes,
    ]
    return [path for path in files if path.is_file()]


def _assemble_microcosm_frame(
    spec: DatasetSpec,
    root: Path,
    config: dict[str, Any],
    episode_trajectories: Sequence[tuple[str, Sequence[tuple[int, int]]]],
    day_fields: Callable[[int], dict[str, float]],
) -> Frame:
    """Shared panel-trajectory Frame builder for v1 and v2 microcosm loaders."""

    env_path = root / "initial_environment.csv"
    comm_path = root / "initial_community.csv"
    data_path = root / spec.episodes
    for required in (env_path, comm_path, data_path):
        if not required.is_file():
            raise FileNotFoundError(f"{spec.id}: missing required source file {required}")

    block = int(config["block"])
    active_species: tuple[int, ...] = config["species"]
    exclude: frozenset[int] = config["exclude_communities"]
    failed_missing = bool(config["failed_snapshot_is_missing"])

    environments = _read_environments(env_path)
    communities = _read_communities(comm_path)
    observations = _read_observations(data_path, active_species, exclude)
    column_names = tuple(column.name for column in spec.columns)
    specs = {column.name: column for column in spec.columns}

    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    segment_ids: dict[str, np.ndarray] = {}
    next_segment_id = 0
    for episode_name, trajectories in episode_trajectories:
        times: list[int] = []
        seg_ids: list[int] = []
        buffers: dict[str, list[float]] = {name: [] for name in column_names}

        for slot_index, (env_id, community) in enumerate(trajectories):
            well_segment_id = next_segment_id
            next_segment_id += 1
            env_row = environments[(block, env_id)]
            vols = communities[community]
            inoculated = [sp_id for sp_id in active_species if vols[sp_id] > 0.0]

            temp_c = float(env_row["temperature_C"])
            nd_key = env_row["light_filter"].strip().lower()
            if nd_key not in ND_FILTER_LEVEL:
                raise ValueError(f"{spec.id}: unknown light_filter {env_row['light_filter']!r}")
            nd_level = ND_FILTER_LEVEL[nd_key]
            color_key = env_row["light_color"].strip()
            if color_key not in LIGHT_COLOR_FLAGS:
                raise ValueError(f"{spec.id}: unknown light_color {env_row['light_color']!r}")
            l_white, l_red, l_blue, l_rb = LIGHT_COLOR_FLAGS[color_key]
            n_pct = float(env_row["nitrogen_wc_percent"])
            p_pct = float(env_row["phosphorus_wc_percent"])
            richness = float(len(inoculated))

            for day in range(1, ACTIVE_DAYS + 1):
                times.append(BASE_DAY + slot_index * SLOT_DAYS + (day - 1))
                seg_ids.append(well_segment_id)
                snapshot = observations.get((env_id, community, day), {})
                failed_capture = failed_missing and bool(inoculated) and all(
                    snapshot.get(sp_id, (0.0, 0))[1] == 0 for sp_id in inoculated
                )

                total_density = 0.0
                row_values: dict[str, float] = {
                    "culture_day": float(day),
                    **day_fields(day),
                    "temperature_c": temp_c,
                    "nd_filter_level": nd_level,
                    "light_white": l_white,
                    "light_red": l_red,
                    "light_blue": l_blue,
                    "light_red_blue": l_rb,
                    "nitrogen_wc_pct": n_pct,
                    "phosphorus_wc_pct": p_pct,
                    "richness": richness,
                }
                for sp_id in active_species:
                    code = SPECIES_BY_ID[sp_id]
                    row_values[f"inoc_{code}_frac"] = vols[sp_id] / 2000.0
                    if failed_capture:
                        row_values[f"log_{code}"] = math.nan
                    elif sp_id not in inoculated:
                        row_values[f"log_{code}"] = 0.0
                    else:
                        density = max(0.0, snapshot.get(sp_id, (0.0, 0))[0])
                        total_density += density
                        row_values[f"log_{code}"] = math.log10(1.0 + density)
                row_values["log_total_density"] = math.nan if failed_capture else math.log10(1.0 + total_density)

                for name in column_names:
                    value = row_values[name]
                    if math.isfinite(value) and not specs[name].admits(value):
                        value = math.nan
                    buffers[name].append(value)

        arrays = {name: np.asarray(values, dtype=np.float64) for name, values in buffers.items()}
        episodes.append((episode_name, np.asarray(times, dtype=np.int64), arrays))
        segment_ids[episode_name] = np.asarray(seg_ids, dtype=np.int64)

    return Frame.build(spec.id, spec.step, episodes, specs, segment_ids=segment_ids)


def load_microcosm_panel(spec: DatasetSpec, root: Path) -> Frame:
    config = _block_config(spec)
    exclude: frozenset[int] = config["exclude_communities"]
    community_order: tuple[int, ...] = config["communities"]
    ep_trajs = [
        (episode_name, _order_trajectories(env_ids, exclude, community_order))
        for episode_name, env_ids in config["episodes"]
    ]
    return _assemble_microcosm_frame(
        spec,
        root,
        config,
        ep_trajs,
        lambda day: {
            "post_dilution": 1.0 if day >= 7 else 0.0,
            "dilution_next_1d": 1.0 if day == 6 else 0.0,
            "dilution_within_2d": 1.0 if day in (5, 6) else 0.0,
            "dilution_within_3d": 1.0 if day in (4, 5, 6) else 0.0,
            "days_since_dilution": float(day - 6) if day >= 7 else 0.0,
        },
    )


register_loader("microcosm_panel", load_microcosm_panel, files=microcosm_source_files)

__all__ = [
    "ACTIVE_DAYS",
    "BALANCED_COMMUNITIES",
    "BALANCED_COMMUNITIES_B2",
    "BASE_DAY",
    "BLOCK_CONFIG",
    "SLOT_DAYS",
    "load_microcosm_panel",
    "microcosm_source_files",
]
