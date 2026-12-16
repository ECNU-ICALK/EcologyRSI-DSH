"""Control World Model (v2) panel-trajectory loader for the 5-species microalgae microcosm.

Builds unified ``known_future`` daily control frames for Block 1 (Temperature x Light x P)
and Block 2 (Light Color x N x P and Light Intensity Gradient) without modifying v1 data or
loaders:

- Replaces v1 horizon-hardcoded lookaheads (``dilution_next_1d/2d/3d``, ``post_dilution``,
  ``days_since_dilution``) with ONE atomic daily ``role="action"`` column:
  ``dilution_event`` (``1.0`` on Day 7, ``0.0`` on Days 1..6 and 8..12, ``NaN`` in 3-day
  inter-well barriers).
- Exposes experimental treatment factors (``temperature_c``, ``nd_filter_level``,
  ``light_*``, ``nitrogen_wc_pct``, ``phosphorus_wc_pct``) under ``role="environment"``
  so tasks can declare ``known_future_roles = ["action", "environment"]``.
- Moves ``culture_day`` into historical-only ``role="community_state"`` alongside
  ``log_total_density`` and exposes evaluation-only ``dilution_shock_flag`` under
  ``role="audit"`` for ``strata_mode = "interval_any"`` dilution-crossing stratification.
- Constructs three **equal-length** episodes per block (required by ``four_stage._calendar``
  which spans all optimization episodes):
  - ``B1_POOLED`` / ``B2_POOLED``: all treatments present in every stage (unseen community
    compositions across the full factorial treatment space).
  - ``B1_OOD_A`` / ``B1_OOD_B`` (Resolution III ``2^(3-1)`` complementary orthogonal
    half-fractions) and ``B2_OOD_A`` / ``B2_OOD_B`` (complementary full-rank 8-vs-8
    treatment splits): ``calibration_fit`` sees only ``E_seen``, ``model_selection`` evaluates
    100% unseen treatment combinations ``E_unseen``, and sealed ``validation``/``final_test``
    preserve v1's exact sealed community sets (with ``7 <-> 15`` swapped inside Block 1 sealed
    to ensure all 5 species are inoculated in ``final_test``).
- Orders wells **community outer, environment inner** so ``calibration_pre_stage`` (first 55%
  of ``calibration_fit``) observes every training environment, with 3-day ``NaN`` barriers
  (15-day slots aligned to ``BASE_DAY``) guaranteeing zero cross-well leakage and zero split
  wells across all five ``four_stage`` partitions.
"""

from __future__ import annotations

from pathlib import Path

from ...data.frame import Frame
from ...data.loaders import register_loader
from ...data.spec import DatasetSpec
from .loader import (
    BALANCED_COMMUNITIES_B2,
    _assemble_microcosm_frame,
    microcosm_source_files,
)

# Block 1 v2 community order: preserves the exact 14 v1 development communities and exact 7 v1
# sealed communities, swapping 7 <-> 15 strictly inside sealed so all 5 species (including S1)
# have >= 1 inoculated community in final_test as well as every other stage:
#   - calibration_fit (6): (1, 12, 13, 18, 10, 21)
#   - calibration_uq  (4): (4, 9, 6, 19)
#   - model_selection (4): (2, 14, 8, 17)
#   - validation      (4): (5, 11, 16, 15)
#   - final_test      (3): (3, 7, 20)
BALANCED_COMMUNITIES_B1_V2: tuple[int, ...] = (
    1, 12, 13, 18, 10, 21,
    4, 9, 6, 19,
    2, 14, 8, 17,
    5, 11, 16, 15,
    3, 7, 20,
)
B1_DEV_COMMUNITIES: tuple[int, ...] = BALANCED_COMMUNITIES_B1_V2[:14]
B1_SEALED_COMMUNITIES: tuple[int, ...] = BALANCED_COMMUNITIES_B1_V2[14:]

# Block 2 v2 community order: identical to v1 BALANCED_COMMUNITIES_B2 (S3 excluded, 20 active):
#   - calibration_fit (6): (17, 4, 12, 1, 18, 5)
#   - calibration_uq  (4): (6, 8, 20, 7)
#   - model_selection (3): (14, 11, 21)
#   - validation      (4): (2, 13, 9, 16)
#   - final_test      (3): (10, 15, 19)
BALANCED_COMMUNITIES_B2_V2: tuple[int, ...] = BALANCED_COMMUNITIES_B2
B2_DEV_COMMUNITIES: tuple[int, ...] = BALANCED_COMMUNITIES_B2_V2[:13]
B2_SEALED_COMMUNITIES: tuple[int, ...] = BALANCED_COMMUNITIES_B2_V2[13:]

B1_ALL_ENVS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
# Resolution III 2^(3-1) orthogonal half-fractions (rank 4/4, cond 3.73 each):
#   E_A = {1:(25,L0,P1), 4:(25,L9,P100), 6:(35,L0,P100), 7:(35,L9,P1)}
#   E_B = {2:(25,L0,P100), 3:(25,L9,P1), 5:(35,L0,P1), 8:(35,L9,P100)}
B1_OOD_A_SEEN: tuple[int, ...] = (1, 4, 6, 7)
B1_OOD_A_UNSEEN: tuple[int, ...] = (2, 3, 5, 8)

B2_ALL_ENVS: tuple[int, ...] = (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 2, 21, 22, 4)
# Complementary full-rank (7/7) 8-vs-8 Block 2 splits:
#   E_A spans all 4 light colors, N {1,100}, P {1,100}, and endpoint ND {0,9} (tests interior 3ND/6ND)
#   E_B spans all 4 light colors, N {1,100}, P {1,100}, and ND {0,3,6} (tests 9ND extrapolation)
B2_OOD_A_SEEN: tuple[int, ...] = (9, 12, 14, 15, 17, 20, 2, 4)
B2_OOD_A_UNSEEN: tuple[int, ...] = (10, 11, 13, 16, 18, 19, 21, 22)


def _pooled_trajectories(
    communities: tuple[int, ...],
    envs: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Order wells community-outer, env-inner across all factorial treatments."""

    return [(env_id, community) for community in communities for env_id in envs]


def _ood_trajectories(
    dev_communities: tuple[int, ...],
    sealed_communities: tuple[int, ...],
    seen_envs: tuple[int, ...],
    unseen_envs: tuple[int, ...],
    all_envs: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Order dev wells with seen treatments first (for fit) and unseen treatments last (for ms).

    Sealed communities appear strictly in the sealed tail across all treatments. Every
    ``(env_id, community)`` well in the block appears exactly once.
    """

    pairs: list[tuple[int, int]] = []
    for community in dev_communities:
        for env_id in seen_envs:
            pairs.append((env_id, community))
    for community in dev_communities:
        for env_id in unseen_envs:
            pairs.append((env_id, community))
    for community in sealed_communities:
        for env_id in all_envs:
            pairs.append((env_id, community))
    return pairs


CONTROL_BLOCK_CONFIG: dict[str, dict] = {
    "block1_data.csv": {
        "block": 1,
        "species": (1, 2, 3, 4, 5),
        "exclude_communities": frozenset(),
        "failed_snapshot_is_missing": False,
        "episodes": (
            ("B1_POOLED", _pooled_trajectories(BALANCED_COMMUNITIES_B1_V2, B1_ALL_ENVS)),
            (
                "B1_OOD_A",
                _ood_trajectories(
                    B1_DEV_COMMUNITIES, B1_SEALED_COMMUNITIES, B1_OOD_A_SEEN, B1_OOD_A_UNSEEN, B1_ALL_ENVS
                ),
            ),
            (
                "B1_OOD_B",
                _ood_trajectories(
                    B1_DEV_COMMUNITIES, B1_SEALED_COMMUNITIES, B1_OOD_A_UNSEEN, B1_OOD_A_SEEN, B1_ALL_ENVS
                ),
            ),
        ),
    },
    "block2_data.csv": {
        "block": 2,
        "species": (1, 2, 4, 5),
        "exclude_communities": frozenset({3}),
        "failed_snapshot_is_missing": True,
        "episodes": (
            ("B2_POOLED", _pooled_trajectories(BALANCED_COMMUNITIES_B2_V2, B2_ALL_ENVS)),
            (
                "B2_OOD_A",
                _ood_trajectories(
                    B2_DEV_COMMUNITIES, B2_SEALED_COMMUNITIES, B2_OOD_A_SEEN, B2_OOD_A_UNSEEN, B2_ALL_ENVS
                ),
            ),
            (
                "B2_OOD_B",
                _ood_trajectories(
                    B2_DEV_COMMUNITIES, B2_SEALED_COMMUNITIES, B2_OOD_A_UNSEEN, B2_OOD_A_SEEN, B2_ALL_ENVS
                ),
            ),
        ),
    },
}


def _control_block_config(spec: DatasetSpec) -> dict:
    config = CONTROL_BLOCK_CONFIG.get(spec.episodes)
    if config is None:
        raise ValueError(f"{spec.id}: unsupported microcosm control data table {spec.episodes!r}")
    return config


def load_microcosm_control_panel(spec: DatasetSpec, root: Path) -> Frame:
    """Build a v2 Control World Model ``Frame`` with atomic daily controls and equal-length episodes."""

    config = _control_block_config(spec)
    return _assemble_microcosm_frame(
        spec,
        root,
        config,
        config["episodes"],
        lambda day: {
            "dilution_event": 1.0 if day == 7 else 0.0,
            "dilution_shock_flag": 1.0 if day == 7 else 0.0,
        },
    )


register_loader("microcosm_control_panel", load_microcosm_control_panel, files=microcosm_source_files)

__all__ = [
    "B1_ALL_ENVS",
    "B1_DEV_COMMUNITIES",
    "B1_OOD_A_SEEN",
    "B1_OOD_A_UNSEEN",
    "B1_SEALED_COMMUNITIES",
    "B2_ALL_ENVS",
    "B2_DEV_COMMUNITIES",
    "B2_OOD_A_SEEN",
    "B2_OOD_A_UNSEEN",
    "B2_SEALED_COMMUNITIES",
    "BALANCED_COMMUNITIES_B1_V2",
    "BALANCED_COMMUNITIES_B2_V2",
    "CONTROL_BLOCK_CONFIG",
    "load_microcosm_control_panel",
]
