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
- Interleaves ``(env_id, community)`` wells round-robin inside ``calibration_fit`` and
  ``calibration_uq`` (keeping physical wells 100% strictly disjoint across all five stages)
  so both ``calibration_pre_stage`` (first 55% of ``calibration_fit``) and tail validation
  windows (e.g. ``VAL_FRAC=0.16`` and rolling backtests) observe every active species and
  balanced training environments, with 3-day ``NaN`` barriers (15-day slots aligned to
  ``BASE_DAY``) guaranteeing zero cross-well leakage and zero split wells across all five
  ``four_stage`` partitions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from ...data.frame import Frame
from ...data.loaders import register_loader
from ...data.spec import DatasetSpec
from ...task.isolation import register_physical_unit_provider
from .loader import (
    BALANCED_COMMUNITIES_B2,
    BLOCK_CONFIG,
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


def _interleave_env_community(pairs: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Interleave ``(env_id, community)`` wells round-robin across communities while balancing environments.

    Preserves the exact set/multiset of physical wells within a single stage (zero cross-stage movement or
    leakage change), while ensuring every prefix (e.g. ``PRE_FIT_SHARE=0.55``) and every tail window
    (e.g. ``VAL_FRAC=0.16`` / rolling backtests) spans all active communities/species and training
    environments rather than trapping a single monoculture community at the tail or omitting species
    from ``calibration_pre_stage``.
    """

    if len(pairs) <= 1:
        return list(pairs)
    by_comm: dict[int, list[int]] = defaultdict(list)
    comm_order: list[int] = []
    env_total: Counter[int] = Counter()
    for env_id, community in pairs:
        if community not in by_comm:
            comm_order.append(community)
        by_comm[community].append(env_id)
        env_total[env_id] += 1
    # Place communities whose environments have lower stage multiplicity first (Python's Timsort preserves
    # original order on ties), maximizing distinct environment coverage in short prefixes for asymmetric pools
    # like @2 POOLED while keeping Cartesian grids in exact community order.
    comm_order.sort(key=lambda comm: sum(env_total[env_id] for env_id in by_comm[comm]))
    comm_size = {c: len(by_comm[c]) for c in comm_order}
    comm_used: dict[int, int] = {c: 0 for c in comm_order}
    comm_rank = {c: idx for idx, c in enumerate(comm_order)}
    env_seen: Counter[int] = Counter()
    ordered: list[tuple[int, int]] = []
    remaining = len(pairs)
    while remaining > 0:
        # Proportional interleaving: pick lowest fractional progress (used / size, rank).
        # Identical to strict round-robin when all communities have equal well counts, while
        # preventing smaller communities in asymmetric pools from exhausting before PRE_FIT_SHARE.
        community = min(
            (c for c in comm_order if by_comm[c]),
            key=lambda c: (comm_used[c] / comm_size[c], comm_rank[c]),
        )
        avail = by_comm[community]
        best_idx = min(range(len(avail)), key=lambda idx: (env_seen[avail[idx]], idx))
        env_id = avail.pop(best_idx)
        comm_used[community] += 1
        env_seen[env_id] += 1
        ordered.append((env_id, community))
        remaining -= 1
    return ordered


def _interleave_fit_and_uq(
    pairs: list[tuple[int, int]],
    *,
    fit_wells: int | None = None,
    uq_wells: int | None = None,
) -> list[tuple[int, int]]:
    """Apply ``_interleave_env_community`` strictly inside ``calibration_fit`` and ``calibration_uq`` slices."""

    if fit_wells is None:
        return pairs
    n_fit = max(0, int(fit_wells))
    n_uq = max(0, int(uq_wells or 0))
    fit_slice = _interleave_env_community(pairs[:n_fit])
    uq_slice = _interleave_env_community(pairs[n_fit : n_fit + n_uq]) if n_uq > 0 else []
    rest = pairs[n_fit + n_uq :]
    return [*fit_slice, *uq_slice, *rest]


def _pooled_trajectories(
    communities: tuple[int, ...],
    envs: tuple[int, ...],
    *,
    fit_wells: int | None = None,
    uq_wells: int | None = None,
) -> list[tuple[int, int]]:
    """Build pooled trajectories with round-robin ``(env, community)`` interleaving inside fit/uq stages."""

    pairs = [(env_id, community) for community in communities for env_id in envs]
    return _interleave_fit_and_uq(pairs, fit_wells=fit_wells, uq_wells=uq_wells)


def _ood_trajectories(
    dev_communities: tuple[int, ...],
    sealed_communities: tuple[int, ...],
    seen_envs: tuple[int, ...],
    unseen_envs: tuple[int, ...],
    all_envs: tuple[int, ...],
    *,
    fit_wells: int | None = None,
    uq_wells: int | None = None,
) -> list[tuple[int, int]]:
    """Order dev wells with seen treatments first (for fit) and unseen treatments last (for ms).

    Sealed communities appear strictly in the sealed tail across all treatments. Every
    ``(env_id, community)`` well in the block appears exactly once, with round-robin
    ``(env, community)`` interleaving strictly inside ``calibration_fit`` and ``calibration_uq``.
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
    return _interleave_fit_and_uq(pairs, fit_wells=fit_wells, uq_wells=uq_wells)


CONTROL_BLOCK_CONFIG: dict[str, dict] = {
    "block1_data.csv": {
        "block": 1,
        "species": (1, 2, 3, 4, 5),
        "exclude_communities": frozenset(),
        "failed_snapshot_is_missing": False,
        "episodes": (
            (
                "B1_POOLED",
                _pooled_trajectories(BALANCED_COMMUNITIES_B1_V2, B1_ALL_ENVS, fit_wells=48, uq_wells=32),
            ),
            (
                "B1_OOD_A",
                _ood_trajectories(
                    B1_DEV_COMMUNITIES,
                    B1_SEALED_COMMUNITIES,
                    B1_OOD_A_SEEN,
                    B1_OOD_A_UNSEEN,
                    B1_ALL_ENVS,
                    fit_wells=48,
                    uq_wells=32,
                ),
            ),
            (
                "B1_OOD_B",
                _ood_trajectories(
                    B1_DEV_COMMUNITIES,
                    B1_SEALED_COMMUNITIES,
                    B1_OOD_A_UNSEEN,
                    B1_OOD_A_SEEN,
                    B1_ALL_ENVS,
                    fit_wells=48,
                    uq_wells=32,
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
            (
                "B2_POOLED",
                _pooled_trajectories(BALANCED_COMMUNITIES_B2_V2, B2_ALL_ENVS, fit_wells=96, uq_wells=64),
            ),
            (
                "B2_OOD_A",
                _ood_trajectories(
                    B2_DEV_COMMUNITIES,
                    B2_SEALED_COMMUNITIES,
                    B2_OOD_A_SEEN,
                    B2_OOD_A_UNSEEN,
                    B2_ALL_ENVS,
                    fit_wells=96,
                    uq_wells=64,
                ),
            ),
            (
                "B2_OOD_B",
                _ood_trajectories(
                    B2_DEV_COMMUNITIES,
                    B2_SEALED_COMMUNITIES,
                    B2_OOD_A_UNSEEN,
                    B2_OOD_A_SEEN,
                    B2_ALL_ENVS,
                    fit_wells=96,
                    uq_wells=64,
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


def _microcosm_control_revision(spec: DatasetSpec) -> dict[str, object]:
    cfg = _control_block_config(spec)
    return {
        "revision": "microcosm_control_panel/2",
        "episodes": [
            [ep_name, [[int(e), int(c)] for e, c in pairs]]
            for ep_name, pairs in cfg["episodes"]
        ],
    }


register_loader(
    "microcosm_control_panel",
    load_microcosm_control_panel,
    files=microcosm_source_files,
    revision=_microcosm_control_revision,
)


# ---------------------------------------------------------------------------
# Microcosm Control World Model @2 (physically well-disjoint train / holdout)
# ---------------------------------------------------------------------------
# Partitions the development communities into strictly disjoint Train vs Holdout
# pools while preserving the exact 7 sealed communities verbatim for validation
# (4 comms) and final_test (3 comms):
#   - Block 1 (@2): 96 wells/episode = 12 fit + 8 uq + 20 ms + 32 val + 24 final_test
#     * Train pool (9 comms): pooled fit=(1,12,13,21), uq=(2,19), ms=(9,10,18) — strictly
#       community-disjoint across fit/uq/ms so calibration_uq mirrors unseen-community
#       generalization and every species spans >= 2 wide positive inoc_frac levels in fit.
#       OOD_A fit=(12,13,21) and uq=(2,19) use only E_seen; B1_POOLED.fit puts E_unseen
#       only on comm 1 (not in OOD_A), B1_POOLED.uq uses only E_seen (full-rank Res III),
#       and B1_POOLED.ms uses comms (9,10,18) disjoint from OOD_A -> ZERO bidirectional
#       intra-train (fit | uq) -> model_selection well overlap!
#     * Holdout pool (5 comms): fit=(6,8,14), uq=(4,17) -> B1_OOD_B (0 overlap with train).
#   - Block 2 (@2): 192 wells/episode = 24 fit + 16 uq + 40 ms + 64 val + 48 final_test
#     * Train pool (8 comms): pooled fit=(8,12,21), uq=(1,20), ms=(6,14,18) — strictly
#       community-disjoint across fit/uq/ms; every species spans {0.0, 0.2, 0.5} inoc_frac
#       and all 16 environments including ND={0, 3, 6, 9} endpoints in calibration_fit.
#       OOD_A fit=(8,12,18) and uq=(1,20) use only E_seen; B2_POOLED.fit puts E_unseen
#       only on comm 21 (not in OOD_A), B2_POOLED.uq uses only E_seen (full-rank 7/7),
#       and B2_POOLED.ms puts E_seen only on comms (6,14) disjoint from OOD_A -> ZERO
#       bidirectional intra-train (fit | uq) -> model_selection well overlap!
#     * Holdout pool (5 comms): fit=(5,7,11), uq=(4,17) -> B2_OOD_B (0 overlap with train).
# Every OOD episode keeps calibration_fit + calibration_uq strictly inside E_seen
# and model_selection strictly inside E_unseen (0 treatment overlap).

B1_V2_POOLED_FIT_COMMUNITIES: tuple[int, ...] = (1, 12, 13, 21)
B1_V2_POOLED_UQ_COMMUNITIES: tuple[int, ...] = (2, 19)
B1_V2_POOLED_MS_COMMUNITIES: tuple[int, ...] = (9, 10, 18)
B1_V2_TRAIN_FIT_COMMUNITIES: tuple[int, ...] = (12, 13, 21)
B1_V2_TRAIN_UQ_COMMUNITIES: tuple[int, ...] = B1_V2_POOLED_UQ_COMMUNITIES
B1_V2_TRAIN_DEV_COMMUNITIES: tuple[int, ...] = (
    *B1_V2_POOLED_FIT_COMMUNITIES,
    *B1_V2_POOLED_UQ_COMMUNITIES,
    *B1_V2_POOLED_MS_COMMUNITIES,
)
B1_V2_HOLDOUT_FIT_COMMUNITIES: tuple[int, ...] = (6, 8, 14)
B1_V2_HOLDOUT_UQ_COMMUNITIES: tuple[int, ...] = (4, 17)
B1_V2_HOLDOUT_DEV_COMMUNITIES: tuple[int, ...] = (
    *B1_V2_HOLDOUT_FIT_COMMUNITIES,
    *B1_V2_HOLDOUT_UQ_COMMUNITIES,
)

B2_V2_POOLED_FIT_COMMUNITIES: tuple[int, ...] = (8, 12, 21)
B2_V2_POOLED_UQ_COMMUNITIES: tuple[int, ...] = (1, 20)
B2_V2_POOLED_MS_COMMUNITIES: tuple[int, ...] = (6, 14, 18)
B2_V2_TRAIN_FIT_COMMUNITIES: tuple[int, ...] = (8, 12, 18)
B2_V2_TRAIN_UQ_COMMUNITIES: tuple[int, ...] = B2_V2_POOLED_UQ_COMMUNITIES
B2_V2_TRAIN_DEV_COMMUNITIES: tuple[int, ...] = (
    *B2_V2_POOLED_FIT_COMMUNITIES,
    *B2_V2_POOLED_UQ_COMMUNITIES,
    *B2_V2_POOLED_MS_COMMUNITIES,
)
B2_V2_HOLDOUT_FIT_COMMUNITIES: tuple[int, ...] = (5, 7, 11)
B2_V2_HOLDOUT_UQ_COMMUNITIES: tuple[int, ...] = (4, 17)
B2_V2_HOLDOUT_DEV_COMMUNITIES: tuple[int, ...] = (
    *B2_V2_HOLDOUT_FIT_COMMUNITIES,
    *B2_V2_HOLDOUT_UQ_COMMUNITIES,
)


def _pooled_trajectories_v2(
    fit_assignments: Sequence[tuple[int, Sequence[int]]],
    uq_assignments: Sequence[tuple[int, Sequence[int]]],
    ms_assignments: Sequence[tuple[int, Sequence[int]]],
    sealed_communities: tuple[int, ...],
    all_envs: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Build @2 pooled trajectory with strictly community-disjoint fit, uq, ms, and sealed stages.

    Uses only the train development community pool so pooled + OOD_A share zero physical wells
    with the holdout development pool used by OOD_B, while keeping ``calibration_fit``,
    ``calibration_uq``, and ``model_selection`` strictly community-disjoint (so ``calibration_uq``
    mirrors unseen-community generalization), covering all species (inoculated and uninoculated)
    and full environmental factor endpoints in every stage.
    """

    fit_comms = {int(c) for c, _ in fit_assignments}
    uq_comms = {int(c) for c, _ in uq_assignments}
    ms_comms = {int(c) for c, _ in ms_assignments}
    sealed_comms = {int(c) for c in sealed_communities}
    if (
        (fit_comms & uq_comms)
        or (fit_comms & ms_comms)
        or (uq_comms & ms_comms)
        or ((fit_comms | uq_comms | ms_comms) & sealed_comms)
    ):
        raise ValueError("pooled @2 stages must be strictly community-disjoint")

    fit_pairs = _interleave_env_community(
        [(int(e), int(c)) for c, env_seq in fit_assignments for e in env_seq]
    )
    uq_pairs = _interleave_env_community(
        [(int(e), int(c)) for c, env_seq in uq_assignments for e in env_seq]
    )
    ms_pairs = [(int(e), int(c)) for c, env_seq in ms_assignments for e in env_seq]
    sealed_pairs = [(int(e), int(c)) for c in sealed_communities for e in all_envs]
    return [*fit_pairs, *uq_pairs, *ms_pairs, *sealed_pairs]


def _ood_trajectories_v2(
    fit_communities: tuple[int, ...],
    uq_communities: tuple[int, ...],
    sealed_communities: tuple[int, ...],
    seen_envs: tuple[int, ...],
    unseen_envs: tuple[int, ...],
    all_envs: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Build @2 OOD trajectory with zero unseen treatments in calibration_fit + calibration_uq.

    - ``calibration_fit``: ``fit_communities`` x ``seen_envs`` (interleaved round-robin)
    - ``calibration_uq``: ``uq_communities`` x ``seen_envs`` (unseen communities, seen envs only, interleaved)
    - ``model_selection``: ``(fit + uq communities)`` x ``unseen_envs`` (100% unseen treatments)
    - ``validation`` + ``final_test``: ``sealed_communities`` x ``all_envs`` (preserved verbatim)
    """

    fit_pairs = _interleave_env_community([(e, c) for c in fit_communities for e in seen_envs])
    uq_pairs = _interleave_env_community([(e, c) for c in uq_communities for e in seen_envs])
    ms_pairs = [(e, c) for c in (*fit_communities, *uq_communities) for e in unseen_envs]
    sealed_pairs = [(e, c) for c in sealed_communities for e in all_envs]
    return [*fit_pairs, *uq_pairs, *ms_pairs, *sealed_pairs]


CONTROL_BLOCK_CONFIG_V2: dict[str, dict] = {
    "block1_data.csv": {
        "block": 1,
        "species": (1, 2, 3, 4, 5),
        "exclude_communities": frozenset(),
        "failed_snapshot_is_missing": False,
        "stage_well_counts": (12, 8, 20, 32, 24),
        "episodes": (
            (
                "B1_POOLED",
                _pooled_trajectories_v2(
                    fit_assignments=(
                        (B1_V2_POOLED_FIT_COMMUNITIES[0], B1_OOD_A_UNSEEN),
                        (B1_V2_POOLED_FIT_COMMUNITIES[1], (1, 4, 6)),
                        (B1_V2_POOLED_FIT_COMMUNITIES[2], (4, 7)),
                        (B1_V2_POOLED_FIT_COMMUNITIES[3], (1, 6, 7)),
                    ),
                    uq_assignments=(
                        (B1_V2_POOLED_UQ_COMMUNITIES[0], B1_OOD_A_SEEN),
                        (B1_V2_POOLED_UQ_COMMUNITIES[1], B1_OOD_A_SEEN),
                    ),
                    ms_assignments=(
                        (B1_V2_POOLED_MS_COMMUNITIES[0], (*B1_OOD_A_SEEN, *B1_OOD_A_UNSEEN[:2])),
                        (B1_V2_POOLED_MS_COMMUNITIES[1], (*B1_OOD_A_UNSEEN, *B1_OOD_A_SEEN[:3])),
                        (B1_V2_POOLED_MS_COMMUNITIES[2], (*B1_OOD_A_SEEN, *B1_OOD_A_UNSEEN[1:])),
                    ),
                    sealed_communities=B1_SEALED_COMMUNITIES,
                    all_envs=B1_ALL_ENVS,
                ),
            ),
            (
                "B1_OOD_A",
                _ood_trajectories_v2(
                    B1_V2_TRAIN_FIT_COMMUNITIES,
                    B1_V2_TRAIN_UQ_COMMUNITIES,
                    B1_SEALED_COMMUNITIES,
                    B1_OOD_A_SEEN,
                    B1_OOD_A_UNSEEN,
                    B1_ALL_ENVS,
                ),
            ),
            (
                "B1_OOD_B",
                _ood_trajectories_v2(
                    B1_V2_HOLDOUT_FIT_COMMUNITIES,
                    B1_V2_HOLDOUT_UQ_COMMUNITIES,
                    B1_SEALED_COMMUNITIES,
                    B1_OOD_A_UNSEEN,
                    B1_OOD_A_SEEN,
                    B1_ALL_ENVS,
                ),
            ),
        ),
    },
    "block2_data.csv": {
        "block": 2,
        "species": (1, 2, 4, 5),
        "exclude_communities": frozenset({3}),
        "failed_snapshot_is_missing": True,
        "stage_well_counts": (24, 16, 40, 64, 48),
        "episodes": (
            (
                "B2_POOLED",
                _pooled_trajectories_v2(
                    fit_assignments=(
                        (B2_V2_POOLED_FIT_COMMUNITIES[0], B2_OOD_A_SEEN),
                        (B2_V2_POOLED_FIT_COMMUNITIES[1], B2_OOD_A_SEEN),
                        (B2_V2_POOLED_FIT_COMMUNITIES[2], B2_OOD_A_UNSEEN),
                    ),
                    uq_assignments=(
                        (B2_V2_POOLED_UQ_COMMUNITIES[0], B2_OOD_A_SEEN),
                        (B2_V2_POOLED_UQ_COMMUNITIES[1], B2_OOD_A_SEEN),
                    ),
                    ms_assignments=(
                        (B2_V2_POOLED_MS_COMMUNITIES[0], B2_ALL_ENVS),
                        (B2_V2_POOLED_MS_COMMUNITIES[1], B2_ALL_ENVS),
                        (B2_V2_POOLED_MS_COMMUNITIES[2], B2_OOD_A_UNSEEN),
                    ),
                    sealed_communities=B2_SEALED_COMMUNITIES,
                    all_envs=B2_ALL_ENVS,
                ),
            ),
            (
                "B2_OOD_A",
                _ood_trajectories_v2(
                    B2_V2_TRAIN_FIT_COMMUNITIES,
                    B2_V2_TRAIN_UQ_COMMUNITIES,
                    B2_SEALED_COMMUNITIES,
                    B2_OOD_A_SEEN,
                    B2_OOD_A_UNSEEN,
                    B2_ALL_ENVS,
                ),
            ),
            (
                "B2_OOD_B",
                _ood_trajectories_v2(
                    B2_V2_HOLDOUT_FIT_COMMUNITIES,
                    B2_V2_HOLDOUT_UQ_COMMUNITIES,
                    B2_SEALED_COMMUNITIES,
                    B2_OOD_A_UNSEEN,
                    B2_OOD_A_SEEN,
                    B2_ALL_ENVS,
                ),
            ),
        ),
    },
}


def _control_block_config_v2(spec: DatasetSpec) -> dict:
    config = CONTROL_BLOCK_CONFIG_V2.get(spec.episodes)
    if config is None:
        raise ValueError(f"{spec.id}: unsupported microcosm control v2 data table {spec.episodes!r}")
    return config


def load_microcosm_control_panel_v2(spec: DatasetSpec, root: Path) -> Frame:
    """Build a @2 physically well-disjoint Control World Model ``Frame``."""

    config = _control_block_config_v2(spec)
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


def _microcosm_control_v2_revision(spec: DatasetSpec) -> dict[str, object]:
    """Config-derived cache revision for @2 disjoint microcosm loader."""

    cfg = _control_block_config_v2(spec)
    return {
        "revision": "microcosm_control_panel_v2/3",
        "stage_well_counts": list(cfg["stage_well_counts"]),
        "episodes": [
            [ep_name, [[int(e), int(c)] for e, c in pairs]]
            for ep_name, pairs in cfg["episodes"]
        ],
    }


register_loader(
    "microcosm_control_panel_v2",
    load_microcosm_control_panel_v2,
    files=microcosm_source_files,
    revision=_microcosm_control_v2_revision,
)


# ---------------------------------------------------------------------------
# Physical well inventory & train/holdout/OOD isolation assertions
# ---------------------------------------------------------------------------

DISJOINT_MICROCOSM_DATASETS: frozenset[str] = frozenset({
    "microcosm_algae_b1_2026_v2_disjoint",
    "microcosm_algae_b2_2026_v2_disjoint",
})
_STAGE_NAMES: tuple[str, ...] = (
    "calibration_fit",
    "calibration_uq",
    "model_selection",
    "validation",
    "final_test",
)
_V1_STAGE_COUNTS: dict[str, tuple[str, tuple[int, int, int, int, int]]] = {
    "microcosm_algae_b1_2026": ("block1_data.csv", (10, 6, 12, 8, 6)),
    "microcosm_algae_b2_2026": ("block2_data.csv", (10, 8, 8, 8, 6)),
}
_V2_STAGE_COUNTS: dict[str, tuple[str, tuple[int, int, int, int, int]]] = {
    "microcosm_algae_b1_2026_v2": ("block1_data.csv", (48, 32, 32, 32, 24)),
    "microcosm_algae_b2_2026_v2": ("block2_data.csv", (96, 64, 48, 64, 48)),
}
_V2_DISJOINT_TABLES: dict[str, str] = {
    "microcosm_algae_b1_2026_v2_disjoint": "block1_data.csv",
    "microcosm_algae_b2_2026_v2_disjoint": "block2_data.csv",
}


def microcosm_episode_stage_wells(
    dataset_id: str,
    episode: str,
) -> dict[str, set[tuple[int, int, int]]] | None:
    """Return physical ``(block, env_id, community)`` wells per stage for a microcosm ``(dataset, episode)``."""

    if dataset_id in _V2_DISJOINT_TABLES:
        cfg = CONTROL_BLOCK_CONFIG_V2[_V2_DISJOINT_TABLES[dataset_id]]
        block = int(cfg["block"])
        counts = cfg["stage_well_counts"]
        pairs = next((p for ep_name, p in cfg["episodes"] if ep_name == episode), None)
        if pairs is None:
            return None
        out: dict[str, set[tuple[int, int, int]]] = {}
        offset = 0
        for st_name, cnt in zip(_STAGE_NAMES, counts, strict=True):
            out[st_name] = {(block, int(e), int(c)) for e, c in pairs[offset : offset + cnt]}
            offset += cnt
        return out

    if dataset_id in _V2_STAGE_COUNTS:
        table_name, counts = _V2_STAGE_COUNTS[dataset_id]
        cfg = CONTROL_BLOCK_CONFIG[table_name]
        block = int(cfg["block"])
        pairs = next((p for ep_name, p in cfg["episodes"] if ep_name == episode), None)
        if pairs is None:
            return None
        out = {}
        offset = 0
        for st_name, cnt in zip(_STAGE_NAMES, counts, strict=True):
            out[st_name] = {(block, int(e), int(c)) for e, c in pairs[offset : offset + cnt]}
            offset += cnt
        return out

    if dataset_id in _V1_STAGE_COUNTS:
        table_name, counts = _V1_STAGE_COUNTS[dataset_id]
        cfg = BLOCK_CONFIG[table_name]
        block = int(cfg["block"])
        ep_envs = next((envs for ep_name, envs in cfg["episodes"] if ep_name == episode), None)
        if ep_envs is None:
            return None
        excluded = cfg.get("exclude_communities") or frozenset()
        comms = [int(c) for c in cfg["communities"] if int(c) not in excluded]
        pairs = [(int(e), int(c)) for c in comms for e in ep_envs]
        out = {}
        offset = 0
        for st_name, cnt in zip(_STAGE_NAMES, counts, strict=True):
            out[st_name] = {(block, int(e), int(c)) for e, c in pairs[offset : offset + cnt]}
            offset += cnt
        return out

    return None


def _resolve_task_stage_wells(task_ref: str) -> tuple[str, str, dict[str, set[tuple[int, int, int]]]] | None:
    from ...task.spec import task_spec

    try:
        spec = task_spec(task_ref)
    except (KeyError, ValueError):
        return None
    if len(spec.episodes) != 1:
        return None
    ep = spec.episodes[0]
    wells = microcosm_episode_stage_wells(spec.dataset, ep)
    if wells is None:
        return None
    return spec.dataset, ep, wells


def microcosm_dev_physical_wells(task_ref: str) -> set[tuple[int, int, int]]:
    """Return physical ``(block, env_id, community)`` development wells (fit + uq + ms) for ``task_ref``."""

    resolved = _resolve_task_stage_wells(task_ref)
    if resolved is None:
        return set()
    _, _, stages = resolved
    return set().union(
        stages["calibration_fit"],
        stages["calibration_uq"],
        stages["model_selection"],
    )


def microcosm_sealed_physical_wells(task_ref: str) -> set[tuple[int, int, int]]:
    """Return physical ``(block, env_id, community)`` sealed wells (validation + final_test) for ``task_ref``."""

    resolved = _resolve_task_stage_wells(task_ref)
    if resolved is None:
        return set()
    _, _, stages = resolved
    return set().union(stages["validation"], stages["final_test"])


def uses_disjoint_microcosm_protocol(task_refs: Sequence[str]) -> bool:
    """True when any task reference uses a physically well-disjoint microcosm dataset (``@2``+)."""

    from ...task.spec import task_spec

    for ref in task_refs:
        try:
            spec = task_spec(ref)
        except (KeyError, ValueError):
            continue
        if spec.dataset in DISJOINT_MICROCOSM_DATASETS:
            return True
    return False


def check_microcosm_suite_physical_isolation(
    train_refs: Sequence[str],
    holdout_refs: Sequence[str],
    *,
    suite_id: str = "",
) -> list[str]:
    """Verify physical ``(block, env_id, community)`` train/holdout zero-intersection, sealed protection,
    and OOD treatment separation (``calibration_fit + calibration_uq`` disjoint from ``model_selection``)."""

    prefix = f"suite {suite_id}: " if suite_id else ""
    violations: list[str] = []
    train_dev: set[tuple[int, int, int]] = set()
    holdout_dev: set[tuple[int, int, int]] = set()
    sealed_all: set[tuple[int, int, int]] = set()

    for side, refs, dev_acc in (("train", train_refs, train_dev), ("holdout", holdout_refs, holdout_dev)):
        side_tasks: list[tuple[str, bool, set[tuple[int, int, int]], set[tuple[int, int, int]]]] = []
        for ref in refs:
            resolved = _resolve_task_stage_wells(ref)
            if resolved is None:
                continue
            ds_id, ep, stages = resolved
            vis_wells = set().union(stages["calibration_fit"], stages["calibration_uq"])
            ms_wells = set(stages["model_selection"])
            dev_wells = set().union(vis_wells, ms_wells)
            sealed_wells = set().union(stages["validation"], stages["final_test"])
            dev_acc.update(dev_wells)
            sealed_all.update(sealed_wells)
            side_tasks.append((ref, ds_id in DISJOINT_MICROCOSM_DATASETS, vis_wells, ms_wells))
            if dev_wells & sealed_wells:
                violations.append(
                    f"{prefix}{ref} ({side}) overlaps {len(dev_wells & sealed_wells)} physical dev/sealed wells"
                )
            if "_OOD_" in ep:
                cal_envs = {e for (_b, e, _c) in vis_wells}
                ms_envs = {e for (_b, e, _c) in ms_wells}
                env_overlap = sorted(cal_envs & ms_envs)
                if env_overlap:
                    violations.append(
                        f"{prefix}{ref} ({side}) OOD calibration_fit+calibration_uq overlaps "
                        f"model_selection treatments {env_overlap}"
                    )
        for ref_a, strict_a, vis_a, _ms_a in side_tasks:
            for ref_b, strict_b, _vis_b, ms_b in side_tasks:
                if not (strict_a or strict_b):
                    continue
                intra_overlap = vis_a & ms_b
                if intra_overlap:
                    violations.append(
                        f"{prefix}{ref_a} ({side}) visible calibration_fit+calibration_uq overlaps "
                        f"{ref_b} ({side}) model_selection on {len(intra_overlap)} physical wells (must be 0)"
                    )

    cross_overlap = train_dev & holdout_dev
    if cross_overlap:
        violations.append(
            f"{prefix}train and holdout share {len(cross_overlap)} physical microcosm "
            f"(block, env_id, community) development wells (must be 0)"
        )
    if (train_dev | holdout_dev) & sealed_all:
        violations.append(
            f"{prefix}development and sealed pools share {len((train_dev | holdout_dev) & sealed_all)} "
            "physical microcosm wells (must be 0)"
        )
    return violations


def _microcosm_ood_treatments(
    episode: str,
    stages: dict[str, set[tuple[int, int, int]]],
) -> tuple[set[int], set[int]] | None:
    if "_OOD_" not in episode:
        return None
    cal_envs = {int(e) for (_b, e, _c) in (stages["calibration_fit"] | stages["calibration_uq"])}
    ms_envs = {int(e) for (_b, e, _c) in stages["model_selection"]}
    return cal_envs, ms_envs


for _ds_id in (*_V1_STAGE_COUNTS, *_V2_STAGE_COUNTS):
    register_physical_unit_provider(
        _ds_id,
        microcosm_episode_stage_wells,
        strict_disjoint=False,
        ood_treatments=_microcosm_ood_treatments,
    )
for _ds_id in _V2_DISJOINT_TABLES:
    register_physical_unit_provider(
        _ds_id,
        microcosm_episode_stage_wells,
        strict_disjoint=True,
        ood_treatments=_microcosm_ood_treatments,
    )


__all__ = [
    "B1_ALL_ENVS",
    "B1_DEV_COMMUNITIES",
    "B1_OOD_A_SEEN",
    "B1_OOD_A_UNSEEN",
    "B1_SEALED_COMMUNITIES",
    "B1_V2_HOLDOUT_DEV_COMMUNITIES",
    "B1_V2_HOLDOUT_FIT_COMMUNITIES",
    "B1_V2_HOLDOUT_UQ_COMMUNITIES",
    "B1_V2_POOLED_FIT_COMMUNITIES",
    "B1_V2_POOLED_MS_COMMUNITIES",
    "B1_V2_POOLED_UQ_COMMUNITIES",
    "B1_V2_TRAIN_DEV_COMMUNITIES",
    "B1_V2_TRAIN_FIT_COMMUNITIES",
    "B1_V2_TRAIN_UQ_COMMUNITIES",
    "B2_ALL_ENVS",
    "B2_DEV_COMMUNITIES",
    "B2_OOD_A_SEEN",
    "B2_OOD_A_UNSEEN",
    "B2_SEALED_COMMUNITIES",
    "B2_V2_HOLDOUT_DEV_COMMUNITIES",
    "B2_V2_HOLDOUT_FIT_COMMUNITIES",
    "B2_V2_HOLDOUT_UQ_COMMUNITIES",
    "B2_V2_POOLED_FIT_COMMUNITIES",
    "B2_V2_POOLED_MS_COMMUNITIES",
    "B2_V2_POOLED_UQ_COMMUNITIES",
    "B2_V2_TRAIN_DEV_COMMUNITIES",
    "B2_V2_TRAIN_FIT_COMMUNITIES",
    "B2_V2_TRAIN_UQ_COMMUNITIES",
    "BALANCED_COMMUNITIES_B1_V2",
    "BALANCED_COMMUNITIES_B2_V2",
    "CONTROL_BLOCK_CONFIG",
    "CONTROL_BLOCK_CONFIG_V2",
    "DISJOINT_MICROCOSM_DATASETS",
    "check_microcosm_suite_physical_isolation",
    "load_microcosm_control_panel",
    "load_microcosm_control_panel_v2",
    "microcosm_dev_physical_wells",
    "microcosm_episode_stage_wells",
    "microcosm_sealed_physical_wells",
    "uses_disjoint_microcosm_protocol",
]
