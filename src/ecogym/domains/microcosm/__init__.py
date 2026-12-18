"""Freshwater microalgae microcosm domain pack (v1 & v2 Control World Model).

Ships the v1 2026 5-species microalgae microcosm Block 1 (Temperature x Light x P) and Block 2
(Light Color x N x P and Light Intensity Gradient) dataset specs, community log-density
forecasting task cards, expert solver (``microcosm.community_growth@1``), and standalone/
cross-domain v1 suites (preserved unchanged for parity), plus the incremental v2 Control World
Model datasets (``microcosm_control_panel`` loader with atomic daily ``dilution_event``,
pooled & complementary OOD factorial episodes, and ``dilution_shock_flag`` audit markers),
conditioned control task cards (``microcosm.b1.control@1``, ``microcosm.b2.control@1``),
conditioned expert solver (``microcosm.control_growth@1``), ecological invariants diagnostic
(``microcosm.ecology@1``), and v2 control suites (``microcosm.control.world_model@1``,
``ecology.control.cross_domain@1``).
"""

from __future__ import annotations

from pathlib import Path

from . import (
    control_expert,  # noqa: F401  (registers microcosm.control_growth@1 and microcosm.ecology@1)
    control_loader,  # noqa: F401  (registers microcosm_control_panel)
    expert,  # noqa: F401  (registers microcosm.community_growth@1)
    loader,  # noqa: F401  (registers microcosm_panel)
)

HERE = Path(__file__).resolve().parent
DATASETS = (
    HERE / "microcosm_algae_b1_2026.toml",
    HERE / "microcosm_algae_b2_2026.toml",
    HERE / "microcosm_algae_b1_2026_v2.toml",
    HERE / "microcosm_algae_b2_2026_v2.toml",
    HERE / "microcosm_algae_b1_2026_v2_disjoint.toml",
    HERE / "microcosm_algae_b2_2026_v2_disjoint.toml",
)
TASKS = (
    HERE / "tasks" / "block1_community.toml",
    HERE / "tasks" / "block2_community.toml",
    HERE / "tasks" / "block1_control.toml",
    HERE / "tasks" / "block2_control.toml",
    HERE / "tasks" / "block1_control_v2.toml",
    HERE / "tasks" / "block2_control_v2.toml",
)
SUITES = (
    HERE / "suites" / "community.toml",
    HERE / "suites" / "cross_domain.toml",
    HERE / "suites" / "all_domains.toml",
    HERE / "suites" / "control_world_model.toml",
    HERE / "suites" / "cross_domain_control.toml",
    HERE / "suites" / "control_world_model_v2.toml",
    HERE / "suites" / "cross_domain_control_v2.toml",
)

__all__ = ["DATASETS", "SUITES", "TASKS"]
