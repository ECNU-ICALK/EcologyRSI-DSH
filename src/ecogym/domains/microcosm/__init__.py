"""Freshwater microalgae microcosm domain pack.

Ships the 2026 5-species microalgae microcosm Block 1 (Temperature x Light x P) and Block 2
(Light Color x N x P and Light Intensity Gradient) dataset specs, community log-density
forecasting task cards, the presence-gated ecological growth expert solver, a standalone
microcosm evolution suite (``microcosm.community@1``), and cross-domain suites combining
greenhouse and microcosm experiments (``ecology.cross_domain@1``, ``ecology.all@1``).
"""

from __future__ import annotations

from pathlib import Path

from . import expert, loader  # noqa: F401  (registers microcosm.community_growth@1 and microcosm_panel)

HERE = Path(__file__).resolve().parent
DATASETS = (HERE / "microcosm_algae_b1_2026.toml", HERE / "microcosm_algae_b2_2026.toml")
TASKS = (HERE / "tasks" / "block1_community.toml", HERE / "tasks" / "block2_community.toml")
SUITES = (
    HERE / "suites" / "community.toml",
    HERE / "suites" / "cross_domain.toml",
    HERE / "suites" / "all_domains.toml",
)

__all__ = ["DATASETS", "SUITES", "TASKS"]
