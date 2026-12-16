"""Bioreactor domain pack: Jena Municipal WWTP Activated Sludge Aeration Control World Model.

Ships the ``jena_wwtp_hourly`` dataset spec (15-minute pre-cleaned UTC hourly loader
``jena_wwtp_tables``), conditioned aeration task card (``bioreactor.jena.aeration@1``),
nitrification-constrained solver (``bioreactor.aeration_control@1``), and
``bioreactor.nitrification@1`` diagnostic. Designed as a prime Leave-One-Domain-Out (LODO)
zero-shot holdout domain for multi-domain ecological world models.
"""

from __future__ import annotations

from pathlib import Path

from . import (
    expert,  # noqa: F401  (registers bioreactor.aeration_control@1 and bioreactor.nitrification@1)
    loader,  # noqa: F401  (registers jena_wwtp_tables)
)

HERE = Path(__file__).resolve().parent
DATASETS = (HERE / "jena_wwtp_hourly.toml",)
TASKS = (HERE / "tasks" / "jena_aeration.toml",)
SUITES: tuple[Path, ...] = ()

__all__ = ["DATASETS", "SUITES", "TASKS"]
