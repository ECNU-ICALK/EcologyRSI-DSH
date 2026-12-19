"""Hydrology domain pack: ResOpsUS + Caravan/CARS Daily Reservoir Control World Model.

Ships the ``resopsus_reservoir_daily`` dataset spec (custom loader ``resopsus_reservoir_tables``
with 7-day 3D NWP weather vintages and causal ``high_release_flag`` audit markers), dual-target
task card (``hydrology.resopsus.reservoir@1`` predicting both catchment ``inflow_m3s`` and
controlled ``storage_mcm``), mass-balance solver (``hydrology.reservoir_balance@1``),
water-balance diagnostic (``hydrology.water_balance@1``), standalone suite
(``hydrology.resopsus.control@1``), and the balanced multi-domain / LODO flagship suites
(``ecology.world_model.4domain@2`` and ``ecology.world_model.5domain@2``, plus legacy
``@1`` suites retained for historical parity).
"""

from __future__ import annotations

from pathlib import Path

from . import (
    expert,  # noqa: F401  (registers hydrology.reservoir_balance@1 and hydrology.water_balance@1)
    loader,  # noqa: F401  (registers resopsus_reservoir_tables)
)

HERE = Path(__file__).resolve().parent
DATASETS = (HERE / "resopsus_reservoir_daily.toml",)
TASKS = (HERE / "tasks" / "reservoir_control.toml",)
SUITES = (
    HERE / "suites" / "reservoir_control.toml",
    HERE / "suites" / "world_model_4domain.toml",
    HERE / "suites" / "world_model_5domain.toml",
    HERE / "suites" / "world_model_4domain_v2.toml",
    HERE / "suites" / "world_model_5domain_v2.toml",
)

__all__ = ["DATASETS", "SUITES", "TASKS"]
