"""Freshwater Aquatics domain pack: USGS continuous hourly rivers & NEON EFI daily lakes/rivers.

Ships two Tier-1 public ecological forecasting datasets, three task cards, two standalone
signed-rank suites, a physically grounded conditioned hydro-thermal solver
(``aquatics.hydro_thermal@1``), and a water-chemistry diagnostic (``aquatics.water_physics@1``):

* ``usgs_river_hourly`` (``usgs_hourly_tables`` loader, 1h UTC, 10 low-ice US river gauges):
  breaks the "only greenhouse is 1h" confound with coupled 24h diel photosynthesis/respiration,
  storm hydrographs, optional upstream dam release (``action``), and 3D NWP ``vintages`` ``(N, 24)``.
* ``neon_aquatics_daily`` (``neon_aquatics_panel`` loader, 1d UTC, NEON EFI + real NOAA GEFS 3D
  ``vintages`` ``(N, 7)``): enforces the verified ecological rule that ``chlorophyll_a`` is
  monitored ONLY at 7 lakes + 3 non-wadeable rivers (``aquatics.neon.lakes@1``), while providing
  a universal 2-target card (``aquatics.neon.thermal_do@1``) for all NEON waterbodies.
"""

from __future__ import annotations

from pathlib import Path

from . import (
    expert,  # noqa: F401  (registers aquatics.hydro_thermal@1 and aquatics.water_physics@1)
    loader,  # noqa: F401  (registers usgs_hourly_tables and neon_aquatics_panel)
)

HERE = Path(__file__).resolve().parent
DATASETS = (
    HERE / "usgs_river_hourly.toml",
    HERE / "neon_aquatics_daily.toml",
)
TASKS = (
    HERE / "tasks" / "usgs_river.toml",
    HERE / "tasks" / "neon_lakes.toml",
    HERE / "tasks" / "neon_thermal_do.toml",
)
SUITES = (
    HERE / "suites" / "usgs_hourly.toml",
    HERE / "suites" / "neon_daily.toml",
)

__all__ = ["DATASETS", "SUITES", "TASKS"]
