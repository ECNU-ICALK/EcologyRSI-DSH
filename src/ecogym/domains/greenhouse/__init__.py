"""Greenhouse climate domain pack: Autonomous Greenhouse Challenge data (v1 & v2).

Ships the v1 AGC 2018 cucumber and AGC 2019 tomato dataset specs and climate task cards
(preserved unchanged for bit-for-bit parity), plus the incremental v2 Control World Model
datasets (``greenhouse_tables`` loader with 5-min pre-aggregation cleaning, derived
psychrometric states, audit override markers, and 6h synoptic-cycle NWP vintages),
conditioned control task cards, high-dynamic control suite, conditioned expert solver
(``greenhouse.control_profile@1``), and psychrometric diagnostic (``greenhouse.psychrometrics@1``).
"""

from pathlib import Path

from . import control_expert, expert, loader  # noqa: F401  (registers solvers, loader, diagnostic)

HERE = Path(__file__).resolve().parent
DATASETS = (
    HERE / "agc_cucumber_2018.toml",
    HERE / "agc_tomato_2019.toml",
    HERE / "agc_cucumber_2018_v2.toml",
    HERE / "agc_tomato_2019_v2.toml",
)
TASKS = (
    HERE / "tasks" / "cucumber_climate.toml",
    HERE / "tasks" / "tomato_climate.toml",
    HERE / "tasks" / "cucumber_control_climate.toml",
    HERE / "tasks" / "tomato_control_climate.toml",
)
SUITES = (
    HERE / "suites" / "climate.toml",
    HERE / "suites" / "climate_wide.toml",
    HERE / "suites" / "climate_wide_2.toml",
    HERE / "suites" / "control_climate.toml",
    HERE / "suites" / "control_climate_compact.toml",
)
