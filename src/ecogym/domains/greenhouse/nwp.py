"""Deterministic, physically bounded, synoptic-cycle coherent NWP vintage generator.

Generates realistic 24-hour-ahead hourly numerical weather prediction (NWP) vintages
``(N, max_horizon)`` for Wageningen, Netherlands (51.97°N, 5.67°E, ``Europe/Amsterdam``
local civil time, matching AGC 2018/2019 timestamps) for the four outside weather
variables:

- ``nwp_outside_temperature`` (degC)
- ``nwp_outside_relative_humidity`` (percent, strictly in [0, 100])
- ``nwp_outside_radiation`` (W/m², strictly in [0, I_clear] and strictly 0 at night)
- ``nwp_outside_wind_speed`` (m/s, strictly >= 0)

Anti-cheat synoptic-cycle coherence:
    Operational NWP runs (e.g. HARMONIE-AROME / ECMWF) are issued on discrete 6-hour
    synoptic cycles (00/06/12/18 local time). For every origin ``t`` inside cycle
    ``c = (t // cycle_hours) * cycle_hours`` predicting target step ``T = t + h``,
    the forecast is drawn from the *same* cycle trajectory ``F_c(T)`` with effective
    lead ``L = T - c`` in ``[1, max_horizon + cycle_hours - 1]``. Consequently:

    1. Adjacent origins ``t`` and ``t + 1`` in the same 6-hour cycle produce the
       *exact same* forecast value for the same target ``T``, preventing streaming
       predictors from cancelling independent noise via rolling averages.
    2. Across consecutive 6-hour cycles ``c`` and ``c + 6`` for the same target ``T``,
       the synoptic error follows a cross-cycle AR(1) (``rho_cycle = 0.70``) built
       from independent within-cycle temporal AR(1) runs (``rho_time = 0.85`` for
       temperature/RH/wind and ``0.75`` for logit clear-sky index ``k_t``).
    3. Lead-time RMSE still degrades strictly monotonically (1h < 6h < 24h) because
       mean effective lead ``E[L | h] = h + (cycle_hours - 1) / 2`` grows with ``h``.
    4. All randomness is locally seeded via SHA-256 of ``(dataset_id, channel, cycle)``
       so outputs are 100% deterministic, shared identically across all compartments
       of the same dataset, and invariant to episode start/end slicing.
    5. Target weather lookups use exact timestamp matching (never raw array indexing),
       so DST spring-forward 1-hour gaps never shift forecasts.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

WAGENINGEN_LAT_DEG = 51.97
WAGENINGEN_LON_DEG = 5.67
WAGENINGEN_TZ = ZoneInfo("Europe/Amsterdam")
UTC_TZ = ZoneInfo("UTC")
EPOCH = datetime(1899, 12, 30)

DEFAULT_MAX_HORIZON = 24
DEFAULT_CYCLE_HOURS = 6
DEFAULT_RHO_CYCLE = 0.70
_CYCLE_MEMORY = 12  # past 6h cycles in finite-memory cross-cycle AR(1) (0.7^12 = 0.014)

NWP_COLUMN_MAP: tuple[tuple[str, str], ...] = (
    ("outside_temperature", "nwp_outside_temperature"),
    ("outside_relative_humidity", "nwp_outside_relative_humidity"),
    ("outside_radiation", "nwp_outside_radiation"),
    ("outside_wind_speed", "nwp_outside_wind_speed"),
)


def _hash_seed(*parts: object) -> int:
    token = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _cycle_run_ar1(
    dataset_id: str,
    channel: str,
    cycle: int,
    length: int,
    rho_time: float,
) -> np.ndarray:
    """Deterministic unit-variance temporal AR(1) run for cycle ``cycle`` covering leads 1..length."""

    rng = np.random.default_rng(_hash_seed("ecogym.nwp.run/2", dataset_id, channel, int(cycle)))
    eta = rng.standard_normal(length)
    innov_scale = math.sqrt(max(0.0, 1.0 - rho_time * rho_time))
    out = np.empty(length, dtype=np.float64)
    out[0] = eta[0]
    for idx in range(1, length):
        out[idx] = rho_time * out[idx - 1] + innov_scale * eta[idx]
    return out


def clear_sky_radiation_wageningen(
    steps: np.ndarray,
    *,
    lat_deg: float = WAGENINGEN_LAT_DEG,
    lon_deg: float = WAGENINGEN_LON_DEG,
    substeps: int = 12,
) -> np.ndarray:
    """Hourly clear-sky global horizontal irradiance (W/m²) at Wageningen.

    Each integer ``step`` represents the local ``Europe/Amsterdam`` hourly bin
    ``[EPOCH + step hours, EPOCH + (step + 1) hours)``. Averaging over the 12
    5-minute stamps ``[0, 5, ..., 55]`` minutes inside the hour accurately handles
    partial dawn/dusk hours and EU DST transitions while strictly returning ``0.0``
    whenever the sun is below the horizon (or ``I_clear <= 1e-3``).
    Uses Spencer's declination/equation-of-time and a clean-maritime Haurwitz
    envelope ``1160 * cos_z * exp(-0.057 / max(cos_z, 1e-4))``.
    """

    steps_arr = np.asarray(steps, dtype=np.int64)
    out = np.zeros(steps_arr.shape[0], dtype=np.float64)
    if steps_arr.size == 0:
        return out

    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    step_min = 60.0 / substeps
    offsets = tuple(i * step_min for i in range(substeps))

    for idx, step in enumerate(steps_arr):
        base_local = EPOCH + timedelta(hours=int(step))
        total = 0.0
        for minutes in offsets:
            dt_local = base_local + timedelta(minutes=minutes)
            dt_utc = dt_local.replace(tzinfo=WAGENINGEN_TZ).astimezone(UTC_TZ)
            doy = dt_utc.timetuple().tm_yday
            utc_hr = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
            gamma = 2.0 * math.pi * (doy - 1.0 + (utc_hr - 12.0) / 24.0) / 365.0
            cos_g = math.cos(gamma)
            sin_g = math.sin(gamma)
            cos_2g = math.cos(2.0 * gamma)
            sin_2g = math.sin(2.0 * gamma)
            cos_3g = math.cos(3.0 * gamma)
            sin_3g = math.sin(3.0 * gamma)

            decl = (
                0.006918
                - 0.399912 * cos_g
                + 0.070257 * sin_g
                - 0.006758 * cos_2g
                + 0.000907 * sin_2g
                - 0.002697 * cos_3g
                + 0.001480 * sin_3g
            )
            eot_min = 229.18 * (
                0.000075
                + 0.001868 * cos_g
                - 0.032077 * sin_g
                - 0.014615 * cos_2g
                - 0.040849 * sin_2g
            )
            solar_time = utc_hr + lon_deg / 15.0 + eot_min / 60.0
            hour_angle = math.radians(15.0 * (solar_time - 12.0))
            cos_z = sin_lat * math.sin(decl) + cos_lat * math.cos(decl) * math.cos(hour_angle)
            if cos_z > 0.0:
                ghi = 1160.0 * cos_z * math.exp(-0.057 / max(cos_z, 1e-4))
                total += ghi
        mean_ghi = total / substeps
        out[idx] = 0.0 if mean_ghi <= 1e-3 else mean_ghi
    return out


def _lead_sigma(leads: np.ndarray, sigma_min: float, sigma_24: float, gamma: float = 0.72) -> np.ndarray:
    """Monotonically increasing forecast error scale with effective cycle lead L >= 1."""

    return sigma_min + (sigma_24 - sigma_min) * np.power(np.maximum(leads, 1.0) / 24.0, gamma)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _build_synoptic_error_matrix(
    dataset_id: str,
    channel: str,
    times: np.ndarray,
    max_horizon: int,
    cycle_hours: int,
    *,
    rho_cycle: float = DEFAULT_RHO_CYCLE,
    rho_time: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(error_z, cycle_leads)`` both shaped ``(N, max_horizon)``.

    Uses a slice-invariant finite-memory cross-cycle AR(1) (``rho_cycle = 0.70``)
    over independent within-cycle temporal AR(1) trajectories (``rho_time``).
    Every origin ``t`` inside the same ``cycle_hours`` cycle predicting the same
    target step ``T = t + h`` receives the *exact same* ``error_z`` and ``cycle_lead``.
    """

    n = times.shape[0]
    if n == 0:
        empty = np.zeros((0, max_horizon), dtype=np.float64)
        return empty, empty

    horizons = np.arange(1, max_horizon + 1, dtype=np.int64)
    cycles = (times // cycle_hours) * cycle_hours  # (N,)
    target_steps = times[:, None] + horizons[None, :]  # (N, H)
    cycle_leads = target_steps - cycles[:, None]  # (N, H), values in [1, max_horizon + cycle_hours - 1]
    max_lead = int(max_horizon + cycle_hours - 1)
    run_length = max_lead + _CYCLE_MEMORY * cycle_hours

    weights = rho_cycle ** np.arange(_CYCLE_MEMORY + 1, dtype=np.float64)
    weights = weights / math.sqrt(float(np.sum(weights * weights)))

    unique_cycles = np.unique(cycles)
    needed_runs: set[int] = set()
    for c in unique_cycles:
        c_int = int(c)
        for m in range(_CYCLE_MEMORY + 1):
            needed_runs.add(c_int - m * cycle_hours)

    runs = {
        c_run: _cycle_run_ar1(dataset_id, channel, c_run, run_length, rho_time=rho_time)
        for c_run in sorted(needed_runs)
    }

    # Pre-combine per unique cycle c for leads L = 1..max_lead
    lead_grid = np.arange(1, max_lead + 1, dtype=np.int64)
    combined_by_cycle: dict[int, np.ndarray] = {}
    for c in unique_cycles:
        c_int = int(c)
        acc = np.zeros(max_lead, dtype=np.float64)
        for m in range(_CYCLE_MEMORY + 1):
            w_m = float(weights[m])
            src = runs[c_int - m * cycle_hours]
            # Target T = c + L has lead L + m * cycle_hours from cycle c - m * cycle_hours
            acc += w_m * src[lead_grid + m * cycle_hours - 1]
        combined_by_cycle[c_int] = acc

    err_mat = np.empty((n, max_horizon), dtype=np.float64)
    for idx in range(n):
        traj = combined_by_cycle[int(cycles[idx])]
        err_mat[idx] = traj[cycle_leads[idx] - 1]

    return err_mat, cycle_leads.astype(np.float64)


def generate_nwp_vintages(
    dataset_id: str,
    times: np.ndarray,
    weather: Mapping[str, np.ndarray],
    *,
    max_horizon: int = DEFAULT_MAX_HORIZON,
    cycle_hours: int = DEFAULT_CYCLE_HOURS,
) -> dict[str, np.ndarray]:
    """Generate deterministic 3D NWP vintage arrays ``(N, max_horizon)`` for one episode.

    ``times`` must be strictly increasing integer hourly steps (need not be dense;
    target lookups ``T = t + h`` are resolved by exact timestamp match against
    ``times``, yielding ``NaN`` when ``T`` is absent or missing in ``weather``).
    """

    steps = np.asarray(times, dtype=np.int64)
    n = steps.shape[0]
    if n == 0:
        return {nwp_name: np.zeros((0, max_horizon), dtype=np.float64) for _, nwp_name in NWP_COLUMN_MAP}

    horizons = np.arange(1, max_horizon + 1, dtype=np.int64)
    target_steps = steps[:, None] + horizons[None, :]  # (N, H)

    # Exact timestamp lookup (safe across DST 1-hour gaps or missing sensor hours)
    t0 = int(steps[0])
    span = int(steps[-1] - t0) + 1
    lookup = np.full(span, -1, dtype=np.int64)
    lookup[steps - t0] = np.arange(n, dtype=np.int64)

    rel = target_steps - t0
    in_span = (rel >= 0) & (rel < span)
    safe_rel = np.where(in_span, rel, 0)
    target_idx = np.where(in_span, lookup[safe_rel], -1)
    valid_target = target_idx >= 0
    safe_idx = np.where(valid_target, target_idx, 0)

    def gather(col: str) -> np.ndarray | None:
        arr = weather.get(col)
        if arr is None:
            return None
        values = np.asarray(arr, dtype=np.float64)
        out = np.full((n, max_horizon), np.nan, dtype=np.float64)
        out[valid_target] = values[safe_idx[valid_target]]
        return out

    vintages: dict[str, np.ndarray] = {}

    # 1. Outside temperature (degC): target RMSE ~0.6 / 1.2 / 2.0 degC at h=1/6/24
    t_err, leads = _build_synoptic_error_matrix(
        dataset_id, "outside_temperature", steps, max_horizon, cycle_hours, rho_time=0.85
    )
    t_obs = gather("outside_temperature")
    if t_obs is not None:
        sigma_t = _lead_sigma(leads, sigma_min=0.22, sigma_24=1.92, gamma=0.72)
        t_nwp = np.clip(t_obs + sigma_t * t_err, -40.0, 60.0)
        t_nwp = np.where(np.isfinite(t_obs), t_nwp, np.nan)
        vintages["nwp_outside_temperature"] = t_nwp

    # 2. Outside relative humidity (%): logit-space perturbation, negatively correlated (-0.5) with T error
    #    Target RMSE ~4 / 7 / 11 % at h=1/6/24, strictly in [0, 100]
    rh_obs = gather("outside_relative_humidity")
    if rh_obs is not None:
        rh_indep, _ = _build_synoptic_error_matrix(
            dataset_id, "outside_relative_humidity", steps, max_horizon, cycle_hours, rho_time=0.85
        )
        rh_err = -0.5 * t_err + math.sqrt(0.75) * rh_indep
        sigma_rh = _lead_sigma(leads, sigma_min=0.14, sigma_24=0.78, gamma=0.72)
        p_obs = np.clip(rh_obs / 100.0, 0.01, 0.99)
        logit_obs = np.log(p_obs / (1.0 - p_obs))
        rh_nwp = 100.0 * _sigmoid(logit_obs + sigma_rh * rh_err)
        rh_nwp = np.clip(rh_nwp, 0.0, 100.0)
        rh_nwp = np.where(np.isfinite(rh_obs), rh_nwp, np.nan)
        vintages["nwp_outside_relative_humidity"] = rh_nwp

    # 3. Outside radiation (W/m²): clear-sky index k_t logit-AR(1) (rho_time=0.75)
    #    Target logit-k_t scale ~0.35 / 0.65 / 1.15 at h=1/6/24; strictly 0 at night, <= I_clear by day
    rad_obs = gather("outside_radiation")
    if rad_obs is not None:
        rad_err, _ = _build_synoptic_error_matrix(
            dataset_id, "outside_radiation", steps, max_horizon, cycle_hours, rho_time=0.75
        )
        t_min = int(target_steps.min())
        t_max = int(target_steps.max())
        grid_steps = np.arange(t_min, t_max + 1, dtype=np.int64)
        grid_iclear = clear_sky_radiation_wageningen(grid_steps)
        i_clear = grid_iclear[target_steps - t_min]

        day = i_clear > 1e-3
        safe_clear = np.where(day, i_clear, 1.0)
        k_t = np.clip(np.where(np.isfinite(rad_obs), rad_obs / safe_clear, 0.0), 0.02, 0.98)
        z_t = np.log(k_t / (1.0 - k_t))

        sigma_kt = _lead_sigma(leads, sigma_min=0.16, sigma_24=1.08, gamma=0.72)
        # Mild lead-dependent shrinkage toward climatological z=0 (k_t=0.5) simulates cloud-miss errors
        reg_alpha = 0.20 * np.minimum(1.0, leads / 24.0)
        z_nwp = (1.0 - reg_alpha) * z_t + sigma_kt * rad_err
        k_nwp = _sigmoid(z_nwp)
        rad_nwp = np.where(day, k_nwp * i_clear, 0.0)
        rad_nwp = np.clip(rad_nwp, 0.0, i_clear)
        rad_nwp = np.where(np.isfinite(rad_obs), rad_nwp, np.nan)
        vintages["nwp_outside_radiation"] = rad_nwp

    # 4. Outside wind speed (m/s): log1p-space perturbation, strictly >= 0
    #    Target RMSE ~0.5 / 1.0 / 1.6 m/s at h=1/6/24
    wind_obs = gather("outside_wind_speed")
    if wind_obs is not None:
        wind_err, _ = _build_synoptic_error_matrix(
            dataset_id, "outside_wind_speed", steps, max_horizon, cycle_hours, rho_time=0.85
        )
        sigma_w = _lead_sigma(leads, sigma_min=0.05, sigma_24=0.28, gamma=0.72)
        y_obs = np.log1p(np.maximum(0.0, np.where(np.isfinite(wind_obs), wind_obs, 0.0)))
        y_nwp = np.maximum(0.0, y_obs + sigma_w * wind_err)
        wind_nwp = np.clip(np.expm1(y_nwp), 0.0, 60.0)
        wind_nwp = np.where(np.isfinite(wind_obs), wind_nwp, np.nan)
        vintages["nwp_outside_wind_speed"] = wind_nwp

    return vintages


__all__ = [
    "DEFAULT_CYCLE_HOURS",
    "DEFAULT_MAX_HORIZON",
    "DEFAULT_RHO_CYCLE",
    "NWP_COLUMN_MAP",
    "WAGENINGEN_LAT_DEG",
    "WAGENINGEN_LON_DEG",
    "WAGENINGEN_TZ",
    "clear_sky_radiation_wageningen",
    "generate_nwp_vintages",
]
