# Greenhouse Control World Model (v2): Domain Knowledge & Methodological Disclosures

## 1. Conditioned World-Model Setting (1A + 2A)
- **Primary targets** (equal weight 1/3 each, horizons 1, 6, and 24 h):
  - `air_temperature` (°C, bounds `[-10, 60]`)
  - `vpd_kpa` (kPa, Tetens vapour pressure deficit, bounds `[0, 6]`)
  - `co2_concentration` (ppm, bounds `[0, 5000]`)
- **Known-future covariates (`known_future_roles = ["action", "weather_forecast"]`)**:
  - **Atomic cross-crop actions (`role = "action"`)**: exactly four unified setpoints across both AGC 2018 cucumber and AGC 2019 tomato — `heating_setpoint` (°C), `ventilation_setpoint` (°C), `humidity_deficit_setpoint` (g/m³), and `co2_setpoint_effective` (ppm, 5-min pre-cleaned `max(400, co2_sp)`).
  - **Synoptic-cycle NWP vintages (`role = "weather_forecast"`)**: deterministic 3D horizon-indexed forecasts `(N, 24)` for `nwp_outside_temperature`, `nwp_outside_relative_humidity`, `nwp_outside_radiation`, and `nwp_outside_wind_speed`, paired with historical `outside_weather`.
- **Historical-only roles**: `state` (indoor observations including `relative_humidity`, `absolute_humidity`, `dew_point`, `humidity_deficit`), `reactive_action` (`co2_dosing_duty_cycle`, `temp_deadband`, `temp_target_mid`, `irrigation_interval`, and 2019 `lighting_setpoint`), `actuator` (realized `heating_pipe_temperature_effective`, `heating_pipe_duty_cycle`, `heating_pipe_excess`, `ventilation_leeward`, `ventilation_windward`, `supplemental_light`, 2019 `hourly_irrigation`), `controller_vip` (2019 realized internal `*_vip` targets), `outside_weather`, `crop` (slow non-exploding rates), `root_zone`, and `resource`.
- **Isolated / forbidden roles**: `crop_state` (cumulative/step crop counters such as `cumulative_leaves`, `cumulative_trusses`, `harvested_trusses`, `stem_density`, `pruning_fraction`, `stem_elongation`) is excluded from hourly climate inputs; `outcome` (yield, quality, heating/CO2/water/electricity use) and `audit` (`override_flag`) are **never** model inputs.

## 2. Physics & Non-Collinear Psychrometric Diagnostics
- **VPD–T collinearity**: Because $e_s(T) = 0.61078 \exp\left(\frac{17.27 T}{T + 237.3}\right)$ and $\text{VPD} = e_s(T)(1 - \text{RH}/100)$, temperature errors automatically induce VPD variation even at constant moisture content.
- **Thermodynamic feasibility**: Independent point predictions $(\hat{T}, \widehat{\text{VPD}})$ can violate physics ($0 \le \widehat{\text{VPD}} \le e_s(\hat{T})$, i.e. implied $\widehat{\text{RH}} \notin [0, 100]\%$), especially on cool humid nights where $e_s(T)$ is small and static `[0, 6]` kPa bounds cannot catch $\widehat{\text{VPD}} > e_s(\hat{T})$.
- **Mandatory secondary diagnostics (`greenhouse.psychrometrics@1`)**: Every evaluation checks pre-clipping thermodynamic violation rates alongside reconstructed non-collinear `relative_humidity` and conserved `absolute_humidity` ($\rho_v = 2166.85\,(e_s(T) - \text{VPD}) / (T + 273.15)$ g/m³). Enforcing $0 \le \widehat{\text{VPD}} \le e_s(\hat{T})$ prevents physically impossible humidity states.
- **Causal physics & counterfactual monotonicity**:
  - Raising `heating_setpoint` (`+2 °C`) warms the greenhouse (`air_temperature` $+1$) and raises $e_s(T)$ faster than transpiration adds moisture, increasing `vpd_kpa` ($+1$).
  - Raising `ventilation_setpoint` (`+2 °C`) delays roof-vent cooling, so `air_temperature` is non-decreasing ($+1$, neutral when vents are already closed).
  - Raising `co2_setpoint_effective` (`+200 ppm`) increases dosing toward higher `co2_concentration` ($+1$) while having near-zero direct thermal effect on `air_temperature` ($0$, $|\Delta \hat{T}| \le 0.25\,^\circ\text{C}$).
  - Unconstrained regression on observational logs frequently learns **wrong-signed** setpoint slopes due to closed-loop confounding (e.g., growers lowering CO2 setpoints when vents open on sunny warm days, or raising heating setpoints during cold spells). Sign-constrained estimation (e.g., `ecotk.ProjectedRidge`) or physically grounded delta features are essential to pass counterfactual probes.
  - **Seasonal-baseline phase alignment**: Whenever a cell's naive baseline is `"seasonal"` (`y(t + h - season_steps)`, e.g. `h = 6` anchored at `y(t - 18)`), the baseline already embeds the diurnal schedule at target phase `t + h`. Compute control and weather deltas relative to the **same diurnal phase** `a(t + h) - a(t + h - season_steps)` (using `ecotk.phase_aligned_control_delta` / `ecotk.baseline_anchor_lag`, with causal fallback to `t` only when the seasonal lag is unavailable) rather than `a(t + h) - a(t)`, avoiding diurnal square-wave double-counting on routine schedules.

## 3. Explicit Disclosure: Closed-Loop Setpoint Confounding & Weather Reactivity
Real AGC controllers do not follow purely open-loop day-ahead schedules; some teams dynamically adjust setpoints online in response to realized solar radiation or indoor state. Development-split audit (`calibration_fit` + `calibration_uq` + `model_selection`, daytime same-hour 24h anomaly $\Delta_{24} I_{\text{glob}}$ explained by $\Delta_{24}$ actions):

| Dataset / Compartment | All-setpoint $R^2$ vs $\Delta_{24} I_{\text{glob}}$ | 4-atomic-action $R^2$ (`lighting_setpoint` removed) | Notes |
|---|---:|---:|---|
| 2018 `AiCU` / `Croperators` / `DeepGreens` / `iGrow` / `Sonoma` | 0.009 – 0.042 | 0.009 – 0.042 | Nearly weather-leakage-free; note 2018 `vip.csv` logs realized VIP targets (no separate `*_sp` file exists). Mild `Sonoma` `co2_sp` vs `Iglob` ($r = -0.187$). |
| 2019 `Digilog` | 0.005 | 0.003 | Clean open-loop schedule. |
| 2019 `IUACAAS` | 0.082 | 0.099 | Low reactivity, low override frequency. |
| 2019 `AICU` | 0.274 | 0.053 | Moving `lighting_setpoint` ($r=-0.380$) to `reactive_action` removes ~80% of radiation coupling. |
| 2019 `Automatoes` (holdout) | 0.386 | 0.134 | Moving `lighting_setpoint` ($r=-0.581$ radiation-shutoff rule) to `reactive_action` cuts reactivity nearly 3×. |
| 2019 `TheAutomators` | 0.423 | 0.446 | **Residual closed-loop weather reactivity** remains even in `*_sp` (`dx_sp` $r=+0.507$, `t_vent_sp` $+0.505$, `t_heat_sp` $+0.374$). |

**Consequences for modeling and evaluation**:
1. Never treat observational skill alone on `TheAutomators` as proof of causal control accuracy; pair overall skill with **Routine vs Override stratification**, **Stale-Future stress testing** (replacing future `action` with yesterday's schedule `a(t+h-24)`), and **Counterfactual Monotonicity Probes**.
2. `temp_deadband`, `temp_target_mid`, `co2_dosing_duty_cycle`, `lighting_setpoint`, and `irrigation_interval` are kept in historical-only `reactive_action` (not `known_future` `action`) so counterfactual perturbations on atomic setpoints remain algebraically consistent and 2019 radiation-shutoff lighting cannot leak future sunshine.

## 4. Missingness, Off-Sentinels & Regime Shifts
- **5-minute pre-aggregation cleaning**:
  - `co2_sp` uses `0` or `300 ppm` off-sentinels (~10.8% in 2018, ~14.7% in 2019). v2 cleans at 5-min level into `co2_setpoint_effective = mean(max(400, co2_sp))` (`action`) and `co2_dosing_duty_cycle = share(co2_sp > 400)` (`reactive_action`).
  - `PipeLow` writes `0 °C` when heating is off. v2 cleans at 5-min level into `heating_pipe_duty_cycle = share(PipeLow > 5)`, `heating_pipe_excess = mean(max(0, PipeLow - Tair))`, and `heating_pipe_temperature_effective = mean(PipeLow if PipeLow > 5 else Tair)`.
  - 2019 `Cum_irr` resets to zero at midnight; v2 sums 5-min `max(0, diff(Cum_irr))` into `hourly_irrigation`.
  - Cross-crop unit alignment: 2018 `HumDef_Vip` (g/kg) is converted to g/m³ via standard air density evaluated at `heating_setpoint` (zero realized-temperature leakage, fallback `1.20 kg/m³`); 2018 `heating_energy_use` (kWh/m²/day) is multiplied by `3.6` to MJ/m²/day.
- **Severe missingness & distribution shift in `ventilation_setpoint` and `heating_setpoint`**:
  - `Automatoes` (2019 holdout): `ventilation_setpoint` is **92% missing in `calibration_fit`** (median `18.4 °C`, deadband `1.0 °C`) -> 70% missing in `calibration_uq` -> **0% missing in `model_selection`** (median `30.0 °C`, deadband `9.5 °C`, a `+11.6 °C` / `+10σ` cliff!).
  - `AICU` (2019): both `ventilation_setpoint` (~76% missing in `calibration_fit` -> 49% in `model_selection`) and `heating_setpoint` (~76.5% missing in `calibration_fit`, ~64.9% in `calibration_uq`, ~62.1% in `model_selection`) are severely sparse; on ~70% of valid `h = 6` counterfactual probe origins, `past(t)` is `NaN` while `future(t + h)` is finite (`past_missing_share` high).
  - **Best practice**: Gate action/future columns on `calibration_fit` coverage (`>= task.min_coverage`) and variance, compute phase-aligned bounded delta features (`future(t+h) - past(t+h-season)` for `"seasonal"` baseline cells; `future(t+h) - past(t)` for `"persistence"` cells) using bounded causal forward-fill + fit-time median fallback (`ecotk.safe_past_series` / `ecotk.safe_past_value` / `ecotk.phase_aligned_control_delta`) so sparse `past(t) == NaN` origins never silently zero out counterfactual control responses, fall back to `0.0` only when `future(t+h)` itself is `NaN` (e.g. stage-end boundary masks), and never apply tight winter-fit quantile Winsorization asymmetrically between past weather and spring NWP forecasts.

## 5. NWP Weather Forecast Structure
- NWP vintages are issued on 6-hour synoptic cycles (`00/06/12/18 Europe/Amsterdam`), with cross-cycle AR(1) correlation ($\rho_{\text{cycle}} = 0.70$) and within-cycle temporal AR(1) correlation ($\rho_{\text{time}} = 0.85$ for $T, \text{RH}, \text{Wind}$; $0.75$ for clear-sky index $\text{logit}(k_t)$).
- Origins inside the same 6-hour cycle share the **exact same** forecast trajectory for a given target timestamp `T = t + h`, so averaging successive streaming vintages cannot cancel noise.
- Solar radiation is bounded strictly in $[0, I_{\text{clear}}(T)]$ using 12-point hourly Wageningen (`51.97°N, 5.67°E`, `Europe/Amsterdam` DST-aware) clear-sky irradiance and is strictly `0` at night.
