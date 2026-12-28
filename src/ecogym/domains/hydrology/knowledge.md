# Hydrology Control World Model (`ResOpsUS + Caravan/CARS`): Domain Knowledge & Physics Notes

## 1. Conditioned World-Model Formulation (Avoiding Trivial Accounting)
Reservoir control is a canonical physical ecological world-model benchmark combining **uncontrolled catchment hydrology** with **human operational release decisions**:

- **Dual Primary Targets (weight 0.5 each, `step = "1d"`, `horizons = [1, 3, 7]`)**:
  1. `inflow_m3s` ($\text{m}^3/\text{s}$, bounds `[0, 100000]`): upstream catchment runoff entering the reservoir — **uncontrolled and unknown in the future**.
  2. `storage_mcm` (million $\text{m}^3$, bounds `[0, 100000]`): total reservoir volume — **directly controlled by human release schedules**.
- **Critical Anti-Leakage Rule**: `inflow_m3s` has `role = "state"` and MUST NEVER appear in `known_future`. Conditioning storage on known future inflow would collapse forecasting into trivial arithmetic ($S_{t+h} = S_t + 0.0864\sum(Q_{\text{in}} - Q_{\text{out}}) - \sum E$). Instead, models must jointly predict catchment runoff from meteorological forecasts + antecedent catchment state AND propagate human releases through reservoir mass balance.
- **Known-Future Covariates (`[future] roles = ["action", "weather_forecast"]`)**:
  - `outflow_m3s` (`role = "action"`): daily human reservoir release decision ($\text{m}^3/\text{s}$).
  - 3D NWP weather forecast vintages (`role = "weather_forecast"`, shape `(N, 7)`): `nwp_precipitation_mm`, `nwp_air_temperature_c`, `nwp_pet_mm`, paired with historical Caravan/CARS catchment forcings (`precipitation_mm`, `air_temperature_c`, `pet_mm`).
- **Historical-Only Covariates**: `elevation_m`, `evaporation_mcm`, `snow_water_eq_mm`, `soil_moisture_frac`, and deterministic annual harmonics `doy_sin`, `doy_cos`.
- **Audit Stratification (`high_release_flag`, `role = "audit"`, `strata_mode = "interval_any"`)**: Marks origins whose horizon `(t, t+h]` intersects a flood-release or high-inflow regime (stratum `1`) versus normal operations (stratum `0`). Never visible to models.

## 2. Physical Mass Balance & Unit Conversion
Exact volumetric conversion between daily discharge ($\text{m}^3/\text{s}$) and reservoir volume (million $\text{m}^3$, MCM):
$$1\ \text{m}^3/\text{s} \times 86{,}400\ \text{s/day} = 0.0864\ \text{MCM/day}$$
Over horizon $h \in \{1, 3, 7\}$ days:
$$S(t + h) - S(t) \approx 0.0864 \sum_{k=1}^{h} Q_{\text{in}}(t + k) - 0.0864 \sum_{k=1}^{h} Q_{\text{out}}(t + k) - \sum_{k=1}^{h} E(t + k)$$
Small residual discrepancies arise in real gauge records from ungauged lateral inflows, bank storage, seepage, and stage-volume rating curve approximations.

## 3. Causal Structure & Closed-Loop Confounding
1. **Closed-loop flood-release confounding**: During storm or snowmelt surges, operators open spillways so `outflow_m3s` increases *simultaneously* with `inflow_m3s` and rising storage. Naive unconstrained regression of `storage_mcm` on `outflow_m3s` without conditioning on predicted inflow can learn a spurious positive slope! Physically valid world models must separate upstream runoff prediction from release mass balance and enforce $\partial \hat{S} / \partial Q_{\text{out}} < 0$.
2. **Upstream causal independence**: Downstream reservoir releases CANNOT alter upstream catchment runoff ($\partial \hat{Q}_{\text{in}} / \partial Q_{\text{out}} \equiv 0$). Models must never feed future `outflow_m3s` into `inflow_m3s` predictors.
3. **Counterfactual probes (`[[probes]]`)**:
   - `outflow_to_storage`: `outflow_m3s +25 m³/s` → `storage_mcm` strictly decreases (`expected_sign = -1`).
   - `outflow_to_inflow_neutral`: `outflow_m3s +25 m³/s` → `inflow_m3s` invariant (`expected_sign = 0`, `max_abs_delta = 0.25`).
   - `nwp_precip_to_inflow`: `nwp_precipitation_mm +20 mm` → `inflow_m3s` strictly increases (`expected_sign = +1`).

## 4. Cross-Climate Reservoir Diversity (10 CONUS Sites)
- **Train (8)**: `RES_SHASTA` (CA Mediterranean rain-on-snow), `RES_FONTANA` (NC humid Appalachian rainfall), `RES_GRAND_COULEE` (WA Pacific NW snowmelt), `RES_GLEN_CANYON` (AZ semi-arid Colorado Plateau), `RES_GARRISON` (ND continental Northern Plains), `RES_BUFORD` (GA humid Southeast rainfall), `RES_OROVILLE` (CA Sierra rain/snow), `RES_ELEPHANT_BUTTE` (NM arid Southwest).
- **Holdout (2)**: `RES_FOLSOM` (CA Sierra flash-flood/snowmelt), `RES_HOOVER` (NV/AZ arid multi-year high-evaporation storage).
- **Inflow Provenance & Forcing Notes**:
  - Operating agencies for `RES_FONTANA` (DAM_ID 1801), `RES_BUFORD` (1863), and `RES_HOOVER` (610) do not report a direct daily inflow column in ResOpsUS; `fetch.py` reconstructs causal net inflow from consecutive-day mass balance, masks severe negative rating-curve/datum-jump artifacts (`q_net < -max(5, 0.05 * Q_out)`) as `NaN` rather than fabricating `0.0`, and writes provenance metadata to `reservoir_meta.json` (inspectable via `reservoir_inflow_provenance`).
  - When a local Caravan/CARS archive is not supplied, `python -m ecogym.domains.hydrology.fetch` downloads daily meteorological forcing (`precipitation_mm`, `air_temperature_c`, `pet_mm`) from the Open-Meteo ERA5 archive at each reservoir's verified coordinates so 3D NWP vintages and `nwp_precip_to_inflow` are active out of the box.
- Annual hydrological seasonality (`365` days) is represented through `doy_sin`/`doy_cos` rather than `season_steps = 365`, keeping `history_steps = 14` and `season_steps = 1`.
