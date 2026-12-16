# Aquatics Domain Background (USGS Continuous Hourly Rivers & NEON EFI Daily Freshwater)

## 1. Coupled Aquatic Hydro-Thermal & Biogeochemical Dynamics

Freshwater rivers and lakes couple three distinct physical-ecological processes that operate across overlapping hourly, synoptic, and annual timescales:

1. **Aquatic Thermal Inertia & Surface Heat Budget (`water_temperature`, degC)**
   - Surface water heat exchange is driven by incoming shortwave solar radiation (`nwp_solar_radiation`), sensible and latent air–water heat flux governed by air–water temperature gradients (`nwp_air_temperature - water_temperature`), and advective mixing from catchment runoff or upstream releases.
   - Because liquid water has high heat capacity, rivers and lakes lag diurnal air temperature peaks by ~2–5 hours (hourly USGS gauges) and smooth multi-day synoptic air fronts over 2–7 days (daily NEON waterbodies), producing strong thermal persistence superimposed on a 24h diel cycle and 365-day seasonal cycle.

2. **Henry's Law & Diel Photosynthesis/Respiration (`dissolved_oxygen`, mg/L)**
   - Equilibrium oxygen solubility $C^*(T)$ decreases monotonically with water temperature (Benson & Krause, 1980): from ~14.6 mg/L at 0 °C to ~9.1 mg/L at 20 °C and ~7.6 mg/L at 30 °C.
   - **Verified physical sign**: warming (`+2 °C` in `nwp_air_temperature`) raises `water_temperature` (`+1`) and lowers `dissolved_oxygen` (`-1`) through both reduced Henry's law solubility and accelerated heterotrophic ecosystem respiration.
   - On hourly timescales (`usgs_river_hourly`), submerged macrophytes and periphyton drive a pronounced 24h photosynthetic oxygen wave (daytime supersaturation peaking in mid-afternoon, nighttime respiration trough before dawn).
   - **Physical validity bounds (`aquatics.water_physics@1`)**: dissolved oxygen must remain non-negative (`DO >= 0`) and cannot exceed extreme photosynthetic supersaturation (`DO <= 1.8 * DO_sat(T)`); joint `(T, DO)` forecasts are additionally audited via reconstructed DO percent-saturation `100 * DO / DO_sat(T)`.

3. **Storm Hydrographs & Upstream Releases (`log1p_discharge`, log1p(m³/s))**
   - River discharge spans orders of magnitude across baseflow and storm pulses; modeling `log1p(Q_m3s)` stabilizes variance while preserving zero-flow safety.
   - Catchment rainfall (`nwp_precipitation`, integrated over `1..h`) generates asymmetric rising-limb storm hydrographs followed by slower power-law/exponential baseflow recession; when an upstream dam release schedule (`upstream_release_log1p`, `role = "action"`) is present, higher planned release strictly raises downstream discharge (`+1`). Free-flowing gauges omit `upstream_release_log1p` cleanly.
   - Hourly USGS tasks are stratified by `storm_flow_flag` (`role = "audit"`), separating high-flow storm pulses from baseflow without leaking storm labels to predictors.

4. **Phytoplankton Biomass (`chlorophyll_a`, ug/L) & Verified NEON Site Restriction**
   - In lakes and slow non-wadeable rivers, solar PAR (`nwp_solar_radiation`), thermal stratification, and nutrient loading control phytoplankton biomass (`chlorophyll_a >= 0`).
   - **CRITICAL SCIENTIFIC RULE (NEON EFI)**: NEON's Ecological Forecasting Initiative monitors `chlorophyll_a` **ONLY** at its **7 lakes** (`NEON_BARC`, `NEON_SUGG`, `NEON_CRAM`, `NEON_LIRO`, `NEON_PRPO`, `NEON_PRLA`, `NEON_TOOK`) and **3 non-wadeable rivers** (`NEON_BLWA`, `NEON_FLNT`, `NEON_TOMB`). Wadeable streams (e.g., `NEON_POSE`, `NEON_ARIK`, `NEON_HOPB`) **do not** carry `chlorophyll_a` sensors.
   - Accordingly, the 3-target task card `aquatics.neon.lakes@1` (`water_temperature`, `dissolved_oxygen`, `chlorophyll_a`) and suite `aquatics.neon.daily@1` include exclusively these 10 verified waterbodies (prioritizing southern ice-free sites first), while the 2-target card `aquatics.neon.thermal_do@1` (`water_temperature`, `dissolved_oxygen`) generalizes to all NEON aquatic sites including wadeable streams.

## 2. Ice-Cover, UTC Alignment & 3D NWP Vintages

- **Strict UTC Timestamp Alignment**: USGS 15-minute records are converted strictly to UTC before 1-hour pre-aggregation, eliminating daylight-saving spring-forward gaps and fall-back duplicate hours.
- **Ice-Cover Caveats**: High-latitude lakes (especially `NEON_TOOK` in Arctic Alaska, and winter periods at Wisconsin `NEON_CRAM`/`NEON_LIRO` and North Dakota `NEON_PRPO`/`NEON_PRLA`) experience seasonal ice cover that decouples water temperature (~0–4 °C under ice) and gas exchange from air temperature, and may interrupt surface optical sensors. Southern US USGS stations and Florida/Alabama/Georgia NEON sites (`NEON_BARC`, `NEON_SUGG`, `NEON_BLWA`, `NEON_FLNT`, `NEON_TOMB`) provide continuous low-ice baselines, while `NEON_TOOK` serves as a tough cold-climate holdout.
- **Real 3D Forecast Vintages (`Frame.vintages`)**: Both `usgs_river_hourly` (`(N, 24)`) and `neon_aquatics_daily` (`(N, 7)`) expose 3D horizon-indexed weather forecasts keyed strictly by `(issue_time, horizon)` via `Origins.future_known(col, h)`. NEON daily natively ingests real NOAA GEFS ensemble-mean forecasts (with automatic Kelvin-to-Celsius and `kg m-2 s-1`-to-`mm/d` unit normalization), falling back to a deterministic synoptic-cycle bounded NWP generator only for channels where historical forecast files are not bundled.
