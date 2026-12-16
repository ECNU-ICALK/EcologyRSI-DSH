# Bioreactor Control World Model (`Jena WWTP` Activated Sludge): Domain Knowledge & Biochemistry

## 1. Conditioned World-Model Formulation (Prime LODO Holdout Domain)
Municipal activated-sludge wastewater treatment plants (WWTPs) are real-world industrial microbial bioreactors driven by continuous diurnal influent loading and active aeration control (`Engelke & Gamboa, 2025`, Zenodo `10.5281/zenodo.24832738`, CC-BY-4.0, 15-minute sensor telemetry pre-cleaned and aggregated to UTC `1h`):

- **Primary Biochemical Targets (`step = "1h"`, `horizons = [1, 6, 24]`, equal weight 1/3)**:
  1. `dissolved_oxygen` ($\text{DO}$, $\text{mg/L}$, bounds `[0, 15]`): aqueous oxygen controlled directly by blower aeration and consumed by heterotrophic respiration and autotrophic nitrification.
  2. `ammonium_n` ($\text{NH}_4\text{-N}$, $\text{mg/L}$, bounds `[0, 100]`): incoming municipal nitrogen load oxidized aerobically to nitrite/nitrate.
  3. `nitrate_n` ($\text{NO}_3\text{-N}$, $\text{mg/L}$, bounds `[0, 100]`): nitrification product removed anaerobically/anoxically via denitrification.
- **Known-Future Atomic Control (`[future] roles = ["action"]`)**:
  - `aeration_airflow` ($\text{m}^3/\text{h}$): blower airflow rate supplied to the biological aeration basin.
- **Strictly Historical-Only Covariates (NEVER known future)**:
  - `influent_flow` ($\text{m}^3/\text{h}$, `role = "exogenous"`): municipal hydraulic load varies with weather and urban human activity and is NOT known in advance.
  - `water_temperature` (`degC`, `role = "state"`): governs nitrification kinetics (Arrhenius factor $\theta^{T-20}$) and oxygen saturation concentration.
  - `total_inorganic_n` ($\text{NH}_4\text{-N} + \text{NO}_3\text{-N}$, `role = "state"`), `return_sludge_flow`, `blower_power_kw`, `air_header_pressure_mbar`, `valve_opening_pct`, `aeration_duty_cycle` (`role = "actuator"`), and `hour_sin` / `hour_cos` (`role = "calendar"`).
- **Evaluation-Only Audit Marker (`aeration_override_flag`, `role = "audit"`, `strata_mode = "target"`)**:
  - Marks target hours $T$ experiencing major aeration step changes ($\ge 25\%$ relative jump vs $T - 24$ or $T - 1$) or causal upper-tail ammonium load peaks.

## 2. Activated Sludge Nitrification Stoichiometry & Confounding
Aerobic nitrification follows two-step autotrophic oxidation:
$$\text{NH}_4^+ + 2\,\text{O}_2 \longrightarrow \text{NO}_3^- + 2\,\text{H}^+ + \text{H}_2\text{O}$$
Consequently, holding incoming load fixed, increasing `aeration_airflow` (`+delta`):
1. **Increases `dissolved_oxygen` (`+1`)** via gas-liquid oxygen mass transfer $k_L a (C_{\text{sat}}(T) - \text{DO})$.
2. **Decreases `ammonium_n` (`-1`)** by accelerating Monod-limited aerobic nitrification $\mu \frac{\text{DO}}{K_{\text{O2}} + \text{DO}} \frac{\text{NH}_4}{K_{\text{NH4}} + \text{NH}_4}$.
3. **Increases `nitrate_n` (`+1`)** because oxidized ammonium converts stoichiometrically into nitrate (and elevated DO suppresses anoxic denitrification).

**Closed-loop PID Confounding Warning**: In operational WWTPs, feedback controllers automatically ramp UP `aeration_airflow` when diurnal `ammonium_n` peaks arrive. Unconstrained models trained purely on observational correlations often learn a *spurious positive* `aeration_airflow -> ammonium_n` slope! Counterfactual probes (`aeration_to_do +1`, `aeration_to_nh4 -1`, `aeration_to_no3 +1`) explicitly detect and reject confounded models.

## 3. Physical Diagnostics (`bioreactor.nitrification@1`)
- **Pre-clip concentration validity**: Zero negative concentrations ($\text{DO}, \text{NH}_4\text{-N}, \text{NO}_3\text{-N} \ge 0$) and DO strictly below physical air-equilibrated ceiling ($\le 15\ \text{mg/L}$).
- **Dissolved Inorganic Nitrogen (DIN) sum consistency**: Reconstructs $\widehat{\text{DIN}} = \max(0, \widehat{\text{NH}}_4\text{-N}) + \max(0, \widehat{\text{NO}}_3\text{-N})$ and scores physical RMSE & skill against observed `total_inorganic_n`.
