# Freshwater Microalgae Microcosm Control World Model (v2): Domain Knowledge & Methodological Notes

## 1. Unified Conditioned World-Model Paradigm (`state + known_future control -> future state`)
Microcosm v2 brings freshwater microalgae community forecasting under the exact same conditioned world-model contract as Greenhouse v2:

- **Primary targets (`role = "population"`, horizons `1, 2, 3` days, bounds `[0.0, 8.0]`)**:
  - **Block 1 (`microcosm_algae_b1_2026_v2`, 5 species, equal weight 0.20)**: `log_synwsp` (`S1`), `log_chlre` (`S2`), `log_gollo` (`S3`), `log_scesp` (`S4`), `log_chlvu` (`S5`) on the `log10(1 + raw_yolo_count)` scale.
  - **Block 2 (`microcosm_algae_b2_2026_v2`, 4 active species, equal weight 0.25)**: `log_synwsp`, `log_chlre`, `log_scesp`, `log_chlvu` on the `log10(1 + cells_per_ml)` scale (`S3 GOLLO` failed to grow in Block 2 and community 3 is structurally empty and excluded).
  - Never transfer raw calibration scales directly between Block 1 and Block 2; learn scale from visible training rows.
- **Unified known-future controls (`known_future_roles = ["action", "environment"]`)**:
  - **Atomic daily action (`role = "action"`)**: ONE column — `dilution_event` (`1.0` on `culture_day == 7` immediately following the Day 6 → Day 7 ~25× serial transfer, `0.0` on Days `1..6` and `8..12`, `NaN` in 3-day inter-well barriers). Horizon-hardcoded v1 lookaheads (`dilution_next_1d/2d/3d`, `post_dilution`, `days_since_dilution`) are intentionally removed so models reason over arbitrary daily control sequences `Origins.future_known("dilution_event", k)` (`k = 1..h`) and atomic counterfactual probes stay algebraically consistent.
  - **Planned environmental controls (`role = "environment"`)**: `temperature_c` (`25` or `35` °C), `nd_filter_level` (ordinal `0, 3, 6, 9` for `none, 3ND, 6ND, 9ND` — transmittance percentages are not measured and must not be fabricated), light spectrum flags (`light_white`, `light_red`, `light_blue`, `light_red_blue`, summing identically to `1`), `nitrogen_wc_pct` (`1` or `100` % WC), and `phosphorus_wc_pct` (`1` or `100` % WC).
- **Historical-only roles**:
  - `community_state`: `log_total_density` (crowding/nutrient drawdown) and `culture_day` (`1..12`). Never use `culture_day == 6` as a hidden dilution shortcut; dilution response must flow causally through `known_future` `dilution_event`.
  - `community`: `richness` and Day-0 inoculation fractions `inoc_<species>_frac` (total 2000 uL split equally among inoculated species).
- **Evaluation-only audit marker (`role = "audit"`, NEVER a model input)**:
  - `dilution_shock_flag` (`1.0` on Day 7 else `0.0`), evaluated with `strata_mode = "interval_any"` so a forecast `(t, h)` belongs to the `dilution_shock` stratum iff ANY step `k ∈ 1..h` crosses Day 7 (`h=1: t=6`, `h=2: t=5,6`, `h=3: t=4,5,6`), and to the `growth` stratum otherwise.

## 2. Pooled Factorial Design & OOD Treatment Generalization
Unlike v1 (which paired only two treatments per episode so most environmental controls were constant within an episode), v2 provides **three equal-length episodes per block** (equal duration is required by `four_stage._calendar`), all ordered **community outer, environment inner** with 15-day slots (12 active days + 3-day `NaN` barriers) and zero split wells across stages:

- **Block 1 (`168` wells = `21` communities × `8` envs; stages `48 / 32 / 32 / 32 / 24` wells)**:
  - `B1_POOLED`: all 8 `(Temperature × Light × P)` treatments in every stage (`6 / 4 / 4 / 4 / 3` communities), testing generalization to unseen community compositions across the full factorial cube.
  - `B1_OOD_A` / `B1_OOD_B`: complementary Resolution III $2^{3-1}$ orthogonal half-fractions (`E_A = {1, 4, 6, 7}` vs `E_B = {2, 3, 5, 8}`, full rank 4/4, condition number 3.73). `calibration_fit` observes exclusively `E_seen`, `model_selection` evaluates **100% unseen `(T, ND, P)` treatment combinations** (`E_unseen`), and sealed `validation`/`final_test` preserve v1's exact 7 sealed communities (swapping `7 <-> 15` strictly inside sealed so every species including `S1` is present in `final_test`).
- **Block 2 (`320` wells = `20` active communities × `16` envs; stages `96 / 64 / 48 / 64 / 48` wells)**:
  - `B2_POOLED`: all 16 treatments in every stage (`6 / 4 / 3 / 4 / 3` communities).
  - `B2_OOD_A` / `B2_OOD_B`: complementary full-rank (7/7) 8-vs-8 splits (`E_A = {9, 12, 14, 15, 17, 20, 2, 4}` testing unseen `Color × N × P` plus interior `3ND`/`6ND` light interpolation; `E_B = {10, 11, 13, 16, 18, 19, 21, 22}` testing complementary `Color × N × P` plus `9ND` extrapolation).
  - Note on collinearity in Block 2: `light_white + light_red + light_blue + light_red_blue == 1` identically; drop one reference level (e.g., `light_white`) in linear designs or apply ridge regularization, and never perturb a single one-hot light flag in isolation.

## 3. Mechanistic Ecology, Invariants & Counterfactual Probes
1. **Structural zero-inoculation invariant**: If `inoc_<species>_frac == 0`, that species was never inoculated and remains identically `0.0` across all 12 days regardless of any control action. `microcosm.ecology@1` checks pre-clipping (`raw_predicted`) zero-inoculation violations (`|raw| > 1e-6`), pre-clipping physical bounds (`[0.0, 8.0]`), and reconstructed community total density $\widehat{\log_{10}(1 + D_{\text{tot}})} = \log_{10}\!\left(1 + \sum_s \max(0, 10^{\hat{y}_s} - 1)\right)$ skill against observed `log_total_density`.
2. **Cumulative dilution & timing**: Over `(t, t+h]`, cumulative future dilutions $c = \sum_{k=1}^h d_{t+k}$ reduce density mechanistically toward $\log_{10}(1 + (10^{y_0} - 1) / 25^c)$, saturating cleanly near $y_0 = 0$ without producing negative log-densities. For multi-day horizons (`h > 1`), timing matters: dilution at `k = h` leaves zero post-transfer regrowth before target time, whereas dilution at `k = 1` allows `h - 1` days of regrowth. Always propagate `NaN` across 3-day well barriers (`max_h = 3 <= 3` guarantees zero cross-well leakage).
3. **Empirically verified counterfactual probe directions (dev-split validated)**:
   - **Single-step dilution pulse** (`dilution_event`, `delta = +1.0`, `perturb_mode = "step_1"`): strictly negative (`-1`) on ALL inoculated focal species (`inoc > 0`), and identically invariant (`0`, `|Δŷ| <= 1e-6`) on ALL uninoculated species (`inoc == 0`).
   - **Phosphorus** (`+99% WC`, `inoc > 0`): reliably positive (`+1`) on `log_chlre` (`S2`) and `log_scesp` (`S4`). *Do NOT assume positive phosphorus response on `S1` (reverses to negative in Block 2) or `S5` (reverses in Block 1).*
   - **Nitrogen** (`+99% WC`, Block 2, `inoc > 0`): reliably positive (`+1`) on `log_scesp` (`S4`), `log_chlvu` (`S5`), and `log_chlre` (`S2`); neutral/weak on `S1` (`Synechococcus`).
   - **Light attenuation** (`nd_filter_level +9`, `inoc > 0`): reliably negative (`-1`) on `log_chlre` (`S2`).
   - **Temperature** (`+10 °C` `25 -> 35 °C`, Block 1, `inoc > 0`): reliably negative (`-1`) on `log_synwsp` (`S1`), `log_chlre` (`S2`), and `log_scesp` (`S4`). *Do NOT assume negative heat response on `S5` (`Chlorella vulgaris`), which is thermotolerant and trends positive at 35 °C.*
4. **Unannounced-Dilution stress test (not seasonal stale-future)**: Because `season_steps = 1` (non-diurnal daily growth trajectories), replacing future actions with yesterday's lag `x(t + h - 1)` is undefined for `h > 1` and would fabricate phantom dilutions after Day 7. Instead, evaluate control reliance via **Unannounced-Dilution Ablation** (`Bench.evaluate_future_ablation(..., override={"dilution_event": lambda v, h: np.zeros_like(v)})`) stratified by `dilution_shock` vs `growth`, alongside the `past_only_expert` preset.

## 4. Known Development-Split Data Quirks
- **Block 1 `35 °C` Days 9–12 sawtooth (`env 5, 7, 8`)**: High-temperature wells exhibit a pronounced odd/even day oscillation in Days 9–12 (e.g., `env 5 S1`: `5.35 -> 2.91 -> 4.67 -> 1.92`). Treat this as an experimental imaging/sampling artifact rather than fitting day-parity rules.
- **Block 1 `S3 (gollo)` sparsity**: Even when inoculated, `log_gollo` has ~41.8% zeros overall (~68.8% on Day 8 immediately after dilution); nonlinear density-dependent dilution drop prevents negative overshoots.
- **Block 1 `S5 (chlvu)` rapid post-dilution regrowth**: Mean observed Day 6 → Day 7 drop is mild (`~ -0.215` log10) due to fast 24 h regrowth after transfer, though conditional dilution response remains strictly negative.
- **Block 2 failed microscope captures**: ~3.8% of active well-days had zero detections across all inoculated species and are encoded as `NaN` in population targets and `log_total_density` rather than false zeros.
- **Rolling backtests (`ecotk.backtest.rolling`)**: Because `step = "1d"` with 15-day trajectory slots, omit `days` or use multiples of 15 (e.g., `days = 45` or `60`) rather than hourly window lengths.
