# Freshwater microalgae microcosm community dynamics: background for forecasting

## Biological system
- Multi-species freshwater microalgae microcosms grown in 24-well plates over 12 consecutive days (`culture_day = 1..12`), spanning monocultures (1 species), bicultures (2 species), 4-species polycultures, and a 5-species polyculture.
- Five focal species:
  - `log_synwsp` (`S1`, *Synechococcus sp.*, cyanobacterium) — typically reaches the highest cell density and responds strongly to light and phosphorus.
  - `log_chlre` (`S2`, *Chlamydomonas reinhardtii*, green alga) — fast-growing motile green alga, sensitive to nutrient depletion and competition.
  - `log_gollo` (`S3`, *Golenkinia longispicula*, green alga) — lower density and higher zero rate in Block 1; absent in Block 2 (did not grow, excluded from Block 2 targets).
  - `log_scesp` (`S4`, *Scenedesmus sp.*, green alga) — robust competitor across light and nutrient regimes.
  - `log_chlvu` (`S5`, *Chlorella vulgaris*, green alga) — compact green alga with strong post-dilution regrowth.
- Targets are measured on the `log10(1 + density)` scale (Block 1: raw YOLO segmentation counts; Block 2: volume-converted `cells/mL`). Never assume Block 1 and Block 2 share identical raw calibration units; learn per-task scale directly from the visible training rows.

## Critical experimental mechanics (known at forecast origin)
- **Structural inoculation zeros (`inoc_<species>_frac`)**: Each well is inoculated at Day 0 with a known composition (`role = community`, total 2000 uL split equally among the inoculated species). If `inoc_<species>_frac == 0`, that species was never inoculated in that well and remains identically `0` across all 12 days. Gating predictions to `0` for uninoculated species avoids unnecessary variance.
- **Day 6 → Day 7 serial transfer dilution (`role = action`)**: Immediately after Day 6 sampling, 500 uL of old culture is diluted into 12 mL of fresh WC medium (~25x dilution, roughly `-1.40` in `log10` density, though effective post-dilution ratios vary by species due to regrowth over the 24 h between transfer and Day 7 imaging). Because this dilution is part of the pre-scheduled protocol, the flags `dilution_next_1d` (Day 6), `dilution_within_2d` (Days 5–6), `dilution_within_3d` (Days 4–6), `post_dilution` (Days 7–12), and `days_since_dilution` are strictly known at the forecast origin.
- **No diurnal or weekly seasonality (`season_steps = 1`)**: Unlike hourly greenhouse climate, microcosm observations are daily snapshots of a 12-day growth–dilution–regrowth trajectory. The naive baseline is persistence (`y(t+h) = y(t)`).
- **Environmental factors (`role = environment`)**: Temperature (`25` or `35` °C), light spectrum indicators (`light_white`, `light_red`, `light_blue`, `light_red_blue`), neutral-density filter attenuation (`nd_filter_level`: ordinal `0, 3, 6, 9` for `none, 3ND, 6ND, 9ND` — transmittance percentages are not measured and should not be fabricated), nitrogen (`1` or `100` % WC), and phosphorus (`1` or `100` % WC).
- **Community state (`log_total_density`, `richness`)**: Total community log-density at time `t` summarizes crowding / nutrient drawdown; co-occurring species' `log_*` densities at time `t` carry discrete Lotka-Volterra competitive and facilitative signals.

## Panel-stream layout and missing observations
- Within each episode, consecutive 12-day community wells are separated by a 3-day `NaN` barrier (15-day slots aligned to 5-day pre-dilution and dilution-recovery blocks, so active-row coverage is 80% and no history read or horizon crosses wells). Never interpolate across `NaN` barriers; history reads and rolling features should reset cleanly whenever a `NaN` barrier separates wells (e.g., check `culture_day` continuity or finite lags).
- Across the chronological stages (`calibration_fit`, `calibration_uq`, `model_selection`, `validation`, `final_test`), every community well represents a distinct species combination from the factorial plate design; exact species-combination lookup will miss held-out wells, so generalize across unseen compositions via species-level responses, `inoc_<species>_frac`, `richness`, and `log_total_density` rather than gating unseen combinations back to naive.
- In Block 2, a small share (~3%) of well-days have failed microscope captures where no inoculated species was detected; those rows are encoded as `NaN` in the population columns rather than zero.
- When running `ecotk.backtest.rolling` on daily (`step = "1d"`) data, omit `days` to use the step-adaptive default (~30 steps) or choose window lengths spanning multiple 15-day trajectory slots (e.g. `days=30` or `days=45`) rather than passing `days=5` intended for hourly data.
