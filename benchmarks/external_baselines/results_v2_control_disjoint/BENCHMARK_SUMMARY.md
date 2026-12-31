# EcologyRSI-DSH External Baselines — Control World Model @2 Physically Well-Disjoint (`v2_disjoint` / Schema v3) Summary

> **Generated (UTC)**: `2026-12-30T22:00:14Z` | **Protocol**: `v2_disjoint` (`ecogym.external_baseline/3`, `isolation_status=physically_well_disjoint`) | **Stage**: `model_selection` (strict zero-leakage; sealed `validation` / `final_test` untouched) | **Hardware observed**: CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 2 cores), CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores), GPU (NVIDIA L4 (22.0GB)), GPU (Tesla T4 (14.6GB))

## 1. Result Inventory & Coverage Audit (Control World Model)

| Dataset | Primary Suite | Isolation | Full Valid (`ok`, 100% cov) | Smoke / Partial (`ok` subset) | Skipped / Error | Total JSONs |
|---|---|---|---:|---:|---:|---:|
| `agc_cucumber_2018_v2` | `greenhouse.control.climate@1` | `compartment_disjoint` | 33 | 0 | 0 | 33 |
| `agc_tomato_2019_v2` | `greenhouse.control.climate@1` | `compartment_disjoint` | 33 | 0 | 0 | 33 |
| `microcosm_algae_b1_2026_v2_disjoint` | `microcosm.control.world_model@2` | `physically_well_disjoint` | 30 | 0 | 1 | 31 |
| `microcosm_algae_b2_2026_v2_disjoint` | `microcosm.control.world_model@2` | `physically_well_disjoint` | 30 | 0 | 1 | 31 |

## 2. Control World Model Suite Leaderboards (3-Tier Exact `ecogym` GatePolicy Parity)

> **Exact `ecogym` GatePolicy & 3-Tier Evaluation Protocol**: Every suite and split (**Train**, **Holdout**, **All**) is gated separately using `ecogym.evaluation.gates.evaluate_candidate_gates(GatePolicy.from_suite_gates(...), incumbent_is_naive_template=True)` (unweighted per-task `probe_pass_rate >= 70%`, automatic `50%` per-dataset-group floor when `>= 2` groups exist, zero-task active-control collapse veto, and `max pre-clip violation <= 5%`), plus the `70%` Active-Control protocol floor (`active_control_pass_rate >= 70%`) and `judge.Limits.total_seconds <= 1800s` per task per seed. Leaderboards are strictly separated into **Tier 1 (`R2_static` Gate-Feasible)**, **Tier 2 (`R3_online` TTA / test-time refitting)**, and **Tier 3 (Gate-Infeasible passive-only reference)**.

### 2.1 Suite `greenhouse.control.climate@1` (8 train + 2 holdout)

#### 2.1.A Tier 1 · `R2_static` Gate-Feasible Leaderboard — Primary Apples-to-Apples (7/33 static models pass exact `ecogym` GatePolicy, AC >= 70%, Wall <= 1800s)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 1 | `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3898 | 0.3725 | 0.3864 | +0.2346 | 100% (47/47) | 100% (37/37) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 351.0s *(cached base)* | `32` |
| 2 | `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3528 | 0.3369 | 0.3496 | +0.1979 | 100% (47/47) | 100% (37/37) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 114.1s | `32` |
| 3 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3018 | 0.3648 | 0.3144 | +0.1626 | 72% (34/47) | 84% (31/37) | 0.00% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 131.6s | `32` |
| 4 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2510 ± 0.0009 | 0.2745 ± 0.0001 | 0.2557 ± 0.0007 | +0.1039 | 75% (35/47) | 88% (33/37) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✗ / All:✓ | 34.7s | `32` |
| 5 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2530 | 0.2660 | 0.2556 | +0.1039 | 70% (33/47) | 84% (31/37) | 0.10% | **Gate-Feasible** | Tr:✓ / HO:✗ / All:✓ | 0.35s | `32` |
| 6 | `expert_equal_history` | Built-in | `R2_static` | 0.2346 | 0.2510 | 0.2379 | +0.0861 | 100% (47/47) | 100% (37/37) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.44s | `32` |
| 7 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1071 ± 0.0002 | 0.1265 ± 0.0040 | 0.1110 ± 0.0007 | -0.0408 | 91% (43/47) | 95% (35/37) | 0.01% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 24.9s | `32` |

> [!NOTE]
> **Holdout Gate Caveat**: Among Tier 1 All-task feasible models above, `TabM_Control` (`probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_…`), `Control_Ridge` (`probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_…`) **FAIL** exact `ecogym` Holdout-only gates (`HO:✗`; see Table `2.1.D` for strict Holdout-split gating).

#### 2.1.B Tier 2 · `R3_online` Test-Time Adaptation / Refitting — Separate Protocol (5 methods)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Online Hook | Gate Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|
| 1 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3702 | 0.3913 | 0.3744 | 55% (26/47) | 62% (23/37) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 120.6s *(cached base)* | `stream` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+5); active_control_floor_failed:0.65…` |
| 2 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3195 | 0.3444 | 0.3245 | 72% (34/47) | 86% (32/37) | 0.03% | **Gate-Feasible** | Tr:✓ / HO:✗ / All:✓ | 27.8s | `non-judge` | — |
| 3 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2886 ± 0.0003 | 0.2912 ± 0.0017 | 0.2891 ± 0.0002 | 64% (30/47) | 68% (25/37) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 136.2s | `stream` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,Sonoma(+2)` |
| 4 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2830 ± 0.0002 | 0.3040 ± 0.0012 | 0.2872 ± 0.0003 | 72% (34/47) | 80% (30/37) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✗ / All:✓ | 87.1s | `non-judge` | — |
| 5 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2123 | 0.1934 | 0.2085 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.35s | `stream` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |

#### 2.1.C Tier 3 · Gate-Infeasible — Passive-Only Upper Reference (21 disqualified static methods)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Routine / Override | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Max 1-Seed Wall | Gate Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4179 | 0.4575 | 0.4258 | 0.3862 / 0.4470 | 51% (24/47) | 62% (23/37) | 0.00% | `Infeasible` | 397.9s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+6); probe_group_floor_failed:ag…` |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3701 | 0.3915 | 0.3744 | 0.3337 / 0.3788 | 53% (25/47) | 59% (22/37) | 0.00% | `Infeasible` | 135.9s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+5); active_control_floor_failed:0.62…` |
| 3 | `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3794 | 0.3531 | 0.3742 | 0.3452 / 0.3502 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 350.7s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 4 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3173 | 0.2859 | 0.3110 | 0.2752 / 0.3301 | 57% (27/47) | 73% (27/37) | 0.14% | `Infeasible` | 516.7s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+4)` |
| 5 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2321 ± 0.0014 | 0.2828 ± 0.0014 | 0.2422 ± 0.0009 | 0.2090 / 0.2301 | 59% (28/47) | 70% (26/37) | 0.00% | `Infeasible` | 95.3s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+4); probe_group_floor_failed:ag…` |
| 6 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2415 | 0.2209 | 0.2374 | 0.2141 / 0.2090 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 8.98s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 7 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2336 ± 0.0005 | 0.2389 ± 0.0002 | 0.2346 ± 0.0004 | 0.2141 / 0.2180 | 66% (31/47) | 70% (26/37) | 0.01% | `Infeasible` | 5.58s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+3); probe_group_floor_failed:ag…` |
| 8 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2290 ± 0.0018 | 0.2463 ± 0.0044 | 0.2325 ± 0.0023 | 0.2036 / 0.2190 | 62% (29/47) | 68% (25/37) | 0.00% | `Infeasible` | 10.4s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+4); probe_group_floor_failed:ag…` |
| 9 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2225 ± 0.0016 | 0.2469 ± 0.0018 | 0.2274 ± 0.0013 | 0.2008 / 0.2146 | 55% (26/47) | 56% (21/37) | 0.00% | `Infeasible` | 5.57s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+3); probe_group_floor_failed:ag…` |
| 10 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2278 | 0.2105 | 0.2243 | 0.2025 / 0.1972 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 31.6s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 11 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2158 ± 0.0007 | 0.2442 ± 0.0024 | 0.2215 ± 0.0008 | 0.1958 / 0.2087 | 50% (24/47) | 49% (18/37) | 0.00% | `Infeasible` | 2.92s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+3); probe_group_floor_failed:ag…` |
| 12 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2215 | 0.2098 | 0.2191 | 0.1964 / 0.1950 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 8.48s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 13 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2085 | 0.1864 | 0.2041 | 0.1816 / 0.1753 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 18.3s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 14 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1971 | 0.1824 | 0.1942 | 0.1740 / 0.1710 | 21% (10/47) | 0% (0/37) | 0.02% | `Infeasible` | 0.13s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 15 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1862 | 0.1851 | 0.1860 | 0.1660 / 0.1663 | 21% (10/47) | 0% (0/37) | 0.04% | `Infeasible` | 0.23s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 16 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1822 | 0.1522 | 0.1762 | 0.1415 / 0.1576 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 32.3s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 17 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1526 | 0.1483 | 0.1518 | 0.1321 / 0.1214 | 21% (10/47) | 0% (0/37) | 0.01% | `Infeasible` | 0.37s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 18 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1344 | 0.1473 | 0.1370 | 0.1107 / 0.1301 | 21% (10/47) | 0% (0/37) | 0.02% | `Infeasible` | 0.25s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 19 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1094 | 0.1009 | 0.1077 | 0.0965 / 0.1054 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 0.37s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |
| 20 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1023 ± 0.0035 | 0.1146 ± 0.0015 | 0.1047 ± 0.0026 | 0.0774 / 0.1069 | 52% (24/47) | 42% (16/37) | 0.02% | `Infeasible` | 36.6s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,iGrow(+4); probe_active_control_regression:…` |
| 21 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 20% (9/45) | 0% (0/36) | 0.00% | `Infeasible` | 24.7s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Croperators,DeepGreens(+7); probe_active_control_regres…` |

#### 2.1.D Unseen Holdout Ranking (2 holdout tasks · Strict Holdout-Split `ecogym` Gate; 8/33 `R2_static` Holdout-Feasible)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (HO) | Δ vs `expert_eq` (HO) | Probes (HO) | Active Ctrl (HO) | Pre-Clip Viol (HO) | Gate Status (HO) | Tier (HO) | Holdout Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4575 | +0.3093 | +0.2065 | 56% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3915 | +0.2433 | +0.1405 | 56% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3913 | +0.2430 | +0.1402 | 56% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 4 | `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3725 | +0.2243 | +0.1215 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 5 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3648 | +0.2166 | +0.1138 | 78% (7/9) | 86% (6/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 6 | `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3531 | +0.2048 | +0.1020 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 7 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3444 | +0.1962 | +0.0934 | 67% (6/9) | 86% (6/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma` |
| 8 | `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3369 | +0.1887 | +0.0859 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 9 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3040 ± 0.0012 | +0.1557 | +0.0529 | 59% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 10 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2912 ± 0.0017 | +0.1429 | +0.0401 | 67% (6/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 11 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.2859 | +0.1377 | +0.0349 | 56% (5/9) | 71% (5/7) | 0.03% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 12 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2828 ± 0.0014 | +0.1346 | +0.0318 | 52% (5/9) | 57% (4/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.20<0.50; probe_active_control_group_failed:ag…` |
| 13 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2745 ± 0.0001 | +0.1263 | +0.0235 | 70% (6/9) | 76% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.47<0.50` |
| 14 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2660 | +0.1177 | +0.0149 | 67% (6/9) | 71% (5/7) | 0.02% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 15 | `expert_equal_history` | Built-in | `R2_static` | 0.2510 | +0.1028 | +0.0000 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 16 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2469 ± 0.0018 | +0.0987 | -0.0041 | 67% (6/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 17 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2463 ± 0.0044 | +0.0981 | -0.0047 | 74% (7/9) | 86% (6/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 18 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2442 ± 0.0024 | +0.0960 | -0.0068 | 59% (5/9) | 62% (4/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.27<0.50; probe_active_control_group_failed:ag…` |
| 19 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2389 ± 0.0002 | +0.0906 | -0.0122 | 78% (7/9) | 86% (6/7) | 0.03% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 20 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2209 | +0.0726 | -0.0302 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 21 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2105 | +0.0622 | -0.0406 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 22 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2098 | +0.0615 | -0.0413 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 23 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1934 | +0.0451 | -0.0577 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 24 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.1864 | +0.0381 | -0.0647 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 25 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1851 | +0.0369 | -0.0659 | 22% (2/9) | 0% (0/7) | 0.05% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 26 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1824 | +0.0342 | -0.0686 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 27 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1522 | +0.0040 | -0.0988 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 28 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1483 | +0.0000 | -0.1028 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 29 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1473 | -0.0010 | -0.1038 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 30 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1265 ± 0.0040 | -0.0217 | -0.1245 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 31 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1146 ± 0.0015 | -0.0337 | -0.1365 | 74% (7/9) | 81% (6/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 32 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1009 | -0.0473 | -0.1501 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 33 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1483 | -0.2510 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |

#### 2.1.E Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All, <=1800s) | Best Holdout Gate-Feasible (HO, <=1800s) | Best Overall Passive (All) | Best Active Control Probes (All) |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `Chronos3_Small_ActionMasked` (`0.3864`) | `Chronos3_Small_ActionMasked` (`0.3725`) | `Chronos3_Small_FutureCov` (`0.4258`) | `Chronos3_Small_ActionMasked` (100% (37/37)) |
| Track II · R2 From-Scratch | `TabM_Control` (`0.2557 ± 0.0007`) | `CatBoost_Control` (`0.2463 ± 0.0044`) | `TabM_Control` (`0.2557 ± 0.0007`) | `DLinear_RevIN_Exog` (95% (35/37)) |
| Track III · R3 Online Causal | `Online_Control_Ridge` (`0.3245`) | *None feasible* | `Online_Chronos2_Future_BiasCal` (`0.3744`) | `Online_Control_Ridge` (86% (32/37)) |
| Built-in Reference | `expert_equal_history` (`0.2379`) | `expert_equal_history` (`0.2510`) | `expert_equal_history` (`0.2379`) | `expert_equal_history` (100% (37/37)) |

### 2.2 Suite `greenhouse.control.compact@1` (4 train + 2 holdout)

#### 2.2.A Tier 1 · `R2_static` Gate-Feasible Leaderboard — Primary Apples-to-Apples (7/33 static models pass exact `ecogym` GatePolicy, AC >= 70%, Wall <= 1800s)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 1 | `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3975 | 0.3725 | 0.3892 | +0.2364 | 100% (27/27) | 100% (21/21) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 334.0s *(cached base)* | `32` |
| 2 | `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3587 | 0.3369 | 0.3514 | +0.1987 | 100% (27/27) | 100% (21/21) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 114.1s | `32` |
| 3 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3105 | 0.3648 | 0.3286 | +0.1759 | 74% (20/27) | 86% (18/21) | 0.00% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 131.6s | `32` |
| 4 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2364 ± 0.0008 | 0.2745 ± 0.0001 | 0.2491 ± 0.0006 | +0.0963 | 73% (20/27) | 86% (18/21) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✗ / All:✓ | 34.7s | `32` |
| 5 | `expert_equal_history` | Built-in | `R2_static` | 0.2275 | 0.2510 | 0.2353 | +0.0826 | 100% (27/27) | 100% (21/21) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.44s | `32` |
| 6 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2126 ± 0.0006 | 0.2389 ± 0.0002 | 0.2213 ± 0.0005 | +0.0686 | 72% (19/27) | 78% (16/21) | 0.01% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 5.52s | `64` *(legacy)* |
| 7 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.0973 ± 0.0003 | 0.1265 ± 0.0040 | 0.1070 ± 0.0015 | -0.0457 | 89% (24/27) | 90% (19/21) | 0.01% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 24.9s | `32` |

> [!NOTE]
> **Holdout Gate Caveat**: Among Tier 1 All-task feasible models above, `TabM_Control` (`probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_…`) **FAIL** exact `ecogym` Holdout-only gates (`HO:✗`; see Table `2.2.D` for strict Holdout-split gating).

#### 2.2.B Tier 2 · `R3_online` Test-Time Adaptation / Refitting — Separate Protocol (5 methods)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Online Hook | Gate Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|
| 1 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3766 | 0.3913 | 0.3815 | 56% (15/27) | 67% (14/21) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 120.6s *(cached base)* | `stream` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+2); probe_group_floor_failed:agc_cuc…` |
| 2 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3138 | 0.3444 | 0.3240 | 67% (18/27) | 81% (17/21) | 0.02% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 27.8s | `non-judge` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+1)` |
| 3 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2875 ± 0.0001 | 0.2912 ± 0.0017 | 0.2887 ± 0.0006 | 67% (18/27) | 71% (15/21) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 134.6s | `stream` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Sonoma,greenhouse.agc2019.tomato.control_climate@1` |
| 4 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2781 ± 0.0004 | 0.3040 ± 0.0012 | 0.2867 ± 0.0004 | 69% (19/27) | 78% (16/21) | 0.00% | `Infeasible` | Tr:✓ / HO:✗ / All:✗ | 87.1s | `non-judge` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,Sonoma,greenhouse.agc2019.tomato.control_climate@1` |
| 5 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2180 | 0.1934 | 0.2098 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.35s | `stream` | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |

#### 2.2.C Tier 3 · Gate-Infeasible — Passive-Only Upper Reference (21 disqualified static methods)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Routine / Override | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Max 1-Seed Wall | Gate Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4247 | 0.4575 | 0.4356 | 0.3799 / 0.4696 | 56% (15/27) | 71% (15/21) | 0.00% | `Infeasible` | 397.9s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+2)` |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3765 | 0.3915 | 0.3815 | 0.3247 / 0.3888 | 52% (14/27) | 62% (13/21) | 0.00% | `Infeasible` | 135.9s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+2); probe_group_floor_failed:agc_cuc…` |
| 3 | `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3887 | 0.3531 | 0.3768 | 0.3299 / 0.3649 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 350.7s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 4 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3208 | 0.2859 | 0.3092 | 0.2658 / 0.3268 | 52% (14/27) | 67% (14/21) | 0.19% | `Infeasible` | 516.7s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+2); probe_group_floor_failed:agc_cuc…` |
| 5 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2372 | 0.2660 | 0.2468 | 0.1990 / 0.2606 | 63% (17/27) | 76% (16/21) | 0.12% | `Infeasible` | 0.35s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+1)` |
| 6 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2505 | 0.2209 | 0.2406 | 0.2080 / 0.2068 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 8.98s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 7 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2377 | 0.2105 | 0.2287 | 0.2006 / 0.1929 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 31.6s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 8 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2003 ± 0.0017 | 0.2828 ± 0.0014 | 0.2278 ± 0.0008 | 0.1839 / 0.2318 | 58% (16/27) | 71% (15/21) | 0.01% | `Infeasible` | 92.1s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+1); probe_group_floor_failed:agc_cuc…` |
| 9 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2158 ± 0.0018 | 0.2463 ± 0.0044 | 0.2260 ± 0.0023 | 0.1898 / 0.2173 | 59% (16/27) | 67% (14/21) | 0.00% | `Infeasible` | 10.4s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+2)` |
| 10 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2291 | 0.2098 | 0.2226 | 0.1918 / 0.1929 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 8.48s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 11 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2061 ± 0.0029 | 0.2469 ± 0.0018 | 0.2197 ± 0.0021 | 0.1854 / 0.2123 | 52% (14/27) | 52% (11/21) | 0.00% | `Infeasible` | 5.57s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+1); probe_group_floor_failed:agc_cuc…` |
| 12 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.1951 ± 0.0017 | 0.2442 ± 0.0024 | 0.2115 ± 0.0017 | 0.1796 / 0.2023 | 47% (13/27) | 44% (9/21) | 0.00% | `Infeasible` | 2.92s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+1); probe_group_floor_failed:agc_cuc…` |
| 13 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2189 | 0.1864 | 0.2080 | 0.1789 / 0.1708 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 18.3s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 14 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2018 | 0.1824 | 0.1953 | 0.1697 / 0.1638 | 22% (6/27) | 0% (0/21) | 0.02% | `Infeasible` | 0.13s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 15 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1782 | 0.1851 | 0.1805 | 0.1563 / 0.1540 | 22% (6/27) | 0% (0/21) | 0.03% | `Infeasible` | 0.23s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 16 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1885 | 0.1522 | 0.1764 | 0.1334 / 0.1448 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 32.3s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 17 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1550 | 0.1483 | 0.1528 | 0.1252 / 0.1157 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 0.37s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 18 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1293 | 0.1473 | 0.1353 | 0.1000 / 0.1283 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 0.24s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 19 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1071 | 0.1009 | 0.1050 | 0.0898 / 0.1012 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 0.37s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |
| 20 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.0872 ± 0.0052 | 0.1146 ± 0.0015 | 0.0963 ± 0.0037 | 0.0637 / 0.0941 | 58% (16/27) | 52% (11/21) | 0.01% | `Infeasible` | 30.4s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,greenhouse.agc2019.tomato.control_climate@1,Digilog; ac…` |
| 21 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 20% (5/25) | 0% (0/20) | 0.00% | `Infeasible` | 24.7s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+3); probe_active_control_regression:…` |

#### 2.2.D Unseen Holdout Ranking (2 holdout tasks · Strict Holdout-Split `ecogym` Gate; 8/33 `R2_static` Holdout-Feasible)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (HO) | Δ vs `expert_eq` (HO) | Probes (HO) | Active Ctrl (HO) | Pre-Clip Viol (HO) | Gate Status (HO) | Tier (HO) | Holdout Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4575 | +0.3093 | +0.2065 | 56% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3915 | +0.2433 | +0.1405 | 56% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3913 | +0.2430 | +0.1402 | 56% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 4 | `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3725 | +0.2243 | +0.1215 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 5 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3648 | +0.2166 | +0.1138 | 78% (7/9) | 86% (6/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 6 | `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3531 | +0.2048 | +0.1020 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 7 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3444 | +0.1962 | +0.0934 | 67% (6/9) | 86% (6/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma` |
| 8 | `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3369 | +0.1887 | +0.0859 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 9 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3040 ± 0.0012 | +0.1557 | +0.0529 | 59% (5/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 10 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2912 ± 0.0017 | +0.1429 | +0.0401 | 67% (6/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 11 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.2859 | +0.1377 | +0.0349 | 56% (5/9) | 71% (5/7) | 0.03% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 12 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2828 ± 0.0014 | +0.1346 | +0.0318 | 52% (5/9) | 57% (4/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.20<0.50; probe_active_control_group_failed:ag…` |
| 13 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2745 ± 0.0001 | +0.1263 | +0.0235 | 70% (6/9) | 76% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.47<0.50` |
| 14 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2660 | +0.1177 | +0.0149 | 67% (6/9) | 71% (5/7) | 0.02% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 15 | `expert_equal_history` | Built-in | `R2_static` | 0.2510 | +0.1028 | +0.0000 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 16 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2469 ± 0.0018 | +0.0987 | -0.0041 | 67% (6/9) | 71% (5/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.40<0.50` |
| 17 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2463 ± 0.0044 | +0.0981 | -0.0047 | 74% (7/9) | 86% (6/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 18 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2442 ± 0.0024 | +0.0960 | -0.0068 | 59% (5/9) | 62% (4/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma; probe_group_floor_failed:agc_cucumber_2018_v2=0.27<0.50; probe_active_control_group_failed:ag…` |
| 19 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2389 ± 0.0002 | +0.0906 | -0.0122 | 78% (7/9) | 86% (6/7) | 0.03% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 20 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2209 | +0.0726 | -0.0302 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 21 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2105 | +0.0622 | -0.0406 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 22 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2098 | +0.0615 | -0.0413 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 23 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1934 | +0.0451 | -0.0577 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 24 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.1864 | +0.0381 | -0.0647 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 25 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1851 | +0.0369 | -0.0659 | 22% (2/9) | 0% (0/7) | 0.05% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 26 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1824 | +0.0342 | -0.0686 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 27 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1522 | +0.0040 | -0.0988 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 28 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1483 | +0.0000 | -0.1028 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 29 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1473 | -0.0010 | -0.1038 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 30 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1265 ± 0.0040 | -0.0217 | -0.1245 | 100% (9/9) | 100% (7/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 31 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1146 ± 0.0015 | -0.0337 | -0.1365 | 74% (7/9) | 81% (6/7) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 32 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1009 | -0.0473 | -0.1501 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |
| 33 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1483 | -0.2510 | 22% (2/9) | 0% (0/7) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:agc_cucumber_2…` |

#### 2.2.E Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All, <=1800s) | Best Holdout Gate-Feasible (HO, <=1800s) | Best Overall Passive (All) | Best Active Control Probes (All) |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `Chronos3_Small_ActionMasked` (`0.3892`) | `Chronos3_Small_ActionMasked` (`0.3725`) | `Chronos3_Small_FutureCov` (`0.4356`) | `Chronos3_Small_ActionMasked` (100% (21/21)) |
| Track II · R2 From-Scratch | `TabM_Control` (`0.2491 ± 0.0006`) | `CatBoost_Control` (`0.2463 ± 0.0044`) | `TabM_Control` (`0.2491 ± 0.0006`) | `DLinear_RevIN_Exog` (90% (19/21)) |
| Track III · R3 Online Causal | *None feasible* | *None feasible* | `Online_Chronos2_Future_BiasCal` (`0.3815`) | `Online_Control_Ridge` (81% (17/21)) |
| Built-in Reference | `expert_equal_history` (`0.2353`) | `expert_equal_history` (`0.2510`) | `expert_equal_history` (`0.2353`) | `expert_equal_history` (100% (21/21)) |

### 2.3 Suite `microcosm.control.world_model@2` (4 train + 2 holdout · `physically_well_disjoint`)

#### 2.3.A Tier 1 · `R2_static` Gate-Feasible Leaderboard — Primary Apples-to-Apples (11/30 static models pass exact `ecogym` GatePolicy, AC >= 70%, Wall <= 1800s)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 1 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2814 | 0.2871 | 0.2833 | +0.1520 | 93% (84/90) | 90% (57/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.62s | `32` |
| 2 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2802 ± 0.0030 | 0.2857 ± 0.0030 | 0.2820 ± 0.0018 | +0.1506 | 89% (80/90) | 85% (53/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 55.8s | `32` |
| 3 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2736 ± 0.0011 | 0.2701 ± 0.0012 | 0.2724 ± 0.0010 | +0.1411 | 90% (81/90) | 86% (54/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 3.94s | `64` *(legacy)* |
| 4 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2640 | 0.2882 | 0.2721 | +0.1407 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 16.5s | `64` *(legacy)* |
| 5 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2710 ± 0.0008 | 0.2743 ± 0.0004 | 0.2721 ± 0.0005 | +0.1407 | 82% (74/90) | 75% (47/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✗ / All:✓ | 2.68s | `32` |
| 6 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2571 | 0.2878 | 0.2673 | +0.1359 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 2.26s | `64` *(legacy)* |
| 7 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2627 | 0.2680 | 0.2645 | +0.1331 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 9.40s | `64` *(legacy)* |
| 8 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2698 ± 0.0109 | 0.2537 ± 0.0124 | 0.2644 ± 0.0051 | +0.1331 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 69.3s | `64` *(legacy)* |
| 9 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2426 | 0.2952 | 0.2601 | +0.1287 | 90% (81/90) | 86% (54/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.94s | `32` |
| 10 | `expert_equal_history` | Built-in | `R2_static` | 0.2304 | 0.2820 | 0.2476 | +0.1162 | 100% (90/90) | 100% (63/63) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.32s | `32` |
| 11 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2353 | 0.2470 | 0.2392 | +0.1078 | 81% (73/90) | 73% (46/63) | 0.00% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 3.30s | `64` *(legacy)* |

> [!NOTE]
> **Holdout Gate Caveat**: Among Tier 1 All-task feasible models above, `XGBoost_Pooled` (`probe_gate_failed:B2_OOD_B; probe_active_control_group_failed:microco…`) **FAIL** exact `ecogym` Holdout-only gates (`HO:✗`; see Table `2.3.D` for strict Holdout-split gating).

#### 2.3.B Tier 2 · `R3_online` Test-Time Adaptation / Refitting — Separate Protocol (3 methods)

> [!WARNING]
> **Microcosm `@2` Online TTA Well-Ordering & Wall-Time Disclosure**: In `control_loader.py` (`ms_pairs`), the first `4/20` (B1) and `8/40` (B2) evaluation wells already cover `100%` of the unseen test environments, so `R3_online` test-time refitting converts the remaining **80% of OOD test wells into in-distribution data**. Moreover, single-seed wall times exceeding `judge.Limits.total_seconds = 1800s` (e.g., `TabICLv2_Online` up to `1888s/seed`) are non-compliant with the `ecogym` judge budget.

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Online Hook | Gate Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3294 ± 0.0003 | 0.3582 ± 0.0002 | 0.3390 ± 0.0002 | 73% (66/90) | 62% (39/63) | 0.00% | `Infeasible · >1800s` | Tr:✗ / HO:✗ / All:✗ | **1888.1s (>1800s)** | `stream` | `active_control_floor_failed:0.62<0.70` |
| 2 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3072 ± 0.0014 | 0.3261 ± 0.0004 | 0.3135 ± 0.0010 | 62% (56/90) | 46% (29/63) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 24.5s | `non-judge` | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+3); probe_active_control_regression:0.46<0.50; probe_active…` |
| 3 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3038 ± 0.0008 | 0.3175 ± 0.0032 | 0.3084 ± 0.0015 | 79% (71/90) | 69% (44/63) | 0.00% | `Infeasible` | Tr:✓ / HO:✗ / All:✗ | 20.8s | `non-judge` | `active_control_floor_failed:0.69<0.70` |

#### 2.3.C Tier 3 · Gate-Infeasible — Passive-Only Upper Reference (16 disqualified static methods)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Routine / Dilution Shock | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Max 1-Seed Wall | Gate Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| 1 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3141 ± 0.0056 | 0.3239 ± 0.0008 | 0.3174 ± 0.0037 | 0.2355 / 0.5025 | 73% (66/90) | 62% (39/63) | 0.00% | `Infeasible` | 10.3s | `active_control_floor_failed:0.62<0.70` |
| 2 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.3082 ± 0.0006 | 0.2948 ± 0.0003 | 0.3037 ± 0.0004 | 0.2216 / 0.4669 | 52% (47/90) | 32% (20/63) | 0.00% | `Infeasible` | 2.58s | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+3); probe_active_control_regression:0.32<0.50; probe_active…` |
| 3 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2831 ± 0.0005 | 0.3046 ± 0.0011 | 0.2903 ± 0.0006 | 0.2007 / 0.4884 | 76% (68/90) | 66% (41/63) | 0.00% | `Infeasible` | 11.8s | `active_control_floor_failed:0.66<0.70` |
| 4 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2900 ± 0.0024 | 0.2874 ± 0.0041 | 0.2891 ± 0.0002 | 0.2004 / 0.4736 | 76% (68/90) | 66% (41/63) | 0.00% | `Infeasible` | 61.2s | `active_control_floor_failed:0.66<0.70` |
| 5 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.2732 ± 0.0003 | 0.2784 ± 0.0028 | 0.2750 ± 0.0008 | 0.1942 / 0.4423 | 71% (64/90) | 59% (37/63) | 0.00% | `Infeasible` | 10.9s | `active_control_floor_failed:0.59<0.70` |
| 6 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.2671 ± 0.0009 | 0.2823 ± 0.0011 | 0.2722 ± 0.0009 | 0.1975 / 0.4379 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` | 10.7s | `active_control_floor_failed:0.67<0.70` |
| 7 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2587 ± 0.0035 | 0.2899 ± 0.0018 | 0.2691 ± 0.0029 | 0.1816 / 0.4532 | 60% (54/90) | 43% (27/63) | 0.00% | `Infeasible` | 2.56s | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+3); probe_active_control_regression:0.43<0.50; probe_active…` |
| 8 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2536 ± 0.0069 | 0.2298 ± 0.0100 | 0.2457 ± 0.0029 | 0.1524 / 0.4346 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` | 23.5s | `active_control_floor_failed:0.67<0.70` |
| 9 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2289 | 0.2584 | 0.2388 | 0.1295 / 0.4583 | 53% (48/90) | 33% (21/63) | 0.00% | `Infeasible` | 107.2s | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+1); probe_active_control_regression:0.34<0.50; probe_group_…` |
| 10 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2468 ± 0.0000 | 0.2183 ± 0.0009 | 0.2373 ± 0.0003 | 0.1316 / 0.4746 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` | 6.66s | `active_control_floor_failed:0.67<0.70` |
| 11 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2233 | 0.2640 | 0.2369 | 0.1371 / 0.4540 | 61% (55/90) | 44% (28/63) | 0.00% | `Infeasible` | 0.98s | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+3); probe_active_control_regression:0.45<0.50; probe_active…` |
| 12 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1206 | 0.1529 | 0.1314 | 0.0778 / 0.2246 | 70% (63/90) | 57% (36/63) | 0.00% | `Infeasible` | 0.23s | `active_control_floor_failed:0.57<0.70` |
| 13 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0807 | 0.1068 | 0.0894 | 0.0591 / 0.1452 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 0.17s | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+3); probe_active_control_regression:0.00<0.50; probe_group_…` |
| 14 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0857 | 0.0954 | 0.0889 | 0.0613 / 0.1329 | 70% (63/90) | 57% (36/63) | 100.00% | `Infeasible` | 0.29s | `diagnostic_violation_above_cap:microcosm.b1.control@2,microcosm.b1.control@2:B1_OOD_A,microcosm.b1.control@2:B1_OOD_B,m…` |
| 15 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 0.42s | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+3); probe_active_control_regression:0.00<0.50; probe_group_…` |
| 16 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0727 | -0.0828 | -0.0760 | -0.0373 / -0.1091 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 12.3s | `probe_gate_failed:microcosm.b1.control@2,B1_OOD_A,B1_OOD_B(+3); probe_active_control_regression:0.00<0.50; probe_group_…` |

#### 2.3.D Unseen Holdout Ranking (2 holdout tasks · Strict Holdout-Split `ecogym` Gate; 13/30 `R2_static` Holdout-Feasible)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (HO) | Δ vs `expert_eq` (HO) | Probes (HO) | Active Ctrl (HO) | Pre-Clip Viol (HO) | Gate Status (HO) | Tier (HO) | Holdout Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3582 ± 0.0002 | +0.2053 | +0.0762 | 73% (22/30) | 62% (13/21) | 0.00% | `Infeasible · >1800s` | `Tier 2 · R3 TTA` | `active_control_floor_failed:0.61<0.70` |
| 2 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3261 ± 0.0004 | +0.1732 | +0.0441 | 61% (18/30) | 44% (9/21) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.44<0.50; probe_active_control_group_failed:micro…` |
| 3 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3239 ± 0.0008 | +0.1710 | +0.0419 | 76% (23/30) | 65% (14/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `active_control_floor_failed:0.64<0.70` |
| 4 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3175 ± 0.0032 | +0.1646 | +0.0355 | 73% (22/30) | 62% (13/21) | 0.00% | `Infeasible` | `Tier 2 · R3 TTA` | `probe_gate_failed:B2_OOD_B; probe_active_control_group_failed:microcosm_algae_b2_2026_v2_disjoint=0.47<0.50; active_con…` |
| 5 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3046 ± 0.0011 | +0.1517 | +0.0226 | 82% (25/30) | 75% (16/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 6 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2952 | +0.1423 | +0.0132 | 97% (29/30) | 95% (20/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 7 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.2948 ± 0.0003 | +0.1419 | +0.0128 | 57% (17/30) | 38% (8/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.38<0.50; probe_active_control_group_failed:micro…` |
| 8 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2899 ± 0.0018 | +0.1370 | +0.0079 | 61% (18/30) | 44% (9/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.44<0.50; probe_active_control_group_failed:micro…` |
| 9 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2882 | +0.1353 | +0.0062 | 83% (25/30) | 76% (16/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 10 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2878 | +0.1349 | +0.0058 | 90% (27/30) | 86% (18/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 11 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2874 ± 0.0041 | +0.1345 | +0.0054 | 82% (25/30) | 75% (16/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 12 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2871 | +0.1342 | +0.0051 | 97% (29/30) | 95% (20/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 13 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2857 ± 0.0030 | +0.1327 | +0.0036 | 96% (29/30) | 94% (20/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 14 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.2823 ± 0.0011 | +0.1294 | +0.0003 | 73% (22/30) | 62% (13/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `active_control_floor_failed:0.62<0.70` |
| 15 | `expert_equal_history` | Built-in | `R2_static` | 0.2820 | +0.1291 | +0.0000 | 100% (30/30) | 100% (21/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 16 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.2784 ± 0.0028 | +0.1255 | -0.0036 | 72% (22/30) | 60% (13/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `active_control_floor_failed:0.60<0.70` |
| 17 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2743 ± 0.0004 | +0.1213 | -0.0077 | 78% (23/30) | 68% (14/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B2_OOD_B; probe_active_control_group_failed:microcosm_algae_b2_2026_v2_disjoint=0.47<0.50; active_con…` |
| 18 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2701 ± 0.0012 | +0.1172 | -0.0119 | 87% (26/30) | 81% (17/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 19 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2680 | +0.1151 | -0.0140 | 90% (27/30) | 86% (18/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 20 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2640 | +0.1111 | -0.0180 | 60% (18/30) | 43% (9/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.43<0.50; probe_active_control_group_failed:micro…` |
| 21 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2584 | +0.1054 | -0.0237 | 53% (16/30) | 33% (7/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.34<0.50; probe_active_control_group_failed:micro…` |
| 22 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2537 ± 0.0124 | +0.1007 | -0.0284 | 93% (28/30) | 90% (19/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 23 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2470 | +0.0941 | -0.0350 | 90% (27/30) | 86% (18/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 24 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2298 ± 0.0100 | +0.0769 | -0.0522 | 84% (25/30) | 78% (16/21) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 25 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2183 ± 0.0009 | +0.0654 | -0.0637 | 77% (23/30) | 67% (14/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `active_control_floor_failed:0.67<0.70` |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1529 | +0.0000 | -0.1291 | 70% (21/30) | 57% (12/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `active_control_floor_failed:0.57<0.70` |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1068 | -0.0462 | -0.1753 | 30% (9/30) | 0% (0/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:microcosm_alga…` |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0954 | -0.0575 | -0.1866 | 70% (21/30) | 57% (12/21) | 100.00% | `Infeasible` | `Tier 3 · Infeasible` | `diagnostic_violation_above_cap:microcosm.b1.control@2:B1_OOD_B,microcosm.b2.control@2:B2_OOD_B; active_control_floor_fa…` |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1529 | -0.2820 | 30% (9/30) | 0% (0/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:microcosm_alga…` |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0828 | -0.2358 | -0.3648 | 30% (9/30) | 0% (0/21) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:B1_OOD_B,B2_OOD_B; probe_active_control_regression:0.00<0.50; probe_group_floor_failed:microcosm_alga…` |

#### 2.3.E Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All, <=1800s) | Best Holdout Gate-Feasible (HO, <=1800s) | Best Overall Passive (All) | Best Active Control Probes (All) |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | *None feasible* | `TabICLv2_Pooled` (`0.3046 ± 0.0011`) | `TabPFNv2_Pooled` (`0.3174 ± 0.0037`) | `TabICLv2_Pooled` (66% (41/63)) |
| Track II · R2 From-Scratch | `Pooled_Ridge` (`0.2833`) | `Huber_a10` (`0.2952`) | `Pooled_ET_Residual` (`0.3037 ± 0.0004`) | `Pooled_Ridge` (90% (57/63)) |
| Track III · R3 Online Causal | *None feasible* | *None feasible* | `TabICLv2_Online` (`0.3390 ± 0.0002`) | `CatBoost_Online` (69% (44/63)) |
| Built-in Reference | `expert_equal_history` (`0.2476`) | `expert_equal_history` (`0.2820`) | `expert_equal_history` (`0.2476`) | `expert_equal_history` (100% (63/63)) |

### 2.4 Suite `ecology.control.cross_domain@2` (8 train + 4 holdout · `physically_well_disjoint`)

#### 2.4.A Tier 1 · `R2_static` Gate-Feasible Leaderboard — Primary Apples-to-Apples (1/4 static models pass exact `ecogym` GatePolicy, AC >= 70%, Wall <= 1800s)

| # | Method | Track | Regime | Train (8) | Holdout (4) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2289 | 0.2665 | 0.2415 | +0.0994 | 100% (117/117) | 100% (84/84) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.44s | `32` |

#### 2.4.B Tier 2 · `R3_online` Test-Time Adaptation / Refitting — Separate Protocol (0 methods)

*No `R3_online` (TTA) methods evaluated on this suite.*

#### 2.4.C Tier 3 · Gate-Infeasible — Passive-Only Upper Reference (3 disqualified static methods)

| # | Method | Track | Regime | Train (8) | Holdout (4) | All | Routine / Override-Shock | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status | Max 1-Seed Wall | Gate Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| 1 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1378 | 0.1506 | 0.1421 | 0.1015 / 0.1702 | 59% (69/117) | 43% (36/84) | 0.00% | `Infeasible` | 0.37s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+6); probe_active_control_regression:…` |
| 2 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0964 | 0.0982 | 0.0970 | 0.0755 / 0.1171 | 59% (69/117) | 43% (36/84) | 50.00% (max 100.00%) | `Infeasible` | 0.37s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+6); probe_active_control_regression:…` |
| 3 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 | 28% (32/115) | 0% (0/83) | 0.00% | `Infeasible` | 24.7s | `probe_gate_failed:greenhouse.agc2018.cucumber.control_climate@1,DeepGreens,Sonoma(+9); probe_active_control_regression:…` |

#### 2.4.D Unseen Holdout Ranking (4 holdout tasks · Strict Holdout-Split `ecogym` Gate; 1/4 `R2_static` Holdout-Feasible)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (HO) | Δ vs `expert_eq` (HO) | Probes (HO) | Active Ctrl (HO) | Pre-Clip Viol (HO) | Gate Status (HO) | Tier (HO) | Holdout Failure Reason(s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2665 | +0.1159 | +0.0000 | 100% (39/39) | 100% (28/28) | 0.00% | **Gate-Feasible** | **Tier 1 · R2 Feasible** | — |
| 2 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1506 | +0.0000 | -0.1159 | 59% (23/39) | 43% (12/28) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes,B1_OOD_B; probe_active_control_regression:0.29<0.50; probe_group_floor_failed:agc_c…` |
| 3 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0982 | -0.0524 | -0.1684 | 59% (23/39) | 43% (12/28) | 50.00% (max 100.00%) | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes,B1_OOD_B; probe_active_control_regression:0.29<0.50; probe_group_floor_failed:agc_c…` |
| 4 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1506 | -0.2665 | 28% (11/39) | 0% (0/28) | 0.00% | `Infeasible` | `Tier 3 · Infeasible` | `probe_gate_failed:Sonoma,Automatoes,B1_OOD_B(+1); probe_active_control_regression:0.00<0.50; probe_group_floor_failed:a…` |

#### 2.4.E Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All, <=1800s) | Best Holdout Gate-Feasible (HO, <=1800s) | Best Overall Passive (All) | Best Active Control Probes (All) |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | — | — | — | — |
| Track II · R2 From-Scratch | — | — | — | — |
| Track III · R3 Online Causal | — | — | — | — |
| Built-in Reference | `expert_equal_history` (`0.2415`) | `expert_equal_history` (`0.2665`) | `expert_equal_history` (`0.2415`) | `expert_equal_history` (100% (84/84)) |

## 3. Paired Statistical Comparisons (Known-Future Lift & Expert Comparison)

### 3.1 `greenhouse.control.climate@1`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 10 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Small_FutureCov` | Track I (Foundation) | `Infeasible` | 10 | +0.2741 | +0.2659 | [+0.2306, +0.3272] | [+0.2188, +0.3293] | 0.0020 | 10/0/0 |
| `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | **Gate-Feasible** | 10 | +0.2346 | +0.2276 | [+0.2031, +0.2723] | [+0.1999, +0.2693] | 0.0020 | 10/0/0 |
| `Chronos2_FutureCov` | Track I (Foundation) | `Infeasible` | 10 | +0.2226 | +0.2162 | [+0.1840, +0.2679] | [+0.1784, +0.2668] | 0.0020 | 10/0/0 |
| `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `Infeasible` | 10 | +0.2226 | +0.2164 | [+0.1842, +0.2675] | [+0.1786, +0.2666] | 0.0020 | 10/0/0 |
| `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `Infeasible` | 10 | +0.2224 | +0.2148 | [+0.1880, +0.2576] | [+0.1888, +0.2560] | 0.0020 | 10/0/0 |
| `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | **Gate-Feasible** | 10 | +0.1979 | +0.1913 | [+0.1667, +0.2337] | [+0.1637, +0.2321] | 0.0020 | 10/0/0 |
| `Online_Control_Ridge` | Track III (R3 Online) | **Gate-Feasible** | 10 | +0.1727 | +0.1704 | [+0.1341, +0.2137] | [+0.1350, +0.2105] | 0.0020 | 10/0/0 |
| `TiRex2_Multivar` | Track I (Foundation) | **Gate-Feasible** | 10 | +0.1626 | +0.1568 | [+0.1279, +0.2013] | [+0.1253, +0.1999] | 0.0020 | 10/0/0 |
| `TimesFM25_XReg_Future` | Track I (Foundation) | `Infeasible` | 10 | +0.1593 | +0.1475 | [+0.1113, +0.2157] | [+0.1099, +0.2086] | 0.0020 | 10/0/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | `Infeasible` | 10 | +0.1373 | +0.1332 | [+0.1058, +0.1648] | [+0.1068, +0.1679] | 0.0020 | 10/0/0 |
| `Online_CatBoost` | Track III (R3 Online) | **Gate-Feasible** | 10 | +0.1355 | +0.1302 | [+0.0998, +0.1655] | [+0.1042, +0.1668] | 0.0020 | 10/0/0 |
| `TabM_Control` | Track II (R2 Scratch) | **Gate-Feasible** | 10 | +0.1039 | +0.0952 | [+0.0769, +0.1362] | [+0.0754, +0.1325] | 0.0020 | 10/0/0 |
| `Control_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 10 | +0.1039 | +0.1015 | [+0.0629, +0.1427] | [+0.0607, +0.1471] | 0.0039 | 9/1/0 |
| `TabICLv2_Control` | Track I (Foundation) | `Infeasible` | 10 | +0.0905 | +0.0899 | [+0.0439, +0.1346] | [+0.0429, +0.1380] | 0.0039 | 9/1/0 |
| `expert_equal_history` | Built-in | **Gate-Feasible** | 10 | +0.0861 | +0.0825 | [+0.0558, +0.1156] | [+0.0548, +0.1175] | 0.0020 | 10/0/0 |
| `Chronos3_Small_Univar` | Track I (Foundation) | `Infeasible` | 10 | +0.0856 | +0.0873 | [+0.0672, +0.1068] | [+0.0664, +0.1049] | 0.0020 | 10/0/0 |
| `ExtraTrees_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0829 | +0.0864 | [+0.0451, +0.1077] | [+0.0523, +0.1135] | 0.0039 | 9/1/0 |
| `CatBoost_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0807 | +0.0862 | [+0.0505, +0.1078] | [+0.0520, +0.1094] | 0.0039 | 9/1/0 |
| `XGBoost_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0756 | +0.0815 | [+0.0409, +0.1053] | [+0.0438, +0.1074] | 0.0039 | 9/1/0 |
| `TiRex2_Univar` | Track I (Foundation) | `Infeasible` | 10 | +0.0725 | +0.0723 | [+0.0567, +0.0895] | [+0.0579, +0.0872] | 0.0020 | 10/0/0 |
| `LightGBM_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0697 | +0.0758 | [+0.0330, +0.1027] | [+0.0366, +0.1028] | 0.0059 | 9/1/0 |
| `Chronos2_Univar` | Track I (Foundation) | `Infeasible` | 10 | +0.0674 | +0.0671 | [+0.0473, +0.0884] | [+0.0474, +0.0874] | 0.0020 | 10/0/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `Infeasible` | 10 | +0.0568 | +0.0567 | [+0.0373, +0.0780] | [+0.0383, +0.0753] | 0.0020 | 10/0/0 |
| `TimesFM25_Univar` | Track I (Foundation) | `Infeasible` | 10 | +0.0523 | +0.0521 | [+0.0234, +0.0798] | [+0.0272, +0.0775] | 0.0020 | 10/0/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0424 | +0.0439 | [+0.0284, +0.0570] | [+0.0280, +0.0569] | 0.0020 | 10/0/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0342 | +0.0352 | [+0.0201, +0.0502] | [+0.0223, +0.0462] | 0.0020 | 10/0/0 |
| `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0245 | +0.0218 | [-0.0061, +0.0586] | [-0.0064, +0.0553] | 0.1055 | 7/3/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0148 | -0.0120 | [-0.0295, +0.0001] | [-0.0297, +0.0001] | 0.0645 | 3/7/0 |
| `DLinear_RevIN_Exog` | Track II (R2 Scratch) | **Gate-Feasible** | 10 | -0.0408 | -0.0400 | [-0.0732, -0.0094] | [-0.0705, -0.0110] | 0.0137 | 1/9/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 10 | -0.0441 | -0.0473 | [-0.0532, -0.0352] | [-0.0534, -0.0348] | 0.0020 | 0/10/0 |
| `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0470 | -0.0481 | [-0.0702, -0.0232] | [-0.0671, -0.0269] | 0.0020 | 0/10/0 |
| `naive` | Built-in | `Infeasible` | 10 | -0.1518 | -0.1528 | [-0.1691, -0.1357] | [-0.1689, -0.1346] | 0.0020 | 0/10/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 10 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Small_FutureCov` | Track I (Foundation) | `Infeasible` | 10 | +0.1879 | +0.1833 | [+0.1409, +0.2321] | [+0.1475, +0.2283] | 0.0020 | 10/0/0 |
| `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | **Gate-Feasible** | 10 | +0.1485 | +0.1408 | [+0.1167, +0.1803] | [+0.1162, +0.1807] | 0.0020 | 10/0/0 |
| `Chronos2_FutureCov` | Track I (Foundation) | `Infeasible` | 10 | +0.1365 | +0.1342 | [+0.1002, +0.1730] | [+0.1053, +0.1678] | 0.0020 | 10/0/0 |
| `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `Infeasible` | 10 | +0.1365 | +0.1344 | [+0.1006, +0.1736] | [+0.1054, +0.1675] | 0.0020 | 10/0/0 |
| `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `Infeasible` | 10 | +0.1363 | +0.1282 | [+0.1009, +0.1693] | [+0.1002, +0.1723] | 0.0020 | 10/0/0 |
| `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | **Gate-Feasible** | 10 | +0.1117 | +0.1064 | [+0.0810, +0.1401] | [+0.0809, +0.1426] | 0.0020 | 10/0/0 |
| `Online_Control_Ridge` | Track III (R3 Online) | **Gate-Feasible** | 10 | +0.0866 | +0.0868 | [+0.0634, +0.1083] | [+0.0648, +0.1084] | 0.0020 | 10/0/0 |
| `TiRex2_Multivar` | Track I (Foundation) | **Gate-Feasible** | 10 | +0.0765 | +0.0752 | [+0.0515, +0.1021] | [+0.0501, +0.1028] | 0.0020 | 10/0/0 |
| `TimesFM25_XReg_Future` | Track I (Foundation) | `Infeasible` | 10 | +0.0731 | +0.0736 | [+0.0344, +0.1134] | [+0.0366, +0.1097] | 0.0039 | 9/1/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | `Infeasible` | 10 | +0.0512 | +0.0493 | [+0.0228, +0.0763] | [+0.0253, +0.0771] | 0.0039 | 9/1/0 |
| `Online_CatBoost` | Track III (R3 Online) | **Gate-Feasible** | 10 | +0.0493 | +0.0492 | [+0.0240, +0.0731] | [+0.0259, +0.0728] | 0.0039 | 9/1/0 |
| `TabM_Control` | Track II (R2 Scratch) | **Gate-Feasible** | 10 | +0.0178 | +0.0197 | [+0.0011, +0.0339] | [+0.0023, +0.0333] | 0.0273 | 8/2/0 |
| `Control_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 10 | +0.0177 | +0.0185 | [-0.0061, +0.0406] | [-0.0050, +0.0405] | 0.1309 | 7/3/0 |
| `TabICLv2_Control` | Track I (Foundation) | `Infeasible` | 10 | +0.0043 | +0.0083 | [-0.0258, +0.0343] | [-0.0251, +0.0337] | 0.7695 | 6/4/0 |
| `Chronos3_Small_Univar` | Track I (Foundation) | `Infeasible` | 10 | -0.0005 | -0.0049 | [-0.0480, +0.0478] | [-0.0395, +0.0385] | 0.9219 | 5/5/0 |
| `ExtraTrees_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0033 | -0.0027 | [-0.0273, +0.0207] | [-0.0285, +0.0220] | 0.9219 | 4/6/0 |
| `CatBoost_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0054 | -0.0052 | [-0.0322, +0.0247] | [-0.0315, +0.0206] | 0.6953 | 5/5/0 |
| `XGBoost_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0105 | -0.0114 | [-0.0351, +0.0148] | [-0.0373, +0.0162] | 0.3750 | 5/5/0 |
| `TiRex2_Univar` | Track I (Foundation) | `Infeasible` | 10 | -0.0136 | -0.0114 | [-0.0499, +0.0229] | [-0.0485, +0.0213] | 0.4316 | 5/5/0 |
| `LightGBM_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0164 | -0.0158 | [-0.0426, +0.0103] | [-0.0448, +0.0120] | 0.3223 | 5/5/0 |
| `Chronos2_Univar` | Track I (Foundation) | `Infeasible` | 10 | -0.0188 | -0.0183 | [-0.0638, +0.0225] | [-0.0577, +0.0201] | 0.2754 | 4/6/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `Infeasible` | 10 | -0.0294 | -0.0319 | [-0.0719, +0.0130] | [-0.0670, +0.0083] | 0.2754 | 5/5/0 |
| `TimesFM25_Univar` | Track I (Foundation) | `Infeasible` | 10 | -0.0338 | -0.0295 | [-0.0854, +0.0159] | [-0.0765, +0.0090] | 0.1055 | 2/8/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0437 | -0.0407 | [-0.0803, -0.0071] | [-0.0802, -0.0072] | 0.0195 | 1/9/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0519 | -0.0513 | [-0.0876, -0.0188] | [-0.0850, -0.0188] | 0.0098 | 2/8/0 |
| `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0617 | -0.0634 | [-0.1167, -0.0116] | [-0.1088, -0.0145] | 0.0371 | 2/8/0 |
| `past_only_expert_equal_history` | Built-in | `Infeasible` | 10 | -0.0861 | -0.0825 | [-0.1156, -0.0558] | [-0.1175, -0.0548] | 0.0020 | 0/10/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.1009 | -0.0959 | [-0.1380, -0.0583] | [-0.1373, -0.0646] | 0.0020 | 0/10/0 |
| `DLinear_RevIN_Exog` | Track II (R2 Scratch) | **Gate-Feasible** | 10 | -0.1269 | -0.1250 | [-0.1827, -0.0762] | [-0.1704, -0.0834] | 0.0020 | 0/10/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 10 | -0.1302 | -0.1253 | [-0.1602, -0.1000] | [-0.1632, -0.0973] | 0.0020 | 0/10/0 |
| `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.1331 | -0.1319 | [-0.1737, -0.0928] | [-0.1689, -0.0974] | 0.0020 | 0/10/0 |
| `naive` | Built-in | `Infeasible` | 10 | -0.2379 | -0.2357 | [-0.2800, -0.2014] | [-0.2743, -0.2015] | 0.0020 | 0/10/0 |

### 3.2 `microcosm.control.world_model@2`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 6 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `TabICLv2_Online` | Track III (R3 Online) | `Infeasible · >1800s` | 6 | +0.2077 | +0.2053 | [+0.1263, +0.3041] | [+0.1405, +0.2748] | 0.0312 | 6/0/0 |
| `TabPFNv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.1860 | +0.1784 | [+0.1059, +0.2902] | [+0.1195, +0.2525] | 0.0312 | 6/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.1821 | +0.1860 | [+0.0646, +0.3075] | [+0.0876, +0.2767] | 0.0312 | 6/0/0 |
| `CatBoost_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.1770 | +0.1763 | [+0.0826, +0.2700] | [+0.0963, +0.2576] | 0.0312 | 6/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1724 | +0.1476 | [+0.0879, +0.3427] | [+0.0759, +0.2688] | 0.0312 | 6/0/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.1589 | +0.1517 | [+0.1080, +0.2420] | [+0.1073, +0.2106] | 0.0312 | 6/0/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1578 | +0.1502 | [+0.0672, +0.2744] | [+0.0796, +0.2359] | 0.0312 | 6/0/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1520 | +0.1359 | [+0.0977, +0.2738] | [+0.0838, +0.2201] | 0.0312 | 6/0/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1506 | +0.1423 | [+0.0752, +0.2287] | [+0.0902, +0.2111] | 0.0312 | 6/0/0 |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1436 | +0.1415 | [+0.0604, +0.2264] | [+0.0731, +0.2141] | 0.0312 | 6/0/0 |
| `LightGBM_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1411 | +0.1388 | [+0.0590, +0.2204] | [+0.0728, +0.2094] | 0.0312 | 6/0/0 |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1408 | +0.1364 | [+0.0540, +0.2189] | [+0.0700, +0.2116] | 0.0312 | 6/0/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1407 | +0.1353 | [+0.0827, +0.2334] | [+0.0868, +0.1946] | 0.0312 | 6/0/0 |
| `XGBoost_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1407 | +0.1340 | [+0.0571, +0.2193] | [+0.0749, +0.2065] | 0.0312 | 6/0/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1378 | +0.1361 | [+0.0452, +0.2470] | [+0.0661, +0.2094] | 0.0312 | 6/0/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1359 | +0.1359 | [+0.0830, +0.1888] | [+0.0958, +0.1761] | 0.0312 | 6/0/0 |
| `EDM_SMap` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1331 | +0.1164 | [+0.0841, +0.2501] | [+0.0690, +0.1972] | 0.0312 | 6/0/0 |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1331 | +0.1204 | [+0.0746, +0.2517] | [+0.0638, +0.2023] | 0.0312 | 6/0/0 |
| `Huber_a10` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1287 | +0.1311 | [+0.0700, +0.1870] | [+0.0860, +0.1715] | 0.0312 | 6/0/0 |
| `expert_equal_history` | Built-in | **Gate-Feasible** | 6 | +0.1162 | +0.1149 | [+0.0766, +0.1526] | [+0.0829, +0.1495] | 0.0312 | 6/0/0 |
| `MiRNN_Masked` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1143 | +0.0988 | [+0.0654, +0.2613] | [+0.0342, +0.1943] | 0.0312 | 6/0/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1078 | +0.0866 | [+0.0720, +0.2362] | [+0.0409, +0.1747] | 0.0312 | 6/0/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1074 | +0.1054 | [+0.0377, +0.1691] | [+0.0507, +0.1641] | 0.0312 | 6/0/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1059 | +0.1008 | [+0.0323, +0.2131] | [+0.0433, +0.1686] | 0.0312 | 6/0/0 |
| `SVR_RBF` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1055 | +0.1069 | [+0.0634, +0.1505] | [+0.0710, +0.1401] | 0.0312 | 6/0/0 |
| `Univar_AR1` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0420 | -0.0419 | [-0.0833, -0.0060] | [-0.0764, -0.0075] | 0.0312 | 0/6/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 6 | -0.0424 | -0.0452 | [-0.1144, +0.0164] | [-0.0915, +0.0066] | 0.0938 | 1/5/0 |
| `naive` | Built-in | `Infeasible` | 6 | -0.1314 | -0.1447 | [-0.2067, -0.0369] | [-0.1918, -0.0710] | 0.0312 | 0/6/0 |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | `Infeasible` | 6 | -0.2074 | -0.2061 | [-0.3001, -0.1096] | [-0.2750, -0.1399] | 0.0312 | 0/6/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 6 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `TabICLv2_Online` | Track III (R3 Online) | `Infeasible · >1800s` | 6 | +0.0915 | +0.0828 | [+0.0490, +0.1515] | [+0.0530, +0.1299] | 0.0312 | 6/0/0 |
| `TabPFNv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.0698 | +0.0631 | [+0.0287, +0.1376] | [+0.0269, +0.1127] | 0.0312 | 6/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.0659 | +0.0629 | [-0.0126, +0.1549] | [-0.0003, +0.1322] | 0.0625 | 5/1/0 |
| `CatBoost_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.0608 | +0.0614 | [+0.0049, +0.1251] | [+0.0057, +0.1159] | 0.0312 | 6/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0562 | +0.0402 | [+0.0093, +0.1901] | [-0.0170, +0.1293] | 0.0312 | 6/0/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.0427 | +0.0422 | [-0.0075, +0.0894] | [+0.0092, +0.0762] | 0.0625 | 5/1/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0416 | +0.0364 | [-0.0100, +0.1218] | [-0.0133, +0.0964] | 0.1562 | 4/2/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0357 | +0.0268 | [-0.0123, +0.1212] | [-0.0114, +0.0829] | 0.0625 | 5/1/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0344 | +0.0374 | [-0.0021, +0.0769] | [-0.0048, +0.0736] | 0.0938 | 5/1/0 |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0274 | +0.0266 | [-0.0168, +0.0938] | [-0.0199, +0.0746] | 0.4375 | 3/3/0 |
| `LightGBM_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0249 | +0.0248 | [-0.0213, +0.0860] | [-0.0232, +0.0729] | 0.4375 | 3/3/0 |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0246 | +0.0208 | [-0.0233, +0.0863] | [-0.0216, +0.0708] | 0.4375 | 4/2/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0245 | +0.0176 | [-0.0053, +0.0808] | [-0.0074, +0.0564] | 0.0625 | 5/1/0 |
| `XGBoost_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0245 | +0.0229 | [-0.0201, +0.0867] | [-0.0207, +0.0698] | 0.4375 | 3/3/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0216 | +0.0256 | [-0.0321, +0.0944] | [-0.0241, +0.0672] | 0.4375 | 4/2/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0197 | +0.0215 | [-0.0143, +0.0367] | [-0.0012, +0.0407] | 0.0938 | 5/1/0 |
| `EDM_SMap` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0169 | +0.0071 | [-0.0352, +0.0975] | [-0.0292, +0.0629] | 0.3125 | 5/1/0 |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0169 | +0.0126 | [-0.0384, +0.0991] | [-0.0342, +0.0679] | 0.6875 | 3/3/0 |
| `Huber_a10` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0125 | +0.0132 | [-0.0072, +0.0344] | [-0.0045, +0.0296] | 0.2188 | 4/2/0 |
| `MiRNN_Masked` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0019 | -0.0077 | [-0.0614, +0.1087] | [-0.0641, +0.0602] | 0.4375 | 1/5/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | -0.0084 | -0.0152 | [-0.0606, +0.0836] | [-0.0615, +0.0448] | 0.5625 | 2/4/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0088 | -0.0119 | [-0.0395, +0.0365] | [-0.0397, +0.0221] | 0.4375 | 2/4/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0103 | -0.0105 | [-0.0990, +0.0604] | [-0.0673, +0.0468] | 0.6875 | 2/4/0 |
| `SVR_RBF` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0107 | -0.0138 | [-0.0638, +0.0317] | [-0.0501, +0.0288] | 0.6875 | 3/3/0 |
| `past_only_expert_equal_history` | Built-in | `Infeasible` | 6 | -0.1162 | -0.1149 | [-0.1526, -0.0766] | [-0.1495, -0.0829] | 0.0312 | 0/6/0 |
| `Univar_AR1` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.1582 | -0.1596 | [-0.1980, -0.0892] | [-0.1986, -0.1178] | 0.0312 | 0/6/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 6 | -0.1586 | -0.1501 | [-0.2413, -0.1216] | [-0.2058, -0.1115] | 0.0312 | 0/6/0 |
| `naive` | Built-in | `Infeasible` | 6 | -0.2476 | -0.2343 | [-0.3336, -0.1895] | [-0.3011, -0.1941] | 0.0312 | 0/6/0 |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | `Infeasible` | 6 | -0.3236 | -0.3159 | [-0.4270, -0.2622] | [-0.3827, -0.2645] | 0.0312 | 0/6/0 |

### 3.3 `ecology.control.cross_domain@2`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 12 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `expert_equal_history` | Built-in | **Gate-Feasible** | 12 | +0.0994 | +0.1001 | [+0.0766, +0.1215] | [+0.0794, +0.1194] | 0.0005 | 12/0/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 12 | -0.0451 | -0.0473 | [-0.0577, -0.0233] | [-0.0653, -0.0249] | 0.0015 | 1/11/0 |
| `naive` | Built-in | `Infeasible` | 12 | -0.1421 | -0.1488 | [-0.1631, -0.1218] | [-0.1682, -0.1160] | 0.0005 | 0/12/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 12 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `past_only_expert_equal_history` | Built-in | `Infeasible` | 12 | -0.0994 | -0.1001 | [-0.1215, -0.0766] | [-0.1194, -0.0794] | 0.0005 | 0/12/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 12 | -0.1445 | -0.1388 | [-0.1691, -0.1234] | [-0.1678, -0.1211] | 0.0005 | 0/12/0 |
| `naive` | Built-in | `Infeasible` | 12 | -0.2415 | -0.2368 | [-0.2627, -0.2195] | [-0.2648, -0.2181] | 0.0005 | 0/12/0 |

## 4. Per-Dataset Detailed Leaderboards (Control World Model Datasets)

### 4.1 `agc_cucumber_2018_v2` (4 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Horizons (1h/6h/24h) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.3642 | 0.5273 | 0.3968 | +0.2565 | 0.3383 / 0.4329 | 48% (11/23) | 61% (11/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.4395 / 0.4161 / 0.3348 | 242.6s | `32` |
| 2 | `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3397 | 0.3904 | 0.3499 | +0.2095 | 0.2933 / 0.3514 | 100% (23/23) | 100% (18/18) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.4083 / 0.3536 / 0.2877 | 200.9s *(cached base)* | `32` |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3218 | 0.4279 | 0.3430 | +0.2027 | 0.2805 / 0.3658 | 52% (12/23) | 67% (12/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3783 / 0.3580 / 0.2926 | 72.3s *(cached base)* | `64` *(legacy)* |
| 4 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3213 | 0.4285 | 0.3428 | +0.2024 | 0.2794 / 0.3662 | 52% (12/23) | 67% (12/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3776 / 0.3581 / 0.2926 | 86.8s | `32` |
| 5 | `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3288 | 0.3645 | 0.3359 | +0.1956 | 0.2914 / 0.3245 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.4028 / 0.3398 / 0.2653 | 200.7s | `32` |
| 6 | `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.3036 | 0.3454 | 0.3120 | +0.1717 | 0.2494 / 0.3165 | 100% (23/23) | 100% (18/18) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.3562 / 0.3115 / 0.2683 | 69.3s | `32` |
| 7 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2806 | 0.3580 | 0.2961 | +0.1558 | 0.2428 / 0.3096 | 70% (16/23) | 89% (16/18) | 0.01% | `Infeasible` | Tr:✓ / HO:✗ / All:✗ | 0.3439 / 0.2905 / 0.2538 | 18.0s | `32` |
| 8 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.2676 | 0.3946 | 0.2930 | +0.1526 | 0.2404 / 0.3057 | 74% (17/23) | 83% (15/18) | 0.00% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 0.3394 / 0.2878 / 0.2517 | 113.6s | `32` |
| 9 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.2546 | 0.3259 | 0.2689 | +0.1286 | 0.2085 / 0.2973 | 52% (12/23) | 67% (12/18) | 0.23% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3061 / 0.2802 / 0.2204 | 360.3s | `64` *(legacy)* |
| 10 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2525 | 0.2484 | 0.2517 | +0.1114 | 0.2007 / 0.2604 | 61% (14/23) | 78% (14/18) | 0.12% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3075 / 0.2406 / 0.2069 | 0.29s | `32` |
| 11 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2365 ± 0.0002 | 0.3060 ± 0.0015 | 0.2504 ± 0.0003 | +0.1101 | 0.2063 / 0.2472 | 62% (14/23) | 80% (14/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2961 / 0.2433 / 0.2119 | 53.0s | `32` |
| 12 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2399 ± 0.0006 | 0.2785 ± 0.0017 | 0.2476 ± 0.0006 | +0.1073 | 0.2065 / 0.2407 | 52% (12/23) | 67% (12/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2906 / 0.2368 / 0.2154 | 105.8s | `64` *(legacy)* |
| 13 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2303 ± 0.0016 | 0.2797 ± 0.0014 | 0.2402 ± 0.0015 | +0.0998 | 0.1885 / 0.2518 | 67% (15/23) | 85% (15/18) | 0.00% | `Infeasible` | Tr:✓ / HO:✗ / All:✗ | 0.2987 / 0.2142 / 0.2076 | 24.3s | `32` |
| 14 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2139 ± 0.0025 | 0.3103 ± 0.0007 | 0.2332 ± 0.0019 | +0.0929 | 0.1843 / 0.2455 | 46% (11/23) | 59% (11/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3007 / 0.2174 / 0.1815 | 52.0s | `64` *(legacy)* |
| 15 | `expert_equal_history` | Built-in | `R2_static` | 0.2147 | 0.2557 | 0.2229 | +0.0826 | 0.1853 / 0.2295 | 100% (23/23) | 100% (18/18) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2732 / 0.2139 / 0.1815 | 0.36s | `32` |
| 16 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2070 ± 0.0013 | 0.2629 ± 0.0047 | 0.2182 ± 0.0018 | +0.0779 | 0.1777 / 0.2152 | 45% (10/23) | 56% (10/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2752 / 0.1971 / 0.1823 | 8.91s | `64` *(legacy)* |
| 17 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2045 ± 0.0024 | 0.2632 ± 0.0013 | 0.2163 ± 0.0019 | +0.0759 | 0.1788 / 0.2092 | 33% (8/23) | 41% (7/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2686 / 0.1980 / 0.1822 | 5.00s | `64` *(legacy)* |
| 18 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2100 ± 0.0004 | 0.2413 ± 0.0008 | 0.2162 ± 0.0004 | +0.0759 | 0.1915 / 0.2067 | 48% (11/23) | 61% (11/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2647 / 0.2008 / 0.1832 | 4.65s | `64` *(legacy)* |
| 19 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2005 ± 0.0001 | 0.2579 ± 0.0048 | 0.2120 ± 0.0010 | +0.0717 | 0.1768 / 0.2047 | 30% (7/23) | 35% (6/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2637 / 0.1931 / 0.1791 | 2.85s | `64` *(legacy)* |
| 20 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2066 | 0.2010 | 0.2055 | +0.0652 | 0.1629 / 0.1965 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3150 / 0.1718 / 0.1298 | 7.03s | `64` *(legacy)* |
| 21 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.1989 | 0.1959 | 0.1983 | +0.0580 | 0.1595 / 0.1940 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2933 / 0.1689 / 0.1327 | 31.6s | `64` *(legacy)* |
| 22 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.1832 | 0.1915 | 0.1849 | +0.0445 | 0.1436 / 0.1807 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2875 / 0.1541 / 0.1130 | 8.48s | `64` *(legacy)* |
| 23 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1767 | 0.1827 | 0.1779 | +0.0376 | 0.1406 / 0.1629 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2590 / 0.1407 / 0.1341 | 0.27s | `64` *(legacy)* |
| 24 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1688 | 0.1827 | 0.1716 | +0.0313 | 0.1359 / 0.1594 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2489 / 0.1386 / 0.1273 | 0.11s | `64` *(legacy)* |
| 25 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1669 | 0.1669 | 0.1669 | +0.0265 | 0.1333 / 0.1617 | 22% (5/23) | 0% (0/18) | 0.02% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2458 / 0.1352 / 0.1196 | 0.19s | `32` |
| 26 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.1648 | 0.1593 | 0.1637 | +0.0234 | 0.1251 / 0.1542 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2704 / 0.1229 / 0.0978 | 13.8s | `64` *(legacy)* |
| 27 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1393 | 0.1446 | 0.1403 | +0.0000 | 0.1020 / 0.1358 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2177 / 0.1099 / 0.0933 | 0.28s | `32` |
| 28 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1346 | 0.1215 | 0.1320 | -0.0083 | 0.0755 / 0.1271 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2350 / 0.0965 / 0.0646 | 25.9s | `64` *(legacy)* |
| 29 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1241 | 0.1396 | 0.1272 | -0.0131 | 0.0786 / 0.1475 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2049 / 0.0907 / 0.0859 | 0.25s | `64` *(legacy)* |
| 30 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1063 | 0.0960 | 0.1043 | -0.0361 | 0.0814 / 0.1176 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.1437 / 0.0843 / 0.0847 | 0.29s | `64` *(legacy)* |
| 31 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.0927 ± 0.0001 | 0.1031 ± 0.0042 | 0.0948 ± 0.0009 | -0.0455 | 0.0236 / 0.1382 | 96% (22/23) | 100% (18/18) | 0.01% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2070 / 0.0650 / 0.0124 | 17.5s | `32` |
| 32 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.0863 ± 0.0059 | 0.0932 ± 0.0058 | 0.0876 ± 0.0049 | -0.0527 | 0.0441 / 0.1017 | 59% (14/23) | 50% (9/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.1814 / 0.0459 / 0.0357 | 24.0s | `64` *(legacy)* |
| 33 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1403 | 0.0000 / 0.0000 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0000 / 0.0000 / 0.0000 | 14.4s | `64` *(legacy)* |

#### Per-Episode Scores (`*` = holdout)

| Method | AiCU | DeepGreens | Croperators | iGrow | Sonoma* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_FutureCov` | 0.3683 | 0.4557 | 0.3785 | 0.2542 | 0.5273 |
| `Chronos3_Small_ActionMasked` | 0.3531 | 0.3792 | 0.3680 | 0.2586 | 0.3904 |
| `Online_Chronos2_Future_BiasCal` | 0.3209 | 0.4036 | 0.3385 | 0.2242 | 0.4279 |
| `Chronos2_FutureCov` | 0.3203 | 0.4030 | 0.3378 | 0.2241 | 0.4285 |
| `Chronos3_Small_WeatherOnly` | 0.3493 | 0.3581 | 0.3542 | 0.2536 | 0.3645 |
| `Chronos2_ActionMasked` | 0.3070 | 0.3535 | 0.3366 | 0.2175 | 0.3454 |
| `Online_Control_Ridge` | 0.2703 | 0.3360 | 0.2905 | 0.2256 | 0.3580 |
| `TiRex2_Multivar` | 0.2764 | 0.3258 | 0.2664 | 0.2016 | 0.3946 |
| `TimesFM25_XReg_Future` | 0.2672 | 0.3041 | 0.2705 | 0.1768 | 0.3259 |
| `Control_Ridge` | 0.2670 | 0.2492 | 0.2812 | 0.2126 | 0.2484 |
| `Online_CatBoost` | 0.2393 | 0.2660 | 0.2460 | 0.1948 | 0.3060 |
| `Online_ExtraTrees_Refit` | 0.2458 | 0.2709 | 0.2514 | 0.1916 | 0.2785 |
| `TabM_Control` | 0.2439 | 0.2454 | 0.2399 | 0.1919 | 0.2797 |
| `TabICLv2_Control` | 0.2556 | 0.1692 | 0.2427 | 0.1882 | 0.3103 |
| `expert_equal_history` | 0.2280 | 0.2299 | 0.2536 | 0.1471 | 0.2557 |
| `CatBoost_Control` | 0.2375 | 0.1675 | 0.2337 | 0.1893 | 0.2629 |
| `XGBoost_Control` | 0.2429 | 0.1523 | 0.2327 | 0.1902 | 0.2632 |
| `ExtraTrees_Control` | 0.2448 | 0.1589 | 0.2496 | 0.1866 | 0.2413 |
| `LightGBM_Control` | 0.2356 | 0.1451 | 0.2309 | 0.1904 | 0.2579 |
| `Chronos3_Small_Univar` | 0.1868 | 0.2655 | 0.1981 | 0.1762 | 0.2010 |
| `TiRex2_Univar` | 0.1962 | 0.2495 | 0.1856 | 0.1643 | 0.1959 |
| `Chronos2_Univar` | 0.1647 | 0.2464 | 0.1758 | 0.1459 | 0.1915 |
| `Online_EW4d_AdaptiveAR` | 0.1616 | 0.2325 | 0.1605 | 0.1523 | 0.1827 |
| `EWMA_Diurnal_StaticAR` | 0.1539 | 0.2228 | 0.1572 | 0.1414 | 0.1827 |
| `Anomaly-Ridge` | 0.1609 | 0.1933 | 0.1647 | 0.1486 | 0.1669 |
| `TimesFM25_Univar` | 0.1536 | 0.2293 | 0.1461 | 0.1304 | 0.1593 |
| `past_only_expert_equal_history` | 0.1403 | 0.1732 | 0.1453 | 0.0983 | 0.1446 |
| `StatsForecast_MSTL_ARIMA` | 0.1103 | 0.2151 | 0.1022 | 0.1109 | 0.1215 |
| `DLinear_Proxy` | 0.0962 | 0.1733 | 0.1184 | 0.1084 | 0.1396 |
| `recipe_seed_eq` | 0.1018 | 0.1229 | 0.1248 | 0.0758 | 0.0960 |
| `DLinear_RevIN_Exog` | 0.0264 | 0.1863 | 0.0720 | 0.0862 | 0.1031 |
| `TimeXer_RevIN_Future` | 0.0513 | 0.1428 | 0.0790 | 0.0719 | 0.0932 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.2 `agc_tomato_2019_v2` (4 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Horizons (1h/6h/24h) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4716 | 0.3878 | 0.4549 | +0.2916 | 0.4342 / 0.4610 | 54% (13/24) | 63% (12/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.5393 / 0.4557 / 0.3696 | 397.9s | `32` |
| 2 | `Chronos3_Small_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.4399 | 0.3547 | 0.4229 | +0.2597 | 0.4041 / 0.4124 | 100% (24/24) | 100% (19/19) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.5252 / 0.4219 / 0.3216 | 351.0s *(cached base)* | `32` |
| 3 | `Chronos3_Small_WeatherOnly` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.4301 | 0.3416 | 0.4124 | +0.2492 | 0.3989 / 0.3760 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.5243 / 0.4063 / 0.3065 | 350.7s | `32` |
| 4 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.4189 | 0.3545 | 0.4061 | +0.2428 | 0.3880 / 0.3915 | 54% (13/24) | 53% (10/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.4853 / 0.4070 / 0.3259 | 135.9s | `32` |
| 5 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.4185 | 0.3546 | 0.4058 | +0.2425 | 0.3877 / 0.3917 | 58% (14/24) | 58% (11/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.4843 / 0.4070 / 0.3259 | 120.6s *(cached base)* | `64` *(legacy)* |
| 6 | `Chronos2_ActionMasked` | Track I (Foundation Model — Causal Action-Masked) | `R2_static` | 0.4020 | 0.3285 | 0.3873 | +0.2241 | 0.3677 / 0.3763 | 100% (24/24) | 100% (19/19) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.4791 / 0.3847 / 0.2980 | 114.1s | `32` |
| 7 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3799 | 0.2460 | 0.3531 | +0.1899 | 0.3420 / 0.3628 | 62% (15/24) | 79% (15/19) | 0.04% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.4406 / 0.3657 / 0.2532 | 516.7s | `64` *(legacy)* |
| 8 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3584 | 0.3309 | 0.3529 | +0.1897 | 0.3319 / 0.3740 | 75% (18/24) | 84% (16/19) | 0.05% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.4453 / 0.3294 / 0.2840 | 27.8s | `32` |
| 9 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3360 | 0.3350 | 0.3358 | +0.1726 | 0.3173 / 0.3430 | 71% (17/24) | 84% (16/19) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.4301 / 0.3037 / 0.2736 | 131.6s | `32` |
| 10 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3372 ± 0.0006 | 0.3038 ± 0.0017 | 0.3305 ± 0.0002 | +0.1673 | 0.3106 / 0.3411 | 75% (18/24) | 68% (13/19) | 0.00% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 0.4142 / 0.3109 / 0.2665 | 136.2s | `64` *(legacy)* |
| 11 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3296 ± 0.0005 | 0.3019 ± 0.0012 | 0.3240 ± 0.0004 | +0.1608 | 0.3043 / 0.3305 | 82% (20/24) | 81% (15/19) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.4225 / 0.3064 / 0.2432 | 87.1s | `32` |
| 12 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2717 ± 0.0001 | 0.2694 ± 0.0011 | 0.2712 ± 0.0002 | +0.1080 | 0.2520 / 0.2584 | 83% (20/24) | 91% (17/19) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.3837 / 0.2163 / 0.2137 | 34.7s | `32` |
| 13 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2764 | 0.2407 | 0.2693 | +0.1061 | 0.2653 / 0.2216 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.4191 / 0.2143 / 0.1744 | 8.98s | `64` *(legacy)* |
| 14 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2536 | 0.2835 | 0.2596 | +0.0964 | 0.2358 / 0.2696 | 79% (19/24) | 89% (17/19) | 0.09% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.3911 / 0.2089 / 0.1788 | 0.35s | `32` |
| 15 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2597 | 0.2280 | 0.2534 | +0.0902 | 0.2491 / 0.2093 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3935 / 0.2039 / 0.1628 | 5.19s | `64` *(legacy)* |
| 16 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2572 ± 0.0008 | 0.2364 ± 0.0010 | 0.2530 ± 0.0008 | +0.0898 | 0.2368 / 0.2292 | 83% (20/24) | 79% (15/19) | 0.02% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.3721 / 0.1944 / 0.1927 | 5.58s | `64` *(legacy)* |
| 17 | `expert_equal_history` | Built-in | `R2_static` | 0.2546 | 0.2464 | 0.2529 | +0.0897 | 0.2368 / 0.2308 | 100% (24/24) | 100% (19/19) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.3558 / 0.2044 / 0.1986 | 0.44s | `32` |
| 18 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2502 ± 0.0011 | 0.2554 ± 0.0022 | 0.2513 ± 0.0006 | +0.0881 | 0.2337 / 0.2147 | 71% (17/24) | 81% (15/19) | 0.01% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 0.3619 / 0.1929 / 0.1990 | 95.3s | `64` *(legacy)* |
| 19 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2566 | 0.2251 | 0.2503 | +0.0871 | 0.2456 / 0.2004 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3943 / 0.1875 / 0.1691 | 4.06s | `64` *(legacy)* |
| 20 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2510 ± 0.0031 | 0.2297 ± 0.0041 | 0.2467 ± 0.0033 | +0.0835 | 0.2295 / 0.2229 | 78% (19/24) | 79% (15/19) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.3685 / 0.1862 / 0.1854 | 10.4s | `64` *(legacy)* |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2523 | 0.2135 | 0.2445 | +0.0813 | 0.2382 / 0.1963 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3827 / 0.1864 / 0.1644 | 18.3s | `64` *(legacy)* |
| 22 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2479 | 0.2040 | 0.2391 | +0.0759 | 0.2312 / 0.2021 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3700 / 0.1808 / 0.1666 | 0.35s | `64` *(legacy)* |
| 23 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2405 ± 0.0011 | 0.2306 ± 0.0023 | 0.2385 ± 0.0007 | +0.0753 | 0.2227 / 0.2200 | 75% (18/24) | 70% (13/19) | 0.00% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 0.3640 / 0.1728 / 0.1787 | 5.57s | `64` *(legacy)* |
| 24 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2311 ± 0.0015 | 0.2305 ± 0.0003 | 0.2310 ± 0.0012 | +0.0678 | 0.2148 / 0.2127 | 69% (17/24) | 61% (12/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.3539 / 0.1697 / 0.1693 | 2.92s | `64` *(legacy)* |
| 25 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.2298 | 0.1830 | 0.2204 | +0.0572 | 0.2074 / 0.1880 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3619 / 0.1632 / 0.1362 | 32.3s | `64` *(legacy)* |
| 26 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2255 | 0.1822 | 0.2168 | +0.0536 | 0.2121 / 0.1826 | 21% (5/24) | 0% (0/19) | 0.04% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3657 / 0.1561 / 0.1285 | 0.13s | `64` *(legacy)* |
| 27 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2056 | 0.2034 | 0.2051 | +0.0419 | 0.1987 / 0.1709 | 21% (5/24) | 0% (0/19) | 0.06% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3543 / 0.1312 / 0.1299 | 0.23s | `32` |
| 28 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1660 | 0.1519 | 0.1632 | +0.0000 | 0.1621 / 0.1071 | 21% (5/24) | 0% (0/19) | 0.02% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2995 / 0.0899 / 0.1002 | 0.37s | `32` |
| 29 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1447 | 0.1549 | 0.1468 | -0.0164 | 0.1429 / 0.1127 | 21% (5/24) | 0% (0/19) | 0.04% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.3048 / 0.0549 / 0.0806 | 0.24s | `64` *(legacy)* |
| 30 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1215 ± 0.0005 | 0.1499 ± 0.0041 | 0.1272 ± 0.0005 | -0.0360 | 0.1088 / 0.1204 | 88% (21/24) | 89% (17/19) | 0.01% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.3011 / 0.0410 / 0.0395 | 24.9s | `32` |
| 31 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1183 ± 0.0040 | 0.1359 ± 0.0030 | 0.1218 ± 0.0037 | -0.0414 | 0.1107 / 0.1121 | 44% (11/24) | 35% (7/19) | 0.03% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.2847 / 0.0369 / 0.0439 | 36.6s | `64` *(legacy)* |
| 32 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1124 | 0.1058 | 0.1111 | -0.0521 | 0.1115 / 0.0932 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2059 / 0.0547 / 0.0726 | 0.37s | `64` *(legacy)* |
| 33 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1632 | 0.0000 / 0.0000 | 18% (4/22) | 0% (0/18) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0000 / 0.0000 / 0.0000 | 24.7s | `64` *(legacy)* |

#### Per-Episode Scores (`*` = holdout)

| Method | AICU | Digilog | IUACAAS | TheAutomators | Automatoes* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_FutureCov` | 0.3898 | 0.4850 | 0.4377 | 0.5741 | 0.3878 |
| `Chronos3_Small_ActionMasked` | 0.3787 | 0.4790 | 0.4307 | 0.4714 | 0.3547 |
| `Chronos3_Small_WeatherOnly` | 0.3744 | 0.4732 | 0.4302 | 0.4425 | 0.3416 |
| `Chronos2_FutureCov` | 0.3417 | 0.4409 | 0.3909 | 0.5023 | 0.3545 |
| `Online_Chronos2_Future_BiasCal` | 0.3415 | 0.4403 | 0.3907 | 0.5017 | 0.3546 |
| `Chronos2_ActionMasked` | 0.3396 | 0.4346 | 0.3932 | 0.4406 | 0.3285 |
| `TimesFM25_XReg_Future` | 0.3178 | 0.3943 | 0.3324 | 0.4752 | 0.2460 |
| `Online_Control_Ridge` | 0.2762 | 0.3727 | 0.3292 | 0.4556 | 0.3309 |
| `TiRex2_Multivar` | 0.3310 | 0.3088 | 0.2915 | 0.4126 | 0.3350 |
| `Online_ExtraTrees_Refit` | 0.2862 | 0.3472 | 0.3229 | 0.3927 | 0.3038 |
| `Online_CatBoost` | 0.2730 | 0.3341 | 0.3168 | 0.3944 | 0.3019 |
| `TabM_Control` | 0.2346 | 0.2218 | 0.2612 | 0.3693 | 0.2694 |
| `Chronos3_Small_Univar` | 0.2750 | 0.2748 | 0.2849 | 0.2710 | 0.2407 |
| `Control_Ridge` | 0.2206 | 0.2119 | 0.1863 | 0.3956 | 0.2835 |
| `Chronos2_Univar` | 0.2543 | 0.2510 | 0.2781 | 0.2556 | 0.2280 |
| `ExtraTrees_Control` | 0.2331 | 0.2134 | 0.2582 | 0.3241 | 0.2364 |
| `expert_equal_history` | 0.2085 | 0.2434 | 0.2148 | 0.3515 | 0.2464 |
| `TabICLv2_Control` | 0.1975 | 0.1790 | 0.2371 | 0.3873 | 0.2554 |
| `TiRex2_Univar` | 0.2611 | 0.2441 | 0.2599 | 0.2613 | 0.2251 |
| `CatBoost_Control` | 0.2512 | 0.2070 | 0.2388 | 0.3069 | 0.2297 |
| `TimesFM25_Univar` | 0.2571 | 0.2355 | 0.2678 | 0.2487 | 0.2135 |
| `Online_EW4d_AdaptiveAR` | 0.2343 | 0.2437 | 0.2637 | 0.2500 | 0.2040 |
| `XGBoost_Control` | 0.2293 | 0.1999 | 0.2292 | 0.3035 | 0.2306 |
| `LightGBM_Control` | 0.2187 | 0.1808 | 0.2266 | 0.2982 | 0.2305 |
| `StatsForecast_MSTL_ARIMA` | 0.2248 | 0.2039 | 0.2547 | 0.2357 | 0.1830 |
| `EWMA_Diurnal_StaticAR` | 0.2001 | 0.2302 | 0.2496 | 0.2219 | 0.1822 |
| `Anomaly-Ridge` | 0.1664 | 0.1922 | 0.2444 | 0.2193 | 0.2034 |
| `past_only_expert_equal_history` | 0.1536 | 0.1530 | 0.1883 | 0.1691 | 0.1519 |
| `DLinear_Proxy` | 0.1485 | 0.0991 | 0.1711 | 0.1602 | 0.1549 |
| `DLinear_RevIN_Exog` | 0.1170 | 0.0595 | 0.1473 | 0.1623 | 0.1499 |
| `TimeXer_RevIN_Future` | 0.0818 | 0.0728 | 0.1630 | 0.1556 | 0.1359 |
| `recipe_seed_eq` | 0.1038 | 0.0999 | 0.1304 | 0.1155 | 0.1058 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.3 `microcosm_algae_b1_2026_v2_disjoint` (2 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Horizons (1d/2d/3d) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|---|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2906 ± 0.0002 | 0.4047 ± 0.0006 | 0.3286 ± 0.0001 | +0.1600 | 0.2301 / 0.5437 | 71% (34/48) | 58% (19/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.3055 / 0.3561 / 0.3242 | 1241.0s | `64` *(legacy)* |
| 2 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2804 ± 0.0040 | 0.3704 ± 0.0019 | 0.3104 ± 0.0030 | +0.1418 | 0.2077 / 0.5240 | 76% (36/48) | 65% (21/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.2746 / 0.3416 / 0.3148 | 7.95s | `32` |
| 3 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2686 ± 0.0001 | 0.3863 ± 0.0010 | 0.3078 ± 0.0004 | +0.1393 | 0.2064 / 0.5160 | 74% (35/48) | 62% (20/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.2881 / 0.3354 / 0.3000 | 9.22s | `32` |
| 4 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2480 | 0.3594 | 0.2851 | +0.1165 | 0.1752 / 0.5014 | 75% (36/48) | 64% (21/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.2582 / 0.3140 / 0.2832 | 2.06s | `64` *(legacy)* |
| 5 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.2515 ± 0.0008 | 0.3429 ± 0.0016 | 0.2820 ± 0.0008 | +0.1134 | 0.1806 / 0.4755 | 51% (25/48) | 29% (10/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2639 / 0.3057 / 0.2763 | 2.47s | `32` |
| 6 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2459 | 0.3512 | 0.2810 | +0.1124 | 0.1699 / 0.5053 | 83% (40/48) | 76% (25/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2542 / 0.3010 / 0.2877 | 11.0s | `64` *(legacy)* |
| 7 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2520 ± 0.0038 | 0.3385 ± 0.0049 | 0.2808 ± 0.0036 | +0.1123 | 0.1758 / 0.4950 | 81% (39/48) | 73% (24/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2459 / 0.3188 / 0.2778 | 20.8s | `32` |
| 8 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2402 ± 0.0011 | 0.3588 ± 0.0006 | 0.2797 ± 0.0009 | +0.1111 | 0.1763 / 0.4914 | 62% (30/48) | 44% (15/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2500 / 0.3208 / 0.2683 | 24.5s | `32` |
| 9 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2496 ± 0.0042 | 0.3354 ± 0.0032 | 0.2782 ± 0.0018 | +0.1096 | 0.1821 / 0.4758 | 94% (45/48) | 91% (30/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2524 / 0.3109 / 0.2712 | 30.1s | `32` |
| 10 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2533 | 0.3213 | 0.2759 | +0.1074 | 0.1755 / 0.4741 | 94% (45/48) | 91% (30/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2429 / 0.3122 / 0.2727 | 0.51s | `32` |
| 11 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2409 | 0.3407 | 0.2742 | +0.1056 | 0.1613 / 0.5076 | 88% (42/48) | 82% (27/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2449 / 0.2958 / 0.2819 | 4.47s | `64` *(legacy)* |
| 12 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2443 ± 0.0067 | 0.3255 ± 0.0068 | 0.2713 ± 0.0037 | +0.1028 | 0.1656 / 0.4780 | 78% (37/48) | 68% (22/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.2492 / 0.3000 / 0.2648 | 42.9s | `32` |
| 13 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2354 | 0.3432 | 0.2713 | +0.1027 | 0.1478 / 0.5200 | 60% (29/48) | 42% (14/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2320 / 0.3033 / 0.2786 | 0.70s | `64` *(legacy)* |
| 14 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2344 | 0.3383 | 0.2691 | +0.1005 | 0.1569 / 0.4953 | 88% (42/48) | 82% (27/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2418 / 0.2877 / 0.2777 | 0.77s | `32` |
| 15 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2352 ± 0.0008 | 0.3211 ± 0.0013 | 0.2638 ± 0.0003 | +0.0952 | 0.1628 / 0.4619 | 90% (43/48) | 85% (28/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2371 / 0.2986 / 0.2557 | 2.07s | `32` |
| 16 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.2302 ± 0.0010 | 0.3264 ± 0.0030 | 0.2623 ± 0.0005 | +0.0937 | 0.1666 / 0.4522 | 73% (35/48) | 61% (20/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2453 / 0.2968 / 0.2448 | 7.92s | `64` *(legacy)* |
| 17 | `expert_equal_history` | Built-in | `R2_static` | 0.2264 | 0.3336 | 0.2621 | +0.0936 | 0.1537 / 0.4767 | 100% (48/48) | 100% (33/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2171 / 0.2918 / 0.2776 | 0.32s | `32` |
| 18 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2396 ± 0.0000 | 0.3052 ± 0.0017 | 0.2615 ± 0.0006 | +0.0929 | 0.1386 / 0.5184 | 73% (35/48) | 61% (20/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2322 / 0.2936 / 0.2587 | 3.50s | `64` *(legacy)* |
| 19 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2360 ± 0.0011 | 0.3123 ± 0.0008 | 0.2614 ± 0.0009 | +0.0929 | 0.1618 / 0.4586 | 96% (46/48) | 94% (31/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2340 / 0.2986 / 0.2517 | 2.37s | `64` *(legacy)* |
| 20 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2391 ± 0.0016 | 0.2952 ± 0.0070 | 0.2578 ± 0.0032 | +0.0892 | 0.1405 / 0.4836 | 85% (41/48) | 79% (26/33) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2243 / 0.2946 / 0.2544 | 53.3s | `64` *(legacy)* |
| 21 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2230 ± 0.0002 | 0.3204 ± 0.0003 | 0.2554 ± 0.0003 | +0.0869 | 0.1544 / 0.4610 | 59% (28/48) | 40% (13/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2424 / 0.3016 / 0.2223 | 2.54s | `32` |
| 22 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.2244 ± 0.0019 | 0.3142 ± 0.0022 | 0.2544 ± 0.0017 | +0.0858 | 0.1550 / 0.4534 | 76% (36/48) | 65% (21/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2317 / 0.2919 / 0.2395 | 8.60s | `64` *(legacy)* |
| 23 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2248 | 0.3067 | 0.2521 | +0.0835 | 0.1286 / 0.5016 | 77% (37/48) | 67% (22/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.2283 / 0.2810 / 0.2471 | 2.08s | `64` *(legacy)* |
| 24 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2187 ± 0.0049 | 0.2722 ± 0.0061 | 0.2365 ± 0.0022 | +0.0679 | 0.1274 / 0.4544 | 76% (36/48) | 65% (21/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.1964 / 0.2688 / 0.2444 | 15.8s | `64` *(legacy)* |
| 25 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.1993 | 0.2953 | 0.2313 | +0.0627 | 0.1006 / 0.4891 | 40% (19/48) | 12% (4/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2253 / 0.2559 / 0.2127 | 50.5s | `64` *(legacy)* |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1495 | 0.2067 | 0.1686 | +0.0000 | 0.0994 / 0.2766 | 69% (33/48) | 55% (18/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.1021 / 0.2033 / 0.2003 | 0.23s | `32` |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1015 | 0.1356 | 0.1129 | -0.0557 | 0.0538 / 0.2162 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0880 / 0.1273 / 0.1234 | 0.17s | `64` *(legacy)* |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0945 | 0.0923 | 0.0938 | -0.0748 | 0.0555 / 0.1617 | 69% (33/48) | 55% (18/33) | 100.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0559 / 0.1063 / 0.1191 | 0.17s | `64` *(legacy)* |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1686 | 0.0000 / 0.0000 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0000 / 0.0000 / 0.0000 | 0.20s | `64` *(legacy)* |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0804 | -0.0934 | -0.0847 | -0.2533 | -0.0237 / -0.1405 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | -0.0839 / -0.0922 / -0.0780 | 12.3s | `64` *(legacy)* |

#### Per-Episode Scores (`*` = holdout)

| Method | B1_POOLED | B1_OOD_A | B1_OOD_B* |
|---|---:|---:|---:|
| `TabICLv2_Online` | 0.3005 | 0.2806 | 0.4047 |
| `TabPFNv2_Pooled` | 0.3004 | 0.2603 | 0.3704 |
| `TabICLv2_Pooled` | 0.2749 | 0.2623 | 0.3863 |
| `MAR1_Gompertz_Pulse` | 0.2276 | 0.2683 | 0.3594 |
| `Pooled_ET_Residual` | 0.2607 | 0.2423 | 0.3429 |
| `MDR_SMap_EN` | 0.2546 | 0.2371 | 0.3512 |
| `CatBoost_Online` | 0.2671 | 0.2369 | 0.3385 |
| `ExtraTrees_Online` | 0.2613 | 0.2190 | 0.3588 |
| `TabM_Pooled` | 0.2696 | 0.2295 | 0.3354 |
| `Pooled_Ridge` | 0.2545 | 0.2520 | 0.3213 |
| `EDM_SMap` | 0.2434 | 0.2385 | 0.3407 |
| `RealMLP_Pooled` | 0.2670 | 0.2216 | 0.3255 |
| `SVR_RBF` | 0.2530 | 0.2178 | 0.3432 |
| `Huber_a10` | 0.2445 | 0.2243 | 0.3383 |
| `XGBoost_Pooled` | 0.2589 | 0.2115 | 0.3211 |
| `CatBoost_Pooled_RMSE` | 0.2457 | 0.2148 | 0.3264 |
| `expert_equal_history` | 0.2213 | 0.2316 | 0.3336 |
| `GPR_Matern_White` | 0.2477 | 0.2315 | 0.3052 |
| `LightGBM_Pooled` | 0.2587 | 0.2134 | 0.3123 |
| `NSM_UDE_Pulse` | 0.2491 | 0.2290 | 0.2952 |
| `Pooled_ET_Direct` | 0.2465 | 0.1995 | 0.3204 |
| `CatBoost_Pooled_Huber` | 0.2405 | 0.2083 | 0.3142 |
| `gLV_Abundance_Pulse` | 0.2178 | 0.2318 | 0.3067 |
| `MiRNN_Masked` | 0.2146 | 0.2228 | 0.2722 |
| `PySINDy_Discrete_Pulse` | 0.2065 | 0.1921 | 0.2953 |
| `past_only_expert_equal_history` | 0.1447 | 0.1544 | 0.2067 |
| `Univar_AR1` | 0.1320 | 0.0711 | 0.1356 |
| `recipe_seed_eq` | 0.0791 | 0.1099 | 0.0923 |
| `naive` | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.0743 | -0.0864 | -0.0934 |

### 4.4 `microcosm_algae_b2_2026_v2_disjoint` (2 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Split Gates (Tr/HO/All) | Horizons (1d/2d/3d) | Max 1-Seed Wall | Probe N |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|---|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3683 ± 0.0008 | 0.3118 ± 0.0009 | 0.3495 ± 0.0002 | +0.2553 | 0.2909 / 0.4980 | 76% (32/42) | 67% (20/30) | 0.00% | `Infeasible · >1800s` | Tr:✓ / HO:✗ / All:✗ | 0.2902 / 0.3467 / 0.4115 | **1888.1s (>1800s)** | `64` *(legacy)* |
| 2 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3743 ± 0.0018 | 0.2934 ± 0.0008 | 0.3473 ± 0.0011 | +0.2531 | 0.2826 / 0.4963 | 62% (26/42) | 47% (14/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2995 / 0.3518 / 0.3906 | 14.2s | `32` |
| 3 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3555 ± 0.0022 | 0.2965 ± 0.0015 | 0.3359 ± 0.0014 | +0.2417 | 0.2859 / 0.4747 | 75% (32/42) | 66% (20/30) | 0.00% | `Infeasible` | Tr:✓ / HO:✗ / All:✗ | 0.2840 / 0.3392 / 0.3844 | 12.0s | `32` |
| 4 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.3649 ± 0.0013 | 0.2468 ± 0.0015 | 0.3255 ± 0.0007 | +0.2313 | 0.2626 / 0.4582 | 53% (22/42) | 34% (10/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2587 / 0.3431 / 0.3748 | 2.58s | `32` |
| 5 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3479 ± 0.0090 | 0.2775 ± 0.0025 | 0.3244 ± 0.0054 | +0.2302 | 0.2632 / 0.4809 | 71% (30/42) | 59% (18/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2769 / 0.3221 / 0.3743 | 10.3s | `32` |
| 6 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3357 ± 0.0048 | 0.2494 ± 0.0017 | 0.3069 ± 0.0035 | +0.2127 | 0.2352 / 0.4692 | 74% (31/42) | 63% (19/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2668 / 0.3132 / 0.3408 | 61.2s | `32` |
| 7 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.3096 | 0.2529 | 0.2907 | +0.1966 | 0.2230 / 0.4543 | 93% (39/42) | 90% (27/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2530 / 0.3104 / 0.3087 | 0.62s | `32` |
| 8 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.3098 ± 0.0001 | 0.2505 ± 0.0012 | 0.2901 ± 0.0003 | +0.1959 | 0.2399 / 0.4224 | 79% (33/42) | 70% (21/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✗ / All:✓ | 0.2474 / 0.2964 / 0.3264 | 10.7s | `64` *(legacy)* |
| 9 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.3162 ± 0.0008 | 0.2304 ± 0.0032 | 0.2876 ± 0.0015 | +0.1934 | 0.2218 / 0.4323 | 70% (29/42) | 58% (17/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2464 / 0.2911 / 0.3253 | 10.9s | `64` *(legacy)* |
| 10 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3108 ± 0.0019 | 0.2359 ± 0.0061 | 0.2858 ± 0.0027 | +0.1916 | 0.2179 / 0.4485 | 84% (35/42) | 78% (23/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2471 / 0.3000 / 0.3104 | 55.8s | `32` |
| 11 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3112 ± 0.0016 | 0.2280 ± 0.0018 | 0.2834 ± 0.0014 | +0.1893 | 0.2188 / 0.4271 | 83% (35/42) | 77% (23/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2389 / 0.2904 / 0.3210 | 3.94s | `64` *(legacy)* |
| 12 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2945 ± 0.0068 | 0.2595 ± 0.0036 | 0.2828 ± 0.0057 | +0.1886 | 0.2087 / 0.4453 | 61% (26/42) | 46% (14/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2691 / 0.2829 / 0.2964 | 2.56s | `32` |
| 13 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3068 ± 0.0020 | 0.2275 ± 0.0020 | 0.2804 ± 0.0013 | +0.1862 | 0.2167 / 0.4236 | 74% (31/42) | 63% (19/30) | 0.00% | `Infeasible` | Tr:✓ / HO:✗ / All:✗ | 0.2280 / 0.2865 / 0.3266 | 2.68s | `32` |
| 14 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2977 ± 0.0010 | 0.2229 ± 0.0017 | 0.2728 ± 0.0012 | +0.1786 | 0.1949 / 0.4608 | 79% (33/42) | 70% (21/30) | 0.00% | **Gate-Feasible** | Tr:✗ / HO:✓ / All:✓ | 0.2025 / 0.2747 / 0.3411 | 11.8s | `32` |
| 15 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3006 ± 0.0205 | 0.2121 ± 0.0307 | 0.2711 ± 0.0075 | +0.1769 | 0.1866 / 0.4377 | 90% (38/42) | 87% (26/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2271 / 0.2929 / 0.2933 | 69.3s | `64` *(legacy)* |
| 16 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2822 | 0.2252 | 0.2632 | +0.1690 | 0.1866 / 0.4403 | 86% (36/42) | 80% (24/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2329 / 0.2794 / 0.2773 | 16.5s | `64` *(legacy)* |
| 17 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2885 ± 0.0179 | 0.1875 ± 0.0254 | 0.2548 ± 0.0078 | +0.1606 | 0.1774 / 0.4149 | 78% (33/42) | 69% (21/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✓ / All:✗ | 0.2055 / 0.2763 / 0.2826 | 23.5s | `64` *(legacy)* |
| 18 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2845 | 0.1953 | 0.2547 | +0.1606 | 0.1717 / 0.4503 | 88% (37/42) | 83% (25/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2038 / 0.2709 / 0.2895 | 9.40s | `64` *(legacy)* |
| 19 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2507 | 0.2521 | 0.2512 | +0.1570 | 0.1808 / 0.4361 | 93% (39/42) | 90% (27/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2324 / 0.2500 / 0.2711 | 0.94s | `32` |
| 20 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2662 | 0.2162 | 0.2495 | +0.1554 | 0.1646 / 0.4254 | 95% (40/42) | 93% (28/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.2166 / 0.2654 / 0.2667 | 2.26s | `64` *(legacy)* |
| 21 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2586 | 0.2214 | 0.2462 | +0.1520 | 0.1584 / 0.4276 | 69% (29/42) | 57% (17/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.2480 / 0.2517 / 0.2389 | 107.2s | `64` *(legacy)* |
| 22 | `expert_equal_history` | Built-in | `R2_static` | 0.2343 | 0.2305 | 0.2330 | +0.1388 | 0.1469 / 0.4329 | 100% (42/42) | 100% (30/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.1935 / 0.2376 / 0.2679 | 0.30s | `32` |
| 23 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2458 | 0.1873 | 0.2263 | +0.1321 | 0.1219 / 0.4129 | 86% (36/42) | 80% (24/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.1865 / 0.2452 / 0.2472 | 3.30s | `64` *(legacy)* |
| 24 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2540 ± 0.0000 | 0.1314 ± 0.0000 | 0.2131 ± 0.0000 | +0.1190 | 0.1245 / 0.4308 | 81% (34/42) | 73% (22/30) | 0.00% | **Gate-Feasible** | Tr:✓ / HO:✓ / All:✓ | 0.1376 / 0.2291 / 0.2727 | 6.66s | `64` *(legacy)* |
| 25 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2113 | 0.1849 | 0.2025 | +0.1083 | 0.1265 / 0.3880 | 62% (26/42) | 47% (14/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.1383 / 0.2221 / 0.2471 | 0.98s | `64` *(legacy)* |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.0917 | 0.0992 | 0.0942 | +0.0000 | 0.0561 / 0.1727 | 71% (30/42) | 60% (18/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0696 / 0.0826 / 0.1304 | 0.22s | `32` |
| 27 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0769 | 0.0985 | 0.0841 | -0.0101 | 0.0671 / 0.1040 | 71% (30/42) | 60% (18/30) | 100.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0658 / 0.0827 / 0.1038 | 0.29s | `64` *(legacy)* |
| 28 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0599 | 0.0779 | 0.0659 | -0.0283 | 0.0643 / 0.0742 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0589 / 0.0664 / 0.0723 | 0.10s | `64` *(legacy)* |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.0942 | 0.0000 / 0.0000 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | 0.0000 / 0.0000 / 0.0000 | 0.42s | `64` *(legacy)* |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0650 | -0.0722 | -0.0674 | -0.1616 | -0.0510 / -0.0777 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | Tr:✗ / HO:✗ / All:✗ | -0.0682 / -0.0758 / -0.0582 | 7.59s | `64` *(legacy)* |

#### Per-Episode Scores (`*` = holdout)

| Method | B2_POOLED | B2_OOD_A | B2_OOD_B* |
|---|---:|---:|---:|
| `TabICLv2_Online` | 0.3410 | 0.3957 | 0.3118 |
| `ExtraTrees_Online` | 0.3444 | 0.4041 | 0.2934 |
| `CatBoost_Online` | 0.3070 | 0.4041 | 0.2965 |
| `Pooled_ET_Residual` | 0.3796 | 0.3502 | 0.2468 |
| `TabPFNv2_Pooled` | 0.3272 | 0.3685 | 0.2775 |
| `RealMLP_Pooled` | 0.3113 | 0.3600 | 0.2494 |
| `Pooled_Ridge` | 0.3108 | 0.3085 | 0.2529 |
| `CatBoost_Pooled_Huber` | 0.2544 | 0.3653 | 0.2505 |
| `CatBoost_Pooled_RMSE` | 0.2596 | 0.3729 | 0.2304 |
| `TabM_Pooled` | 0.2656 | 0.3559 | 0.2359 |
| `LightGBM_Pooled` | 0.2573 | 0.3650 | 0.2280 |
| `Pooled_ET_Direct` | 0.2839 | 0.3050 | 0.2595 |
| `XGBoost_Pooled` | 0.2479 | 0.3657 | 0.2275 |
| `TabICLv2_Pooled` | 0.2789 | 0.3164 | 0.2229 |
| `NSM_UDE_Pulse` | 0.2886 | 0.3125 | 0.2121 |
| `MDR_SMap_EN` | 0.2703 | 0.2941 | 0.2252 |
| `MiRNN_Masked` | 0.2983 | 0.2787 | 0.1875 |
| `EDM_SMap` | 0.2871 | 0.2819 | 0.1953 |
| `Huber_a10` | 0.2239 | 0.2775 | 0.2521 |
| `MAR1_Gompertz_Pulse` | 0.2258 | 0.3066 | 0.2162 |
| `PySINDy_Discrete_Pulse` | 0.2016 | 0.3155 | 0.2214 |
| `expert_equal_history` | 0.1895 | 0.2790 | 0.2305 |
| `gLV_Abundance_Pulse` | 0.2731 | 0.2184 | 0.1873 |
| `GPR_Matern_White` | 0.2500 | 0.2580 | 0.1314 |
| `SVR_RBF` | 0.1257 | 0.2969 | 0.1849 |
| `past_only_expert_equal_history` | 0.0369 | 0.1464 | 0.0992 |
| `recipe_seed_eq` | 0.0533 | 0.1005 | 0.0985 |
| `Univar_AR1` | 0.0309 | 0.0888 | 0.0779 |
| `naive` | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.0727 | -0.0573 | -0.0722 |

## 5. Skipped, Partial, or Failed Methods Audit

| Dataset | Method | Track | Regime | Hardware | Status | Min Cov | Reason / Error |
|---|---|---|---|---|---|---:|---|
| `microcosm_algae_b1_2026_v2_disjoint` | `TabPFN25_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your da |
| `microcosm_algae_b2_2026_v2_disjoint` | `TabPFN25_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your da |
