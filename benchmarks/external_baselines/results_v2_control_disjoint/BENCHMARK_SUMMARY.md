# EcologyRSI-DSH External Baselines — Control World Model @2 Physically Well-Disjoint (`v2_disjoint` / Schema v3) Summary

> **Generated (UTC)**: `2026-12-28T10:59:32Z` | **Protocol**: `v2_disjoint` (`ecogym.external_baseline/3`, `isolation_status=physically_well_disjoint`) | **Stage**: `model_selection` (strict zero-leakage; sealed `validation` / `final_test` untouched) | **Hardware observed**: CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 2 cores), CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores), GPU (NVIDIA L4 (22.0GB)), GPU (Tesla T4 (14.6GB))

## 1. Result Inventory & Coverage Audit (Control World Model)

| Dataset | Primary Suite | Isolation | Full Valid (`ok`, 100% cov) | Smoke / Partial (`ok` subset) | Skipped / Error | Total JSONs |
|---|---|---|---:|---:|---:|---:|
| `agc_cucumber_2018_v2` | `greenhouse.control.climate@1` | `compartment_disjoint` | 30 | 0 | 0 | 30 |
| `agc_tomato_2019_v2` | `greenhouse.control.climate@1` | `compartment_disjoint` | 30 | 0 | 0 | 30 |
| `microcosm_algae_b1_2026_v2_disjoint` | `microcosm.control.world_model@2` | `physically_well_disjoint` | 30 | 0 | 1 | 31 |
| `microcosm_algae_b2_2026_v2_disjoint` | `microcosm.control.world_model@2` | `physically_well_disjoint` | 30 | 0 | 1 | 31 |

## 2. Control World Model Suite Leaderboards (Gate-Feasible First, Accuracy, Active Control & Physics)

> **Evaluation Axes & Gate-Feasibility**: **Bounded Symmetric RMSE Skill** (Train / Holdout / All) · **Δ vs `past_only_eq`** (Known-Future Conditioning Lift over past-only expert) · **Strata** (`routine` vs `override` on Greenhouse; `routine` vs `override` dilution-shock on Microcosm) · **Total Probes** & **Active Control Probes (`expected_sign != 0`)** · **Pre-Clip Violation Rate** · **Gate Status**: `Gate-Feasible` requires `probe_pass_rate >= 70%`, `active_control_pass_rate >= 70%` (zero per-task collapse), and `max pre-clip violation <= 5%`. Test-time adaptation (`R3_online`) models are explicitly tagged `` `R3_online` *(TTA)* ``.

### 2.1 Suite `greenhouse.control.climate@1` (8 train + 2 holdout)

#### 2.1.A Gate-Feasible Leaderboard (5/30 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2830 ± 0.0002 | 0.3040 ± 0.0012 | 0.2872 ± 0.0003 | +0.1355 | 74% (35/47) | 81% (30/37) | 0.00% | **Gate-Feasible** | 2247.0s |
| 2 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2510 ± 0.0009 | 0.2745 ± 0.0001 | 0.2557 ± 0.0007 | +0.1039 | 76% (35/47) | 89% (33/37) | 0.00% | **Gate-Feasible** | 752.3s |
| 3 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2530 | 0.2660 | 0.2556 | +0.1039 | 70% (33/47) | 84% (31/37) | 0.10% | **Gate-Feasible** | 3.17s |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2346 | 0.2510 | 0.2379 | +0.0861 | 100% (47/47) | 100% (37/37) | 0.00% | **Gate-Feasible** | 3.87s |
| 5 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1071 ± 0.0002 | 0.1265 ± 0.0040 | 0.1110 ± 0.0007 | -0.0408 | 91% (43/47) | 95% (35/37) | 0.01% | **Gate-Feasible** | 418.3s |

#### 2.1.B Full Leaderboard (All 30 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4179 | 0.4575 | 0.4258 | +0.2741 | 0.3862 / 0.4470 | 55% (26/47) | 68% (25/37) | 0.00% | `Infeasible` | 3515.3s |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3701 | 0.3915 | 0.3744 | +0.2226 | 0.3337 / 0.3788 | 55% (26/47) | 62% (23/37) | 0.00% | `Infeasible` | 1220.4s |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3702 | 0.3913 | 0.3744 | +0.2226 | 0.3341 / 0.3787 | 55% (26/47) | 62% (23/37) | 0.00% | `Infeasible` | 1.91s |
| 4 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3195 | 0.3444 | 0.3245 | +0.1727 | 0.2873 / 0.3418 | 68% (32/47) | 84% (31/37) | 0.03% | `Infeasible` | 238.5s |
| 5 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3018 | 0.3648 | 0.3144 | +0.1626 | 0.2789 / 0.3244 | 64% (30/47) | 76% (28/37) | 0.00% | `Infeasible` | 713.9s |
| 6 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3173 | 0.2859 | 0.3110 | +0.1593 | 0.2752 / 0.3301 | 57% (27/47) | 73% (27/37) | 0.14% | `Infeasible` | 4310.4s |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2886 ± 0.0003 | 0.2912 ± 0.0017 | 0.2891 ± 0.0002 | +0.1373 | 0.2586 / 0.2909 | 64% (30/47) | 68% (25/37) | 0.00% | `Infeasible` | 3464.0s |
| 8 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2830 ± 0.0002 | 0.3040 ± 0.0012 | 0.2872 ± 0.0003 | +0.1355 | 0.2553 / 0.2888 | 74% (35/47) | 81% (30/37) | 0.00% | **Gate-Feasible** | 2247.0s |
| 9 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2510 ± 0.0009 | 0.2745 ± 0.0001 | 0.2557 ± 0.0007 | +0.1039 | 0.2202 / 0.2551 | 76% (35/47) | 89% (33/37) | 0.00% | **Gate-Feasible** | 752.3s |
| 10 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2530 | 0.2660 | 0.2556 | +0.1039 | 0.2183 / 0.2650 | 70% (33/47) | 84% (31/37) | 0.10% | **Gate-Feasible** | 3.17s |
| 11 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2321 ± 0.0014 | 0.2828 ± 0.0014 | 0.2422 ± 0.0009 | +0.0905 | 0.2090 / 0.2301 | 59% (27/47) | 70% (25/37) | 0.00% | `Infeasible` | 2071.9s |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2346 | 0.2510 | 0.2379 | +0.0861 | 0.2111 / 0.2302 | 100% (47/47) | 100% (37/37) | 0.00% | **Gate-Feasible** | 3.87s |
| 13 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2415 | 0.2209 | 0.2374 | +0.0856 | 0.2141 / 0.2090 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 75.7s |
| 14 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2336 ± 0.0005 | 0.2389 ± 0.0002 | 0.2346 ± 0.0004 | +0.0829 | 0.2141 / 0.2180 | 66% (31/47) | 70% (26/37) | 0.01% | `Infeasible` | 147.5s |
| 15 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2290 ± 0.0018 | 0.2463 ± 0.0044 | 0.2325 ± 0.0023 | +0.0807 | 0.2036 / 0.2190 | 62% (29/47) | 68% (25/37) | 0.00% | `Infeasible` | 244.3s |
| 16 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2225 ± 0.0016 | 0.2469 ± 0.0018 | 0.2274 ± 0.0013 | +0.0756 | 0.2008 / 0.2146 | 55% (26/47) | 56% (20/37) | 0.00% | `Infeasible` | 129.7s |
| 17 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2278 | 0.2105 | 0.2243 | +0.0725 | 0.2025 / 0.1972 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 63.0s |
| 18 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2158 ± 0.0007 | 0.2442 ± 0.0024 | 0.2215 ± 0.0008 | +0.0697 | 0.1958 / 0.2087 | 50% (24/47) | 49% (18/37) | 0.00% | `Infeasible` | 70.3s |
| 19 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2215 | 0.2098 | 0.2191 | +0.0674 | 0.1964 / 0.1950 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 47.7s |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2123 | 0.1934 | 0.2085 | +0.0568 | 0.1859 / 0.1825 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 3.04s |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2085 | 0.1864 | 0.2041 | +0.0523 | 0.1816 / 0.1753 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 156.5s |
| 22 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1971 | 0.1824 | 0.1942 | +0.0424 | 0.1740 / 0.1710 | 21% (10/47) | 0% (0/37) | 0.02% | `Infeasible` | 1.10s |
| 23 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1862 | 0.1851 | 0.1860 | +0.0342 | 0.1660 / 0.1663 | 21% (10/47) | 0% (0/37) | 0.04% | `Infeasible` | 2.07s |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1822 | 0.1522 | 0.1762 | +0.0245 | 0.1415 / 0.1576 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 281.8s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1526 | 0.1483 | 0.1518 | +0.0000 | 0.1321 / 0.1214 | 21% (10/47) | 0% (0/37) | 0.01% | `Infeasible` | 3.27s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1344 | 0.1473 | 0.1370 | -0.0148 | 0.1107 / 0.1301 | 21% (10/47) | 0% (0/37) | 0.02% | `Infeasible` | 2.36s |
| 27 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1071 ± 0.0002 | 0.1265 ± 0.0040 | 0.1110 ± 0.0007 | -0.0408 | 0.0662 / 0.1293 | 91% (43/47) | 95% (35/37) | 0.01% | **Gate-Feasible** | 418.3s |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1094 | 0.1009 | 0.1077 | -0.0441 | 0.0965 / 0.1054 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` | 3.27s |
| 29 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1023 ± 0.0035 | 0.1146 ± 0.0015 | 0.1047 ± 0.0026 | -0.0470 | 0.0774 / 0.1069 | 52% (25/47) | 42% (16/37) | 0.02% | `Infeasible` | 777.2s |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1518 | 0.0000 / 0.0000 | 20% (9/45) | 0% (0/36) | 0.00% | `Infeasible` | 41.4s |

#### 2.1.C Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4575 | +0.3093 | +0.2065 | 55% (26/47) | 68% (25/37) | 0.00% | `Infeasible` |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3915 | +0.2433 | +0.1405 | 55% (26/47) | 62% (23/37) | 0.00% | `Infeasible` |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3913 | +0.2430 | +0.1402 | 55% (26/47) | 62% (23/37) | 0.00% | `Infeasible` |
| 4 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3648 | +0.2166 | +0.1138 | 64% (30/47) | 76% (28/37) | 0.00% | `Infeasible` |
| 5 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3444 | +0.1962 | +0.0934 | 68% (32/47) | 84% (31/37) | 0.03% | `Infeasible` |
| 6 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3040 ± 0.0012 | +0.1557 | +0.0529 | 74% (35/47) | 81% (30/37) | 0.00% | **Gate-Feasible** |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2912 ± 0.0017 | +0.1429 | +0.0401 | 64% (30/47) | 68% (25/37) | 0.00% | `Infeasible` |
| 8 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.2859 | +0.1377 | +0.0349 | 57% (27/47) | 73% (27/37) | 0.14% | `Infeasible` |
| 9 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2828 ± 0.0014 | +0.1346 | +0.0318 | 59% (27/47) | 70% (25/37) | 0.00% | `Infeasible` |
| 10 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2745 ± 0.0001 | +0.1263 | +0.0235 | 76% (35/47) | 89% (33/37) | 0.00% | **Gate-Feasible** |
| 11 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2660 | +0.1177 | +0.0149 | 70% (33/47) | 84% (31/37) | 0.10% | **Gate-Feasible** |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2510 | +0.1028 | +0.0000 | 100% (47/47) | 100% (37/37) | 0.00% | **Gate-Feasible** |
| 13 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2469 ± 0.0018 | +0.0987 | -0.0041 | 55% (26/47) | 56% (20/37) | 0.00% | `Infeasible` |
| 14 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2463 ± 0.0044 | +0.0981 | -0.0047 | 62% (29/47) | 68% (25/37) | 0.00% | `Infeasible` |
| 15 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2442 ± 0.0024 | +0.0960 | -0.0068 | 50% (24/47) | 49% (18/37) | 0.00% | `Infeasible` |
| 16 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2389 ± 0.0002 | +0.0906 | -0.0122 | 66% (31/47) | 70% (26/37) | 0.01% | `Infeasible` |
| 17 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2209 | +0.0726 | -0.0302 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` |
| 18 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2105 | +0.0622 | -0.0406 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` |
| 19 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2098 | +0.0615 | -0.0413 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1934 | +0.0451 | -0.0577 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.1864 | +0.0381 | -0.0647 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` |
| 22 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1851 | +0.0369 | -0.0659 | 21% (10/47) | 0% (0/37) | 0.04% | `Infeasible` |
| 23 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1824 | +0.0342 | -0.0686 | 21% (10/47) | 0% (0/37) | 0.02% | `Infeasible` |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1522 | +0.0040 | -0.0988 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1483 | +0.0000 | -0.1028 | 21% (10/47) | 0% (0/37) | 0.01% | `Infeasible` |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1473 | -0.0010 | -0.1038 | 21% (10/47) | 0% (0/37) | 0.02% | `Infeasible` |
| 27 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1265 ± 0.0040 | -0.0217 | -0.1245 | 91% (43/47) | 95% (35/37) | 0.01% | **Gate-Feasible** |
| 28 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1146 ± 0.0015 | -0.0337 | -0.1365 | 52% (25/47) | 42% (16/37) | 0.02% | `Infeasible` |
| 29 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1009 | -0.0473 | -0.1501 | 21% (10/47) | 0% (0/37) | 0.00% | `Infeasible` |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1483 | -0.2510 | 20% (9/45) | 0% (0/36) | 0.00% | `Infeasible` |

#### 2.1.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | *None feasible* | `Chronos3_Small_FutureCov` (`0.4258`) | `Chronos3_Small_FutureCov` (`0.4575`) | `TiRex2_Multivar` (76% (28/37)) |
| Track II · R2 From-Scratch | `TabM_Control` (`0.2557 ± 0.0007`) | `TabM_Control` (`0.2557 ± 0.0007`) | `TabM_Control` (`0.2745 ± 0.0001`) | `DLinear_RevIN_Exog` (95% (35/37)) |
| Track III · R3 Online Causal | `Online_CatBoost` (`0.2872 ± 0.0003`) | `Online_Chronos2_Future_BiasCal` (`0.3744`) | `Online_Chronos2_Future_BiasCal` (`0.3913`) | `Online_Control_Ridge` (84% (31/37)) |
| Built-in Reference | `expert_equal_history` (`0.2379`) | `expert_equal_history` (`0.2379`) | `expert_equal_history` (`0.2510`) | `expert_equal_history` (100% (37/37)) |

### 2.2 Suite `greenhouse.control.compact@1` (4 train + 2 holdout)

#### 2.2.A Gate-Feasible Leaderboard (6/30 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3105 | 0.3648 | 0.3286 | +0.1758 | 74% (20/27) | 86% (18/21) | 0.00% | **Gate-Feasible** | 428.0s |
| 2 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2781 ± 0.0004 | 0.3040 ± 0.0012 | 0.2867 ± 0.0004 | +0.1340 | 74% (20/27) | 81% (17/21) | 0.00% | **Gate-Feasible** | 1312.9s |
| 3 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2364 ± 0.0008 | 0.2745 ± 0.0001 | 0.2491 ± 0.0006 | +0.0963 | 73% (19/27) | 86% (18/21) | 0.00% | **Gate-Feasible** | 435.8s |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2275 | 0.2510 | 0.2353 | +0.0826 | 100% (27/27) | 100% (21/21) | 0.00% | **Gate-Feasible** | 2.30s |
| 5 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2126 ± 0.0006 | 0.2389 ± 0.0002 | 0.2213 ± 0.0005 | +0.0686 | 72% (19/27) | 78% (16/21) | 0.01% | **Gate-Feasible** | 86.7s |
| 6 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.0973 ± 0.0003 | 0.1265 ± 0.0040 | 0.1070 ± 0.0015 | -0.0457 | 89% (24/27) | 90% (19/21) | 0.01% | **Gate-Feasible** | 222.9s |

#### 2.2.B Full Leaderboard (All 30 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4247 | 0.4575 | 0.4356 | +0.2829 | 0.3799 / 0.4696 | 59% (16/27) | 76% (16/21) | 0.00% | `Infeasible` | 2074.2s |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3765 | 0.3915 | 0.3815 | +0.2287 | 0.3247 / 0.3888 | 56% (15/27) | 67% (14/21) | 0.00% | `Infeasible` | 725.3s |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3766 | 0.3913 | 0.3815 | +0.2287 | 0.3253 / 0.3888 | 56% (15/27) | 67% (14/21) | 0.00% | `Infeasible` | 1.14s |
| 4 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3105 | 0.3648 | 0.3286 | +0.1758 | 0.2816 / 0.3423 | 74% (20/27) | 86% (18/21) | 0.00% | **Gate-Feasible** | 428.0s |
| 5 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3138 | 0.3444 | 0.3240 | +0.1712 | 0.2760 / 0.3431 | 59% (16/27) | 76% (16/21) | 0.02% | `Infeasible` | 140.2s |
| 6 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3208 | 0.2859 | 0.3092 | +0.1564 | 0.2658 / 0.3268 | 52% (14/27) | 67% (14/21) | 0.19% | `Infeasible` | 2575.3s |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2875 ± 0.0001 | 0.2912 ± 0.0017 | 0.2887 ± 0.0006 | +0.1360 | 0.2492 / 0.2912 | 67% (18/27) | 71% (15/21) | 0.00% | `Infeasible` | 2015.7s |
| 8 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2781 ± 0.0004 | 0.3040 ± 0.0012 | 0.2867 ± 0.0004 | +0.1340 | 0.2469 / 0.2843 | 74% (20/27) | 81% (17/21) | 0.00% | **Gate-Feasible** | 1312.9s |
| 9 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2364 ± 0.0008 | 0.2745 ± 0.0001 | 0.2491 ± 0.0006 | +0.0963 | 0.2061 / 0.2437 | 73% (19/27) | 86% (18/21) | 0.00% | **Gate-Feasible** | 435.8s |
| 10 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2372 | 0.2660 | 0.2468 | +0.0940 | 0.1990 / 0.2606 | 63% (17/27) | 76% (16/21) | 0.12% | `Infeasible` | 1.86s |
| 11 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2505 | 0.2209 | 0.2406 | +0.0879 | 0.2080 / 0.2068 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 45.9s |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2275 | 0.2510 | 0.2353 | +0.0826 | 0.2028 / 0.2273 | 100% (27/27) | 100% (21/21) | 0.00% | **Gate-Feasible** | 2.30s |
| 13 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2377 | 0.2105 | 0.2287 | +0.0759 | 0.2006 / 0.1929 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 49.2s |
| 14 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2003 ± 0.0017 | 0.2828 ± 0.0014 | 0.2278 ± 0.0008 | +0.0751 | 0.1839 / 0.2318 | 58% (16/27) | 71% (15/21) | 0.01% | `Infeasible` | 1193.5s |
| 15 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2158 ± 0.0018 | 0.2463 ± 0.0044 | 0.2260 ± 0.0023 | +0.0732 | 0.1898 / 0.2173 | 59% (16/27) | 67% (14/21) | 0.00% | `Infeasible` | 149.6s |
| 16 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2291 | 0.2098 | 0.2226 | +0.0699 | 0.1918 / 0.1929 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 30.5s |
| 17 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2126 ± 0.0006 | 0.2389 ± 0.0002 | 0.2213 ± 0.0005 | +0.0686 | 0.1985 / 0.2047 | 72% (19/27) | 78% (16/21) | 0.01% | **Gate-Feasible** | 86.7s |
| 18 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2061 ± 0.0029 | 0.2469 ± 0.0018 | 0.2197 ± 0.0021 | +0.0669 | 0.1854 / 0.2123 | 52% (14/27) | 52% (10/21) | 0.00% | `Infeasible` | 78.7s |
| 19 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.1951 ± 0.0017 | 0.2442 ± 0.0024 | 0.2115 ± 0.0017 | +0.0587 | 0.1796 / 0.2023 | 47% (13/27) | 44% (9/21) | 0.00% | `Infeasible` | 41.0s |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2180 | 0.1934 | 0.2098 | +0.0570 | 0.1822 / 0.1740 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 1.79s |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2189 | 0.1864 | 0.2080 | +0.0553 | 0.1789 / 0.1708 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 93.1s |
| 22 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2018 | 0.1824 | 0.1953 | +0.0425 | 0.1697 / 0.1638 | 22% (6/27) | 0% (0/21) | 0.02% | `Infeasible` | 0.66s |
| 23 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1782 | 0.1851 | 0.1805 | +0.0277 | 0.1563 / 0.1540 | 22% (6/27) | 0% (0/21) | 0.03% | `Infeasible` | 1.22s |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1885 | 0.1522 | 0.1764 | +0.0237 | 0.1334 / 0.1448 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 168.7s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1550 | 0.1483 | 0.1528 | +0.0000 | 0.1252 / 0.1157 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 1.96s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1293 | 0.1473 | 0.1353 | -0.0175 | 0.1000 / 0.1283 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 1.40s |
| 27 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.0973 ± 0.0003 | 0.1265 ± 0.0040 | 0.1070 ± 0.0015 | -0.0457 | 0.0560 / 0.1129 | 89% (24/27) | 90% (19/21) | 0.01% | **Gate-Feasible** | 222.9s |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1071 | 0.1009 | 0.1050 | -0.0477 | 0.0898 / 0.1012 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` | 1.96s |
| 29 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.0872 ± 0.0052 | 0.1146 ± 0.0015 | 0.0963 ± 0.0037 | -0.0565 | 0.0637 / 0.0941 | 58% (16/27) | 52% (11/21) | 0.01% | `Infeasible` | 427.2s |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1528 | 0.0000 / 0.0000 | 20% (5/25) | 0% (0/20) | 0.00% | `Infeasible` | 40.3s |

#### 2.2.C Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4575 | +0.3093 | +0.2065 | 59% (16/27) | 76% (16/21) | 0.00% | `Infeasible` |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3915 | +0.2433 | +0.1405 | 56% (15/27) | 67% (14/21) | 0.00% | `Infeasible` |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3913 | +0.2430 | +0.1402 | 56% (15/27) | 67% (14/21) | 0.00% | `Infeasible` |
| 4 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3648 | +0.2166 | +0.1138 | 74% (20/27) | 86% (18/21) | 0.00% | **Gate-Feasible** |
| 5 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3444 | +0.1962 | +0.0934 | 59% (16/27) | 76% (16/21) | 0.02% | `Infeasible` |
| 6 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3040 ± 0.0012 | +0.1557 | +0.0529 | 74% (20/27) | 81% (17/21) | 0.00% | **Gate-Feasible** |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2912 ± 0.0017 | +0.1429 | +0.0401 | 67% (18/27) | 71% (15/21) | 0.00% | `Infeasible` |
| 8 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.2859 | +0.1377 | +0.0349 | 52% (14/27) | 67% (14/21) | 0.19% | `Infeasible` |
| 9 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2828 ± 0.0014 | +0.1346 | +0.0318 | 58% (16/27) | 71% (15/21) | 0.01% | `Infeasible` |
| 10 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2745 ± 0.0001 | +0.1263 | +0.0235 | 73% (19/27) | 86% (18/21) | 0.00% | **Gate-Feasible** |
| 11 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2660 | +0.1177 | +0.0149 | 63% (17/27) | 76% (16/21) | 0.12% | `Infeasible` |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2510 | +0.1028 | +0.0000 | 100% (27/27) | 100% (21/21) | 0.00% | **Gate-Feasible** |
| 13 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2469 ± 0.0018 | +0.0987 | -0.0041 | 52% (14/27) | 52% (10/21) | 0.00% | `Infeasible` |
| 14 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2463 ± 0.0044 | +0.0981 | -0.0047 | 59% (16/27) | 67% (14/21) | 0.00% | `Infeasible` |
| 15 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2442 ± 0.0024 | +0.0960 | -0.0068 | 47% (13/27) | 44% (9/21) | 0.00% | `Infeasible` |
| 16 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2389 ± 0.0002 | +0.0906 | -0.0122 | 72% (19/27) | 78% (16/21) | 0.01% | **Gate-Feasible** |
| 17 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2209 | +0.0726 | -0.0302 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 18 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2105 | +0.0622 | -0.0406 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 19 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2098 | +0.0615 | -0.0413 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1934 | +0.0451 | -0.0577 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.1864 | +0.0381 | -0.0647 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 22 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1851 | +0.0369 | -0.0659 | 22% (6/27) | 0% (0/21) | 0.03% | `Infeasible` |
| 23 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1824 | +0.0342 | -0.0686 | 22% (6/27) | 0% (0/21) | 0.02% | `Infeasible` |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1522 | +0.0040 | -0.0988 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1483 | +0.0000 | -0.1028 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1473 | -0.0010 | -0.1038 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 27 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1265 ± 0.0040 | -0.0217 | -0.1245 | 89% (24/27) | 90% (19/21) | 0.01% | **Gate-Feasible** |
| 28 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1146 ± 0.0015 | -0.0337 | -0.1365 | 58% (16/27) | 52% (11/21) | 0.01% | `Infeasible` |
| 29 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1009 | -0.0473 | -0.1501 | 22% (6/27) | 0% (0/21) | 0.00% | `Infeasible` |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1483 | -0.2510 | 20% (5/25) | 0% (0/20) | 0.00% | `Infeasible` |

#### 2.2.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `TiRex2_Multivar` (`0.3286`) | `Chronos3_Small_FutureCov` (`0.4356`) | `Chronos3_Small_FutureCov` (`0.4575`) | `TiRex2_Multivar` (86% (18/21)) |
| Track II · R2 From-Scratch | `TabM_Control` (`0.2491 ± 0.0006`) | `TabM_Control` (`0.2491 ± 0.0006`) | `TabM_Control` (`0.2745 ± 0.0001`) | `DLinear_RevIN_Exog` (90% (19/21)) |
| Track III · R3 Online Causal | `Online_CatBoost` (`0.2867 ± 0.0004`) | `Online_Chronos2_Future_BiasCal` (`0.3815`) | `Online_Chronos2_Future_BiasCal` (`0.3913`) | `Online_CatBoost` (81% (17/21)) |
| Built-in Reference | `expert_equal_history` (`0.2353`) | `expert_equal_history` (`0.2353`) | `expert_equal_history` (`0.2510`) | `expert_equal_history` (100% (21/21)) |

### 2.3 Suite `microcosm.control.world_model@2` (4 train + 2 holdout · `physically_well_disjoint`)

#### 2.3.A Gate-Feasible Leaderboard (11/30 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2814 | 0.2871 | 0.2833 | +0.1520 | 94% (85/90) | 92% (58/63) | 0.00% | **Gate-Feasible** | 9.64s |
| 2 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2801 ± 0.0008 | 0.2853 ± 0.0010 | 0.2818 ± 0.0009 | +0.1505 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** | 742.4s |
| 3 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2736 ± 0.0011 | 0.2701 ± 0.0012 | 0.2724 ± 0.0010 | +0.1411 | 90% (81/90) | 86% (54/63) | 0.00% | **Gate-Feasible** | 41.5s |
| 4 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2640 | 0.2882 | 0.2721 | +0.1407 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 70.8s |
| 5 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2710 ± 0.0008 | 0.2743 ± 0.0004 | 0.2721 ± 0.0005 | +0.1407 | 83% (75/90) | 76% (48/63) | 0.00% | **Gate-Feasible** | 55.4s |
| 6 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2571 | 0.2878 | 0.2673 | +0.1359 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 11.2s |
| 7 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2627 | 0.2680 | 0.2645 | +0.1331 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | 32.5s |
| 8 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2698 ± 0.0109 | 0.2537 ± 0.0124 | 0.2644 ± 0.0051 | +0.1331 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | 993.5s |
| 9 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2426 | 0.2952 | 0.2601 | +0.1287 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** | 8.24s |
| 10 | `expert_equal_history` | Built-in | `R2_static` | 0.2304 | 0.2820 | 0.2476 | +0.1162 | 100% (90/90) | 100% (63/63) | 0.00% | **Gate-Feasible** | 2.28s |
| 11 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2353 | 0.2470 | 0.2392 | +0.1078 | 81% (73/90) | 73% (46/63) | 0.00% | **Gate-Feasible** | 12.7s |

#### 2.3.B Full Leaderboard (All 30 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Dilution Shock | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3294 ± 0.0003 | 0.3582 ± 0.0002 | 0.3390 ± 0.0002 | +0.2077 | 0.2605 / 0.5209 | 73% (66/90) | 62% (39/63) | 0.00% | `Infeasible` | 26436.2s |
| 2 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3141 ± 0.0055 | 0.3239 ± 0.0008 | 0.3174 ± 0.0036 | +0.1860 | 0.2355 / 0.5025 | 73% (66/90) | 62% (39/63) | 0.00% | `Infeasible` | 300.9s |
| 3 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3072 ± 0.0014 | 0.3261 ± 0.0004 | 0.3135 ± 0.0010 | +0.1821 | 0.2294 / 0.4938 | 56% (50/90) | 37% (23/63) | 0.00% | `Infeasible` | 730.9s |
| 4 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3038 ± 0.0008 | 0.3175 ± 0.0032 | 0.3084 ± 0.0015 | +0.1770 | 0.2308 / 0.4849 | 77% (70/90) | 67% (43/63) | 0.00% | `Infeasible` | 648.3s |
| 5 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.3082 ± 0.0006 | 0.2948 ± 0.0003 | 0.3037 ± 0.0004 | +0.1724 | 0.2216 / 0.4669 | 51% (47/90) | 30% (20/63) | 0.00% | `Infeasible` | 74.5s |
| 6 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2831 ± 0.0005 | 0.3046 ± 0.0011 | 0.2903 ± 0.0006 | +0.1589 | 0.2007 / 0.4884 | 74% (66/90) | 63% (39/63) | 0.00% | `Infeasible` | 294.8s |
| 7 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2878 ± 0.0026 | 0.2882 ± 0.0084 | 0.2880 ± 0.0039 | +0.1566 | 0.1990 / 0.4765 | 76% (68/90) | 66% (41/63) | 0.00% | `Infeasible` | 1031.2s |
| 8 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2814 | 0.2871 | 0.2833 | +0.1520 | 0.1993 / 0.4642 | 94% (85/90) | 92% (58/63) | 0.00% | **Gate-Feasible** | 9.64s |
| 9 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2801 ± 0.0008 | 0.2853 ± 0.0010 | 0.2818 ± 0.0009 | +0.1505 | 0.1991 / 0.4630 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** | 742.4s |
| 10 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.2732 ± 0.0003 | 0.2784 ± 0.0028 | 0.2750 ± 0.0008 | +0.1436 | 0.1942 / 0.4423 | 71% (65/90) | 59% (38/63) | 0.00% | `Infeasible` | 147.4s |
| 11 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2736 ± 0.0011 | 0.2701 ± 0.0012 | 0.2724 ± 0.0010 | +0.1411 | 0.1903 / 0.4429 | 90% (81/90) | 86% (54/63) | 0.00% | **Gate-Feasible** | 41.5s |
| 12 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.2671 ± 0.0009 | 0.2823 ± 0.0011 | 0.2722 ± 0.0009 | +0.1408 | 0.1975 / 0.4379 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` | 159.3s |
| 13 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2640 | 0.2882 | 0.2721 | +0.1407 | 0.1783 / 0.4728 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 70.8s |
| 14 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2710 ± 0.0008 | 0.2743 ± 0.0004 | 0.2721 ± 0.0005 | +0.1407 | 0.1898 / 0.4427 | 83% (75/90) | 76% (48/63) | 0.00% | **Gate-Feasible** | 55.4s |
| 15 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2587 ± 0.0035 | 0.2899 ± 0.0018 | 0.2691 ± 0.0029 | +0.1378 | 0.1816 / 0.4532 | 57% (51/90) | 39% (24/63) | 0.00% | `Infeasible` | 72.5s |
| 16 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2571 | 0.2878 | 0.2673 | +0.1359 | 0.1699 / 0.4634 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 11.2s |
| 17 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2627 | 0.2680 | 0.2645 | +0.1331 | 0.1665 / 0.4789 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | 32.5s |
| 18 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2698 ± 0.0109 | 0.2537 ± 0.0124 | 0.2644 ± 0.0051 | +0.1331 | 0.1635 / 0.4606 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | 993.5s |
| 19 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2426 | 0.2952 | 0.2601 | +0.1287 | 0.1688 / 0.4657 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** | 8.24s |
| 20 | `expert_equal_history` | Built-in | `R2_static` | 0.2304 | 0.2820 | 0.2476 | +0.1162 | 0.1503 / 0.4548 | 100% (90/90) | 100% (63/63) | 0.00% | **Gate-Feasible** | 2.28s |
| 21 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2536 ± 0.0069 | 0.2298 ± 0.0100 | 0.2457 ± 0.0029 | +0.1143 | 0.1524 / 0.4346 | 77% (70/90) | 67% (43/63) | 0.00% | `Infeasible` | 301.6s |
| 22 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2353 | 0.2470 | 0.2392 | +0.1078 | 0.1253 / 0.4572 | 81% (73/90) | 73% (46/63) | 0.00% | **Gate-Feasible** | 12.7s |
| 23 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2289 | 0.2584 | 0.2388 | +0.1074 | 0.1295 / 0.4583 | 53% (48/90) | 33% (21/63) | 0.00% | `Infeasible` | 390.0s |
| 24 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2468 ± 0.0000 | 0.2183 ± 0.0009 | 0.2373 ± 0.0003 | +0.1059 | 0.1316 / 0.4746 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` | 70.8s |
| 25 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2233 | 0.2640 | 0.2369 | +0.1055 | 0.1371 / 0.4540 | 61% (55/90) | 44% (28/63) | 0.00% | `Infeasible` | 4.60s |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1206 | 0.1529 | 0.1314 | +0.0000 | 0.0778 / 0.2246 | 70% (63/90) | 57% (36/63) | 0.00% | `Infeasible` | 1.69s |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0807 | 0.1068 | 0.0894 | -0.0420 | 0.0591 / 0.1452 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 0.78s |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0857 | 0.0954 | 0.0889 | -0.0424 | 0.0613 / 0.1329 | 70% (63/90) | 57% (36/63) | 100.00% | `Infeasible` | 1.34s |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1314 | 0.0000 / 0.0000 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 1.21s |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0727 | -0.0828 | -0.0760 | -0.2074 | -0.0373 / -0.1091 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 36.9s |

#### 2.3.C Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3582 ± 0.0002 | +0.2053 | +0.0762 | 73% (66/90) | 62% (39/63) | 0.00% | `Infeasible` |
| 2 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3261 ± 0.0004 | +0.1732 | +0.0441 | 56% (50/90) | 37% (23/63) | 0.00% | `Infeasible` |
| 3 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3239 ± 0.0008 | +0.1710 | +0.0419 | 73% (66/90) | 62% (39/63) | 0.00% | `Infeasible` |
| 4 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3175 ± 0.0032 | +0.1646 | +0.0355 | 77% (70/90) | 67% (43/63) | 0.00% | `Infeasible` |
| 5 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3046 ± 0.0011 | +0.1517 | +0.0226 | 74% (66/90) | 63% (39/63) | 0.00% | `Infeasible` |
| 6 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2952 | +0.1423 | +0.0132 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** |
| 7 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.2948 ± 0.0003 | +0.1419 | +0.0128 | 51% (47/90) | 30% (20/63) | 0.00% | `Infeasible` |
| 8 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2899 ± 0.0018 | +0.1370 | +0.0079 | 57% (51/90) | 39% (24/63) | 0.00% | `Infeasible` |
| 9 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2882 ± 0.0084 | +0.1353 | +0.0062 | 76% (68/90) | 66% (41/63) | 0.00% | `Infeasible` |
| 10 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2882 | +0.1353 | +0.0062 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** |
| 11 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2878 | +0.1349 | +0.0058 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** |
| 12 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2871 | +0.1342 | +0.0051 | 94% (85/90) | 92% (58/63) | 0.00% | **Gate-Feasible** |
| 13 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2853 ± 0.0010 | +0.1323 | +0.0032 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** |
| 14 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.2823 ± 0.0011 | +0.1294 | +0.0003 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` |
| 15 | `expert_equal_history` | Built-in | `R2_static` | 0.2820 | +0.1291 | +0.0000 | 100% (90/90) | 100% (63/63) | 0.00% | **Gate-Feasible** |
| 16 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.2784 ± 0.0028 | +0.1255 | -0.0036 | 71% (65/90) | 59% (38/63) | 0.00% | `Infeasible` |
| 17 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2743 ± 0.0004 | +0.1213 | -0.0077 | 83% (75/90) | 76% (48/63) | 0.00% | **Gate-Feasible** |
| 18 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2701 ± 0.0012 | +0.1172 | -0.0119 | 90% (81/90) | 86% (54/63) | 0.00% | **Gate-Feasible** |
| 19 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2680 | +0.1151 | -0.0140 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** |
| 20 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2640 | +0.1111 | -0.0180 | 61% (55/90) | 44% (28/63) | 0.00% | `Infeasible` |
| 21 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2584 | +0.1054 | -0.0237 | 53% (48/90) | 33% (21/63) | 0.00% | `Infeasible` |
| 22 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2537 ± 0.0124 | +0.1007 | -0.0284 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** |
| 23 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2470 | +0.0941 | -0.0350 | 81% (73/90) | 73% (46/63) | 0.00% | **Gate-Feasible** |
| 24 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2298 ± 0.0100 | +0.0769 | -0.0522 | 77% (70/90) | 67% (43/63) | 0.00% | `Infeasible` |
| 25 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2183 ± 0.0009 | +0.0654 | -0.0637 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1529 | +0.0000 | -0.1291 | 70% (63/90) | 57% (36/63) | 0.00% | `Infeasible` |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1068 | -0.0462 | -0.1753 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0954 | -0.0575 | -0.1866 | 70% (63/90) | 57% (36/63) | 100.00% | `Infeasible` |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1529 | -0.2820 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0828 | -0.2358 | -0.3648 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` |

#### 2.3.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | *None feasible* | `TabPFNv2_Pooled` (`0.3174 ± 0.0036`) | `TabPFNv2_Pooled` (`0.3239 ± 0.0008`) | `TabICLv2_Pooled` (63% (39/63)) |
| Track II · R2 From-Scratch | `Pooled_Ridge` (`0.2833`) | `Pooled_ET_Residual` (`0.3037 ± 0.0004`) | `Huber_a10` (`0.2952`) | `Pooled_Ridge` (92% (58/63)) |
| Track III · R3 Online Causal | *None feasible* | `TabICLv2_Online` (`0.3390 ± 0.0002`) | `TabICLv2_Online` (`0.3582 ± 0.0002`) | `CatBoost_Online` (67% (43/63)) |
| Built-in Reference | `expert_equal_history` (`0.2476`) | `expert_equal_history` (`0.2476`) | `expert_equal_history` (`0.2820`) | `expert_equal_history` (100% (63/63)) |

### 2.4 Suite `ecology.control.cross_domain@2` (8 train + 4 holdout · `physically_well_disjoint`)

#### 2.4.A Gate-Feasible Leaderboard (1/4 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (8) | Holdout (4) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2289 | 0.2665 | 0.2415 | +0.0994 | 100% (117/117) | 100% (84/84) | 0.00% | **Gate-Feasible** | 4.58s |

#### 2.4.B Full Leaderboard (All 4 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (8) | Holdout (4) | All | Δ vs `past_only_eq` | Routine / Override-Shock | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2289 | 0.2665 | 0.2415 | +0.0994 | 0.1766 / 0.3411 | 100% (117/117) | 100% (84/84) | 0.00% | **Gate-Feasible** | 4.58s |
| 2 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1378 | 0.1506 | 0.1421 | +0.0000 | 0.1015 / 0.1702 | 59% (69/117) | 43% (36/84) | 0.00% | `Infeasible` | 3.65s |
| 3 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0964 | 0.0982 | 0.0970 | -0.0451 | 0.0755 / 0.1171 | 59% (69/117) | 43% (36/84) | 50.00% (max 100.00%) | `Infeasible` | 3.30s |
| 4 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1421 | 0.0000 / 0.0000 | 28% (32/115) | 0% (0/83) | 0.00% | `Infeasible` | 41.5s |

#### 2.4.C Unseen Holdout Ranking (4 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2665 | +0.1159 | +0.0000 | 100% (117/117) | 100% (84/84) | 0.00% | **Gate-Feasible** |
| 2 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1506 | +0.0000 | -0.1159 | 59% (69/117) | 43% (36/84) | 0.00% | `Infeasible` |
| 3 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0982 | -0.0524 | -0.1684 | 59% (69/117) | 43% (36/84) | 50.00% (max 100.00%) | `Infeasible` |
| 4 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1506 | -0.2665 | 28% (32/115) | 0% (0/83) | 0.00% | `Infeasible` |

#### 2.4.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | — | — | — | — |
| Track II · R2 From-Scratch | — | — | — | — |
| Track III · R3 Online Causal | — | — | — | — |
| Built-in Reference | `expert_equal_history` (`0.2415`) | `expert_equal_history` (`0.2415`) | `expert_equal_history` (`0.2665`) | `expert_equal_history` (100% (84/84)) |

## 3. Paired Statistical Comparisons (Known-Future Lift & Expert Comparison)

### 3.1 `greenhouse.control.climate@1`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 10 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Small_FutureCov` | Track I (Foundation) | `Infeasible` | 10 | +0.2741 | +0.2659 | [+0.2306, +0.3272] | [+0.2188, +0.3293] | 0.0020 | 10/0/0 |
| `Chronos2_FutureCov` | Track I (Foundation) | `Infeasible` | 10 | +0.2226 | +0.2162 | [+0.1840, +0.2679] | [+0.1784, +0.2668] | 0.0020 | 10/0/0 |
| `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `Infeasible` | 10 | +0.2226 | +0.2164 | [+0.1842, +0.2675] | [+0.1786, +0.2666] | 0.0020 | 10/0/0 |
| `Online_Control_Ridge` | Track III (R3 Online) | `Infeasible` | 10 | +0.1727 | +0.1704 | [+0.1341, +0.2137] | [+0.1350, +0.2105] | 0.0020 | 10/0/0 |
| `TiRex2_Multivar` | Track I (Foundation) | `Infeasible` | 10 | +0.1626 | +0.1568 | [+0.1279, +0.2013] | [+0.1253, +0.1999] | 0.0020 | 10/0/0 |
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
| `Chronos2_FutureCov` | Track I (Foundation) | `Infeasible` | 10 | +0.1365 | +0.1342 | [+0.1002, +0.1730] | [+0.1053, +0.1678] | 0.0020 | 10/0/0 |
| `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `Infeasible` | 10 | +0.1365 | +0.1344 | [+0.1006, +0.1736] | [+0.1054, +0.1675] | 0.0020 | 10/0/0 |
| `Online_Control_Ridge` | Track III (R3 Online) | `Infeasible` | 10 | +0.0866 | +0.0868 | [+0.0634, +0.1083] | [+0.0648, +0.1084] | 0.0020 | 10/0/0 |
| `TiRex2_Multivar` | Track I (Foundation) | `Infeasible` | 10 | +0.0765 | +0.0752 | [+0.0515, +0.1021] | [+0.0501, +0.1028] | 0.0020 | 10/0/0 |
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
| `TabICLv2_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.2077 | +0.2053 | [+0.1263, +0.3041] | [+0.1405, +0.2748] | 0.0312 | 6/0/0 |
| `TabPFNv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.1860 | +0.1783 | [+0.1059, +0.2902] | [+0.1195, +0.2524] | 0.0312 | 6/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.1821 | +0.1860 | [+0.0646, +0.3075] | [+0.0876, +0.2767] | 0.0312 | 6/0/0 |
| `CatBoost_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.1770 | +0.1763 | [+0.0826, +0.2700] | [+0.0963, +0.2576] | 0.0312 | 6/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1724 | +0.1476 | [+0.0879, +0.3427] | [+0.0759, +0.2688] | 0.0312 | 6/0/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.1589 | +0.1517 | [+0.1080, +0.2420] | [+0.1073, +0.2106] | 0.0312 | 6/0/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1566 | +0.1540 | [+0.0645, +0.2756] | [+0.0759, +0.2373] | 0.0312 | 6/0/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1520 | +0.1359 | [+0.0977, +0.2738] | [+0.0838, +0.2201] | 0.0312 | 6/0/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1505 | +0.1413 | [+0.0744, +0.2296] | [+0.0899, +0.2110] | 0.0312 | 6/0/0 |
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
| `TabICLv2_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.0915 | +0.0828 | [+0.0490, +0.1515] | [+0.0530, +0.1299] | 0.0312 | 6/0/0 |
| `TabPFNv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.0698 | +0.0631 | [+0.0287, +0.1376] | [+0.0268, +0.1127] | 0.0312 | 6/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.0659 | +0.0629 | [-0.0126, +0.1549] | [-0.0003, +0.1322] | 0.0625 | 5/1/0 |
| `CatBoost_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.0608 | +0.0614 | [+0.0049, +0.1251] | [+0.0057, +0.1159] | 0.0312 | 6/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0562 | +0.0402 | [+0.0093, +0.1901] | [-0.0170, +0.1293] | 0.0312 | 6/0/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | `Infeasible` | 6 | +0.0427 | +0.0422 | [-0.0075, +0.0894] | [+0.0092, +0.0762] | 0.0625 | 5/1/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0404 | +0.0363 | [-0.0127, +0.1230] | [-0.0158, +0.0966] | 0.1562 | 4/2/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0357 | +0.0268 | [-0.0123, +0.1212] | [-0.0114, +0.0829] | 0.0625 | 5/1/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0343 | +0.0371 | [-0.0028, +0.0770] | [-0.0052, +0.0737] | 0.0625 | 5/1/0 |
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

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1h/6h/24h) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.3642 | 0.5273 | 0.3968 | +0.2565 | 0.3383 / 0.4329 | 52% (12/23) | 67% (12/18) | 0.00% | `Infeasible` | 0.4395 / 0.4161 / 0.3348 | 1380.4s |
| 2 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3218 | 0.4279 | 0.3430 | +0.2027 | 0.2805 / 0.3658 | 52% (12/23) | 67% (12/18) | 0.00% | `Infeasible` | 0.3783 / 0.3580 / 0.2926 | 0.79s |
| 3 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3213 | 0.4285 | 0.3428 | +0.2024 | 0.2794 / 0.3662 | 52% (12/23) | 67% (12/18) | 0.00% | `Infeasible` | 0.3776 / 0.3581 / 0.2926 | 493.7s |
| 4 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2806 | 0.3580 | 0.2961 | +0.1558 | 0.2428 / 0.3096 | 70% (16/23) | 89% (16/18) | 0.01% | `Infeasible` | 0.3439 / 0.2905 / 0.2538 | 95.6s |
| 5 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.2676 | 0.3946 | 0.2930 | +0.1526 | 0.2404 / 0.3057 | 61% (14/23) | 67% (12/18) | 0.00% | `Infeasible` | 0.3395 / 0.2878 / 0.2517 | 282.2s |
| 6 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.2546 | 0.3259 | 0.2689 | +0.1286 | 0.2085 / 0.2973 | 52% (12/23) | 67% (12/18) | 0.23% | `Infeasible` | 0.3061 / 0.2802 / 0.2204 | 1764.7s |
| 7 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2525 | 0.2484 | 0.2517 | +0.1114 | 0.2007 / 0.2604 | 61% (14/23) | 78% (14/18) | 0.12% | `Infeasible` | 0.3075 / 0.2406 / 0.2069 | 1.41s |
| 8 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2365 ± 0.0002 | 0.3060 ± 0.0015 | 0.2504 ± 0.0003 | +0.1101 | 0.2063 / 0.2472 | 61% (14/23) | 78% (14/18) | 0.00% | `Infeasible` | 0.2961 / 0.2433 / 0.2119 | 888.0s |
| 9 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2399 ± 0.0006 | 0.2785 ± 0.0017 | 0.2476 ± 0.0006 | +0.1073 | 0.2065 / 0.2407 | 52% (12/23) | 67% (12/18) | 0.00% | `Infeasible` | 0.2906 / 0.2368 / 0.2154 | 1522.9s |
| 10 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2303 ± 0.0016 | 0.2797 ± 0.0014 | 0.2402 ± 0.0015 | +0.0998 | 0.1885 / 0.2518 | 67% (15/23) | 85% (15/18) | 0.00% | `Infeasible` | 0.2987 / 0.2142 / 0.2076 | 318.6s |
| 11 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2139 ± 0.0025 | 0.3103 ± 0.0007 | 0.2332 ± 0.0019 | +0.0929 | 0.1843 / 0.2455 | 46% (10/23) | 59% (10/18) | 0.00% | `Infeasible` | 0.3007 / 0.2174 / 0.1815 | 756.8s |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2147 | 0.2557 | 0.2229 | +0.0826 | 0.1853 / 0.2295 | 100% (23/23) | 100% (18/18) | 0.00% | **Gate-Feasible** | 0.2732 / 0.2139 / 0.1815 | 1.71s |
| 13 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2070 ± 0.0013 | 0.2629 ± 0.0047 | 0.2182 ± 0.0018 | +0.0779 | 0.1777 / 0.2152 | 45% (10/23) | 56% (10/18) | 0.00% | `Infeasible` | 0.2752 / 0.1971 / 0.1823 | 118.8s |
| 14 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2045 ± 0.0024 | 0.2632 ± 0.0013 | 0.2163 ± 0.0019 | +0.0759 | 0.1788 / 0.2092 | 33% (8/23) | 41% (7/18) | 0.00% | `Infeasible` | 0.2686 / 0.1980 / 0.1822 | 63.8s |
| 15 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2100 ± 0.0004 | 0.2413 ± 0.0008 | 0.2162 ± 0.0004 | +0.0759 | 0.1915 / 0.2067 | 48% (11/23) | 61% (11/18) | 0.00% | `Infeasible` | 0.2647 / 0.2008 / 0.1832 | 67.7s |
| 16 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2005 ± 0.0001 | 0.2579 ± 0.0048 | 0.2120 ± 0.0010 | +0.0717 | 0.1768 / 0.2047 | 30% (7/23) | 35% (6/18) | 0.00% | `Infeasible` | 0.2637 / 0.1931 / 0.1791 | 33.4s |
| 17 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2066 | 0.2010 | 0.2055 | +0.0652 | 0.1629 / 0.1965 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.3150 / 0.1718 / 0.1298 | 31.2s |
| 18 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.1989 | 0.1959 | 0.1983 | +0.0580 | 0.1595 / 0.1940 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2933 / 0.1689 / 0.1327 | 43.2s |
| 19 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.1832 | 0.1915 | 0.1849 | +0.0445 | 0.1436 / 0.1807 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2875 / 0.1541 / 0.1130 | 22.4s |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1767 | 0.1827 | 0.1779 | +0.0376 | 0.1406 / 0.1629 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2590 / 0.1407 / 0.1341 | 1.33s |
| 21 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1688 | 0.1827 | 0.1716 | +0.0313 | 0.1359 / 0.1594 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2489 / 0.1386 / 0.1273 | 0.49s |
| 22 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1669 | 0.1669 | 0.1669 | +0.0265 | 0.1333 / 0.1617 | 22% (5/23) | 0% (0/18) | 0.02% | `Infeasible` | 0.2458 / 0.1352 / 0.1196 | 0.93s |
| 23 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.1648 | 0.1593 | 0.1637 | +0.0234 | 0.1251 / 0.1542 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2704 / 0.1229 / 0.0978 | 67.1s |
| 24 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1393 | 0.1446 | 0.1403 | +0.0000 | 0.1020 / 0.1358 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2177 / 0.1099 / 0.0933 | 1.43s |
| 25 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1346 | 0.1215 | 0.1320 | -0.0083 | 0.0755 / 0.1271 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2350 / 0.0965 / 0.0646 | 123.7s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1241 | 0.1396 | 0.1272 | -0.0131 | 0.0786 / 0.1475 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.2049 / 0.0907 / 0.0859 | 1.19s |
| 27 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1063 | 0.0960 | 0.1043 | -0.0361 | 0.0814 / 0.1176 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.1437 / 0.0843 / 0.0847 | 1.43s |
| 28 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.0927 ± 0.0001 | 0.1031 ± 0.0042 | 0.0948 ± 0.0009 | -0.0455 | 0.0236 / 0.1382 | 96% (22/23) | 100% (18/18) | 0.01% | **Gate-Feasible** | 0.2070 / 0.0650 / 0.0124 | 214.5s |
| 29 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.0863 ± 0.0059 | 0.0932 ± 0.0058 | 0.0876 ± 0.0049 | -0.0527 | 0.0441 / 0.1017 | 59% (14/23) | 50% (9/18) | 0.00% | `Infeasible` | 0.1814 / 0.0459 / 0.0357 | 304.6s |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1403 | 0.0000 / 0.0000 | 22% (5/23) | 0% (0/18) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 15.4s |

#### Per-Episode Scores (`*` = holdout)

| Method | AiCU | DeepGreens | Croperators | iGrow | Sonoma* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_FutureCov` | 0.3683 | 0.4557 | 0.3785 | 0.2542 | 0.5273 |
| `Online_Chronos2_Future_BiasCal` | 0.3209 | 0.4036 | 0.3385 | 0.2242 | 0.4279 |
| `Chronos2_FutureCov` | 0.3203 | 0.4030 | 0.3378 | 0.2241 | 0.4285 |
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

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1h/6h/24h) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4716 | 0.3878 | 0.4549 | +0.2916 | 0.4342 / 0.4610 | 58% (14/24) | 68% (13/19) | 0.00% | `Infeasible` | 0.5393 / 0.4557 / 0.3696 | 2134.9s |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.4189 | 0.3545 | 0.4061 | +0.2428 | 0.3880 / 0.3915 | 58% (14/24) | 58% (11/19) | 0.00% | `Infeasible` | 0.4853 / 0.4070 / 0.3259 | 726.7s |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.4185 | 0.3546 | 0.4058 | +0.2425 | 0.3877 / 0.3917 | 58% (14/24) | 58% (11/19) | 0.00% | `Infeasible` | 0.4843 / 0.4070 / 0.3259 | 1.12s |
| 4 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3799 | 0.2460 | 0.3531 | +0.1899 | 0.3420 / 0.3628 | 62% (15/24) | 79% (15/19) | 0.04% | `Infeasible` | 0.4406 / 0.3657 / 0.2532 | 2545.8s |
| 5 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3584 | 0.3309 | 0.3529 | +0.1897 | 0.3319 / 0.3740 | 67% (16/24) | 79% (15/19) | 0.05% | `Infeasible` | 0.4453 / 0.3294 / 0.2840 | 142.9s |
| 6 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3360 | 0.3350 | 0.3358 | +0.1726 | 0.3173 / 0.3430 | 67% (16/24) | 84% (16/19) | 0.00% | `Infeasible` | 0.4301 / 0.3037 / 0.2736 | 431.7s |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3372 ± 0.0006 | 0.3038 ± 0.0017 | 0.3305 ± 0.0002 | +0.1673 | 0.3106 / 0.3411 | 75% (18/24) | 68% (13/19) | 0.00% | `Infeasible` | 0.4142 / 0.3109 / 0.2665 | 1941.1s |
| 8 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3296 ± 0.0005 | 0.3019 ± 0.0012 | 0.3240 ± 0.0004 | +0.1608 | 0.3043 / 0.3305 | 88% (21/24) | 84% (16/19) | 0.00% | **Gate-Feasible** | 0.4225 / 0.3064 / 0.2432 | 1359.0s |
| 9 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2717 ± 0.0001 | 0.2694 ± 0.0011 | 0.2712 ± 0.0002 | +0.1080 | 0.2520 / 0.2584 | 85% (20/24) | 93% (18/19) | 0.00% | **Gate-Feasible** | 0.3837 / 0.2163 / 0.2137 | 433.8s |
| 10 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2764 | 0.2407 | 0.2693 | +0.1061 | 0.2653 / 0.2216 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | 0.4191 / 0.2143 / 0.1744 | 44.5s |
| 11 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2536 | 0.2835 | 0.2596 | +0.0964 | 0.2358 / 0.2696 | 79% (19/24) | 89% (17/19) | 0.09% | **Gate-Feasible** | 0.3911 / 0.2089 / 0.1788 | 1.76s |
| 12 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2597 | 0.2280 | 0.2534 | +0.0902 | 0.2491 / 0.2093 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | 0.3935 / 0.2039 / 0.1628 | 25.3s |
| 13 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2572 ± 0.0008 | 0.2364 ± 0.0010 | 0.2530 ± 0.0008 | +0.0898 | 0.2368 / 0.2292 | 83% (20/24) | 79% (15/19) | 0.02% | **Gate-Feasible** | 0.3721 / 0.1944 / 0.1927 | 79.9s |
| 14 | `expert_equal_history` | Built-in | `R2_static` | 0.2546 | 0.2464 | 0.2529 | +0.0897 | 0.2368 / 0.2308 | 100% (24/24) | 100% (19/19) | 0.00% | **Gate-Feasible** | 0.3558 / 0.2044 / 0.1986 | 2.16s |
| 15 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2502 ± 0.0011 | 0.2554 ± 0.0022 | 0.2513 ± 0.0006 | +0.0881 | 0.2337 / 0.2147 | 71% (17/24) | 81% (15/19) | 0.01% | **Gate-Feasible** | 0.3619 / 0.1929 / 0.1990 | 1315.1s |
| 16 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2566 | 0.2251 | 0.2503 | +0.0871 | 0.2456 / 0.2004 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | 0.3943 / 0.1875 / 0.1691 | 19.8s |
| 17 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2510 ± 0.0031 | 0.2297 ± 0.0041 | 0.2467 ± 0.0033 | +0.0835 | 0.2295 / 0.2229 | 78% (19/24) | 79% (15/19) | 0.00% | **Gate-Feasible** | 0.3685 / 0.1862 / 0.1854 | 125.5s |
| 18 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2523 | 0.2135 | 0.2445 | +0.0813 | 0.2382 / 0.1963 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | 0.3827 / 0.1864 / 0.1644 | 89.4s |
| 19 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2479 | 0.2040 | 0.2391 | +0.0759 | 0.2312 / 0.2021 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | 0.3700 / 0.1808 / 0.1666 | 1.71s |
| 20 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2405 ± 0.0011 | 0.2306 ± 0.0023 | 0.2385 ± 0.0007 | +0.0753 | 0.2227 / 0.2200 | 75% (18/24) | 70% (13/19) | 0.00% | **Gate-Feasible** | 0.3640 / 0.1728 / 0.1787 | 65.8s |
| 21 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2311 ± 0.0015 | 0.2305 ± 0.0003 | 0.2310 ± 0.0012 | +0.0678 | 0.2148 / 0.2127 | 69% (17/24) | 61% (12/19) | 0.00% | `Infeasible` | 0.3539 / 0.1697 / 0.1693 | 36.9s |
| 22 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.2298 | 0.1830 | 0.2204 | +0.0572 | 0.2074 / 0.1880 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | 0.3619 / 0.1632 / 0.1362 | 158.1s |
| 23 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2255 | 0.1822 | 0.2168 | +0.0536 | 0.2121 / 0.1826 | 21% (5/24) | 0% (0/19) | 0.04% | `Infeasible` | 0.3657 / 0.1561 / 0.1285 | 0.61s |
| 24 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2056 | 0.2034 | 0.2051 | +0.0419 | 0.1987 / 0.1709 | 21% (5/24) | 0% (0/19) | 0.06% | `Infeasible` | 0.3543 / 0.1312 / 0.1299 | 1.14s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1660 | 0.1519 | 0.1632 | +0.0000 | 0.1621 / 0.1071 | 21% (5/24) | 0% (0/19) | 0.02% | `Infeasible` | 0.2995 / 0.0899 / 0.1002 | 1.84s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1447 | 0.1549 | 0.1468 | -0.0164 | 0.1429 / 0.1127 | 21% (5/24) | 0% (0/19) | 0.04% | `Infeasible` | 0.3048 / 0.0549 / 0.0806 | 1.16s |
| 27 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1215 ± 0.0005 | 0.1499 ± 0.0041 | 0.1272 ± 0.0005 | -0.0360 | 0.1088 / 0.1204 | 88% (21/24) | 89% (17/19) | 0.01% | **Gate-Feasible** | 0.3011 / 0.0410 / 0.0395 | 203.9s |
| 28 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1183 ± 0.0040 | 0.1359 ± 0.0030 | 0.1218 ± 0.0037 | -0.0414 | 0.1107 / 0.1121 | 44% (11/24) | 35% (7/19) | 0.03% | `Infeasible` | 0.2847 / 0.0369 / 0.0439 | 472.6s |
| 29 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1124 | 0.1058 | 0.1111 | -0.0521 | 0.1115 / 0.0932 | 21% (5/24) | 0% (0/19) | 0.00% | `Infeasible` | 0.2059 / 0.0547 / 0.0726 | 1.84s |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1632 | 0.0000 / 0.0000 | 18% (4/22) | 0% (0/18) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 26.0s |

#### Per-Episode Scores (`*` = holdout)

| Method | AICU | Digilog | IUACAAS | TheAutomators | Automatoes* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_FutureCov` | 0.3898 | 0.4850 | 0.4377 | 0.5741 | 0.3878 |
| `Chronos2_FutureCov` | 0.3417 | 0.4409 | 0.3909 | 0.5023 | 0.3545 |
| `Online_Chronos2_Future_BiasCal` | 0.3415 | 0.4403 | 0.3907 | 0.5017 | 0.3546 |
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

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1d/2d/3d) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2906 ± 0.0002 | 0.4047 ± 0.0006 | 0.3286 ± 0.0001 | +0.1600 | 0.2301 / 0.5437 | 71% (34/48) | 58% (19/33) | 0.00% | `Infeasible` | 0.3055 / 0.3561 / 0.3242 | 9981.7s |
| 2 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2804 ± 0.0040 | 0.3703 ± 0.0020 | 0.3103 ± 0.0031 | +0.1418 | 0.2077 / 0.5240 | 76% (36/48) | 65% (21/33) | 0.00% | `Infeasible` | 0.2746 / 0.3416 / 0.3148 | 116.7s |
| 3 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2686 ± 0.0001 | 0.3863 ± 0.0010 | 0.3078 ± 0.0004 | +0.1393 | 0.2064 / 0.5160 | 74% (35/48) | 62% (20/33) | 0.00% | `Infeasible` | 0.2881 / 0.3354 / 0.3000 | 118.9s |
| 4 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2480 | 0.3594 | 0.2851 | +0.1165 | 0.1752 / 0.5014 | 75% (36/48) | 64% (21/33) | 0.00% | `Infeasible` | 0.2582 / 0.3140 / 0.2832 | 5.66s |
| 5 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.2515 ± 0.0008 | 0.3429 ± 0.0016 | 0.2820 ± 0.0008 | +0.1134 | 0.1806 / 0.4755 | 47% (23/48) | 23% (8/33) | 0.00% | `Infeasible` | 0.2639 / 0.3057 / 0.2763 | 32.5s |
| 6 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2459 | 0.3512 | 0.2810 | +0.1124 | 0.1699 / 0.5053 | 83% (40/48) | 76% (25/33) | 0.00% | **Gate-Feasible** | 0.2542 / 0.3010 / 0.2877 | 30.1s |
| 7 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2520 ± 0.0038 | 0.3385 ± 0.0049 | 0.2808 ± 0.0036 | +0.1123 | 0.1758 / 0.4950 | 79% (38/48) | 70% (23/33) | 0.00% | `Infeasible` | 0.2459 / 0.3188 / 0.2778 | 411.4s |
| 8 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2402 ± 0.0011 | 0.3588 ± 0.0006 | 0.2797 ± 0.0009 | +0.1111 | 0.1763 / 0.4914 | 54% (26/48) | 33% (11/33) | 0.00% | `Infeasible` | 0.2500 / 0.3208 / 0.2683 | 464.0s |
| 9 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2497 ± 0.0021 | 0.3369 ± 0.0025 | 0.2788 ± 0.0013 | +0.1102 | 0.1811 / 0.4789 | 97% (47/48) | 96% (32/33) | 0.00% | **Gate-Feasible** | 0.2512 / 0.3140 / 0.2710 | 289.1s |
| 10 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2533 | 0.3213 | 0.2759 | +0.1074 | 0.1755 / 0.4741 | 98% (47/48) | 97% (32/33) | 0.00% | **Gate-Feasible** | 0.2429 / 0.3122 / 0.2727 | 5.67s |
| 11 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2409 | 0.3407 | 0.2742 | +0.1056 | 0.1613 / 0.5076 | 88% (42/48) | 82% (27/33) | 0.00% | **Gate-Feasible** | 0.2449 / 0.2958 / 0.2819 | 11.6s |
| 12 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2354 | 0.3432 | 0.2713 | +0.1027 | 0.1478 / 0.5200 | 60% (29/48) | 42% (14/33) | 0.00% | `Infeasible` | 0.2320 / 0.3033 / 0.2786 | 2.01s |
| 13 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2344 | 0.3383 | 0.2691 | +0.1005 | 0.1569 / 0.4953 | 92% (44/48) | 88% (29/33) | 0.00% | **Gate-Feasible** | 0.2418 / 0.2877 / 0.2777 | 2.27s |
| 14 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2384 ± 0.0052 | 0.3233 ± 0.0107 | 0.2667 ± 0.0058 | +0.0982 | 0.1602 / 0.4817 | 81% (39/48) | 73% (24/33) | 0.00% | **Gate-Feasible** | 0.2421 / 0.3079 / 0.2503 | 433.0s |
| 15 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2352 ± 0.0008 | 0.3211 ± 0.0013 | 0.2638 ± 0.0003 | +0.0952 | 0.1628 / 0.4619 | 93% (45/48) | 90% (30/33) | 0.00% | **Gate-Feasible** | 0.2371 / 0.2986 / 0.2557 | 23.7s |
| 16 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.2302 ± 0.0010 | 0.3264 ± 0.0030 | 0.2623 ± 0.0005 | +0.0937 | 0.1666 / 0.4522 | 73% (35/48) | 61% (20/33) | 0.00% | `Infeasible` | 0.2453 / 0.2968 / 0.2448 | 67.8s |
| 17 | `expert_equal_history` | Built-in | `R2_static` | 0.2264 | 0.3336 | 0.2621 | +0.0936 | 0.1537 / 0.4767 | 100% (48/48) | 100% (33/33) | 0.00% | **Gate-Feasible** | 0.2171 / 0.2918 / 0.2776 | 1.23s |
| 18 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2396 ± 0.0000 | 0.3052 ± 0.0017 | 0.2615 ± 0.0006 | +0.0929 | 0.1386 / 0.5184 | 73% (35/48) | 61% (20/33) | 0.00% | `Infeasible` | 0.2322 / 0.2936 / 0.2587 | 28.0s |
| 19 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2360 ± 0.0011 | 0.3123 ± 0.0008 | 0.2614 ± 0.0009 | +0.0929 | 0.1618 / 0.4586 | 96% (46/48) | 94% (31/33) | 0.00% | **Gate-Feasible** | 0.2340 / 0.2986 / 0.2517 | 18.6s |
| 20 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2391 ± 0.0016 | 0.2952 ± 0.0070 | 0.2578 ± 0.0032 | +0.0892 | 0.1405 / 0.4836 | 85% (41/48) | 79% (26/33) | 0.00% | **Gate-Feasible** | 0.2243 / 0.2946 / 0.2544 | 399.2s |
| 21 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2230 ± 0.0002 | 0.3204 ± 0.0003 | 0.2554 ± 0.0003 | +0.0869 | 0.1544 / 0.4610 | 55% (26/48) | 34% (11/33) | 0.00% | `Infeasible` | 0.2424 / 0.3016 / 0.2223 | 32.6s |
| 22 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.2244 ± 0.0019 | 0.3142 ± 0.0022 | 0.2544 ± 0.0017 | +0.0858 | 0.1550 / 0.4534 | 76% (36/48) | 65% (21/33) | 0.00% | `Infeasible` | 0.2317 / 0.2919 / 0.2395 | 70.6s |
| 23 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2248 | 0.3067 | 0.2521 | +0.0835 | 0.1286 / 0.5016 | 77% (37/48) | 67% (22/33) | 0.00% | `Infeasible` | 0.2283 / 0.2810 / 0.2471 | 5.19s |
| 24 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2187 ± 0.0049 | 0.2722 ± 0.0061 | 0.2365 ± 0.0022 | +0.0679 | 0.1274 / 0.4544 | 76% (37/48) | 65% (22/33) | 0.00% | `Infeasible` | 0.1964 / 0.2688 / 0.2444 | 124.4s |
| 25 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.1993 | 0.2953 | 0.2313 | +0.0627 | 0.1006 / 0.4891 | 40% (19/48) | 12% (4/33) | 0.00% | `Infeasible` | 0.2253 / 0.2559 / 0.2127 | 135.8s |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1495 | 0.2067 | 0.1686 | +0.0000 | 0.0994 / 0.2766 | 69% (33/48) | 55% (18/33) | 0.00% | `Infeasible` | 0.1021 / 0.2033 / 0.2003 | 0.68s |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1015 | 0.1356 | 0.1129 | -0.0557 | 0.0538 / 0.2162 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | 0.0880 / 0.1273 / 0.1234 | 0.48s |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0945 | 0.0923 | 0.0938 | -0.0748 | 0.0555 / 0.1617 | 69% (33/48) | 55% (18/33) | 100.00% | `Infeasible` | 0.0559 / 0.1063 / 0.1191 | 0.51s |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1686 | 0.0000 / 0.0000 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 0.43s |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0804 | -0.0934 | -0.0847 | -0.2533 | -0.0237 / -0.1405 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | -0.0839 / -0.0922 / -0.0780 | 18.2s |

#### Per-Episode Scores (`*` = holdout)

| Method | B1_POOLED | B1_OOD_A | B1_OOD_B* |
|---|---:|---:|---:|
| `TabICLv2_Online` | 0.3005 | 0.2806 | 0.4047 |
| `TabPFNv2_Pooled` | 0.3004 | 0.2603 | 0.3703 |
| `TabICLv2_Pooled` | 0.2749 | 0.2623 | 0.3863 |
| `MAR1_Gompertz_Pulse` | 0.2276 | 0.2683 | 0.3594 |
| `Pooled_ET_Residual` | 0.2607 | 0.2423 | 0.3429 |
| `MDR_SMap_EN` | 0.2546 | 0.2371 | 0.3512 |
| `CatBoost_Online` | 0.2671 | 0.2369 | 0.3385 |
| `ExtraTrees_Online` | 0.2613 | 0.2190 | 0.3588 |
| `TabM_Pooled` | 0.2707 | 0.2288 | 0.3369 |
| `Pooled_Ridge` | 0.2545 | 0.2520 | 0.3213 |
| `EDM_SMap` | 0.2434 | 0.2385 | 0.3407 |
| `SVR_RBF` | 0.2530 | 0.2178 | 0.3432 |
| `Huber_a10` | 0.2445 | 0.2243 | 0.3383 |
| `RealMLP_Pooled` | 0.2580 | 0.2189 | 0.3233 |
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

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1d/2d/3d) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3683 ± 0.0008 | 0.3118 ± 0.0009 | 0.3495 ± 0.0002 | +0.2553 | 0.2909 / 0.4980 | 76% (32/42) | 67% (20/30) | 0.00% | `Infeasible` | 0.2902 / 0.3467 / 0.4115 | 16454.5s |
| 2 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3743 ± 0.0018 | 0.2934 ± 0.0008 | 0.3473 ± 0.0011 | +0.2531 | 0.2826 / 0.4963 | 58% (24/42) | 41% (12/30) | 0.00% | `Infeasible` | 0.2995 / 0.3518 / 0.3906 | 267.0s |
| 3 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3555 ± 0.0022 | 0.2965 ± 0.0015 | 0.3359 ± 0.0014 | +0.2417 | 0.2859 / 0.4747 | 74% (32/42) | 63% (20/30) | 0.00% | `Infeasible` | 0.2840 / 0.3392 / 0.3844 | 236.9s |
| 4 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.3649 ± 0.0013 | 0.2468 ± 0.0015 | 0.3255 ± 0.0007 | +0.2313 | 0.2626 / 0.4582 | 56% (24/42) | 38% (12/30) | 0.00% | `Infeasible` | 0.2587 / 0.3431 / 0.3748 | 42.0s |
| 5 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3479 ± 0.0089 | 0.2775 ± 0.0025 | 0.3244 ± 0.0054 | +0.2302 | 0.2632 / 0.4809 | 71% (30/42) | 59% (18/30) | 0.00% | `Infeasible` | 0.2768 / 0.3221 / 0.3742 | 184.2s |
| 6 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3372 ± 0.0015 | 0.2532 ± 0.0080 | 0.3092 ± 0.0024 | +0.2150 | 0.2378 / 0.4712 | 71% (29/42) | 59% (17/30) | 0.00% | `Infeasible` | 0.2659 / 0.3135 / 0.3482 | 598.1s |
| 7 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.3096 | 0.2529 | 0.2907 | +0.1966 | 0.2230 / 0.4543 | 90% (38/42) | 87% (26/30) | 0.00% | **Gate-Feasible** | 0.2530 / 0.3104 / 0.3087 | 3.97s |
| 8 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.3098 ± 0.0001 | 0.2505 ± 0.0012 | 0.2901 ± 0.0003 | +0.1959 | 0.2399 / 0.4224 | 79% (33/42) | 70% (21/30) | 0.00% | **Gate-Feasible** | 0.2474 / 0.2964 / 0.3264 | 88.6s |
| 9 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.3162 ± 0.0008 | 0.2304 ± 0.0032 | 0.2876 ± 0.0015 | +0.1934 | 0.2218 / 0.4323 | 70% (30/42) | 58% (18/30) | 0.00% | `Infeasible` | 0.2464 / 0.2911 / 0.3253 | 79.6s |
| 10 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3105 ± 0.0010 | 0.2337 ± 0.0042 | 0.2849 ± 0.0016 | +0.1908 | 0.2170 / 0.4471 | 83% (35/42) | 77% (23/30) | 0.00% | **Gate-Feasible** | 0.2462 / 0.2991 / 0.3095 | 453.3s |
| 11 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3112 ± 0.0016 | 0.2280 ± 0.0018 | 0.2834 ± 0.0014 | +0.1893 | 0.2188 / 0.4271 | 83% (35/42) | 77% (23/30) | 0.00% | **Gate-Feasible** | 0.2389 / 0.2904 / 0.3210 | 22.9s |
| 12 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2945 ± 0.0068 | 0.2595 ± 0.0036 | 0.2828 ± 0.0057 | +0.1886 | 0.2087 / 0.4453 | 60% (25/42) | 44% (13/30) | 0.00% | `Infeasible` | 0.2691 / 0.2829 / 0.2964 | 39.9s |
| 13 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3068 ± 0.0020 | 0.2275 ± 0.0020 | 0.2804 ± 0.0013 | +0.1862 | 0.2167 / 0.4236 | 71% (30/42) | 60% (18/30) | 0.00% | `Infeasible` | 0.2280 / 0.2865 / 0.3266 | 31.7s |
| 14 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2977 ± 0.0010 | 0.2229 ± 0.0017 | 0.2728 ± 0.0012 | +0.1786 | 0.1949 / 0.4608 | 75% (31/42) | 66% (19/30) | 0.00% | `Infeasible` | 0.2025 / 0.2747 / 0.3411 | 175.9s |
| 15 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3006 ± 0.0205 | 0.2121 ± 0.0307 | 0.2711 ± 0.0075 | +0.1769 | 0.1866 / 0.4377 | 90% (38/42) | 87% (26/30) | 0.00% | **Gate-Feasible** | 0.2271 / 0.2929 / 0.2933 | 594.3s |
| 16 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2822 | 0.2252 | 0.2632 | +0.1690 | 0.1866 / 0.4403 | 86% (36/42) | 80% (24/30) | 0.00% | **Gate-Feasible** | 0.2329 / 0.2794 / 0.2773 | 40.7s |
| 17 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2885 ± 0.0179 | 0.1875 ± 0.0254 | 0.2548 ± 0.0078 | +0.1606 | 0.1774 / 0.4149 | 78% (33/42) | 69% (21/30) | 0.00% | `Infeasible` | 0.2055 / 0.2763 / 0.2826 | 177.2s |
| 18 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2845 | 0.1953 | 0.2547 | +0.1606 | 0.1717 / 0.4503 | 88% (37/42) | 83% (25/30) | 0.00% | **Gate-Feasible** | 0.2038 / 0.2709 / 0.2895 | 20.9s |
| 19 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2507 | 0.2521 | 0.2512 | +0.1570 | 0.1808 / 0.4361 | 90% (38/42) | 87% (26/30) | 0.00% | **Gate-Feasible** | 0.2324 / 0.2500 / 0.2711 | 5.97s |
| 20 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2662 | 0.2162 | 0.2495 | +0.1554 | 0.1646 / 0.4254 | 95% (40/42) | 93% (28/30) | 0.00% | **Gate-Feasible** | 0.2166 / 0.2654 / 0.2667 | 5.57s |
| 21 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2586 | 0.2214 | 0.2462 | +0.1520 | 0.1584 / 0.4276 | 69% (29/42) | 57% (17/30) | 0.00% | `Infeasible` | 0.2480 / 0.2517 / 0.2389 | 254.2s |
| 22 | `expert_equal_history` | Built-in | `R2_static` | 0.2343 | 0.2305 | 0.2330 | +0.1388 | 0.1469 / 0.4329 | 100% (42/42) | 100% (30/30) | 0.00% | **Gate-Feasible** | 0.1935 / 0.2376 / 0.2679 | 1.05s |
| 23 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2458 | 0.1873 | 0.2263 | +0.1321 | 0.1219 / 0.4129 | 86% (36/42) | 80% (24/30) | 0.00% | **Gate-Feasible** | 0.1865 / 0.2452 / 0.2472 | 7.50s |
| 24 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2540 ± 0.0000 | 0.1314 ± 0.0000 | 0.2131 ± 0.0000 | +0.1190 | 0.1245 / 0.4308 | 81% (34/42) | 73% (22/30) | 0.00% | **Gate-Feasible** | 0.1376 / 0.2291 / 0.2727 | 42.8s |
| 25 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2113 | 0.1849 | 0.2025 | +0.1083 | 0.1265 / 0.3880 | 62% (26/42) | 47% (14/30) | 0.00% | `Infeasible` | 0.1383 / 0.2221 / 0.2471 | 2.59s |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.0917 | 0.0992 | 0.0942 | +0.0000 | 0.0561 / 0.1727 | 71% (30/42) | 60% (18/30) | 0.00% | `Infeasible` | 0.0696 / 0.0826 / 0.1304 | 1.01s |
| 27 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0769 | 0.0985 | 0.0841 | -0.0101 | 0.0671 / 0.1040 | 71% (30/42) | 60% (18/30) | 100.00% | `Infeasible` | 0.0658 / 0.0827 / 0.1038 | 0.83s |
| 28 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0599 | 0.0779 | 0.0659 | -0.0283 | 0.0643 / 0.0742 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | 0.0589 / 0.0664 / 0.0723 | 0.30s |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.0942 | 0.0000 / 0.0000 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 0.78s |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0650 | -0.0722 | -0.0674 | -0.1616 | -0.0510 / -0.0777 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | -0.0682 / -0.0758 / -0.0582 | 18.8s |

#### Per-Episode Scores (`*` = holdout)

| Method | B2_POOLED | B2_OOD_A | B2_OOD_B* |
|---|---:|---:|---:|
| `TabICLv2_Online` | 0.3410 | 0.3957 | 0.3118 |
| `ExtraTrees_Online` | 0.3444 | 0.4041 | 0.2934 |
| `CatBoost_Online` | 0.3070 | 0.4041 | 0.2965 |
| `Pooled_ET_Residual` | 0.3796 | 0.3502 | 0.2468 |
| `TabPFNv2_Pooled` | 0.3271 | 0.3686 | 0.2775 |
| `RealMLP_Pooled` | 0.3125 | 0.3619 | 0.2532 |
| `Pooled_Ridge` | 0.3108 | 0.3085 | 0.2529 |
| `CatBoost_Pooled_Huber` | 0.2544 | 0.3653 | 0.2505 |
| `CatBoost_Pooled_RMSE` | 0.2596 | 0.3729 | 0.2304 |
| `TabM_Pooled` | 0.2665 | 0.3546 | 0.2337 |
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
