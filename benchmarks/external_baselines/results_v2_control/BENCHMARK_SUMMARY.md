# EcologyRSI-DSH External Baselines — Control World Model (v2 / Schema v3) Summary

> **Generated (UTC)**: `2026-12-16T03:01:16Z` | **Protocol**: `v2` (`ecogym.external_baseline/3`) | **Stage**: `model_selection` (strict zero-leakage; sealed `validation` / `final_test` untouched) | **Hardware observed**: CPU (Apple M2 Max, 12 cores), CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores), GPU (NVIDIA L4 (22.0GB))

## 1. Result Inventory & Coverage Audit (Phase 1 Control World Model)

| Dataset | Primary Suite | Full Valid (`ok`, 100% cov) | Smoke / Partial (`ok` subset) | Skipped / Error | Total JSONs |
|---|---|---:|---:|---:|---:|
| `agc_cucumber_2018_v2` | `greenhouse.control.climate@1` | 30 | 0 | 0 | 30 |
| `agc_tomato_2019_v2` | `greenhouse.control.climate@1` | 30 | 0 | 0 | 30 |
| `microcosm_algae_b1_2026_v2` | `microcosm.control.world_model@1` | 29 | 0 | 1 | 30 |
| `microcosm_algae_b2_2026_v2` | `microcosm.control.world_model@1` | 29 | 0 | 0 | 29 |

## 2. Control World Model Suite Leaderboards (Accuracy, Strata, Counterfactual Probes & Physics)

> **Evaluation Axes**: **Bounded Symmetric RMSE Skill** (Train / Holdout / All) · **Δ vs `past_only_eq`** (Known-Future Conditioning Lift over past-only expert) · **Strata** (`routine` vs `override` on Greenhouse; `routine` vs `override` dilution-shock on Microcosm) · **Counterfactual Probe Pass Rate** (causal intervention fidelity) · **Pre-Clip Diagnostic Violation Rate** (lower is better; 0.00% = zero physical violations).

### 2.1 Suite `greenhouse.control.climate@1` (8 train + 2 holdout)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Override | Probes | Pre-Clip Viol | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4154 | 0.4581 | 0.4239 | +0.2724 | 0.3952 / 0.4252 | 47% (23/49) | 0.00% | 3581.9s |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3678 | 0.3918 | 0.3726 | +0.2211 | 0.3372 / 0.3641 | 41% (20/49) | 0.00% | 1186.9s |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` | 0.3678 | 0.3915 | 0.3726 | +0.2211 | 0.3377 / 0.3638 | 41% (20/49) | 0.00% | 1.63s |
| 4 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` | 0.3172 | 0.3444 | 0.3226 | +0.1711 | 0.2923 / 0.3287 | 67% (33/49) | 0.05% | 58.6s |
| 5 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3007 | 0.3646 | 0.3135 | +0.1620 | 0.2827 / 0.3123 | 51% (25/49) | 0.00% | 756.6s |
| 6 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3123 | 0.2509 | 0.3000 | +0.1485 | 0.2767 / 0.2997 | 53% (26/49) | 0.14% | 4320.1s |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | 0.2876 ± 0.0003 | 0.2904 ± 0.0010 | 0.2882 ± 0.0001 | +0.1367 | 0.2649 / 0.2795 | 41% (20/49) | 0.00% | 583.4s |
| 8 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` | 0.2814 ± 0.0005 | 0.3046 ± 0.0009 | 0.2860 ± 0.0006 | +0.1345 | 0.2609 / 0.2754 | 53% (26/49) | 0.00% | 737.3s |
| 9 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2498 ± 0.0012 | 0.2750 ± 0.0005 | 0.2549 ± 0.0009 | +0.1034 | 0.2264 / 0.2431 | 65% (32/49) | 0.00% | 749.6s |
| 10 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2505 | 0.2655 | 0.2535 | +0.1020 | 0.2220 / 0.2528 | 67% (33/49) | 0.09% | 1.07s |
| 11 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2310 ± 0.0012 | 0.2820 ± 0.0012 | 0.2412 ± 0.0008 | +0.0897 | 0.2155 / 0.2138 | 49% (24/49) | 0.00% | 1755.7s |
| 12 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2417 | 0.2207 | 0.2375 | +0.0860 | 0.2208 / 0.2018 | 39% (19/49) | 0.00% | 74.6s |
| 13 | `expert_equal_history` | Built-in | `R2_static` | 0.2321 | 0.2512 | 0.2359 | +0.0844 | 0.2119 / 0.2252 | 100% (49/49) | 0.00% | 1.00s |
| 14 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2336 ± 0.0003 | 0.2378 ± 0.0007 | 0.2344 ± 0.0004 | +0.0829 | 0.2196 / 0.2074 | 55% (27/49) | 0.01% | 63.5s |
| 15 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2288 ± 0.0014 | 0.2483 ± 0.0014 | 0.2327 ± 0.0009 | +0.0812 | 0.2116 / 0.2091 | 57% (28/49) | 0.00% | 136.8s |
| 16 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2214 ± 0.0007 | 0.2461 ± 0.0005 | 0.2264 ± 0.0007 | +0.0749 | 0.2049 / 0.2058 | 47% (23/49) | 0.00% | 138.3s |
| 17 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2279 | 0.2103 | 0.2244 | +0.0729 | 0.2081 / 0.1899 | 39% (19/49) | 0.00% | 61.2s |
| 18 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2160 ± 0.0006 | 0.2436 ± 0.0029 | 0.2215 ± 0.0002 | +0.0700 | 0.2013 / 0.2005 | 45% (22/49) | 0.00% | 67.7s |
| 19 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2216 | 0.2094 | 0.2192 | +0.0677 | 0.2016 / 0.1893 | 39% (19/49) | 0.00% | 42.2s |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | 0.2125 | 0.1931 | 0.2086 | +0.0571 | 0.1916 / 0.1776 | 39% (19/49) | 0.00% | 0.72s |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2087 | 0.1863 | 0.2042 | +0.0527 | 0.1878 / 0.1680 | 39% (19/49) | 0.00% | 158.7s |
| 22 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1973 | 0.1820 | 0.1943 | +0.0428 | 0.1793 / 0.1669 | 39% (19/49) | 0.02% | 0.43s |
| 23 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1860 | 0.1849 | 0.1858 | +0.0343 | 0.1712 / 0.1605 | 39% (19/49) | 0.04% | 0.73s |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1825 | 0.1521 | 0.1764 | +0.0249 | 0.1499 / 0.1509 | 39% (19/49) | 0.00% | 418.5s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1524 | 0.1479 | 0.1515 | +0.0000 | 0.1357 / 0.1195 | 39% (19/49) | 0.01% | 0.76s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1344 | 0.1470 | 0.1369 | -0.0146 | 0.1149 / 0.1234 | 39% (19/49) | 0.02% | 0.76s |
| 27 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1078 ± 0.0025 | 0.1163 ± 0.0046 | 0.1095 ± 0.0024 | -0.0420 | 0.0887 / 0.1066 | 24% (12/49) | 0.05% | 759.6s |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1094 | 0.1007 | 0.1076 | -0.0438 | 0.0979 / 0.1000 | 39% (19/49) | 0.00% | 0.74s |
| 29 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | -0.0023 ± 0.0023 | 0.0556 ± 0.0005 | 0.0093 ± 0.0018 | -0.1422 | -0.0349 / 0.0566 | 35% (17/49) | 1.10% | 123.7s |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1515 | 0.0000 / 0.0000 | 38% (18/47) | 0.00% | 0.64s |

#### 2.1.A Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes | Pre-Clip Viol |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | 0.4581 | +0.3102 | +0.2069 | 47% (23/49) | 0.00% |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | 0.3918 | +0.2439 | +0.1406 | 41% (20/49) | 0.00% |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | 0.3915 | +0.2437 | +0.1404 | 41% (20/49) | 0.00% |
| 4 | `TiRex2_Multivar` | Track I (Foundation) | 0.3646 | +0.2168 | +0.1135 | 51% (25/49) | 0.00% |
| 5 | `Online_Control_Ridge` | Track III (R3 Online) | 0.3444 | +0.1966 | +0.0933 | 67% (33/49) | 0.05% |
| 6 | `Online_CatBoost` | Track III (R3 Online) | 0.3046 ± 0.0009 | +0.1567 | +0.0534 | 53% (26/49) | 0.00% |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | 0.2904 ± 0.0010 | +0.1426 | +0.0393 | 41% (20/49) | 0.00% |
| 8 | `TabICLv2_Control` | Track I (Foundation) | 0.2820 ± 0.0012 | +0.1342 | +0.0309 | 49% (24/49) | 0.00% |
| 9 | `TabM_Control` | Track II (R2 Scratch) | 0.2750 ± 0.0005 | +0.1271 | +0.0238 | 65% (32/49) | 0.00% |
| 10 | `Control_Ridge` | Track II (R2 Scratch) | 0.2655 | +0.1176 | +0.0143 | 67% (33/49) | 0.09% |
| 11 | `expert_equal_history` | Built-in | 0.2512 | +0.1033 | +0.0000 | 100% (49/49) | 0.00% |
| 12 | `TimesFM25_XReg_Future` | Track I (Foundation) | 0.2509 | +0.1031 | -0.0002 | 53% (26/49) | 0.14% |
| 13 | `CatBoost_Control` | Track II (R2 Scratch) | 0.2483 ± 0.0014 | +0.1004 | -0.0029 | 57% (28/49) | 0.00% |
| 14 | `XGBoost_Control` | Track II (R2 Scratch) | 0.2461 ± 0.0005 | +0.0983 | -0.0050 | 47% (23/49) | 0.00% |
| 15 | `LightGBM_Control` | Track II (R2 Scratch) | 0.2436 ± 0.0029 | +0.0958 | -0.0075 | 45% (22/49) | 0.00% |
| 16 | `ExtraTrees_Control` | Track II (R2 Scratch) | 0.2378 ± 0.0007 | +0.0899 | -0.0134 | 55% (27/49) | 0.01% |
| 17 | `Chronos3_Small_Univar` | Track I (Foundation) | 0.2207 | +0.0728 | -0.0305 | 39% (19/49) | 0.00% |
| 18 | `TiRex2_Univar` | Track I (Foundation) | 0.2103 | +0.0625 | -0.0408 | 39% (19/49) | 0.00% |
| 19 | `Chronos2_Univar` | Track I (Foundation) | 0.2094 | +0.0615 | -0.0418 | 39% (19/49) | 0.00% |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | 0.1931 | +0.0453 | -0.0580 | 39% (19/49) | 0.00% |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | 0.1863 | +0.0384 | -0.0649 | 39% (19/49) | 0.00% |
| 22 | `Anomaly-Ridge` | Track II (R2 Scratch) | 0.1849 | +0.0371 | -0.0662 | 39% (19/49) | 0.04% |
| 23 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | 0.1820 | +0.0342 | -0.0691 | 39% (19/49) | 0.02% |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | 0.1521 | +0.0042 | -0.0991 | 39% (19/49) | 0.00% |
| 25 | `past_only_expert_equal_history` | Built-in | 0.1479 | +0.0000 | -0.1033 | 39% (19/49) | 0.01% |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | 0.1470 | -0.0008 | -0.1041 | 39% (19/49) | 0.02% |
| 27 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | 0.1163 ± 0.0046 | -0.0316 | -0.1349 | 24% (12/49) | 0.05% |
| 28 | `recipe_seed_eq` | Built-in | 0.1007 | -0.0471 | -0.1504 | 39% (19/49) | 0.00% |
| 29 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | 0.0556 ± 0.0005 | -0.0922 | -0.1955 | 35% (17/49) | 1.10% |
| 30 | `naive` | Built-in | 0.0000 | -0.1479 | -0.2512 | 38% (18/47) | 0.00% |

#### 2.1.B Best Method per Evaluation Track

| Evaluation Track | Best on All | Best on Holdout | Best Probe Pass Rate |
|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `Chronos3_Small_FutureCov` (`0.4239`) | `Chronos3_Small_FutureCov` (`0.4581`) | `TimesFM25_XReg_Future` (53% (26/49)) |
| Track II · R2 From-Scratch | `TabM_Control` (`0.2549 ± 0.0009`) | `TabM_Control` (`0.2750 ± 0.0005`) | `Control_Ridge` (67% (33/49)) |
| Track III · R3 Online Causal | `Online_Chronos2_Future_BiasCal` (`0.3726`) | `Online_Chronos2_Future_BiasCal` (`0.3915`) | `Online_Control_Ridge` (67% (33/49)) |
| Built-in Reference | `expert_equal_history` (`0.2359`) | `expert_equal_history` (`0.2512`) | `expert_equal_history` (100% (49/49)) |

### 2.2 Suite `greenhouse.control.compact@1` (4 train + 2 holdout)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Override | Probes | Pre-Clip Viol | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4192 | 0.4581 | 0.4321 | +0.2798 | 0.3944 / 0.4336 | 45% (13/29) | 0.00% | 2122.4s |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3714 | 0.3918 | 0.3782 | +0.2259 | 0.3297 / 0.3656 | 38% (11/29) | 0.00% | 710.1s |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` | 0.3714 | 0.3915 | 0.3781 | +0.2258 | 0.3303 / 0.3653 | 38% (11/29) | 0.00% | 0.97s |
| 4 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3084 | 0.3646 | 0.3271 | +0.1748 | 0.2875 / 0.3230 | 55% (16/29) | 0.00% | 464.8s |
| 5 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` | 0.3090 | 0.3444 | 0.3208 | +0.1685 | 0.2836 / 0.3220 | 66% (19/29) | 0.06% | 34.5s |
| 6 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3116 | 0.2509 | 0.2913 | +0.1390 | 0.2684 / 0.2768 | 48% (14/29) | 0.21% | 2584.5s |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | 0.2854 ± 0.0005 | 0.2904 ± 0.0010 | 0.2871 ± 0.0000 | +0.1347 | 0.2596 / 0.2727 | 45% (13/29) | 0.00% | 343.1s |
| 8 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` | 0.2754 ± 0.0005 | 0.3046 ± 0.0009 | 0.2851 ± 0.0006 | +0.1328 | 0.2562 / 0.2632 | 45% (13/29) | 0.00% | 435.3s |
| 9 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2340 ± 0.0013 | 0.2750 ± 0.0005 | 0.2477 ± 0.0008 | +0.0953 | 0.2158 / 0.2242 | 62% (18/29) | 0.00% | 433.0s |
| 10 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2323 | 0.2655 | 0.2433 | +0.0910 | 0.2047 / 0.2406 | 59% (17/29) | 0.10% | 0.63s |
| 11 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2509 | 0.2207 | 0.2408 | +0.0885 | 0.2187 / 0.1953 | 38% (11/29) | 0.00% | 45.1s |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2273 | 0.2512 | 0.2352 | +0.0829 | 0.2083 / 0.2183 | 100% (29/29) | 0.00% | 0.58s |
| 13 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2381 | 0.2103 | 0.2288 | +0.0765 | 0.2093 / 0.1811 | 38% (11/29) | 0.00% | 42.3s |
| 14 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2147 ± 0.0021 | 0.2483 ± 0.0014 | 0.2259 ± 0.0011 | +0.0736 | 0.2017 / 0.2008 | 55% (16/29) | 0.01% | 83.6s |
| 15 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.1975 ± 0.0016 | 0.2820 ± 0.0012 | 0.2257 ± 0.0007 | +0.0733 | 0.1930 / 0.2046 | 48% (14/29) | 0.01% | 1022.3s |
| 16 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2295 | 0.2094 | 0.2228 | +0.0704 | 0.2003 / 0.1837 | 38% (11/29) | 0.00% | 26.4s |
| 17 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2127 ± 0.0002 | 0.2378 ± 0.0007 | 0.2211 ± 0.0004 | +0.0687 | 0.2073 / 0.1870 | 59% (17/29) | 0.01% | 37.5s |
| 18 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2037 ± 0.0011 | 0.2461 ± 0.0005 | 0.2178 ± 0.0007 | +0.0655 | 0.1919 / 0.1956 | 45% (13/29) | 0.00% | 84.9s |
| 19 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.1943 ± 0.0008 | 0.2436 ± 0.0029 | 0.2107 ± 0.0014 | +0.0584 | 0.1877 / 0.1874 | 48% (14/29) | 0.00% | 39.8s |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | 0.2183 | 0.1931 | 0.2099 | +0.0576 | 0.1914 / 0.1664 | 38% (11/29) | 0.00% | 0.44s |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2190 | 0.1863 | 0.2081 | +0.0558 | 0.1886 / 0.1595 | 38% (11/29) | 0.00% | 94.9s |
| 22 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2021 | 0.1820 | 0.1954 | +0.0431 | 0.1783 / 0.1573 | 38% (11/29) | 0.02% | 0.26s |
| 23 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1779 | 0.1849 | 0.1802 | +0.0279 | 0.1645 / 0.1451 | 38% (11/29) | 0.03% | 0.43s |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1888 | 0.1521 | 0.1766 | +0.0242 | 0.1468 / 0.1341 | 38% (11/29) | 0.00% | 252.9s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1546 | 0.1479 | 0.1523 | +0.0000 | 0.1311 / 0.1127 | 38% (11/29) | 0.00% | 0.46s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1294 | 0.1470 | 0.1353 | -0.0170 | 0.1069 / 0.1168 | 38% (11/29) | 0.00% | 0.46s |
| 27 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1073 | 0.1007 | 0.1051 | -0.0472 | 0.0925 / 0.0923 | 38% (11/29) | 0.00% | 0.45s |
| 28 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.0940 ± 0.0058 | 0.1163 ± 0.0046 | 0.1014 ± 0.0047 | -0.0509 | 0.0796 / 0.0848 | 28% (8/29) | 0.02% | 425.9s |
| 29 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | -0.0004 ± 0.0037 | 0.0556 ± 0.0005 | 0.0183 ± 0.0025 | -0.1340 | -0.0291 / 0.0455 | 38% (11/29) | 0.73% | 59.7s |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1523 | 0.0000 / 0.0000 | 37% (10/27) | 0.00% | 0.39s |

#### 2.2.A Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes | Pre-Clip Viol |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | 0.4581 | +0.3102 | +0.2069 | 45% (13/29) | 0.00% |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | 0.3918 | +0.2439 | +0.1406 | 38% (11/29) | 0.00% |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | 0.3915 | +0.2437 | +0.1404 | 38% (11/29) | 0.00% |
| 4 | `TiRex2_Multivar` | Track I (Foundation) | 0.3646 | +0.2168 | +0.1135 | 55% (16/29) | 0.00% |
| 5 | `Online_Control_Ridge` | Track III (R3 Online) | 0.3444 | +0.1966 | +0.0933 | 66% (19/29) | 0.06% |
| 6 | `Online_CatBoost` | Track III (R3 Online) | 0.3046 ± 0.0009 | +0.1567 | +0.0534 | 45% (13/29) | 0.00% |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | 0.2904 ± 0.0010 | +0.1426 | +0.0393 | 45% (13/29) | 0.00% |
| 8 | `TabICLv2_Control` | Track I (Foundation) | 0.2820 ± 0.0012 | +0.1342 | +0.0309 | 48% (14/29) | 0.01% |
| 9 | `TabM_Control` | Track II (R2 Scratch) | 0.2750 ± 0.0005 | +0.1271 | +0.0238 | 62% (18/29) | 0.00% |
| 10 | `Control_Ridge` | Track II (R2 Scratch) | 0.2655 | +0.1176 | +0.0143 | 59% (17/29) | 0.10% |
| 11 | `expert_equal_history` | Built-in | 0.2512 | +0.1033 | +0.0000 | 100% (29/29) | 0.00% |
| 12 | `TimesFM25_XReg_Future` | Track I (Foundation) | 0.2509 | +0.1031 | -0.0002 | 48% (14/29) | 0.21% |
| 13 | `CatBoost_Control` | Track II (R2 Scratch) | 0.2483 ± 0.0014 | +0.1004 | -0.0029 | 55% (16/29) | 0.01% |
| 14 | `XGBoost_Control` | Track II (R2 Scratch) | 0.2461 ± 0.0005 | +0.0983 | -0.0050 | 45% (13/29) | 0.00% |
| 15 | `LightGBM_Control` | Track II (R2 Scratch) | 0.2436 ± 0.0029 | +0.0958 | -0.0075 | 48% (14/29) | 0.00% |
| 16 | `ExtraTrees_Control` | Track II (R2 Scratch) | 0.2378 ± 0.0007 | +0.0899 | -0.0134 | 59% (17/29) | 0.01% |
| 17 | `Chronos3_Small_Univar` | Track I (Foundation) | 0.2207 | +0.0728 | -0.0305 | 38% (11/29) | 0.00% |
| 18 | `TiRex2_Univar` | Track I (Foundation) | 0.2103 | +0.0625 | -0.0408 | 38% (11/29) | 0.00% |
| 19 | `Chronos2_Univar` | Track I (Foundation) | 0.2094 | +0.0615 | -0.0418 | 38% (11/29) | 0.00% |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | 0.1931 | +0.0453 | -0.0580 | 38% (11/29) | 0.00% |
| 21 | `TimesFM25_Univar` | Track I (Foundation) | 0.1863 | +0.0384 | -0.0649 | 38% (11/29) | 0.00% |
| 22 | `Anomaly-Ridge` | Track II (R2 Scratch) | 0.1849 | +0.0371 | -0.0662 | 38% (11/29) | 0.03% |
| 23 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | 0.1820 | +0.0342 | -0.0691 | 38% (11/29) | 0.02% |
| 24 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | 0.1521 | +0.0042 | -0.0991 | 38% (11/29) | 0.00% |
| 25 | `past_only_expert_equal_history` | Built-in | 0.1479 | +0.0000 | -0.1033 | 38% (11/29) | 0.00% |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | 0.1470 | -0.0008 | -0.1041 | 38% (11/29) | 0.00% |
| 27 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | 0.1163 ± 0.0046 | -0.0316 | -0.1349 | 28% (8/29) | 0.02% |
| 28 | `recipe_seed_eq` | Built-in | 0.1007 | -0.0471 | -0.1504 | 38% (11/29) | 0.00% |
| 29 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | 0.0556 ± 0.0005 | -0.0922 | -0.1955 | 38% (11/29) | 0.73% |
| 30 | `naive` | Built-in | 0.0000 | -0.1479 | -0.2512 | 37% (10/27) | 0.00% |

#### 2.2.B Best Method per Evaluation Track

| Evaluation Track | Best on All | Best on Holdout | Best Probe Pass Rate |
|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `Chronos3_Small_FutureCov` (`0.4321`) | `Chronos3_Small_FutureCov` (`0.4581`) | `TiRex2_Multivar` (55% (16/29)) |
| Track II · R2 From-Scratch | `TabM_Control` (`0.2477 ± 0.0008`) | `TabM_Control` (`0.2750 ± 0.0005`) | `TabM_Control` (62% (18/29)) |
| Track III · R3 Online Causal | `Online_Chronos2_Future_BiasCal` (`0.3781`) | `Online_Chronos2_Future_BiasCal` (`0.3915`) | `Online_Control_Ridge` (66% (19/29)) |
| Built-in Reference | `expert_equal_history` (`0.2352`) | `expert_equal_history` (`0.2512`) | `expert_equal_history` (100% (29/29)) |

### 2.3 Suite `microcosm.control.world_model@1` (4 train + 2 holdout)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Dilution Shock | Probes | Pre-Clip Viol | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.4857 ± 0.0010 | 0.4459 ± 0.0010 | 0.4725 ± 0.0007 | +0.2629 | 0.4035 / 0.6260 | 58% (52/90) | 0.00% | 389.7s |
| 2 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.4620 ± 0.0002 | 0.4349 ± 0.0007 | 0.4530 ± 0.0001 | +0.2434 | 0.3754 / 0.6142 | 34% (31/90) | 0.00% | 26.5s |
| 3 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | 0.4569 ± 0.0003 | 0.4247 ± 0.0004 | 0.4461 ± 0.0002 | +0.2366 | 0.3662 / 0.6173 | 42% (38/90) | 0.00% | 85.1s |
| 4 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.4454 ± 0.0009 | 0.4423 ± 0.0008 | 0.4443 ± 0.0004 | +0.2348 | 0.3727 / 0.6024 | 63% (57/90) | 0.00% | 220.8s |
| 5 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4533 | 0.4147 | 0.4404 | +0.2309 | 0.3634 / 0.6005 | 58% (52/90) | 0.00% | 1418.9s |
| 6 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.4496 ± 0.0008 | 0.4107 ± 0.0003 | 0.4366 ± 0.0006 | +0.2271 | 0.3547 / 0.6115 | 47% (42/90) | 0.00% | 26.0s |
| 7 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4369 | 0.4148 | 0.4295 | +0.2200 | 0.3495 / 0.5972 | 66% (59/90) | 0.00% | 996.5s |
| 8 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.4224 ± 0.0000 | 0.3929 ± 0.0000 | 0.4125 ± 0.0000 | +0.2030 | 0.3319 / 0.5845 | 62% (56/90) | 0.00% | 85.3s |
| 9 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.4181 | 0.3995 | 0.4119 | +0.2023 | 0.3361 / 0.5839 | 57% (51/90) | 0.00% | 7.68s |
| 10 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.4219 | 0.3916 | 0.4118 | +0.2023 | 0.3321 / 0.5820 | 68% (61/90) | 0.00% | 37.6s |
| 11 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.4153 | 0.3940 | 0.4082 | +0.1987 | 0.3244 / 0.5874 | 61% (55/90) | 0.00% | 52.3s |
| 12 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.4147 ± 0.0002 | 0.3946 ± 0.0009 | 0.4080 ± 0.0002 | +0.1985 | 0.3261 / 0.5840 | 66% (59/90) | 0.00% | 76.7s |
| 13 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | 0.4129 ± 0.0019 | 0.3966 ± 0.0010 | 0.4075 ± 0.0010 | +0.1980 | 0.3242 / 0.5850 | 64% (58/90) | 0.00% | 100.9s |
| 14 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.4145 ± 0.0008 | 0.3825 ± 0.0019 | 0.4039 ± 0.0001 | +0.1943 | 0.3162 / 0.5809 | 67% (60/90) | 0.00% | 60.4s |
| 15 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4114 ± 0.0006 | 0.3776 ± 0.0007 | 0.4001 ± 0.0002 | +0.1906 | 0.3135 / 0.5728 | 67% (60/90) | 0.00% | 67.7s |
| 16 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4037 ± 0.0009 | 0.3713 ± 0.0003 | 0.3929 ± 0.0007 | +0.1834 | 0.3065 / 0.5644 | 67% (60/90) | 0.00% | 42.8s |
| 17 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.3595 | 0.3400 | 0.3530 | +0.1434 | 0.2663 / 0.5328 | 70% (63/90) | 0.00% | 1.93s |
| 18 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3620 | 0.3345 | 0.3528 | +0.1433 | 0.2563 / 0.5460 | 63% (57/90) | 0.00% | 116.8s |
| 19 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3528 | 0.3300 | 0.3452 | +0.1357 | 0.2522 / 0.5265 | 98% (88/90) | 0.00% | 1212.1s |
| 20 | `expert_equal_history` | Built-in | `R2_static` | 0.3484 | 0.3361 | 0.3443 | +0.1348 | 0.2536 / 0.5292 | 100% (90/90) | 0.00% | 0.53s |
| 21 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.3440 | 0.3433 | 0.3438 | +0.1342 | 0.2531 / 0.5396 | 70% (63/90) | 0.00% | 2.23s |
| 22 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.3423 | 0.3336 | 0.3394 | +0.1298 | 0.2517 / 0.5130 | 89% (80/90) | 0.00% | 316.0s |
| 23 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3417 | 0.3322 | 0.3386 | +0.1290 | 0.2397 / 0.5389 | 90% (81/90) | 0.00% | 4.38s |
| 24 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3237 | 0.3119 | 0.3198 | +0.1102 | 0.2133 / 0.5350 | 91% (82/90) | 0.00% | 4.68s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.2120 | 0.2046 | 0.2095 | +0.0000 | 0.1520 / 0.3022 | 30% (27/90) | 0.00% | 0.36s |
| 26 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0974 | 0.0939 | 0.0962 | -0.1133 | 0.0510 / 0.1627 | 30% (27/90) | 0.00% | 0.33s |
| 27 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0883 | 0.0887 | 0.0884 | -0.1211 | 0.0640 / 0.1251 | 30% (27/90) | 100.00% | 0.24s |
| 28 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.2095 | 0.0000 / 0.0000 | 30% (27/90) | 0.00% | 0.14s |
| 29 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0874 | -0.1004 | -0.0917 | -0.3013 | -0.0400 / -0.1354 | 30% (27/90) | 0.00% | 37.3s |

#### 2.3.A Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes | Pre-Clip Viol |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `TabPFNv2_Pooled` | Track I (Foundation) | 0.4459 ± 0.0010 | +0.2413 | +0.1098 | 58% (52/90) | 0.00% |
| 2 | `TabICLv2_Pooled` | Track I (Foundation) | 0.4423 ± 0.0008 | +0.2377 | +0.1062 | 63% (57/90) | 0.00% |
| 3 | `Pooled_ET_Residual` | Track II (R2 Scratch) | 0.4349 ± 0.0007 | +0.2303 | +0.0988 | 34% (31/90) | 0.00% |
| 4 | `ExtraTrees_Online` | Track III (R3 Online) | 0.4247 ± 0.0004 | +0.2201 | +0.0885 | 42% (38/90) | 0.00% |
| 5 | `TabM_Pooled` | Track II (R2 Scratch) | 0.4148 | +0.2102 | +0.0787 | 66% (59/90) | 0.00% |
| 6 | `RealMLP_Pooled` | Track II (R2 Scratch) | 0.4147 | +0.2102 | +0.0786 | 58% (52/90) | 0.00% |
| 7 | `Pooled_ET_Direct` | Track II (R2 Scratch) | 0.4107 ± 0.0003 | +0.2061 | +0.0746 | 47% (42/90) | 0.00% |
| 8 | `SVR_RBF` | Track II (R2 Scratch) | 0.3995 | +0.1949 | +0.0633 | 57% (51/90) | 0.00% |
| 9 | `CatBoost_Online` | Track III (R3 Online) | 0.3966 ± 0.0010 | +0.1921 | +0.0605 | 64% (58/90) | 0.00% |
| 10 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | 0.3946 ± 0.0009 | +0.1900 | +0.0584 | 66% (59/90) | 0.00% |
| 11 | `MDR_SMap_EN` | Track II (R2 Scratch) | 0.3940 | +0.1895 | +0.0579 | 61% (55/90) | 0.00% |
| 12 | `GPR_Matern_White` | Track II (R2 Scratch) | 0.3929 ± 0.0000 | +0.1883 | +0.0567 | 62% (56/90) | 0.00% |
| 13 | `EDM_SMap` | Track II (R2 Scratch) | 0.3916 | +0.1871 | +0.0555 | 68% (61/90) | 0.00% |
| 14 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | 0.3825 ± 0.0019 | +0.1779 | +0.0463 | 67% (60/90) | 0.00% |
| 15 | `XGBoost_Pooled` | Track II (R2 Scratch) | 0.3776 ± 0.0007 | +0.1731 | +0.0415 | 67% (60/90) | 0.00% |
| 16 | `LightGBM_Pooled` | Track II (R2 Scratch) | 0.3713 ± 0.0003 | +0.1667 | +0.0352 | 67% (60/90) | 0.00% |
| 17 | `Huber_a10` | Track II (R2 Scratch) | 0.3433 | +0.1388 | +0.0072 | 70% (63/90) | 0.00% |
| 18 | `Pooled_Ridge` | Track II (R2 Scratch) | 0.3400 | +0.1355 | +0.0039 | 70% (63/90) | 0.00% |
| 19 | `expert_equal_history` | Built-in | 0.3361 | +0.1316 | +0.0000 | 100% (90/90) | 0.00% |
| 20 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | 0.3345 | +0.1299 | -0.0017 | 63% (57/90) | 0.00% |
| 21 | `MiRNN_Masked` | Track II (R2 Scratch) | 0.3336 | +0.1290 | -0.0026 | 89% (80/90) | 0.00% |
| 22 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | 0.3322 | +0.1277 | -0.0039 | 90% (81/90) | 0.00% |
| 23 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | 0.3300 | +0.1255 | -0.0061 | 98% (88/90) | 0.00% |
| 24 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | 0.3119 | +0.1073 | -0.0242 | 91% (82/90) | 0.00% |
| 25 | `past_only_expert_equal_history` | Built-in | 0.2046 | +0.0000 | -0.1316 | 30% (27/90) | 0.00% |
| 26 | `Univar_AR1` | Track II (R2 Scratch) | 0.0939 | -0.1106 | -0.2422 | 30% (27/90) | 0.00% |
| 27 | `recipe_seed_eq` | Built-in | 0.0887 | -0.1159 | -0.2474 | 30% (27/90) | 100.00% |
| 28 | `naive` | Built-in | 0.0000 | -0.2046 | -0.3361 | 30% (27/90) | 0.00% |
| 29 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | -0.1004 | -0.3050 | -0.4365 | 30% (27/90) | 0.00% |

#### 2.3.B Best Method per Evaluation Track

| Evaluation Track | Best on All | Best on Holdout | Best Probe Pass Rate |
|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `TabPFNv2_Pooled` (`0.4725 ± 0.0007`) | `TabPFNv2_Pooled` (`0.4459 ± 0.0010`) | `TabICLv2_Pooled` (63% (57/90)) |
| Track II · R2 From-Scratch | `Pooled_ET_Residual` (`0.4530 ± 0.0001`) | `Pooled_ET_Residual` (`0.4349 ± 0.0007`) | `NSM_UDE_Pulse` (98% (88/90)) |
| Track III · R3 Online Causal | `ExtraTrees_Online` (`0.4461 ± 0.0002`) | `ExtraTrees_Online` (`0.4247 ± 0.0004`) | `CatBoost_Online` (64% (58/90)) |
| Built-in Reference | `expert_equal_history` (`0.3443`) | `expert_equal_history` (`0.3361`) | `expert_equal_history` (100% (90/90)) |

### 2.4 Suite `ecology.control.cross_domain@1` (8 train + 4 holdout)

| # | Method | Track | Regime | Train (8) | Holdout (4) | All | Δ vs `past_only_eq` | Routine / Override-Shock | Probes | Pre-Clip Viol | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2878 | 0.2936 | 0.2898 | +0.1088 | 0.2309 / 0.3738 | 100% (119/119) | 0.00% | 1.11s |
| 2 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1833 | 0.1762 | 0.1809 | +0.0000 | 0.1415 / 0.2075 | 32% (38/119) | 0.00% | 0.82s |
| 3 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0978 | 0.0947 | 0.0968 | -0.0842 | 0.0783 / 0.1087 | 32% (38/119) | 50.00% | 0.68s |
| 4 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1809 | 0.0000 / 0.0000 | 32% (37/117) | 0.00% | 0.53s |

#### 2.4.A Unseen Holdout Ranking (4 holdout tasks)

| Rank | Method | Track | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes | Pre-Clip Viol |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `expert_equal_history` | Built-in | 0.2936 | +0.1174 | +0.0000 | 100% (119/119) | 0.00% |
| 2 | `past_only_expert_equal_history` | Built-in | 0.1762 | +0.0000 | -0.1174 | 32% (38/119) | 0.00% |
| 3 | `recipe_seed_eq` | Built-in | 0.0947 | -0.0815 | -0.1989 | 32% (38/119) | 50.00% |
| 4 | `naive` | Built-in | 0.0000 | -0.1762 | -0.2936 | 32% (37/117) | 0.00% |

#### 2.4.B Best Method per Evaluation Track

| Evaluation Track | Best on All | Best on Holdout | Best Probe Pass Rate |
|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | — | — | — |
| Track II · R2 From-Scratch | — | — | — |
| Track III · R3 Online Causal | — | — | — |
| Built-in Reference | `expert_equal_history` (`0.2898`) | `expert_equal_history` (`0.2936`) | `expert_equal_history` (100% (119/119)) |

## 3. Paired Statistical Comparisons (Known-Future Lift & Expert Comparison)

### 3.1 `greenhouse.control.climate@1`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 10 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Small_FutureCov` | Track I (Foundation) | 10 | +0.2724 | +0.2649 | [+0.2167, +0.3282] | [+0.2151, +0.3298] | 0.0020 | 10/0/0 |
| `Chronos2_FutureCov` | Track I (Foundation) | 10 | +0.2211 | +0.2157 | [+0.1770, +0.2690] | [+0.1756, +0.2667] | 0.0020 | 10/0/0 |
| `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | 10 | +0.2211 | +0.2158 | [+0.1772, +0.2686] | [+0.1758, +0.2664] | 0.0020 | 10/0/0 |
| `Online_Control_Ridge` | Track III (R3 Online) | 10 | +0.1711 | +0.1664 | [+0.1316, +0.2143] | [+0.1319, +0.2103] | 0.0020 | 10/0/0 |
| `TiRex2_Multivar` | Track I (Foundation) | 10 | +0.1620 | +0.1559 | [+0.1247, +0.2019] | [+0.1242, +0.1997] | 0.0020 | 10/0/0 |
| `TimesFM25_XReg_Future` | Track I (Foundation) | 10 | +0.1485 | +0.1422 | [+0.0863, +0.2111] | [+0.0899, +0.2072] | 0.0020 | 10/0/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | 10 | +0.1367 | +0.1330 | [+0.1026, +0.1647] | [+0.1059, +0.1675] | 0.0020 | 10/0/0 |
| `Online_CatBoost` | Track III (R3 Online) | 10 | +0.1345 | +0.1288 | [+0.0984, +0.1661] | [+0.1027, +0.1663] | 0.0020 | 10/0/0 |
| `TabM_Control` | Track II (R2 Scratch) | 10 | +0.1034 | +0.0946 | [+0.0774, +0.1373] | [+0.0748, +0.1320] | 0.0020 | 10/0/0 |
| `Control_Ridge` | Track II (R2 Scratch) | 10 | +0.1020 | +0.1006 | [+0.0625, +0.1432] | [+0.0591, +0.1449] | 0.0039 | 9/1/0 |
| `TabICLv2_Control` | Track I (Foundation) | 10 | +0.0897 | +0.0898 | [+0.0453, +0.1342] | [+0.0433, +0.1361] | 0.0039 | 9/1/0 |
| `Chronos3_Small_Univar` | Track I (Foundation) | 10 | +0.0860 | +0.0872 | [+0.0672, +0.1068] | [+0.0672, +0.1049] | 0.0020 | 10/0/0 |
| `expert_equal_history` | Built-in | 10 | +0.0844 | +0.0829 | [+0.0506, +0.1186] | [+0.0481, +0.1207] | 0.0020 | 10/0/0 |
| `ExtraTrees_Control` | Track II (R2 Scratch) | 10 | +0.0829 | +0.0851 | [+0.0479, +0.1092] | [+0.0536, +0.1122] | 0.0039 | 9/1/0 |
| `CatBoost_Control` | Track II (R2 Scratch) | 10 | +0.0812 | +0.0871 | [+0.0533, +0.1088] | [+0.0528, +0.1096] | 0.0039 | 9/1/0 |
| `XGBoost_Control` | Track II (R2 Scratch) | 10 | +0.0749 | +0.0804 | [+0.0421, +0.1044] | [+0.0442, +0.1056] | 0.0039 | 9/1/0 |
| `TiRex2_Univar` | Track I (Foundation) | 10 | +0.0729 | +0.0726 | [+0.0583, +0.0894] | [+0.0586, +0.0873] | 0.0020 | 10/0/0 |
| `LightGBM_Control` | Track II (R2 Scratch) | 10 | +0.0700 | +0.0756 | [+0.0334, +0.1016] | [+0.0373, +0.1027] | 0.0039 | 9/1/0 |
| `Chronos2_Univar` | Track I (Foundation) | 10 | +0.0677 | +0.0669 | [+0.0473, +0.0887] | [+0.0482, +0.0872] | 0.0020 | 10/0/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | 10 | +0.0571 | +0.0567 | [+0.0381, +0.0776] | [+0.0391, +0.0751] | 0.0020 | 10/0/0 |
| `TimesFM25_Univar` | Track I (Foundation) | 10 | +0.0527 | +0.0519 | [+0.0246, +0.0798] | [+0.0279, +0.0774] | 0.0020 | 10/0/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | 10 | +0.0428 | +0.0439 | [+0.0290, +0.0573] | [+0.0287, +0.0568] | 0.0020 | 10/0/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | 10 | +0.0343 | +0.0351 | [+0.0203, +0.0503] | [+0.0222, +0.0464] | 0.0020 | 10/0/0 |
| `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | 10 | +0.0249 | +0.0222 | [-0.0058, +0.0587] | [-0.0056, +0.0554] | 0.1055 | 7/3/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | 10 | -0.0146 | -0.0118 | [-0.0301, +0.0001] | [-0.0293, +0.0002] | 0.0645 | 3/7/0 |
| `TimeXer_RevIN_Future` | Track II (R2 Scratch) | 10 | -0.0420 | -0.0427 | [-0.0609, -0.0223] | [-0.0614, -0.0226] | 0.0039 | 1/9/0 |
| `recipe_seed_eq` | Built-in | 10 | -0.0438 | -0.0465 | [-0.0533, -0.0348] | [-0.0534, -0.0343] | 0.0020 | 0/10/0 |
| `DLinear_RevIN_Exog` | Track II (R2 Scratch) | 10 | -0.1422 | -0.1242 | [-0.2041, -0.0906] | [-0.1998, -0.0846] | 0.0020 | 0/10/0 |
| `naive` | Built-in | 10 | -0.1515 | -0.1527 | [-0.1691, -0.1357] | [-0.1688, -0.1341] | 0.0020 | 0/10/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 10 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Small_FutureCov` | Track I (Foundation) | 10 | +0.1880 | +0.1871 | [+0.1324, +0.2363] | [+0.1448, +0.2312] | 0.0020 | 10/0/0 |
| `Chronos2_FutureCov` | Track I (Foundation) | 10 | +0.1367 | +0.1375 | [+0.0982, +0.1730] | [+0.1038, +0.1697] | 0.0020 | 10/0/0 |
| `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | 10 | +0.1367 | +0.1374 | [+0.0985, +0.1730] | [+0.1039, +0.1694] | 0.0020 | 10/0/0 |
| `Online_Control_Ridge` | Track III (R3 Online) | 10 | +0.0867 | +0.0881 | [+0.0613, +0.1118] | [+0.0621, +0.1113] | 0.0020 | 10/0/0 |
| `TiRex2_Multivar` | Track I (Foundation) | 10 | +0.0775 | +0.0775 | [+0.0545, +0.1025] | [+0.0510, +0.1041] | 0.0020 | 10/0/0 |
| `TimesFM25_XReg_Future` | Track I (Foundation) | 10 | +0.0641 | +0.0721 | [+0.0150, +0.1111] | [+0.0158, +0.1125] | 0.0195 | 9/1/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | 10 | +0.0523 | +0.0470 | [+0.0253, +0.0825] | [+0.0239, +0.0807] | 0.0039 | 9/1/0 |
| `Online_CatBoost` | Track III (R3 Online) | 10 | +0.0501 | +0.0506 | [+0.0232, +0.0791] | [+0.0241, +0.0761] | 0.0039 | 9/1/0 |
| `TabM_Control` | Track II (R2 Scratch) | 10 | +0.0189 | +0.0177 | [-0.0012, +0.0405] | [-0.0009, +0.0387] | 0.0645 | 8/2/0 |
| `Control_Ridge` | Track II (R2 Scratch) | 10 | +0.0176 | +0.0171 | [-0.0029, +0.0355] | [-0.0036, +0.0388] | 0.1602 | 7/3/0 |
| `TabICLv2_Control` | Track I (Foundation) | 10 | +0.0053 | +0.0068 | [-0.0266, +0.0381] | [-0.0261, +0.0366] | 0.7695 | 6/4/0 |
| `Chronos3_Small_Univar` | Track I (Foundation) | 10 | +0.0016 | +0.0020 | [-0.0392, +0.0439] | [-0.0398, +0.0430] | 0.8457 | 5/5/0 |
| `ExtraTrees_Control` | Track II (R2 Scratch) | 10 | -0.0015 | -0.0027 | [-0.0334, +0.0280] | [-0.0305, +0.0274] | 0.8457 | 4/6/0 |
| `CatBoost_Control` | Track II (R2 Scratch) | 10 | -0.0032 | -0.0029 | [-0.0374, +0.0308] | [-0.0332, +0.0268] | 0.7695 | 5/5/0 |
| `XGBoost_Control` | Track II (R2 Scratch) | 10 | -0.0095 | -0.0063 | [-0.0402, +0.0251] | [-0.0394, +0.0203] | 0.4922 | 5/5/0 |
| `TiRex2_Univar` | Track I (Foundation) | 10 | -0.0115 | -0.0129 | [-0.0532, +0.0290] | [-0.0494, +0.0264] | 0.6250 | 4/6/0 |
| `LightGBM_Control` | Track II (R2 Scratch) | 10 | -0.0144 | -0.0129 | [-0.0438, +0.0172] | [-0.0456, +0.0168] | 0.3750 | 4/6/0 |
| `Chronos2_Univar` | Track I (Foundation) | 10 | -0.0168 | -0.0206 | [-0.0614, +0.0222] | [-0.0584, +0.0249] | 0.4922 | 5/5/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | 10 | -0.0273 | -0.0270 | [-0.0706, +0.0126] | [-0.0680, +0.0133] | 0.2754 | 4/6/0 |
| `TimesFM25_Univar` | Track I (Foundation) | 10 | -0.0317 | -0.0340 | [-0.0751, +0.0131] | [-0.0769, +0.0134] | 0.1309 | 2/8/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | 10 | -0.0416 | -0.0395 | [-0.0798, -0.0043] | [-0.0820, -0.0012] | 0.0273 | 1/9/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | 10 | -0.0501 | -0.0515 | [-0.0894, -0.0156] | [-0.0885, -0.0117] | 0.0371 | 2/8/0 |
| `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | 10 | -0.0595 | -0.0630 | [-0.1125, -0.0127] | [-0.1089, -0.0101] | 0.0371 | 2/8/0 |
| `past_only_expert_equal_history` | Built-in | 10 | -0.0844 | -0.0829 | [-0.1186, -0.0506] | [-0.1207, -0.0481] | 0.0020 | 0/10/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | 10 | -0.0990 | -0.0963 | [-0.1361, -0.0568] | [-0.1395, -0.0585] | 0.0020 | 0/10/0 |
| `TimeXer_RevIN_Future` | Track II (R2 Scratch) | 10 | -0.1264 | -0.1292 | [-0.1631, -0.0872] | [-0.1643, -0.0885] | 0.0020 | 0/10/0 |
| `recipe_seed_eq` | Built-in | 10 | -0.1283 | -0.1252 | [-0.1578, -0.0907] | [-0.1662, -0.0903] | 0.0020 | 0/10/0 |
| `DLinear_RevIN_Exog` | Track II (R2 Scratch) | 10 | -0.2266 | -0.2233 | [-0.2843, -0.1623] | [-0.2895, -0.1638] | 0.0020 | 0/10/0 |
| `naive` | Built-in | 10 | -0.2359 | -0.2336 | [-0.2755, -0.1982] | [-0.2764, -0.1954] | 0.0020 | 0/10/0 |

### 3.2 `microcosm.control.world_model@1`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 6 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `TabPFNv2_Pooled` | Track I (Foundation) | 6 | +0.2629 | +0.2615 | [+0.2309, +0.3035] | [+0.2344, +0.2914] | 0.0312 | 6/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | 6 | +0.2434 | +0.2407 | [+0.2115, +0.2978] | [+0.2094, +0.2774] | 0.0312 | 6/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | 6 | +0.2366 | +0.2386 | [+0.1910, +0.2917] | [+0.1908, +0.2824] | 0.0312 | 6/0/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | 6 | +0.2348 | +0.2360 | [+0.1683, +0.2949] | [+0.1917, +0.2779] | 0.0312 | 6/0/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | 6 | +0.2309 | +0.2297 | [+0.1833, +0.2936] | [+0.1886, +0.2732] | 0.0312 | 6/0/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | 6 | +0.2271 | +0.2301 | [+0.1814, +0.2876] | [+0.1806, +0.2735] | 0.0312 | 6/0/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | 6 | +0.2200 | +0.2163 | [+0.1911, +0.2685] | [+0.1897, +0.2503] | 0.0312 | 6/0/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | 6 | +0.2030 | +0.2062 | [+0.1558, +0.2647] | [+0.1564, +0.2496] | 0.0312 | 6/0/0 |
| `SVR_RBF` | Track II (R2 Scratch) | 6 | +0.2023 | +0.1949 | [+0.1090, +0.2780] | [+0.1344, +0.2703] | 0.0312 | 6/0/0 |
| `EDM_SMap` | Track II (R2 Scratch) | 6 | +0.2023 | +0.2034 | [+0.1598, +0.2625] | [+0.1572, +0.2473] | 0.0312 | 6/0/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | 6 | +0.1987 | +0.2016 | [+0.1633, +0.2466] | [+0.1595, +0.2379] | 0.0312 | 6/0/0 |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | 6 | +0.1985 | +0.2010 | [+0.1488, +0.2533] | [+0.1555, +0.2414] | 0.0312 | 6/0/0 |
| `CatBoost_Online` | Track III (R3 Online) | 6 | +0.1980 | +0.1980 | [+0.1475, +0.2484] | [+0.1554, +0.2405] | 0.0312 | 6/0/0 |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | 6 | +0.1943 | +0.1943 | [+0.1610, +0.2378] | [+0.1611, +0.2275] | 0.0312 | 6/0/0 |
| `XGBoost_Pooled` | Track II (R2 Scratch) | 6 | +0.1906 | +0.1887 | [+0.1637, +0.2351] | [+0.1609, +0.2203] | 0.0312 | 6/0/0 |
| `LightGBM_Pooled` | Track II (R2 Scratch) | 6 | +0.1834 | +0.1808 | [+0.1553, +0.2272] | [+0.1546, +0.2121] | 0.0312 | 6/0/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | 6 | +0.1434 | +0.1382 | [+0.1007, +0.1815] | [+0.1116, +0.1753] | 0.0312 | 6/0/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | 6 | +0.1433 | +0.1492 | [+0.0880, +0.2124] | [+0.0906, +0.1959] | 0.0312 | 6/0/0 |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | 6 | +0.1357 | +0.1347 | [+0.0794, +0.1969] | [+0.0852, +0.1862] | 0.0312 | 6/0/0 |
| `expert_equal_history` | Built-in | 6 | +0.1348 | +0.1316 | [+0.0942, +0.1915] | [+0.0941, +0.1754] | 0.0312 | 6/0/0 |
| `Huber_a10` | Track II (R2 Scratch) | 6 | +0.1342 | +0.1355 | [+0.0865, +0.1767] | [+0.0948, +0.1736] | 0.0312 | 6/0/0 |
| `MiRNN_Masked` | Track II (R2 Scratch) | 6 | +0.1298 | +0.1290 | [+0.0745, +0.1786] | [+0.0876, +0.1720] | 0.0312 | 6/0/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | 6 | +0.1290 | +0.1277 | [+0.0899, +0.1642] | [+0.0977, +0.1604] | 0.0312 | 6/0/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | 6 | +0.1102 | +0.1104 | [+0.0690, +0.1519] | [+0.0785, +0.1420] | 0.0312 | 6/0/0 |
| `Univar_AR1` | Track II (R2 Scratch) | 6 | -0.1133 | -0.1106 | [-0.1537, -0.0644] | [-0.1554, -0.0713] | 0.0312 | 0/6/0 |
| `recipe_seed_eq` | Built-in | 6 | -0.1211 | -0.1208 | [-0.1290, -0.1121] | [-0.1288, -0.1134] | 0.0312 | 0/6/0 |
| `naive` | Built-in | 6 | -0.2095 | -0.2117 | [-0.2282, -0.1882] | [-0.2249, -0.1942] | 0.0312 | 0/6/0 |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | 6 | -0.3013 | -0.3020 | [-0.3245, -0.2795] | [-0.3188, -0.2838] | 0.0312 | 0/6/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 6 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `TabPFNv2_Pooled` | Track I (Foundation) | 6 | +0.1281 | +0.1278 | [+0.0944, +0.1673] | [+0.0988, +0.1575] | 0.0312 | 6/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | 6 | +0.1086 | +0.1083 | [+0.0871, +0.1382] | [+0.0892, +0.1280] | 0.0312 | 6/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | 6 | +0.1018 | +0.1061 | [+0.0666, +0.1163] | [+0.0824, +0.1213] | 0.0312 | 6/0/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | 6 | +0.1000 | +0.1176 | [-0.0232, +0.1502] | [+0.0343, +0.1658] | 0.0625 | 5/1/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | 6 | +0.0961 | +0.0973 | [+0.0589, +0.1286] | [+0.0666, +0.1256] | 0.0312 | 6/0/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | 6 | +0.0923 | +0.0951 | [+0.0570, +0.1081] | [+0.0729, +0.1117] | 0.0312 | 6/0/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | 6 | +0.0852 | +0.0871 | [+0.0412, +0.1130] | [+0.0579, +0.1125] | 0.0312 | 6/0/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | 6 | +0.0682 | +0.0673 | [+0.0460, +0.0997] | [+0.0482, +0.0882] | 0.0312 | 6/0/0 |
| `SVR_RBF` | Track II (R2 Scratch) | 6 | +0.0675 | +0.0716 | [+0.0148, +0.1130] | [+0.0338, +0.1013] | 0.0312 | 6/0/0 |
| `EDM_SMap` | Track II (R2 Scratch) | 6 | +0.0675 | +0.0681 | [+0.0503, +0.0819] | [+0.0557, +0.0793] | 0.0312 | 6/0/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | 6 | +0.0639 | +0.0646 | [+0.0511, +0.0744] | [+0.0545, +0.0733] | 0.0312 | 6/0/0 |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | 6 | +0.0637 | +0.0636 | [+0.0475, +0.0883] | [+0.0474, +0.0800] | 0.0312 | 6/0/0 |
| `CatBoost_Online` | Track III (R3 Online) | 6 | +0.0632 | +0.0631 | [+0.0475, +0.0834] | [+0.0479, +0.0785] | 0.0312 | 6/0/0 |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | 6 | +0.0595 | +0.0581 | [+0.0362, +0.0894] | [+0.0384, +0.0807] | 0.0312 | 6/0/0 |
| `XGBoost_Pooled` | Track II (R2 Scratch) | 6 | +0.0558 | +0.0557 | [+0.0222, +0.0893] | [+0.0297, +0.0819] | 0.0312 | 6/0/0 |
| `LightGBM_Pooled` | Track II (R2 Scratch) | 6 | +0.0486 | +0.0485 | [+0.0110, +0.0875] | [+0.0204, +0.0768] | 0.0312 | 6/0/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | 6 | +0.0087 | +0.0078 | [-0.0099, +0.0375] | [-0.0083, +0.0256] | 0.3125 | 4/2/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | 6 | +0.0085 | +0.0062 | [-0.0165, +0.0474] | [-0.0149, +0.0319] | 0.6875 | 3/3/0 |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | 6 | +0.0009 | +0.0031 | [-0.0156, +0.0249] | [-0.0150, +0.0168] | 0.8438 | 4/2/0 |
| `Huber_a10` | Track II (R2 Scratch) | 6 | -0.0005 | +0.0000 | [-0.0147, +0.0143] | [-0.0112, +0.0102] | 1.0000 | 4/2/0 |
| `MiRNN_Masked` | Track II (R2 Scratch) | 6 | -0.0049 | -0.0046 | [-0.0229, +0.0136] | [-0.0200, +0.0101] | 0.5625 | 3/3/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | 6 | -0.0058 | -0.0046 | [-0.0273, +0.0097] | [-0.0207, +0.0091] | 0.5625 | 2/4/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | 6 | -0.0245 | -0.0242 | [-0.0512, +0.0060] | [-0.0495, +0.0004] | 0.1562 | 2/4/0 |
| `past_only_expert_equal_history` | Built-in | 6 | -0.1348 | -0.1316 | [-0.1915, -0.0942] | [-0.1754, -0.0941] | 0.0312 | 0/6/0 |
| `Univar_AR1` | Track II (R2 Scratch) | 6 | -0.2481 | -0.2502 | [-0.3451, -0.1586] | [-0.3267, -0.1695] | 0.0312 | 0/6/0 |
| `recipe_seed_eq` | Built-in | 6 | -0.2559 | -0.2560 | [-0.3187, -0.2062] | [-0.3004, -0.2113] | 0.0312 | 0/6/0 |
| `naive` | Built-in | 6 | -0.3443 | -0.3428 | [-0.4032, -0.2824] | [-0.3938, -0.2949] | 0.0312 | 0/6/0 |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | 6 | -0.4361 | -0.4365 | [-0.4934, -0.3737] | [-0.4843, -0.3878] | 0.0312 | 0/6/0 |

### 3.3 `ecology.control.cross_domain@1`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 12 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `expert_equal_history` | Built-in | 12 | +0.1088 | +0.1032 | [+0.0809, +0.1371] | [+0.0833, +0.1344] | 0.0005 | 12/0/0 |
| `recipe_seed_eq` | Built-in | 12 | -0.0842 | -0.0838 | [-0.1196, -0.0498] | [-0.1090, -0.0593] | 0.0005 | 0/12/0 |
| `naive` | Built-in | 12 | -0.1809 | -0.1819 | [-0.2046, -0.1542] | [-0.2016, -0.1603] | 0.0005 | 0/12/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 12 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `past_only_expert_equal_history` | Built-in | 12 | -0.1088 | -0.1032 | [-0.1371, -0.0809] | [-0.1344, -0.0833] | 0.0005 | 0/12/0 |
| `recipe_seed_eq` | Built-in | 12 | -0.1930 | -0.1909 | [-0.2399, -0.1327] | [-0.2396, -0.1464] | 0.0005 | 0/12/0 |
| `naive` | Built-in | 12 | -0.2898 | -0.2849 | [-0.3327, -0.2405] | [-0.3320, -0.2476] | 0.0005 | 0/12/0 |

## 4. Per-Dataset Detailed Leaderboards (v2 Control Datasets)

### 4.1 `agc_cucumber_2018_v2` (4 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Pre-Clip Viol | Horizons (1h/6h/24h) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.3577 | 0.5273 | 0.3916 | +0.2521 | 0.3498 / 0.3941 | 44% (11/25) | 0.00% | 0.4366 / 0.4095 / 0.3288 | 1399.9s |
| 2 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` | 0.3160 | 0.4279 | 0.3384 | +0.1988 | 0.2834 / 0.3406 | 40% (10/25) | 0.00% | 0.3756 / 0.3508 / 0.2887 | 0.69s |
| 3 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3156 | 0.4285 | 0.3382 | +0.1986 | 0.2822 / 0.3413 | 40% (10/25) | 0.00% | 0.3749 / 0.3509 / 0.2888 | 484.8s |
| 4 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` | 0.2754 | 0.3580 | 0.2920 | +0.1524 | 0.2506 / 0.2906 | 72% (18/25) | 0.05% | 0.3423 / 0.2857 / 0.2479 | 23.4s |
| 5 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.2648 | 0.3946 | 0.2907 | +0.1512 | 0.2450 / 0.2886 | 48% (12/25) | 0.00% | 0.3391 / 0.2855 / 0.2477 | 316.0s |
| 6 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.2440 | 0.3259 | 0.2604 | +0.1208 | 0.2055 / 0.2680 | 48% (12/25) | 0.23% | 0.3017 / 0.2714 / 0.2082 | 1786.5s |
| 7 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` | 0.2338 ± 0.0008 | 0.3060 ± 0.0015 | 0.2483 ± 0.0009 | +0.1087 | 0.2166 / 0.2329 | 40% (10/25) | 0.00% | 0.2946 / 0.2399 / 0.2103 | 284.1s |
| 8 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2472 | 0.2484 | 0.2474 | +0.1078 | 0.2041 / 0.2435 | 56% (14/25) | 0.10% | 0.3048 / 0.2364 / 0.2010 | 0.48s |
| 9 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | 0.2376 ± 0.0003 | 0.2778 ± 0.0017 | 0.2456 ± 0.0005 | +0.1060 | 0.2185 / 0.2267 | 16% (4/25) | 0.00% | 0.2906 / 0.2344 / 0.2119 | 210.5s |
| 10 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2264 ± 0.0019 | 0.2797 ± 0.0014 | 0.2370 ± 0.0018 | +0.0974 | 0.1985 / 0.2350 | 52% (13/25) | 0.00% | 0.2964 / 0.2099 / 0.2047 | 317.9s |
| 11 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2093 ± 0.0019 | 0.3103 ± 0.0007 | 0.2295 ± 0.0014 | +0.0899 | 0.1920 / 0.2204 | 32% (8/25) | 0.00% | 0.2964 / 0.2165 / 0.1754 | 650.7s |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2090 | 0.2538 | 0.2180 | +0.0784 | 0.1879 / 0.2159 | 100% (25/25) | 0.00% | 0.2696 / 0.2081 / 0.1763 | 0.43s |
| 13 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2095 ± 0.0001 | 0.2407 ± 0.0005 | 0.2157 ± 0.0002 | +0.0761 | 0.2032 / 0.1923 | 32% (8/25) | 0.00% | 0.2640 / 0.2016 / 0.1816 | 27.6s |
| 14 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2039 ± 0.0010 | 0.2629 ± 0.0047 | 0.2157 ± 0.0017 | +0.0761 | 0.1897 / 0.1993 | 32% (8/25) | 0.01% | 0.2741 / 0.1938 / 0.1792 | 64.1s |
| 15 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2010 ± 0.0011 | 0.2632 ± 0.0013 | 0.2134 ± 0.0009 | +0.0738 | 0.1877 / 0.1939 | 32% (8/25) | 0.00% | 0.2670 / 0.1941 / 0.1792 | 69.2s |
| 16 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.1989 ± 0.0015 | 0.2579 ± 0.0048 | 0.2107 ± 0.0012 | +0.0711 | 0.1880 / 0.1905 | 28% (7/25) | 0.00% | 0.2620 / 0.1904 / 0.1797 | 32.5s |
| 17 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2066 | 0.2010 | 0.2055 | +0.0659 | 0.1775 / 0.1871 | 40% (10/25) | 0.00% | 0.3150 / 0.1718 / 0.1298 | 30.5s |
| 18 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.1989 | 0.1959 | 0.1983 | +0.0587 | 0.1718 / 0.1854 | 40% (10/25) | 0.00% | 0.2934 / 0.1689 / 0.1327 | 34.0s |
| 19 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.1832 | 0.1915 | 0.1849 | +0.0453 | 0.1564 / 0.1719 | 40% (10/25) | 0.00% | 0.2875 / 0.1541 / 0.1130 | 18.8s |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | 0.1767 | 0.1827 | 0.1779 | +0.0384 | 0.1543 / 0.1613 | 40% (10/25) | 0.00% | 0.2590 / 0.1407 / 0.1341 | 0.30s |
| 21 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1688 | 0.1827 | 0.1716 | +0.0320 | 0.1494 / 0.1559 | 40% (10/25) | 0.00% | 0.2489 / 0.1386 / 0.1273 | 0.19s |
| 22 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1660 | 0.1669 | 0.1662 | +0.0266 | 0.1449 / 0.1557 | 40% (10/25) | 0.02% | 0.2452 / 0.1351 / 0.1182 | 0.32s |
| 23 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.1648 | 0.1593 | 0.1637 | +0.0241 | 0.1377 / 0.1469 | 40% (10/25) | 0.00% | 0.2704 / 0.1229 / 0.0978 | 69.1s |
| 24 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1383 | 0.1446 | 0.1396 | +0.0000 | 0.1110 / 0.1361 | 40% (10/25) | 0.00% | 0.2162 / 0.1093 / 0.0932 | 0.31s |
| 25 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1346 | 0.1215 | 0.1320 | -0.0076 | 0.0919 / 0.1218 | 40% (10/25) | 0.00% | 0.2350 / 0.0965 / 0.0646 | 211.0s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1241 | 0.1396 | 0.1272 | -0.0124 | 0.0879 / 0.1373 | 40% (10/25) | 0.00% | 0.2049 / 0.0907 / 0.0859 | 0.39s |
| 27 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1063 | 0.0960 | 0.1043 | -0.0353 | 0.0856 / 0.1088 | 40% (10/25) | 0.00% | 0.1437 / 0.0843 / 0.0847 | 0.31s |
| 28 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.0923 ± 0.0048 | 0.1025 ± 0.0041 | 0.0944 ± 0.0040 | -0.0452 | 0.0640 / 0.1010 | 28% (7/25) | 0.02% | 0.1949 / 0.0529 / 0.0352 | 263.0s |
| 29 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.0307 ± 0.0059 | 0.0225 ± 0.0025 | 0.0291 ± 0.0047 | -0.1105 | -0.0354 / 0.0813 | 36% (9/25) | 0.37% | 0.1787 / -0.1160 / 0.0244 | 52.6s |
| 30 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1396 | 0.0000 / 0.0000 | 40% (10/25) | 0.00% | 0.0000 / 0.0000 / 0.0000 | 0.26s |

#### Per-Episode Scores (`*` = holdout)

| Method | AiCU | DeepGreens | Croperators | iGrow | Sonoma* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_FutureCov` | 0.3330 | 0.4652 | 0.3785 | 0.2542 | 0.5273 |
| `Online_Chronos2_Future_BiasCal` | 0.2995 | 0.4019 | 0.3385 | 0.2240 | 0.4279 |
| `Chronos2_FutureCov` | 0.2991 | 0.4015 | 0.3378 | 0.2240 | 0.4285 |
| `Online_Control_Ridge` | 0.2495 | 0.3369 | 0.2905 | 0.2249 | 0.3580 |
| `TiRex2_Multivar` | 0.2649 | 0.3269 | 0.2664 | 0.2008 | 0.3946 |
| `TimesFM25_XReg_Future` | 0.2229 | 0.3082 | 0.2705 | 0.1745 | 0.3259 |
| `Online_CatBoost` | 0.2269 | 0.2680 | 0.2460 | 0.1943 | 0.3060 |
| `Control_Ridge` | 0.2465 | 0.2491 | 0.2812 | 0.2119 | 0.2484 |
| `Online_ExtraTrees_Refit` | 0.2346 | 0.2723 | 0.2514 | 0.1921 | 0.2778 |
| `TabM_Control` | 0.2269 | 0.2479 | 0.2399 | 0.1906 | 0.2797 |
| `TabICLv2_Control` | 0.2346 | 0.1717 | 0.2427 | 0.1881 | 0.3103 |
| `expert_equal_history` | 0.2092 | 0.2301 | 0.2541 | 0.1427 | 0.2538 |
| `ExtraTrees_Control` | 0.2373 | 0.1649 | 0.2494 | 0.1864 | 0.2407 |
| `CatBoost_Control` | 0.2262 | 0.1655 | 0.2337 | 0.1900 | 0.2629 |
| `XGBoost_Control` | 0.2267 | 0.1538 | 0.2327 | 0.1907 | 0.2632 |
| `LightGBM_Control` | 0.2265 | 0.1480 | 0.2309 | 0.1903 | 0.2579 |
| `Chronos3_Small_Univar` | 0.1868 | 0.2655 | 0.1981 | 0.1762 | 0.2010 |
| `TiRex2_Univar` | 0.1962 | 0.2495 | 0.1856 | 0.1643 | 0.1959 |
| `Chronos2_Univar` | 0.1647 | 0.2464 | 0.1758 | 0.1459 | 0.1915 |
| `Online_EW4d_AdaptiveAR` | 0.1616 | 0.2325 | 0.1605 | 0.1523 | 0.1827 |
| `EWMA_Diurnal_StaticAR` | 0.1539 | 0.2228 | 0.1572 | 0.1414 | 0.1827 |
| `Anomaly-Ridge` | 0.1578 | 0.1930 | 0.1647 | 0.1486 | 0.1669 |
| `TimesFM25_Univar` | 0.1536 | 0.2293 | 0.1461 | 0.1304 | 0.1593 |
| `past_only_expert_equal_history` | 0.1366 | 0.1732 | 0.1453 | 0.0983 | 0.1446 |
| `StatsForecast_MSTL_ARIMA` | 0.1103 | 0.2151 | 0.1022 | 0.1109 | 0.1215 |
| `DLinear_Proxy` | 0.0962 | 0.1733 | 0.1184 | 0.1084 | 0.1396 |
| `recipe_seed_eq` | 0.1018 | 0.1229 | 0.1248 | 0.0758 | 0.0960 |
| `TimeXer_RevIN_Future` | 0.0808 | 0.1404 | 0.0792 | 0.0688 | 0.1025 |
| `DLinear_RevIN_Exog` | -0.0115 | 0.1089 | 0.0283 | -0.0029 | 0.0225 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.2 `agc_tomato_2019_v2` (4 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Pre-Clip Viol | Horizons (1h/6h/24h) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4730 | 0.3889 | 0.4562 | +0.2928 | 0.4407 / 0.4564 | 50% (12/24) | 0.00% | 0.5409 / 0.4565 / 0.3713 | 2181.9s |
| 2 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.4201 | 0.3550 | 0.4071 | +0.2437 | 0.3923 / 0.3868 | 42% (10/24) | 0.00% | 0.4863 / 0.4080 / 0.3269 | 702.1s |
| 3 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` | 0.4197 | 0.3551 | 0.4068 | +0.2434 | 0.3920 / 0.3870 | 42% (10/24) | 0.00% | 0.4853 / 0.4081 / 0.3268 | 0.93s |
| 4 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` | 0.3589 | 0.3309 | 0.3533 | +0.1899 | 0.3341 / 0.3667 | 62% (15/24) | 0.05% | 0.4448 / 0.3303 / 0.2847 | 35.3s |
| 5 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3806 | 0.1759 | 0.3397 | +0.1763 | 0.3479 / 0.3315 | 58% (14/24) | 0.05% | 0.4407 / 0.3501 / 0.2282 | 2533.7s |
| 6 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3366 | 0.3347 | 0.3362 | +0.1728 | 0.3203 / 0.3360 | 54% (13/24) | 0.00% | 0.4309 / 0.3041 / 0.2736 | 440.6s |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | 0.3377 ± 0.0008 | 0.3031 ± 0.0005 | 0.3308 ± 0.0006 | +0.1674 | 0.3114 / 0.3322 | 67% (16/24) | 0.00% | 0.4138 / 0.3107 / 0.2678 | 372.9s |
| 8 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` | 0.3289 ± 0.0006 | 0.3031 ± 0.0005 | 0.3238 ± 0.0004 | +0.1604 | 0.3052 / 0.3179 | 67% (16/24) | 0.00% | 0.4239 / 0.3061 / 0.2412 | 453.2s |
| 9 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2733 ± 0.0005 | 0.2703 ± 0.0023 | 0.2727 ± 0.0001 | +0.1093 | 0.2543 / 0.2511 | 79% (19/24) | 0.00% | 0.3850 / 0.2175 / 0.2155 | 431.7s |
| 10 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2768 | 0.2404 | 0.2695 | +0.1061 | 0.2640 / 0.2165 | 38% (9/24) | 0.00% | 0.4197 / 0.2144 / 0.1744 | 44.1s |
| 11 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2538 | 0.2826 | 0.2596 | +0.0962 | 0.2398 / 0.2621 | 79% (19/24) | 0.09% | 0.3911 / 0.2088 / 0.1788 | 0.58s |
| 12 | `expert_equal_history` | Built-in | `R2_static` | 0.2552 | 0.2485 | 0.2538 | +0.0904 | 0.2360 / 0.2345 | 100% (24/24) | 0.00% | 0.3576 / 0.2052 / 0.1987 | 0.57s |
| 13 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2600 | 0.2273 | 0.2535 | +0.0901 | 0.2467 / 0.2068 | 38% (9/24) | 0.00% | 0.3940 / 0.2038 / 0.1625 | 23.5s |
| 14 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2576 ± 0.0006 | 0.2349 ± 0.0009 | 0.2531 ± 0.0007 | +0.0897 | 0.2361 / 0.2224 | 79% (19/24) | 0.01% | 0.3726 / 0.1947 / 0.1920 | 36.0s |
| 15 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2526 ± 0.0011 | 0.2538 ± 0.0018 | 0.2529 ± 0.0007 | +0.0895 | 0.2390 / 0.2071 | 67% (16/24) | 0.01% | 0.3638 / 0.1961 / 0.1987 | 1104.9s |
| 16 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2570 | 0.2247 | 0.2505 | +0.0871 | 0.2444 / 0.1943 | 38% (9/24) | 0.00% | 0.3947 / 0.1878 / 0.1691 | 27.2s |
| 17 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2537 ± 0.0024 | 0.2337 ± 0.0048 | 0.2497 ± 0.0015 | +0.0863 | 0.2334 / 0.2188 | 83% (20/24) | 0.00% | 0.3707 / 0.1901 / 0.1883 | 72.7s |
| 18 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2525 | 0.2132 | 0.2446 | +0.0812 | 0.2380 / 0.1892 | 38% (9/24) | 0.00% | 0.3825 / 0.1867 / 0.1648 | 89.7s |
| 19 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2419 ± 0.0009 | 0.2291 ± 0.0007 | 0.2393 ± 0.0007 | +0.0759 | 0.2221 / 0.2176 | 62% (15/24) | 0.00% | 0.3653 / 0.1754 / 0.1774 | 69.0s |
| 20 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | 0.2482 | 0.2036 | 0.2392 | +0.0758 | 0.2290 / 0.1938 | 38% (9/24) | 0.00% | 0.3699 / 0.1811 / 0.1668 | 0.42s |
| 21 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2331 ± 0.0022 | 0.2293 ± 0.0020 | 0.2323 ± 0.0014 | +0.0689 | 0.2145 / 0.2105 | 62% (15/24) | 0.00% | 0.3534 / 0.1717 / 0.1720 | 35.2s |
| 22 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.2303 | 0.1827 | 0.2208 | +0.0574 | 0.2079 / 0.1801 | 38% (9/24) | 0.00% | 0.3622 / 0.1635 / 0.1365 | 207.5s |
| 23 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2259 | 0.1814 | 0.2170 | +0.0536 | 0.2092 / 0.1778 | 38% (9/24) | 0.04% | 0.3658 / 0.1564 / 0.1287 | 0.24s |
| 24 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2060 | 0.2030 | 0.2054 | +0.0420 | 0.1974 / 0.1653 | 38% (9/24) | 0.07% | 0.3545 / 0.1316 / 0.1301 | 0.41s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1665 | 0.1512 | 0.1634 | +0.0000 | 0.1603 / 0.1030 | 38% (9/24) | 0.02% | 0.2999 / 0.0900 / 0.1003 | 0.45s |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1447 | 0.1545 | 0.1466 | -0.0168 | 0.1419 / 0.1095 | 38% (9/24) | 0.04% | 0.3047 / 0.0546 / 0.0806 | 0.37s |
| 27 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1233 ± 0.0069 | 0.1300 ± 0.0090 | 0.1247 ± 0.0067 | -0.0387 | 0.1135 / 0.1123 | 21% (5/24) | 0.07% | 0.2959 / 0.0439 / 0.0342 | 496.6s |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1124 | 0.1055 | 0.1110 | -0.0524 | 0.1103 / 0.0911 | 38% (9/24) | 0.00% | 0.2058 / 0.0547 / 0.0726 | 0.44s |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1634 | 0.0000 / 0.0000 | 36% (8/22) | 0.00% | 0.0000 / 0.0000 / 0.0000 | 0.38s |
| 30 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | -0.0353 ± 0.0019 | 0.0888 ± 0.0022 | -0.0105 ± 0.0014 | -0.1739 | -0.0344 / 0.0319 | 33% (8/24) | 1.83% | 0.2422 / -0.1597 / -0.1139 | 71.1s |

#### Per-Episode Scores (`*` = holdout)

| Method | AICU | Digilog | IUACAAS | TheAutomators | Automatoes* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_FutureCov` | 0.3912 | 0.4873 | 0.4389 | 0.5749 | 0.3889 |
| `Chronos2_FutureCov` | 0.3429 | 0.4422 | 0.3914 | 0.5039 | 0.3550 |
| `Online_Chronos2_Future_BiasCal` | 0.3427 | 0.4414 | 0.3912 | 0.5034 | 0.3551 |
| `Online_Control_Ridge` | 0.2755 | 0.3739 | 0.3302 | 0.4558 | 0.3309 |
| `TimesFM25_XReg_Future` | 0.3200 | 0.3951 | 0.3305 | 0.4768 | 0.1759 |
| `TiRex2_Multivar` | 0.3314 | 0.3102 | 0.2915 | 0.4131 | 0.3347 |
| `Online_ExtraTrees_Refit` | 0.2871 | 0.3476 | 0.3238 | 0.3922 | 0.3031 |
| `Online_CatBoost` | 0.2720 | 0.3345 | 0.3152 | 0.3941 | 0.3031 |
| `TabM_Control` | 0.2343 | 0.2267 | 0.2619 | 0.3702 | 0.2703 |
| `Chronos3_Small_Univar` | 0.2756 | 0.2758 | 0.2850 | 0.2708 | 0.2404 |
| `Control_Ridge` | 0.2195 | 0.2140 | 0.1861 | 0.3957 | 0.2826 |
| `expert_equal_history` | 0.2188 | 0.2510 | 0.1890 | 0.3619 | 0.2485 |
| `Chronos2_Univar` | 0.2555 | 0.2513 | 0.2780 | 0.2553 | 0.2273 |
| `ExtraTrees_Control` | 0.2310 | 0.2176 | 0.2578 | 0.3241 | 0.2349 |
| `TabICLv2_Control` | 0.1995 | 0.1841 | 0.2398 | 0.3871 | 0.2538 |
| `TiRex2_Univar` | 0.2614 | 0.2451 | 0.2600 | 0.2614 | 0.2247 |
| `CatBoost_Control` | 0.2536 | 0.2136 | 0.2416 | 0.3059 | 0.2337 |
| `TimesFM25_Univar` | 0.2572 | 0.2360 | 0.2681 | 0.2486 | 0.2132 |
| `XGBoost_Control` | 0.2277 | 0.2065 | 0.2304 | 0.3031 | 0.2291 |
| `Online_EW4d_AdaptiveAR` | 0.2344 | 0.2446 | 0.2635 | 0.2502 | 0.2036 |
| `LightGBM_Control` | 0.2162 | 0.1865 | 0.2261 | 0.3035 | 0.2293 |
| `StatsForecast_MSTL_ARIMA` | 0.2251 | 0.2048 | 0.2553 | 0.2360 | 0.1827 |
| `EWMA_Diurnal_StaticAR` | 0.2003 | 0.2312 | 0.2498 | 0.2221 | 0.1814 |
| `Anomaly-Ridge` | 0.1660 | 0.1948 | 0.2440 | 0.2193 | 0.2030 |
| `past_only_expert_equal_history` | 0.1543 | 0.1542 | 0.1883 | 0.1691 | 0.1512 |
| `DLinear_Proxy` | 0.1493 | 0.0989 | 0.1713 | 0.1593 | 0.1545 |
| `TimeXer_RevIN_Future` | 0.0895 | 0.0652 | 0.1660 | 0.1726 | 0.1300 |
| `recipe_seed_eq` | 0.1042 | 0.1002 | 0.1302 | 0.1151 | 0.1055 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `DLinear_RevIN_Exog` | 0.0539 | -0.1528 | -0.0736 | 0.0313 | 0.0888 |

### 4.3 `microcosm_algae_b1_2026_v2` (2 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Pre-Clip Viol | Horizons (1d/2d/3d) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| 1 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.4569 ± 0.0016 | 0.4282 ± 0.0016 | 0.4473 ± 0.0016 | +0.2454 | 0.3380 / 0.6550 | 58% (28/48) | 0.00% | 0.4278 / 0.4609 / 0.4533 | 139.4s |
| 2 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.4393 ± 0.0013 | 0.4259 ± 0.0008 | 0.4348 ± 0.0011 | +0.2329 | 0.3283 / 0.6415 | 62% (30/48) | 0.00% | 0.4086 / 0.4462 / 0.4496 | 91.7s |
| 3 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.4267 ± 0.0002 | 0.4089 ± 0.0010 | 0.4208 ± 0.0002 | +0.2189 | 0.3147 / 0.6216 | 31% (15/48) | 0.00% | 0.3926 / 0.4369 / 0.4328 | 11.5s |
| 4 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | 0.4076 ± 0.0004 | 0.3883 ± 0.0008 | 0.4012 ± 0.0001 | +0.1993 | 0.2848 / 0.6278 | 42% (20/48) | 0.00% | 0.3584 / 0.4165 / 0.4287 | 38.3s |
| 5 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4111 ± 0.0038 | 0.3807 ± 0.0010 | 0.4010 ± 0.0028 | +0.1991 | 0.2879 / 0.6133 | 60% (29/48) | 0.00% | 0.3645 / 0.4194 / 0.4190 | 1130.4s |
| 6 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4033 ± 0.0021 | 0.3925 ± 0.0006 | 0.3997 ± 0.0013 | +0.1978 | 0.2853 / 0.6103 | 69% (33/48) | 0.00% | 0.3672 / 0.4180 / 0.4139 | 770.5s |
| 7 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.3997 ± 0.0013 | 0.3788 ± 0.0003 | 0.3928 ± 0.0009 | +0.1909 | 0.2739 / 0.6251 | 46% (22/48) | 0.00% | 0.3475 / 0.4124 / 0.4184 | 11.5s |
| 8 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3784 ± 0.0012 | 0.3610 ± 0.0013 | 0.3726 ± 0.0011 | +0.1707 | 0.2551 / 0.5819 | 69% (33/48) | 0.00% | 0.3363 / 0.3917 / 0.3899 | 30.7s |
| 9 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.3764 ± 0.0009 | 0.3644 ± 0.0029 | 0.3724 ± 0.0004 | +0.1705 | 0.2548 / 0.5859 | 69% (33/48) | 0.00% | 0.3328 / 0.3928 / 0.3916 | 29.2s |
| 10 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.3692 | 0.3720 | 0.3702 | +0.1683 | 0.2524 / 0.5919 | 65% (31/48) | 0.00% | 0.3373 / 0.3946 / 0.3785 | 12.2s |
| 11 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.3677 | 0.3729 | 0.3694 | +0.1675 | 0.2476 / 0.6017 | 58% (28/48) | 0.00% | 0.3413 / 0.3869 / 0.3801 | 18.1s |
| 12 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.3691 ± 0.0000 | 0.3677 ± 0.0000 | 0.3686 ± 0.0000 | +0.1667 | 0.2418 / 0.6084 | 62% (30/48) | 0.00% | 0.3288 / 0.3868 / 0.3903 | 23.3s |
| 13 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.3634 ± 0.0007 | 0.3750 ± 0.0015 | 0.3673 ± 0.0003 | +0.1654 | 0.2473 / 0.5932 | 69% (33/48) | 0.00% | 0.3252 / 0.3988 / 0.3778 | 34.9s |
| 14 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.3726 ± 0.0011 | 0.3566 ± 0.0003 | 0.3673 ± 0.0008 | +0.1654 | 0.2520 / 0.5704 | 69% (33/48) | 0.00% | 0.3334 / 0.3842 / 0.3843 | 19.6s |
| 15 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | 0.3622 ± 0.0014 | 0.3734 ± 0.0032 | 0.3660 ± 0.0007 | +0.1641 | 0.2436 / 0.5952 | 69% (33/48) | 0.00% | 0.3212 / 0.3988 / 0.3779 | 51.5s |
| 16 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.3419 | 0.3768 | 0.3535 | +0.1516 | 0.2257 / 0.6024 | 54% (26/48) | 0.00% | 0.3102 / 0.3782 / 0.3722 | 2.55s |
| 17 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.3203 | 0.3314 | 0.3240 | +0.1221 | 0.2069 / 0.5406 | 69% (33/48) | 0.00% | 0.2960 / 0.3515 / 0.3247 | 0.84s |
| 18 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3010 | 0.3300 | 0.3107 | +0.1088 | 0.1811 / 0.5587 | 83% (40/48) | 0.00% | 0.2850 / 0.3324 / 0.3146 | 2.03s |
| 19 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2945 | 0.3361 | 0.3083 | +0.1065 | 0.1823 / 0.5565 | 69% (33/48) | 0.00% | 0.2691 / 0.3439 / 0.3121 | 0.98s |
| 20 | `expert_equal_history` | Built-in | `R2_static` | 0.2986 | 0.3218 | 0.3063 | +0.1045 | 0.1850 / 0.5308 | 100% (48/48) | 0.00% | 0.2677 / 0.3381 / 0.3132 | 0.28s |
| 21 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3025 | 0.3052 | 0.3034 | +0.1015 | 0.1636 / 0.5649 | 56% (27/48) | 0.00% | 0.2931 / 0.3139 / 0.3033 | 42.1s |
| 22 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2923 ± 0.0046 | 0.3252 ± 0.0014 | 0.3033 ± 0.0034 | +0.1014 | 0.1790 / 0.5288 | 98% (47/48) | 0.00% | 0.2584 / 0.3403 / 0.3111 | 957.5s |
| 23 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2887 | 0.3245 | 0.3006 | +0.0988 | 0.1754 / 0.5461 | 85% (41/48) | 0.00% | 0.2685 / 0.3364 / 0.2970 | 2.19s |
| 24 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2910 ± 0.0114 | 0.3162 ± 0.0122 | 0.2994 ± 0.0076 | +0.0975 | 0.1838 / 0.5092 | 96% (46/48) | 0.00% | 0.2501 / 0.3376 / 0.3105 | 266.9s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.2042 | 0.1974 | 0.2019 | +0.0000 | 0.0998 / 0.3532 | 31% (15/48) | 0.00% | 0.1489 / 0.2215 / 0.2352 | 0.18s |
| 26 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1224 | 0.1255 | 0.1234 | -0.0785 | 0.0447 / 0.2337 | 31% (15/48) | 0.00% | 0.0916 / 0.1316 / 0.1471 | 0.15s |
| 27 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0836 | 0.0829 | 0.0834 | -0.1185 | 0.0331 / 0.1537 | 31% (15/48) | 100.00% | 0.0573 / 0.0895 / 0.1033 | 0.11s |
| 28 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.2019 | 0.0000 / 0.0000 | 31% (15/48) | 0.00% | 0.0000 / 0.0000 / 0.0000 | 0.07s |
| 29 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0915 | -0.0881 | -0.0904 | -0.2923 | -0.0228 / -0.1420 | 31% (15/48) | 0.00% | -0.0906 / -0.0975 / -0.0831 | 21.3s |

#### Per-Episode Scores (`*` = holdout)

| Method | B1_MIXED | B1_OOD_A | B1_OOD_B* |
|---|---:|---:|---:|
| `TabPFNv2_Pooled` | 0.4497 | 0.4641 | 0.4282 |
| `TabICLv2_Pooled` | 0.4133 | 0.4652 | 0.4259 |
| `Pooled_ET_Residual` | 0.4205 | 0.4329 | 0.4089 |
| `ExtraTrees_Online` | 0.3986 | 0.4166 | 0.3883 |
| `RealMLP_Pooled` | 0.4002 | 0.4221 | 0.3807 |
| `TabM_Pooled` | 0.3954 | 0.4112 | 0.3925 |
| `Pooled_ET_Direct` | 0.3905 | 0.4090 | 0.3788 |
| `XGBoost_Pooled` | 0.3717 | 0.3852 | 0.3610 |
| `CatBoost_Pooled_RMSE` | 0.3718 | 0.3811 | 0.3644 |
| `EDM_SMap` | 0.3480 | 0.3904 | 0.3720 |
| `MDR_SMap_EN` | 0.3515 | 0.3839 | 0.3729 |
| `GPR_Matern_White` | 0.3440 | 0.3941 | 0.3677 |
| `CatBoost_Pooled_Huber` | 0.3580 | 0.3689 | 0.3750 |
| `LightGBM_Pooled` | 0.3699 | 0.3754 | 0.3566 |
| `CatBoost_Online` | 0.3568 | 0.3676 | 0.3734 |
| `SVR_RBF` | 0.2972 | 0.3867 | 0.3768 |
| `Pooled_Ridge` | 0.3199 | 0.3208 | 0.3314 |
| `MAR1_Gompertz_Pulse` | 0.2921 | 0.3100 | 0.3300 |
| `Huber_a10` | 0.2824 | 0.3066 | 0.3361 |
| `expert_equal_history` | 0.2824 | 0.3149 | 0.3218 |
| `PySINDy_Discrete_Pulse` | 0.2762 | 0.3289 | 0.3052 |
| `NSM_UDE_Pulse` | 0.2851 | 0.2995 | 0.3252 |
| `gLV_Abundance_Pulse` | 0.2883 | 0.2891 | 0.3245 |
| `MiRNN_Masked` | 0.2874 | 0.2946 | 0.3162 |
| `past_only_expert_equal_history` | 0.1882 | 0.2201 | 0.1974 |
| `Univar_AR1` | 0.1238 | 0.1211 | 0.1255 |
| `recipe_seed_eq` | 0.0761 | 0.0911 | 0.0829 |
| `naive` | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.0913 | -0.0918 | -0.0881 |

### 4.4 `microcosm_algae_b2_2026_v2` (2 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Pre-Clip Viol | Horizons (1d/2d/3d) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| 1 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.5146 ± 0.0005 | 0.4635 ± 0.0024 | 0.4976 ± 0.0005 | +0.2804 | 0.4689 / 0.5971 | 57% (24/42) | 0.00% | 0.4493 / 0.5122 / 0.5312 | 250.3s |
| 2 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | 0.5061 ± 0.0005 | 0.4610 ± 0.0005 | 0.4911 ± 0.0005 | +0.2739 | 0.4476 / 0.6067 | 43% (18/42) | 0.00% | 0.4225 / 0.5155 / 0.5352 | 46.8s |
| 3 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.4973 ± 0.0004 | 0.4609 ± 0.0016 | 0.4851 ± 0.0003 | +0.2679 | 0.4361 / 0.6069 | 38% (16/42) | 0.00% | 0.4444 / 0.4934 / 0.5176 | 15.0s |
| 4 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.4994 ± 0.0010 | 0.4426 ± 0.0003 | 0.4805 ± 0.0007 | +0.2633 | 0.4356 / 0.5979 | 48% (20/42) | 0.00% | 0.4150 / 0.5086 / 0.5178 | 14.5s |
| 5 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4955 | 0.4488 | 0.4799 | +0.2627 | 0.4388 / 0.5878 | 55% (23/42) | 0.00% | 0.4241 / 0.5014 / 0.5141 | 288.5s |
| 6 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.4942 | 0.4222 | 0.4702 | +0.2530 | 0.4465 / 0.5653 | 60% (25/42) | 0.00% | 0.4092 / 0.4840 / 0.5173 | 5.12s |
| 7 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4705 | 0.4371 | 0.4594 | +0.2422 | 0.4136 / 0.5840 | 62% (26/42) | 0.00% | 0.4046 / 0.4722 / 0.5014 | 225.9s |
| 8 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.4757 ± 0.0000 | 0.4180 ± 0.0000 | 0.4564 ± 0.0000 | +0.2392 | 0.4221 / 0.5607 | 62% (26/42) | 0.00% | 0.4124 / 0.4659 / 0.4910 | 62.0s |
| 9 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.4515 ± 0.0029 | 0.4586 ± 0.0010 | 0.4539 ± 0.0017 | +0.2367 | 0.4172 / 0.5634 | 64% (27/42) | 0.00% | 0.4165 / 0.4659 / 0.4792 | 129.2s |
| 10 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.4746 | 0.4113 | 0.4535 | +0.2363 | 0.4119 / 0.5722 | 71% (30/42) | 0.00% | 0.4067 / 0.4687 / 0.4852 | 25.4s |
| 11 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | 0.4636 ± 0.0028 | 0.4199 ± 0.0017 | 0.4491 ± 0.0024 | +0.2319 | 0.4048 / 0.5748 | 60% (25/42) | 0.00% | 0.3899 / 0.4680 / 0.4892 | 49.4s |
| 12 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.4660 ± 0.0006 | 0.4141 ± 0.0006 | 0.4487 ± 0.0006 | +0.2315 | 0.4050 / 0.5749 | 62% (26/42) | 0.00% | 0.3835 / 0.4694 / 0.4933 | 41.8s |
| 13 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.4629 | 0.4152 | 0.4470 | +0.2298 | 0.4012 / 0.5732 | 64% (27/42) | 0.00% | 0.3906 / 0.4682 / 0.4822 | 34.2s |
| 14 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.4527 ± 0.0009 | 0.4005 ± 0.0011 | 0.4353 ± 0.0003 | +0.2181 | 0.3775 / 0.5759 | 64% (27/42) | 0.00% | 0.3760 / 0.4552 / 0.4747 | 31.2s |
| 15 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4443 ± 0.0007 | 0.3942 ± 0.0026 | 0.4276 ± 0.0007 | +0.2104 | 0.3719 / 0.5637 | 64% (27/42) | 0.00% | 0.3737 / 0.4433 / 0.4658 | 37.0s |
| 16 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4348 ± 0.0007 | 0.3860 ± 0.0004 | 0.4185 ± 0.0006 | +0.2013 | 0.3610 / 0.5584 | 64% (27/42) | 0.00% | 0.3658 / 0.4362 / 0.4536 | 23.2s |
| 17 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.4214 | 0.3637 | 0.4022 | +0.1850 | 0.3491 / 0.5270 | 71% (30/42) | 0.00% | 0.3646 / 0.4196 / 0.4224 | 74.7s |
| 18 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.4133 | 0.3349 | 0.3872 | +0.1700 | 0.3254 / 0.5242 | 98% (41/42) | 0.00% | 0.3146 / 0.4153 / 0.4316 | 254.7s |
| 19 | `expert_equal_history` | Built-in | `R2_static` | 0.3982 | 0.3505 | 0.3823 | +0.1651 | 0.3221 / 0.5276 | 100% (42/42) | 0.00% | 0.3225 / 0.4075 / 0.4169 | 0.25s |
| 20 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.3986 | 0.3486 | 0.3820 | +0.1647 | 0.3258 / 0.5250 | 71% (30/42) | 0.00% | 0.3317 / 0.4049 / 0.4092 | 1.10s |
| 21 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.3935 | 0.3510 | 0.3793 | +0.1621 | 0.3197 / 0.5168 | 81% (34/42) | 0.00% | 0.3015 / 0.4092 / 0.4273 | 49.0s |
| 22 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.3935 | 0.3505 | 0.3792 | +0.1620 | 0.3238 / 0.5226 | 71% (30/42) | 0.00% | 0.3231 / 0.4026 / 0.4119 | 1.25s |
| 23 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3824 | 0.3344 | 0.3664 | +0.1492 | 0.2982 / 0.5191 | 98% (41/42) | 0.00% | 0.3206 / 0.3869 / 0.3917 | 2.34s |
| 24 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3588 | 0.2993 | 0.3389 | +0.1217 | 0.2512 / 0.5239 | 98% (41/42) | 0.00% | 0.2903 / 0.3628 / 0.3636 | 2.50s |
| 25 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.2199 | 0.2118 | 0.2172 | +0.0000 | 0.2042 / 0.2513 | 29% (12/42) | 0.00% | 0.1611 / 0.2263 / 0.2642 | 0.17s |
| 26 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0930 | 0.0945 | 0.0935 | -0.1237 | 0.0949 / 0.0965 | 29% (12/42) | 100.00% | 0.0654 / 0.0937 / 0.1214 | 0.12s |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0723 | 0.0624 | 0.0690 | -0.1482 | 0.0574 / 0.0917 | 29% (12/42) | 0.00% | 0.0593 / 0.0729 / 0.0749 | 0.19s |
| 28 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.2172 | 0.0000 / 0.0000 | 29% (12/42) | 0.00% | 0.0000 / 0.0000 / 0.0000 | 0.07s |
| 29 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0833 | -0.1127 | -0.0931 | -0.3103 | -0.0571 / -0.1289 | 29% (12/42) | 0.00% | -0.1046 / -0.0947 / -0.0799 | 16.0s |

#### Per-Episode Scores (`*` = holdout)

| Method | B2_MIXED | B2_OOD_A | B2_OOD_B* |
|---|---:|---:|---:|
| `TabPFNv2_Pooled` | 0.4975 | 0.5317 | 0.4635 |
| `ExtraTrees_Online` | 0.5034 | 0.5088 | 0.4610 |
| `Pooled_ET_Residual` | 0.5094 | 0.4851 | 0.4609 |
| `Pooled_ET_Direct` | 0.4993 | 0.4995 | 0.4426 |
| `RealMLP_Pooled` | 0.4691 | 0.5218 | 0.4488 |
| `SVR_RBF` | 0.4822 | 0.5062 | 0.4222 |
| `TabM_Pooled` | 0.4443 | 0.4967 | 0.4371 |
| `GPR_Matern_White` | 0.4585 | 0.4929 | 0.4180 |
| `TabICLv2_Pooled` | 0.3800 | 0.5230 | 0.4586 |
| `EDM_SMap` | 0.4742 | 0.4751 | 0.4113 |
| `CatBoost_Online` | 0.4507 | 0.4766 | 0.4199 |
| `CatBoost_Pooled_Huber` | 0.4506 | 0.4815 | 0.4141 |
| `MDR_SMap_EN` | 0.4583 | 0.4676 | 0.4152 |
| `CatBoost_Pooled_RMSE` | 0.4393 | 0.4660 | 0.4005 |
| `XGBoost_Pooled` | 0.4253 | 0.4633 | 0.3942 |
| `LightGBM_Pooled` | 0.4141 | 0.4554 | 0.3860 |
| `PySINDy_Discrete_Pulse` | 0.4023 | 0.4406 | 0.3637 |
| `NSM_UDE_Pulse` | 0.4085 | 0.4181 | 0.3349 |
| `expert_equal_history` | 0.4032 | 0.3932 | 0.3505 |
| `Pooled_Ridge` | 0.3932 | 0.4040 | 0.3486 |
| `MiRNN_Masked` | 0.3803 | 0.4068 | 0.3510 |
| `Huber_a10` | 0.3884 | 0.3987 | 0.3505 |
| `MAR1_Gompertz_Pulse` | 0.3759 | 0.3889 | 0.3344 |
| `gLV_Abundance_Pulse` | 0.3636 | 0.3539 | 0.2993 |
| `past_only_expert_equal_history` | 0.2117 | 0.2282 | 0.2118 |
| `recipe_seed_eq` | 0.0845 | 0.1015 | 0.0945 |
| `Univar_AR1` | 0.0580 | 0.0867 | 0.0624 |
| `naive` | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.0902 | -0.0763 | -0.1127 |

## 5. Skipped, Partial, or Failed Methods Audit

| Dataset | Method | Track | Regime | Hardware | Status | Min Cov | Reason / Error |
|---|---|---|---|---|---|---:|---|
| `microcosm_algae_b1_2026_v2` | `TabPFN25_Pooled` | Track I (Foundation) | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | `skipped` | 0.000 | TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your da |
