# EcologyRSI-DSH External Baselines Benchmark Summary

> **Generated (UTC)**: `2026-12-13T20:41:42Z` | **Stage**: `model_selection` (strict zero-leakage; sealed `validation` / `final_test` untouched) | **Hardware observed**: CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores), GPU (Tesla T4 (14.6GB))

## 1. Result Inventory & Coverage Audit

| Dataset | Suite | Full Valid (`ok`, 100% cov) | Smoke / Partial (`ok` subset) | Skipped / Error | Total JSONs |
|---|---|---:|---:|---:|---:|
| `agc_cucumber_2018` | `greenhouse.wide.climate@2` | 30 | 0 | 2 | 32 |
| `agc_tomato_2019` | `greenhouse.wide.climate@2` | 30 | 0 | 2 | 32 |
| `microcosm_algae_b1_2026` | `microcosm.community@1` | 29 | 0 | 1 | 30 |
| `microcosm_algae_b2_2026` | `microcosm.community@1` | 29 | 0 | 1 | 30 |

## 2. Four-Track Suite Leaderboards (Strict Train vs Holdout Separation)

> **Four-Track Taxonomy**: **Track I** = Pretrained Zero-Shot/ICL Foundation Models · **Track II** = Single-Task `R2_static` From-Scratch · **Track III** = Causal Streaming `R3_online` · **Track IV** = Cross-Task Self-Evolved Harness. Milestones without holdout evaluation are explicitly marked `N/A (train-only)`.

### 2.1 Suite `greenhouse.wide.climate@2` (8 train + 2 holdout)

#### 2.1.A Train Split Leaderboard (8 train tasks)

| Method | Track | Regime | Hardware | Train (8) | 2018 (4 tr) | 2019 (4 tr) | Δ vs `expert_eq` (tr) | Holdout (2) | Wall |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `Chronos3_Small_Covariates` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2690 | 0.2396 | 0.2985 | +0.1226 | 0.2928 | 3599.1s |
| `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2315 | 0.2002 | 0.2629 | +0.0851 | 0.2437 | 147.7s |
| `Chronos2_Covariates` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2311 | 0.2155 | 0.2468 | +0.0847 | 0.2592 | 949.3s |
| `Online_Chronos2_BiasCal` | Track III (R3 Online) | `R3_online` | GPU (Tesla T4 (14.6GB)) | 0.2306 | 0.2150 | 0.2461 | +0.0841 | 0.2587 | 1083.8s |
| **Evo Local 4-Run G9** | Track IV (Evo) | `R3_online` | Local CPU (evolution) | 0.2180 | — | — | +0.0716 | 0.2160 | — |
| `ChronosBolt_Base` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2143 | 0.1845 | 0.2440 | +0.0678 | 0.2316 | 93.4s |
| `Chronos2_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2104 | 0.1807 | 0.2402 | +0.0640 | 0.2330 | 66.9s |
| **Evo Colab V4 G7a (adopted)** | Track IV (Evo) | `R3_online` | Colab CPU (evolution) | 0.2067 | 0.1770 | 0.2364 | +0.0602 | N/A (train-only) | — |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2034 | 0.1738 | 0.2330 | +0.0570 | 0.2258 | 1.12s |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2031 ± 0.0001 | 0.1668 | 0.2394 | +0.0567 | 0.2266 ± 0.0009 | 978.2s |
| **Evo Colab V9 G6d (adopted)** | Track IV (Evo) | `R3_online` | Colab CPU (evolution) | 0.2023 | — | — | +0.0559 | N/A (train-only) | — |
| `Online_EWMA_Anomaly_Ridge` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2016 | 0.1718 | 0.2314 | +0.0552 | 0.2286 | 73.8s |
| `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1995 | 0.1601 | 0.2389 | +0.0531 | 0.2129 | 210.0s |
| `TimesFM25_XReg` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1952 | 0.1651 | 0.2253 | +0.0488 | 0.2111 | 3931.6s |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1856 | 0.1661 | 0.2052 | +0.0392 | 0.2177 | 0.21s |
| `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1785 | 0.1652 | 0.1919 | +0.0321 | 0.2042 | 0.82s |
| `ExtraTrees_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1769 ± 0.0006 | 0.1516 | 0.2021 | +0.0304 | 0.2084 ± 0.0002 | 91.3s |
| `TabM_Anomaly` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1767 ± 0.0003 | 0.1553 | 0.1982 | +0.0303 | 0.1923 ± 0.0018 | 914.9s |
| `CatBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1744 ± 0.0005 | 0.1466 | 0.2022 | +0.0279 | 0.2059 ± 0.0023 | 158.1s |
| `DHR_TargetOnly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1719 | 0.1614 | 0.1825 | +0.0255 | 0.2068 | 0.72s |
| `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1715 | 0.1309 | 0.2122 | +0.0251 | 0.1931 | 327.6s |
| `XGBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1708 ± 0.0013 | 0.1463 | 0.1954 | +0.0244 | 0.2034 ± 0.0004 | 63.9s |
| `LightGBM_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1678 ± 0.0017 | 0.1431 | 0.1924 | +0.0213 | 0.2033 ± 0.0023 | 35.6s |
| **Evo Colab V4 Gen 0 (seed)** | Track IV (Evo) | `R3_online` | Colab CPU (evolution) | 0.1602 | 0.1390 | 0.1814 | +0.0137 | N/A (train-only) | — |
| `expert_equal_history` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1464 | 0.1343 | 0.1586 | +0.0000 | 0.1696 | 1.38s |
| `PatchTST_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1303 ± 0.0007 | 0.1176 | 0.1430 | -0.0161 | 0.1723 ± 0.0020 | 382.4s |
| `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1297 | 0.1188 | 0.1407 | -0.0167 | 0.1547 | 1.29s |
| `DLinear_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1291 ± 0.0006 | 0.1129 | 0.1452 | -0.0173 | 0.1592 ± 0.0007 | 288.9s |
| `TabICLv2_Anomaly` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1219 ± 0.0004 | 0.1054 | 0.1385 | -0.0245 | 0.1696 ± 0.0011 | 1162.2s |
| `iTransformer_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1192 ± 0.0024 | 0.1030 | 0.1354 | -0.0272 | 0.1357 ± 0.0055 | 473.6s |
| `recipe_seed_eq` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1045 | 0.1033 | 0.1057 | -0.0419 | 0.1134 | 1.34s |
| `TimeXer_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1024 ± 0.0008 | 0.0923 | 0.1124 | -0.0441 | 0.1410 ± 0.0025 | 1219.5s |
| `GRU_Residual` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.0509 ± 0.0041 | 0.0522 | 0.0495 | -0.0956 | 0.0583 ± 0.0015 | 199.0s |
| `naive` | Built-in | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.0000 | 0.0000 | 0.0000 | -0.1464 | 0.0000 | 25.4s |

#### 2.1.B Holdout Split Leaderboard (2 unseen holdout tasks — train-only milestones excluded)

| Rank | Method | Track | Regime | Holdout (2) | Δ vs `expert_eq` (ho) | Train (8) |
|---:|---|---|---|---:|---:|---:|
| 1 | `Chronos3_Small_Covariates` | Track I (Foundation) | `R2_static` | 0.2928 | +0.1232 | 0.2690 |
| 2 | `Chronos2_Covariates` | Track I (Foundation) | `R2_static` | 0.2592 | +0.0896 | 0.2311 |
| 3 | `Online_Chronos2_BiasCal` | Track III (R3 Online) | `R3_online` | 0.2587 | +0.0891 | 0.2306 |
| 4 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2437 | +0.0741 | 0.2315 |
| 5 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2330 | +0.0634 | 0.2104 |
| 6 | `ChronosBolt_Base` | Track I (Foundation) | `R2_static` | 0.2316 | +0.0620 | 0.2143 |
| 7 | `Online_EWMA_Anomaly_Ridge` | Track III (R3 Online) | `R3_online` | 0.2286 | +0.0590 | 0.2016 |
| 8 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | 0.2266 ± 0.0009 | +0.0570 | 0.2031 ± 0.0001 |
| 9 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | 0.2258 | +0.0562 | 0.2034 |
| 10 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2177 | +0.0481 | 0.1856 |
| 11 | **Evo Local 4-Run G9** | Track IV (Evo) | `R3_online` | 0.2160 | +0.0464 | 0.2180 |
| 12 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2129 | +0.0433 | 0.1995 |
| 13 | `TimesFM25_XReg` | Track I (Foundation) | `R2_static` | 0.2111 | +0.0415 | 0.1952 |
| 14 | `ExtraTrees_Anomaly` | Track II (R2 Scratch) | `R2_static` | 0.2084 ± 0.0002 | +0.0389 | 0.1769 ± 0.0006 |
| 15 | `DHR_TargetOnly` | Track II (R2 Scratch) | `R2_static` | 0.2068 | +0.0372 | 0.1719 |
| 16 | `CatBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | 0.2059 ± 0.0023 | +0.0364 | 0.1744 ± 0.0005 |
| 17 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2042 | +0.0346 | 0.1785 |
| 18 | `XGBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | 0.2034 ± 0.0004 | +0.0338 | 0.1708 ± 0.0013 |
| 19 | `LightGBM_Anomaly` | Track II (R2 Scratch) | `R2_static` | 0.2033 ± 0.0023 | +0.0337 | 0.1678 ± 0.0017 |
| 20 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1931 | +0.0235 | 0.1715 |
| 21 | `TabM_Anomaly` | Track II (R2 Scratch) | `R2_static` | 0.1923 ± 0.0018 | +0.0228 | 0.1767 ± 0.0003 |
| 22 | `PatchTST_RevIN` | Track II (R2 Scratch) | `R2_static` | 0.1723 ± 0.0020 | +0.0027 | 0.1303 ± 0.0007 |
| 23 | `expert_equal_history` | Built-in | `R2_static` | 0.1696 | +0.0000 | 0.1464 |
| 24 | `TabICLv2_Anomaly` | Track I (Foundation) | `R2_static` | 0.1696 ± 0.0011 | -0.0000 | 0.1219 ± 0.0004 |
| 25 | `DLinear_RevIN` | Track II (R2 Scratch) | `R2_static` | 0.1592 ± 0.0007 | -0.0104 | 0.1291 ± 0.0006 |
| 26 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1547 | -0.0148 | 0.1297 |
| 27 | `TimeXer_RevIN` | Track II (R2 Scratch) | `R2_static` | 0.1410 ± 0.0025 | -0.0286 | 0.1024 ± 0.0008 |
| 28 | `iTransformer_RevIN` | Track II (R2 Scratch) | `R2_static` | 0.1357 ± 0.0055 | -0.0339 | 0.1192 ± 0.0024 |
| 29 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1134 | -0.0562 | 0.1045 |
| 30 | `GRU_Residual` | Track II (R2 Scratch) | `R2_static` | 0.0583 ± 0.0015 | -0.1113 | 0.0509 ± 0.0041 |
| 31 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1696 | 0.0000 |

#### 2.1.C Best Method per Evaluation Track

| Evaluation Track | Best on Train (8) | Best on Holdout (2) |
|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `Chronos3_Small_Covariates` (`0.2690`) | `Chronos3_Small_Covariates` (`0.2928`) |
| Track II · R2 From-Scratch | `EWMA_Diurnal_StaticAR` (`0.1856`) | `EWMA_Diurnal_StaticAR` (`0.2177`) |
| Track III · R3 Online Causal | `Online_Chronos2_BiasCal` (`0.2306`) | `Online_Chronos2_BiasCal` (`0.2587`) |
| Track IV · Cross-Task Evolved | **Evo Local 4-Run G9** (`0.2180`) | **Evo Local 4-Run G9** (`0.2160`) |
| Built-in Reference | `expert_equal_history` (`0.1464`) | `expert_equal_history` (`0.1696`) |

- **Evo Colab V4 G7a (adopted)**: evo:f517a068ef03 G7a (pure template 100% keep, 8/8 wins; train-only) *(source: `~/.ecogym/colab-backups/evo-f517a068ef03-api-backup.tar.gz`)*
- **Evo Colab V4 Gen 0 (seed)**: evo:f517a068ef03 Gen 0 pre-evolution seed (train-only) *(source: `~/.ecogym/colab-backups/evo-f517a068ef03-api-backup.tar.gz`)*
- **Evo Colab V9 G6d (adopted)**: evo:b01313f21b48 (unadopted G9c 0.2037; train-only, per-task archive not locally cached) *(source: `verified repo record`)*
- **Evo Local 4-Run G9**: 4-run local continuation (Run 4 G9 train 0.2180; Run 3 exact 2-holdout 0.2160) *(source: `verified repo record`)*

### 2.2 Suite `microcosm.community@1` (8 train + 4 holdout)

#### 2.2.A Train Split Leaderboard (8 train tasks)

| Method | Track | Regime | Hardware | Train (8) | B1 (3 tr) | B2 (5 tr) | Δ vs `expert_eq` (tr) | Holdout (4) | Wall |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **Evo Colab V9 G7a (adopted)** | Track IV (Evo) | `R3_online` | Colab CPU (evolution) | 0.4923 | — | — | +0.0868 | N/A (train-only) | — |
| `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4859 ± 0.0013 | 0.4622 | 0.5001 | +0.0804 | 0.4758 ± 0.0030 | 67.3s |
| `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4799 ± 0.0004 | 0.4264 | 0.5120 | +0.0744 | 0.4692 ± 0.0014 | 361.4s |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4788 ± 0.0008 | 0.4261 | 0.5105 | +0.0733 | 0.4528 ± 0.0021 | 40.7s |
| `TabICLv2_Online` | Track III (R3 Online) | `R3_online` | GPU (Tesla T4 (14.6GB)) | 0.4711 ± 0.0021 | 0.4719 | 0.4707 | +0.0656 | 0.4256 ± 0.0026 | 4089.9s |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4661 ± 0.0008 | 0.4364 | 0.4839 | +0.0606 | 0.4643 ± 0.0008 | 40.9s |
| `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4480 ± 0.0019 | 0.4351 | 0.4558 | +0.0425 | 0.4273 ± 0.0036 | 95.9s |
| `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4407 | 0.3836 | 0.4749 | +0.0352 | 0.4128 | 34.0s |
| `CatBoost_Online` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4379 ± 0.0016 | 0.4094 | 0.4550 | +0.0324 | 0.4757 ± 0.0011 | 274.2s |
| `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4361 | 0.3884 | 0.4648 | +0.0306 | 0.3974 | 20.6s |
| `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4329 ± 0.0060 | 0.3959 | 0.4550 | +0.0273 | 0.4227 ± 0.0078 | 1291.7s |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4305 ± 0.0009 | 0.3902 | 0.4547 | +0.0250 | 0.4664 ± 0.0012 | 103.7s |
| **Evo Colab V8 G3a (unadopted)** | Track IV (Evo) | `R3_online` | Colab CPU (evolution) | 0.4256 | 0.4068 | 0.4369 | +0.0201 | N/A (train-only) | — |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4253 ± 0.0019 | 0.3895 | 0.4469 | +0.0198 | 0.4334 ± 0.0022 | 98.9s |
| `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4168 | 0.3459 | 0.4594 | +0.0113 | 0.3977 | 3.57s |
| `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4121 ± 0.0015 | 0.3906 | 0.4250 | +0.0066 | 0.4275 ± 0.0013 | 55.9s |
| `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4106 ± 0.0000 | 0.3547 | 0.4442 | +0.0051 | 0.3747 ± 0.0000 | 54.3s |
| `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4092 ± 0.0052 | 0.3999 | 0.4148 | +0.0037 | 0.4189 ± 0.0066 | 1030.7s |
| `Huber_a10` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4061 | 0.3592 | 0.4342 | +0.0006 | 0.4329 | 3.39s |
| `expert_equal_history` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4055 | 0.3683 | 0.4278 | +0.0000 | 0.3937 | 1.06s |
| `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4050 ± 0.0016 | 0.3864 | 0.4161 | -0.0005 | 0.4210 ± 0.0028 | 24.2s |
| **Evo Colab V8 G2a (adopted)** | Track IV (Evo) | `R3_online` | Colab CPU (evolution) | 0.4033 | 0.3939 | 0.4090 | -0.0022 | N/A (train-only) | — |
| `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3964 | 0.3689 | 0.4129 | -0.0091 | 0.4291 | 3.29s |
| `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.3917 ± 0.0067 | 0.3173 | 0.4364 | -0.0138 | 0.3562 ± 0.0023 | 661.7s |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3789 | 0.3432 | 0.4003 | -0.0267 | 0.3900 | 3.97s |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.3621 ± 0.0008 | 0.2647 | 0.4206 | -0.0434 | 0.3873 ± 0.0046 | 1992.3s |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3619 | 0.3283 | 0.3820 | -0.0436 | 0.3809 | 42.8s |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3610 | 0.3390 | 0.3742 | -0.0445 | 0.3745 | 4.04s |
| **Evo Colab V8 Gen 0 (seed)** | Track IV (Evo) | `R3_online` | Colab CPU (evolution) | 0.3581 | 0.3553 | 0.3598 | -0.0474 | N/A (train-only) | — |
| `recipe_seed_eq` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1993 | 0.1844 | 0.2082 | -0.2062 | 0.2234 | 0.94s |
| `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1476 | 0.1717 | 0.1332 | -0.2579 | 0.1392 | 0.20s |
| `naive` | Built-in | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.0000 | 0.0000 | 0.0000 | -0.4055 | 0.0000 | 0.84s |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | -0.1235 | -0.1142 | -0.1291 | -0.5290 | -0.1531 | 17.1s |

#### 2.2.B Holdout Split Leaderboard (4 unseen holdout tasks — train-only milestones excluded)

| Rank | Method | Track | Regime | Holdout (4) | Δ vs `expert_eq` (ho) | Train (8) |
|---:|---|---|---|---:|---:|---:|
| 1 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.4758 ± 0.0030 | +0.0821 | 0.4859 ± 0.0013 |
| 2 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | 0.4757 ± 0.0011 | +0.0820 | 0.4379 ± 0.0016 |
| 3 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | 0.4692 ± 0.0014 | +0.0755 | 0.4799 ± 0.0004 |
| 4 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.4664 ± 0.0012 | +0.0727 | 0.4305 ± 0.0009 |
| 5 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.4643 ± 0.0008 | +0.0706 | 0.4661 ± 0.0008 |
| 6 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.4528 ± 0.0021 | +0.0591 | 0.4788 ± 0.0008 |
| 7 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.4334 ± 0.0022 | +0.0397 | 0.4253 ± 0.0019 |
| 8 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.4329 | +0.0392 | 0.4061 |
| 9 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.4291 | +0.0354 | 0.3964 |
| 10 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4275 ± 0.0013 | +0.0338 | 0.4121 ± 0.0015 |
| 11 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.4273 ± 0.0036 | +0.0336 | 0.4480 ± 0.0019 |
| 12 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` | 0.4256 ± 0.0026 | +0.0319 | 0.4711 ± 0.0021 |
| 13 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4227 ± 0.0078 | +0.0290 | 0.4329 ± 0.0060 |
| 14 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4210 ± 0.0028 | +0.0273 | 0.4050 ± 0.0016 |
| 15 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.4189 ± 0.0066 | +0.0252 | 0.4092 ± 0.0052 |
| 16 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.4128 | +0.0191 | 0.4407 |
| 17 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.3977 | +0.0040 | 0.4168 |
| 18 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.3974 | +0.0037 | 0.4361 |
| 19 | `expert_equal_history` | Built-in | `R2_static` | 0.3937 | +0.0000 | 0.4055 |
| 20 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3900 | -0.0037 | 0.3789 |
| 21 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3873 ± 0.0046 | -0.0064 | 0.3621 ± 0.0008 |
| 22 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3809 | -0.0128 | 0.3619 |
| 23 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.3747 ± 0.0000 | -0.0190 | 0.4106 ± 0.0000 |
| 24 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.3745 | -0.0192 | 0.3610 |
| 25 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.3562 ± 0.0023 | -0.0375 | 0.3917 ± 0.0067 |
| 26 | `recipe_seed_eq` | Built-in | `R2_static` | 0.2234 | -0.1703 | 0.1993 |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1392 | -0.2545 | 0.1476 |
| 28 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.3937 | 0.0000 |
| 29 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.1531 | -0.5468 | -0.1235 |

#### 2.2.C Best Method per Evaluation Track

| Evaluation Track | Best on Train (8) | Best on Holdout (4) |
|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | `TabPFNv2_Pooled` (`0.4859 ± 0.0013`) | `TabPFNv2_Pooled` (`0.4758 ± 0.0030`) |
| Track II · R2 From-Scratch | `Pooled_ET_Direct` (`0.4788 ± 0.0008`) | `CatBoost_Pooled_Huber` (`0.4664 ± 0.0012`) |
| Track III · R3 Online Causal | `ExtraTrees_Online` (`0.4799 ± 0.0004`) | `CatBoost_Online` (`0.4757 ± 0.0011`) |
| Track IV · Cross-Task Evolved | **Evo Colab V9 G7a (adopted)** (`0.4923`) | N/A (train-only) |
| Built-in Reference | `expert_equal_history` (`0.4055`) | `expert_equal_history` (`0.3937`) |

- **Evo Colab V9 G7a (adopted)**: evo:34c1dafba48d G7a 0.4923 (tpl 0.4938; unadopted G8a 0.4947; train-only) *(source: `verified repo record`)*
- **Evo Colab V8 G3a (unadopted)**: evo:0ecf11c10dd9 G3a (tpl 0.4186; phosphorus unlocked; train-only) *(source: `reports/colab-evolution-review-and-delivery-2026-12-11.md`)*
- **Evo Colab V8 G2a (adopted)**: evo:0ecf11c10dd9 G2a (tpl 0.3951; train-only) *(source: `reports/colab-evolution-review-and-delivery-2026-12-11.md`)*
- **Evo Colab V8 Gen 0 (seed)**: evo:0ecf11c10dd9 Gen 0 pre-evolution seed (train-only) *(source: `reports/colab-evolution-review-and-delivery-2026-12-11.md`)*

## 3. Paired Statistical Comparisons (`ecogym.evaluation.suite` Wilcoxon / Hodges-Lehmann / Paired-t)

### 3.1 `greenhouse.wide.climate@2`

#### Paired vs `expert_equal_history` (all 10 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Small_Covariates` | Track I (Foundation) | 10 | +0.1228 | +0.1232 | [+0.1029, +0.1428] | [+0.1028, +0.1427] | 0.0020 | 10/0/0 |
| `Chronos3_Small_Univar` | Track I (Foundation) | 10 | +0.0829 | +0.0840 | [+0.0679, +0.1006] | [+0.0654, +0.1004] | 0.0020 | 10/0/0 |
| `Chronos2_Covariates` | Track I (Foundation) | 10 | +0.0857 | +0.0840 | [+0.0743, +0.0962] | [+0.0754, +0.0960] | 0.0020 | 10/0/0 |
| `Online_Chronos2_BiasCal` | Track III (R3 Online) | 10 | +0.0851 | +0.0834 | [+0.0742, +0.0956] | [+0.0750, +0.0953] | 0.0020 | 10/0/0 |
| `ChronosBolt_Base` | Track I (Foundation) | 10 | +0.0667 | +0.0676 | [+0.0539, +0.0802] | [+0.0524, +0.0810] | 0.0020 | 10/0/0 |
| `Chronos2_Univar` | Track I (Foundation) | 10 | +0.0639 | +0.0644 | [+0.0467, +0.0797] | [+0.0477, +0.0801] | 0.0020 | 10/0/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | 10 | +0.0568 | +0.0573 | [+0.0413, +0.0740] | [+0.0400, +0.0736] | 0.0020 | 10/0/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | 10 | +0.0568 | +0.0580 | [+0.0345, +0.0771] | [+0.0368, +0.0768] | 0.0020 | 10/0/0 |
| `Online_EWMA_Anomaly_Ridge` | Track III (R3 Online) | 10 | +0.0560 | +0.0570 | [+0.0360, +0.0729] | [+0.0385, +0.0734] | 0.0020 | 10/0/0 |
| `TimesFM25_Univar` | Track I (Foundation) | 10 | +0.0511 | +0.0522 | [+0.0258, +0.0776] | [+0.0280, +0.0742] | 0.0039 | 9/1/0 |
| `TimesFM25_XReg` | Track I (Foundation) | 10 | +0.0473 | +0.0483 | [+0.0271, +0.0676] | [+0.0290, +0.0657] | 0.0020 | 10/0/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | 10 | +0.0410 | +0.0411 | [+0.0274, +0.0537] | [+0.0272, +0.0548] | 0.0020 | 10/0/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | 10 | +0.0326 | +0.0329 | [+0.0226, +0.0433] | [+0.0236, +0.0417] | 0.0020 | 10/0/0 |
| `ExtraTrees_Anomaly` | Track II (R2 Scratch) | 10 | +0.0321 | +0.0320 | [+0.0190, +0.0465] | [+0.0194, +0.0449] | 0.0020 | 10/0/0 |
| `TabM_Anomaly` | Track II (R2 Scratch) | 10 | +0.0288 | +0.0285 | [+0.0162, +0.0421] | [+0.0162, +0.0414] | 0.0020 | 10/0/0 |
| `CatBoost_Anomaly` | Track II (R2 Scratch) | 10 | +0.0296 | +0.0311 | [+0.0137, +0.0457] | [+0.0132, +0.0460] | 0.0098 | 8/2/0 |
| `DHR_TargetOnly` | Track II (R2 Scratch) | 10 | +0.0278 | +0.0289 | [+0.0175, +0.0389] | [+0.0177, +0.0380] | 0.0020 | 10/0/0 |
| `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | 10 | +0.0248 | +0.0252 | [-0.0017, +0.0551] | [-0.0028, +0.0524] | 0.1055 | 7/3/0 |
| `XGBoost_Anomaly` | Track II (R2 Scratch) | 10 | +0.0263 | +0.0270 | [+0.0107, +0.0416] | [+0.0115, +0.0411] | 0.0098 | 8/2/0 |
| `LightGBM_Anomaly` | Track II (R2 Scratch) | 10 | +0.0238 | +0.0257 | [+0.0076, +0.0414] | [+0.0078, +0.0398] | 0.0098 | 8/2/0 |
| `PatchTST_RevIN` | Track II (R2 Scratch) | 10 | -0.0123 | -0.0132 | [-0.0319, +0.0042] | [-0.0280, +0.0034] | 0.1934 | 4/6/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | 10 | -0.0163 | -0.0148 | [-0.0322, +0.0005] | [-0.0314, -0.0012] | 0.0645 | 3/7/0 |
| `DLinear_RevIN` | Track II (R2 Scratch) | 10 | -0.0160 | -0.0118 | [-0.0297, -0.0018] | [-0.0298, -0.0021] | 0.0098 | 2/8/0 |
| `TabICLv2_Anomaly` | Track I (Foundation) | 10 | -0.0196 | -0.0211 | [-0.0444, +0.0043] | [-0.0424, +0.0033] | 0.1309 | 3/7/0 |
| `iTransformer_RevIN` | Track II (R2 Scratch) | 10 | -0.0286 | -0.0297 | [-0.0533, -0.0096] | [-0.0469, -0.0102] | 0.0098 | 1/9/0 |
| `recipe_seed_eq` | Built-in | 10 | -0.0448 | -0.0456 | [-0.0573, -0.0321] | [-0.0564, -0.0331] | 0.0020 | 0/10/0 |
| `TimeXer_RevIN` | Track II (R2 Scratch) | 10 | -0.0410 | -0.0422 | [-0.0603, -0.0253] | [-0.0598, -0.0222] | 0.0039 | 1/9/0 |
| `GRU_Residual` | Track II (R2 Scratch) | 10 | -0.0987 | -0.1001 | [-0.1340, -0.0655] | [-0.1283, -0.0691] | 0.0020 | 0/10/0 |
| `naive` | Built-in | 10 | -0.1510 | -0.1513 | [-0.1696, -0.1339] | [-0.1710, -0.1311] | 0.0020 | 0/10/0 |

#### Paired vs `Evo Colab V4 G7a (adopted)` (8 training tasks; negative Δ = evolution leads)

| External Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Small_Covariates` | Track I (Foundation) | 8 | +0.0624 | +0.0633 | [+0.0500, +0.0743] | [+0.0509, +0.0738] | 0.0078 | 8/0/0 |
| `Chronos3_Small_Univar` | Track I (Foundation) | 8 | +0.0249 | +0.0237 | [+0.0205, +0.0318] | [+0.0192, +0.0305] | 0.0078 | 8/0/0 |
| `Chronos2_Covariates` | Track I (Foundation) | 8 | +0.0245 | +0.0247 | [+0.0096, +0.0435] | [+0.0101, +0.0388] | 0.0078 | 8/0/0 |
| `Online_Chronos2_BiasCal` | Track III (R3 Online) | 8 | +0.0239 | +0.0241 | [+0.0092, +0.0428] | [+0.0095, +0.0383] | 0.0078 | 8/0/0 |
| `ChronosBolt_Base` | Track I (Foundation) | 8 | +0.0076 | +0.0074 | [-0.0059, +0.0225] | [-0.0054, +0.0206] | 0.3125 | 5/3/0 |
| `Chronos2_Univar` | Track I (Foundation) | 8 | +0.0038 | +0.0037 | [-0.0063, +0.0135] | [-0.0044, +0.0120] | 0.3125 | 4/4/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | 8 | -0.0033 | -0.0027 | [-0.0068, +0.0000] | [-0.0066, +0.0000] | 0.0547 | 1/7/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | 8 | -0.0036 | -0.0035 | [-0.0109, +0.0041] | [-0.0100, +0.0028] | 0.2500 | 3/5/0 |
| `Online_EWMA_Anomaly_Ridge` | Track III (R3 Online) | 8 | -0.0051 | -0.0038 | [-0.0105, +0.0000] | [-0.0101, +0.0000] | 0.0547 | 1/7/0 |
| `TimesFM25_Univar` | Track I (Foundation) | 8 | -0.0072 | -0.0066 | [-0.0202, +0.0081] | [-0.0207, +0.0063] | 0.1953 | 2/6/0 |
| `TimesFM25_XReg` | Track I (Foundation) | 8 | -0.0115 | -0.0112 | [-0.0254, +0.0036] | [-0.0235, +0.0006] | 0.0781 | 2/6/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | 8 | -0.0210 | -0.0217 | [-0.0348, -0.0096] | [-0.0314, -0.0106] | 0.0078 | 0/8/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | 8 | -0.0281 | -0.0283 | [-0.0508, -0.0061] | [-0.0475, -0.0087] | 0.0078 | 0/8/0 |
| `ExtraTrees_Anomaly` | Track II (R2 Scratch) | 8 | -0.0298 | -0.0283 | [-0.0468, -0.0153] | [-0.0444, -0.0152] | 0.0078 | 0/8/0 |
| `TabM_Anomaly` | Track II (R2 Scratch) | 8 | -0.0300 | -0.0273 | [-0.0455, -0.0184] | [-0.0433, -0.0166] | 0.0078 | 0/8/0 |
| `CatBoost_Anomaly` | Track II (R2 Scratch) | 8 | -0.0323 | -0.0296 | [-0.0524, -0.0158] | [-0.0496, -0.0150] | 0.0078 | 0/8/0 |
| `DHR_TargetOnly` | Track II (R2 Scratch) | 8 | -0.0348 | -0.0319 | [-0.0590, -0.0116] | [-0.0572, -0.0123] | 0.0078 | 0/8/0 |
| `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | 8 | -0.0352 | -0.0344 | [-0.0546, -0.0175] | [-0.0511, -0.0192] | 0.0078 | 0/8/0 |
| `XGBoost_Anomaly` | Track II (R2 Scratch) | 8 | -0.0359 | -0.0342 | [-0.0561, -0.0184] | [-0.0537, -0.0181] | 0.0078 | 0/8/0 |
| `LightGBM_Anomaly` | Track II (R2 Scratch) | 8 | -0.0389 | -0.0386 | [-0.0611, -0.0183] | [-0.0581, -0.0198] | 0.0078 | 0/8/0 |
| `expert_equal_history` | Built-in | 8 | -0.0602 | -0.0622 | [-0.0817, -0.0424] | [-0.0810, -0.0395] | 0.0078 | 0/8/0 |
| `PatchTST_RevIN` | Track II (R2 Scratch) | 8 | -0.0763 | -0.0663 | [-0.0992, -0.0579] | [-0.0991, -0.0536] | 0.0078 | 0/8/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | 8 | -0.0769 | -0.0705 | [-0.1082, -0.0538] | [-0.1038, -0.0501] | 0.0078 | 0/8/0 |
| `DLinear_RevIN` | Track II (R2 Scratch) | 8 | -0.0776 | -0.0755 | [-0.0951, -0.0600] | [-0.0952, -0.0599] | 0.0078 | 0/8/0 |
| `TabICLv2_Anomaly` | Track I (Foundation) | 8 | -0.0847 | -0.0798 | [-0.1261, -0.0530] | [-0.1168, -0.0526] | 0.0078 | 0/8/0 |
| `iTransformer_RevIN` | Track II (R2 Scratch) | 8 | -0.0875 | -0.0821 | [-0.1065, -0.0671] | [-0.1083, -0.0666] | 0.0078 | 0/8/0 |
| `recipe_seed_eq` | Built-in | 8 | -0.1022 | -0.1044 | [-0.1374, -0.0648] | [-0.1331, -0.0712] | 0.0078 | 0/8/0 |
| `TimeXer_RevIN` | Track II (R2 Scratch) | 8 | -0.1043 | -0.0901 | [-0.1373, -0.0821] | [-0.1362, -0.0724] | 0.0078 | 0/8/0 |
| `GRU_Residual` | Track II (R2 Scratch) | 8 | -0.1558 | -0.1417 | [-0.1960, -0.1199] | [-0.1990, -0.1126] | 0.0078 | 0/8/0 |
| `naive` | Built-in | 8 | -0.2067 | -0.2070 | [-0.2430, -0.1630] | [-0.2398, -0.1735] | 0.0078 | 0/8/0 |

### 3.2 `microcosm.community@1`

#### Paired vs `expert_equal_history` (all 12 tasks)

| Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `TabPFNv2_Pooled` | Track I (Foundation) | 12 | +0.0810 | +0.0835 | [+0.0493, +0.1069] | [+0.0546, +0.1073] | 0.0005 | 12/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | 12 | +0.0747 | +0.0676 | [+0.0424, +0.1115] | [+0.0407, +0.1088] | 0.0005 | 12/0/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | 12 | +0.0686 | +0.0592 | [+0.0416, +0.1026] | [+0.0370, +0.1001] | 0.0005 | 12/0/0 |
| `TabICLv2_Online` | Track III (R3 Online) | 12 | +0.0544 | +0.0575 | [+0.0126, +0.0986] | [+0.0143, +0.0945] | 0.0269 | 9/3/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | 12 | +0.0639 | +0.0674 | [+0.0409, +0.0918] | [+0.0284, +0.0994] | 0.0093 | 11/1/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | 12 | +0.0396 | +0.0491 | [+0.0070, +0.0762] | [+0.0066, +0.0725] | 0.0210 | 9/3/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | 12 | +0.0298 | +0.0318 | [+0.0072, +0.0523] | [+0.0098, +0.0498] | 0.0122 | 10/2/0 |
| `CatBoost_Online` | Track III (R3 Online) | 12 | +0.0489 | +0.0428 | [+0.0185, +0.0815] | [+0.0187, +0.0792] | 0.0005 | 12/0/0 |
| `EDM_SMap` | Track II (R2 Scratch) | 12 | +0.0216 | +0.0269 | [+0.0001, +0.0471] | [-0.0021, +0.0454] | 0.0425 | 10/2/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | 12 | +0.0279 | +0.0225 | [+0.0079, +0.0509] | [+0.0075, +0.0484] | 0.0049 | 10/2/0 |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | 12 | +0.0409 | +0.0375 | [+0.0151, +0.0736] | [+0.0129, +0.0689] | 0.0068 | 10/2/0 |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | 12 | +0.0264 | +0.0265 | [-0.0031, +0.0568] | [-0.0016, +0.0545] | 0.0771 | 9/3/0 |
| `SVR_RBF` | Track II (R2 Scratch) | 12 | +0.0089 | +0.0092 | [-0.0164, +0.0351] | [-0.0138, +0.0316] | 0.4238 | 7/5/0 |
| `XGBoost_Pooled` | Track II (R2 Scratch) | 12 | +0.0157 | +0.0197 | [-0.0275, +0.0561] | [-0.0214, +0.0527] | 0.3804 | 8/4/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | 12 | -0.0029 | +0.0028 | [-0.0298, +0.0225] | [-0.0290, +0.0232] | 0.7910 | 7/5/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | 12 | +0.0108 | +0.0078 | [-0.0356, +0.0530] | [-0.0303, +0.0520] | 0.6221 | 7/5/0 |
| `Huber_a10` | Track II (R2 Scratch) | 12 | +0.0135 | +0.0093 | [-0.0081, +0.0373] | [-0.0082, +0.0351] | 0.3804 | 6/6/0 |
| `LightGBM_Pooled` | Track II (R2 Scratch) | 12 | +0.0087 | +0.0113 | [-0.0334, +0.0494] | [-0.0282, +0.0457] | 0.6221 | 8/4/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | 12 | +0.0057 | +0.0036 | [-0.0220, +0.0310] | [-0.0173, +0.0288] | 0.7910 | 6/6/0 |
| `MiRNN_Masked` | Track II (R2 Scratch) | 12 | -0.0217 | -0.0211 | [-0.0492, +0.0090] | [-0.0481, +0.0047] | 0.1514 | 4/8/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | 12 | -0.0190 | -0.0188 | [-0.0513, +0.0139] | [-0.0481, +0.0101] | 0.1763 | 4/8/0 |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | 12 | -0.0311 | -0.0235 | [-0.0670, +0.0070] | [-0.0660, +0.0038] | 0.0923 | 4/8/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | 12 | -0.0334 | -0.0330 | [-0.0633, +0.0012] | [-0.0651, -0.0017] | 0.0522 | 4/8/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | 12 | -0.0361 | -0.0349 | [-0.0715, -0.0006] | [-0.0691, -0.0030] | 0.0425 | 3/9/0 |
| `recipe_seed_eq` | Built-in | 12 | -0.1942 | -0.1955 | [-0.2540, -0.1339] | [-0.2460, -0.1425] | 0.0005 | 0/12/0 |
| `Univar_AR1` | Track II (R2 Scratch) | 12 | -0.2568 | -0.2621 | [-0.3271, -0.1796] | [-0.3242, -0.1893] | 0.0005 | 0/12/0 |
| `naive` | Built-in | 12 | -0.4016 | -0.4056 | [-0.4905, -0.3208] | [-0.4742, -0.3290] | 0.0005 | 0/12/0 |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | 12 | -0.5349 | -0.5355 | [-0.6383, -0.4381] | [-0.6269, -0.4430] | 0.0005 | 0/12/0 |

#### Paired vs `Evo Colab V8 G3a (unadopted)` (8 training tasks; negative Δ = evolution leads)

| External Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `TabPFNv2_Pooled` | Track I (Foundation) | 8 | +0.0603 | +0.0606 | [+0.0355, +0.0832] | [+0.0407, +0.0798] | 0.0078 | 8/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | 8 | +0.0542 | +0.0388 | [+0.0197, +0.1040] | [+0.0094, +0.0991] | 0.0078 | 8/0/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | 8 | +0.0532 | +0.0484 | [+0.0178, +0.0922] | [+0.0101, +0.0963] | 0.0078 | 8/0/0 |
| `TabICLv2_Online` | Track III (R3 Online) | 8 | +0.0455 | +0.0415 | [+0.0226, +0.0726] | [+0.0208, +0.0702] | 0.0078 | 8/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | 8 | +0.0405 | +0.0377 | [-0.0062, +0.0833] | [-0.0007, +0.0817] | 0.0781 | 7/1/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | 8 | +0.0224 | +0.0239 | [-0.0107, +0.0493] | [-0.0033, +0.0481] | 0.1094 | 6/2/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | 8 | +0.0151 | +0.0079 | [-0.0244, +0.0607] | [-0.0232, +0.0533] | 0.4609 | 4/4/0 |
| `CatBoost_Online` | Track III (R3 Online) | 8 | +0.0122 | +0.0118 | [-0.0092, +0.0342] | [-0.0069, +0.0314] | 0.2500 | 5/3/0 |
| `EDM_SMap` | Track II (R2 Scratch) | 8 | +0.0105 | +0.0020 | [-0.0218, +0.0510] | [-0.0260, +0.0470] | 0.9453 | 3/5/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | 8 | +0.0072 | +0.0052 | [-0.0207, +0.0356] | [-0.0174, +0.0318] | 0.7422 | 5/3/0 |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | 8 | +0.0049 | +0.0030 | [-0.0174, +0.0309] | [-0.0173, +0.0271] | 0.8438 | 4/4/0 |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | 8 | -0.0003 | -0.0037 | [-0.0275, +0.0291] | [-0.0256, +0.0250] | 0.8438 | 4/4/0 |
| `SVR_RBF` | Track II (R2 Scratch) | 8 | -0.0088 | -0.0083 | [-0.0577, +0.0385] | [-0.0543, +0.0367] | 0.5469 | 2/6/0 |
| `XGBoost_Pooled` | Track II (R2 Scratch) | 8 | -0.0135 | -0.0168 | [-0.0440, +0.0213] | [-0.0414, +0.0144] | 0.2500 | 2/6/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | 8 | -0.0150 | -0.0211 | [-0.0499, +0.0322] | [-0.0521, +0.0221] | 0.3828 | 2/6/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | 8 | -0.0164 | -0.0166 | [-0.0462, +0.0132] | [-0.0455, +0.0126] | 0.3125 | 2/6/0 |
| `Huber_a10` | Track II (R2 Scratch) | 8 | -0.0195 | -0.0200 | [-0.0516, +0.0218] | [-0.0553, +0.0162] | 0.1953 | 2/6/0 |
| `expert_equal_history` | Built-in | 8 | -0.0201 | -0.0231 | [-0.0487, +0.0131] | [-0.0474, +0.0072] | 0.1484 | 2/6/0 |
| `LightGBM_Pooled` | Track II (R2 Scratch) | 8 | -0.0207 | -0.0227 | [-0.0503, +0.0052] | [-0.0476, +0.0063] | 0.1953 | 3/5/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | 8 | -0.0292 | -0.0289 | [-0.0480, -0.0119] | [-0.0440, -0.0145] | 0.0078 | 0/8/0 |
| `MiRNN_Masked` | Track II (R2 Scratch) | 8 | -0.0339 | -0.0256 | [-0.0900, +0.0132] | [-0.0829, +0.0150] | 0.1484 | 3/5/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | 8 | -0.0468 | -0.0469 | [-0.0903, +0.0214] | [-0.1000, +0.0064] | 0.1094 | 1/7/0 |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | 8 | -0.0635 | -0.0604 | [-0.1433, +0.0201] | [-0.1359, +0.0089] | 0.0781 | 1/7/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | 8 | -0.0638 | -0.0680 | [-0.1175, -0.0171] | [-0.1058, -0.0217] | 0.0156 | 1/7/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | 8 | -0.0646 | -0.0716 | [-0.1052, -0.0081] | [-0.1111, -0.0181] | 0.0156 | 1/7/0 |
| `recipe_seed_eq` | Built-in | 8 | -0.2264 | -0.2241 | [-0.3126, -0.1480] | [-0.2970, -0.1557] | 0.0078 | 0/8/0 |
| `Univar_AR1` | Track II (R2 Scratch) | 8 | -0.2780 | -0.2721 | [-0.3606, -0.2024] | [-0.3546, -0.2014] | 0.0078 | 0/8/0 |
| `naive` | Built-in | 8 | -0.4256 | -0.4230 | [-0.5333, -0.3142] | [-0.5252, -0.3260] | 0.0078 | 0/8/0 |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | 8 | -0.5491 | -0.5503 | [-0.6848, -0.4086] | [-0.6733, -0.4250] | 0.0078 | 0/8/0 |

#### Paired vs `Evo Colab V8 G2a (adopted)` (8 training tasks; negative Δ = evolution leads)

| External Method | Track | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---:|---:|---:|---|---|---:|---:|
| `TabPFNv2_Pooled` | Track I (Foundation) | 8 | +0.0826 | +0.0727 | [+0.0575, +0.1206] | [+0.0485, +0.1166] | 0.0078 | 8/0/0 |
| `ExtraTrees_Online` | Track III (R3 Online) | 8 | +0.0765 | +0.0580 | [+0.0275, +0.1299] | [+0.0205, +0.1326] | 0.0078 | 8/0/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | 8 | +0.0755 | +0.0635 | [+0.0254, +0.1337] | [+0.0203, +0.1307] | 0.0078 | 8/0/0 |
| `TabICLv2_Online` | Track III (R3 Online) | 8 | +0.0678 | +0.0652 | [+0.0440, +0.0942] | [+0.0447, +0.0909] | 0.0078 | 8/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | 8 | +0.0628 | +0.0588 | [+0.0062, +0.1266] | [+0.0109, +0.1147] | 0.0234 | 7/1/0 |
| `TabICLv2_Pooled` | Track I (Foundation) | 8 | +0.0447 | +0.0416 | [+0.0139, +0.0829] | [+0.0121, +0.0773] | 0.0156 | 7/1/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | 8 | +0.0374 | +0.0411 | [-0.0145, +0.1020] | [-0.0109, +0.0856] | 0.3125 | 4/4/0 |
| `CatBoost_Online` | Track III (R3 Online) | 8 | +0.0345 | +0.0357 | [+0.0078, +0.0613] | [+0.0108, +0.0583] | 0.0156 | 7/1/0 |
| `EDM_SMap` | Track II (R2 Scratch) | 8 | +0.0328 | +0.0340 | [-0.0062, +0.0838] | [-0.0066, +0.0722] | 0.1094 | 6/2/0 |
| `RealMLP_Pooled` | Track II (R2 Scratch) | 8 | +0.0295 | +0.0273 | [-0.0033, +0.0604] | [+0.0018, +0.0573] | 0.1094 | 5/3/0 |
| `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | 8 | +0.0272 | +0.0273 | [-0.0141, +0.0671] | [-0.0069, +0.0613] | 0.1484 | 5/3/0 |
| `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | 8 | +0.0220 | +0.0152 | [-0.0122, +0.0656] | [-0.0133, +0.0574] | 0.4609 | 4/4/0 |
| `SVR_RBF` | Track II (R2 Scratch) | 8 | +0.0135 | +0.0156 | [-0.0464, +0.0850] | [-0.0405, +0.0675] | 0.6406 | 4/4/0 |
| `XGBoost_Pooled` | Track II (R2 Scratch) | 8 | +0.0088 | +0.0015 | [-0.0266, +0.0464] | [-0.0262, +0.0438] | 1.0000 | 3/5/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | 8 | +0.0073 | +0.0106 | [-0.0368, +0.0686] | [-0.0384, +0.0530] | 0.7422 | 3/5/0 |
| `TabM_Pooled` | Track II (R2 Scratch) | 8 | +0.0059 | +0.0053 | [-0.0323, +0.0515] | [-0.0295, +0.0412] | 0.9453 | 3/5/0 |
| `Huber_a10` | Track II (R2 Scratch) | 8 | +0.0028 | +0.0040 | [-0.0395, +0.0404] | [-0.0370, +0.0425] | 0.9453 | 3/5/0 |
| `expert_equal_history` | Built-in | 8 | +0.0022 | +0.0034 | [-0.0358, +0.0482] | [-0.0321, +0.0365] | 1.0000 | 3/5/0 |
| `LightGBM_Pooled` | Track II (R2 Scratch) | 8 | +0.0016 | +0.0016 | [-0.0338, +0.0363] | [-0.0290, +0.0323] | 1.0000 | 3/5/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | 8 | -0.0069 | -0.0074 | [-0.0331, +0.0192] | [-0.0315, +0.0176] | 0.4609 | 3/5/0 |
| `MiRNN_Masked` | Track II (R2 Scratch) | 8 | -0.0116 | -0.0100 | [-0.0807, +0.0473] | [-0.0723, +0.0490] | 0.8438 | 4/4/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | 8 | -0.0245 | -0.0324 | [-0.0712, +0.0342] | [-0.0739, +0.0249] | 0.1484 | 1/7/0 |
| `NSM_UDE_Pulse` | Track II (R2 Scratch) | 8 | -0.0412 | -0.0367 | [-0.1289, +0.0414] | [-0.1183, +0.0358] | 0.3125 | 2/6/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | 8 | -0.0415 | -0.0400 | [-0.0861, -0.0016] | [-0.0778, -0.0051] | 0.0391 | 1/7/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | 8 | -0.0423 | -0.0554 | [-0.0918, +0.0109] | [-0.0913, +0.0067] | 0.1484 | 2/6/0 |
| `recipe_seed_eq` | Built-in | 8 | -0.2041 | -0.2020 | [-0.3012, -0.1207] | [-0.2813, -0.1268] | 0.0078 | 0/8/0 |
| `Univar_AR1` | Track II (R2 Scratch) | 8 | -0.2557 | -0.2548 | [-0.3222, -0.1865] | [-0.3181, -0.1933] | 0.0078 | 0/8/0 |
| `naive` | Built-in | 8 | -0.4033 | -0.3966 | [-0.5232, -0.2974] | [-0.5035, -0.3031] | 0.0078 | 0/8/0 |
| `Chronos2_ShortSeq_Control` | Track I (Foundation) | 8 | -0.5268 | -0.5327 | [-0.6635, -0.3954] | [-0.6510, -0.4026] | 0.0078 | 0/8/0 |

## 4. Per-Dataset Detailed Leaderboards

### 4.1 `agc_cucumber_2018` (4 train + 1 holdout)

| # | Method | Track | Regime | Hardware | Train | Holdout | All | Horizons (1h/6h/24h) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `Chronos3_Small_Covariates` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2396 | 0.2521 | 0.2421 | 0.3456 / 0.2267 / 0.1541 | 1.000 | 1314.3s | +0.1073 |
| 2 | `Chronos2_Covariates` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2155 | 0.2207 | 0.2165 | 0.3035 / 0.1946 / 0.1515 | 1.000 | 354.9s | +0.0818 |
| 3 | `Online_Chronos2_BiasCal` | Track III (R3 Online) | `R3_online` | GPU (Tesla T4 (14.6GB)) | 0.2150 | 0.2200 | 0.2160 | 0.3026 / 0.1941 / 0.1512 | 1.000 | 415.7s | +0.0812 |
| 4 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2002 | 0.1958 | 0.1993 | 0.3010 / 0.1672 / 0.1298 | 1.000 | 57.8s | +0.0645 |
| 5 | `ChronosBolt_Base` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1845 | 0.1896 | 0.1855 | 0.2726 / 0.1551 / 0.1289 | 1.000 | 37.0s | +0.0507 |
| 6 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1807 | 0.1854 | 0.1816 | 0.2779 / 0.1466 / 0.1203 | 1.000 | 27.4s | +0.0469 |
| 7 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1738 | 0.1801 | 0.1751 | 0.2470 / 0.1420 / 0.1362 | 1.000 | 0.44s | +0.0403 |
| 8 | `Online_EWMA_Anomaly_Ridge` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1718 | 0.1849 | 0.1745 | 0.2570 / 0.1476 / 0.1188 | 1.000 | 28.2s | +0.0397 |
| 9 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1668 ± 0.0006 | 0.1777 ± 0.0016 | 0.1690 ± 0.0005 | 0.2461 / 0.1490 / 0.1120 | 1.000 | 368.3s | +0.0342 |
| 10 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1661 | 0.1782 | 0.1685 | 0.2367 / 0.1392 / 0.1296 | 1.000 | 0.09s | +0.0337 |
| 11 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1652 | 0.1605 | 0.1643 | 0.2369 / 0.1319 / 0.1241 | 1.000 | 0.34s | +0.0295 |
| 12 | `DHR_TargetOnly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1614 | 0.1739 | 0.1639 | 0.2305 / 0.1372 / 0.1239 | 1.000 | 0.31s | +0.0291 |
| 13 | `TimesFM25_XReg` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1651 | 0.1578 | 0.1637 | 0.2502 / 0.1293 / 0.1115 | 1.000 | 1520.6s | +0.0289 |
| 14 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1601 | 0.1548 | 0.1590 | 0.2564 / 0.1201 / 0.1006 | 1.000 | 82.8s | +0.0242 |
| 15 | `ExtraTrees_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1516 ± 0.0002 | 0.1677 ± 0.0003 | 0.1548 ± 0.0001 | 0.2287 / 0.1338 / 0.1019 | 1.000 | 40.0s | +0.0200 |
| 16 | `TabM_Anomaly` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1553 ± 0.0017 | 0.1378 ± 0.0019 | 0.1518 ± 0.0015 | 0.2270 / 0.1298 / 0.0985 | 1.000 | 360.6s | +0.0170 |
| 17 | `CatBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1466 ± 0.0017 | 0.1638 ± 0.0029 | 0.1500 ± 0.0019 | 0.2131 / 0.1237 / 0.1133 | 1.000 | 65.3s | +0.0152 |
| 18 | `XGBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1463 ± 0.0007 | 0.1627 ± 0.0012 | 0.1496 ± 0.0008 | 0.2138 / 0.1228 / 0.1121 | 1.000 | 31.0s | +0.0148 |
| 19 | `LightGBM_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1431 ± 0.0005 | 0.1626 ± 0.0057 | 0.1470 ± 0.0010 | 0.2091 / 0.1220 / 0.1100 | 1.000 | 15.6s | +0.0122 |
| 20 | `expert_equal_history` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1343 | 0.1368 | 0.1348 | 0.2041 / 0.1075 / 0.0927 | 1.000 | 0.60s | +0.0000 |
| 21 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1309 | 0.1231 | 0.1293 | 0.2223 / 0.0991 / 0.0666 | 1.000 | 132.3s | -0.0055 |
| 22 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1188 | 0.1355 | 0.1221 | 0.1932 / 0.0880 / 0.0851 | 1.000 | 0.70s | -0.0126 |
| 23 | `PatchTST_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1176 ± 0.0021 | 0.1299 ± 0.0034 | 0.1201 ± 0.0011 | 0.2032 / 0.0835 / 0.0736 | 1.000 | 155.2s | -0.0147 |
| 24 | `DLinear_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1129 ± 0.0023 | 0.1212 ± 0.0011 | 0.1145 ± 0.0017 | 0.2047 / 0.0720 / 0.0669 | 1.000 | 98.0s | -0.0202 |
| 25 | `TabICLv2_Anomaly` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1054 ± 0.0008 | 0.1263 ± 0.0020 | 0.1096 ± 0.0005 | 0.2406 / 0.0653 / 0.0228 | 1.000 | 533.2s | -0.0252 |
| 26 | `recipe_seed_eq` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1033 | 0.0959 | 0.1018 | 0.1376 / 0.0836 / 0.0842 | 1.000 | 0.59s | -0.0330 |
| 27 | `iTransformer_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1030 ± 0.0026 | 0.0845 ± 0.0083 | 0.0993 ± 0.0013 | 0.1867 / 0.0611 / 0.0501 | 1.000 | 149.9s | -0.0355 |
| 28 | `TimeXer_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.0923 ± 0.0028 | 0.1037 ± 0.0017 | 0.0946 ± 0.0020 | 0.1840 / 0.0563 / 0.0435 | 1.000 | 402.0s | -0.0402 |
| 29 | `GRU_Residual` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.0522 ± 0.0096 | 0.0680 ± 0.0031 | 0.0553 ± 0.0076 | 0.1463 / -0.0122 / 0.0319 | 1.000 | 65.4s | -0.0794 |
| 30 | `naive` | Built-in | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 8.68s | -0.1348 |

#### Per-Episode Scores (`*` = holdout)

| Method | AiCU | DeepGreens | Croperators | iGrow | Sonoma* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_Covariates` | 0.2174 | 0.3039 | 0.2353 | 0.2018 | 0.2521 |
| `Chronos2_Covariates` | 0.1986 | 0.2703 | 0.2139 | 0.1791 | 0.2207 |
| `Online_Chronos2_BiasCal` | 0.1980 | 0.2694 | 0.2138 | 0.1788 | 0.2200 |
| `Chronos3_Small_Univar` | 0.1846 | 0.2479 | 0.1938 | 0.1746 | 0.1958 |
| `ChronosBolt_Base` | 0.1903 | 0.2222 | 0.1724 | 0.1530 | 0.1896 |
| `Chronos2_Univar` | 0.1760 | 0.2343 | 0.1639 | 0.1484 | 0.1854 |
| `Online_EW4d_AdaptiveAR` | 0.1629 | 0.2199 | 0.1607 | 0.1517 | 0.1801 |
| `Online_EWMA_Anomaly_Ridge` | 0.1567 | 0.2181 | 0.1598 | 0.1528 | 0.1849 |
| `Online_ExtraTrees_Refit` | 0.1509 | 0.2127 | 0.1622 | 0.1416 | 0.1777 |
| `EWMA_Diurnal_StaticAR` | 0.1552 | 0.2111 | 0.1574 | 0.1406 | 0.1782 |
| `Anomaly-Ridge` | 0.1581 | 0.1908 | 0.1649 | 0.1471 | 0.1605 |
| `DHR_TargetOnly` | 0.1569 | 0.1901 | 0.1587 | 0.1399 | 0.1739 |
| `TimesFM25_XReg` | 0.1604 | 0.2264 | 0.1458 | 0.1281 | 0.1578 |
| `TimesFM25_Univar` | 0.1548 | 0.2140 | 0.1420 | 0.1295 | 0.1548 |
| `ExtraTrees_Anomaly` | 0.1524 | 0.1623 | 0.1536 | 0.1380 | 0.1677 |
| `TabM_Anomaly` | 0.1457 | 0.1960 | 0.1551 | 0.1242 | 0.1378 |
| `CatBoost_Anomaly` | 0.1510 | 0.1492 | 0.1422 | 0.1438 | 0.1638 |
| `XGBoost_Anomaly` | 0.1489 | 0.1571 | 0.1372 | 0.1418 | 0.1627 |
| `LightGBM_Anomaly` | 0.1479 | 0.1505 | 0.1340 | 0.1400 | 0.1626 |
| `expert_equal_history` | 0.1353 | 0.1611 | 0.1447 | 0.0959 | 0.1368 |
| `StatsForecast_MSTL_ARIMA` | 0.1127 | 0.1988 | 0.1035 | 0.1085 | 0.1231 |
| `DLinear_Proxy` | 0.0935 | 0.1616 | 0.1114 | 0.1086 | 0.1355 |
| `PatchTST_RevIN` | 0.1011 | 0.1650 | 0.1059 | 0.0986 | 0.1299 |
| `DLinear_RevIN` | 0.0825 | 0.1536 | 0.1168 | 0.0986 | 0.1212 |
| `TabICLv2_Anomaly` | 0.0982 | 0.1243 | 0.0921 | 0.1068 | 0.1263 |
| `recipe_seed_eq` | 0.1015 | 0.1152 | 0.1215 | 0.0748 | 0.0959 |
| `iTransformer_RevIN` | 0.0796 | 0.1574 | 0.0904 | 0.0844 | 0.0845 |
| `TimeXer_RevIN` | 0.0808 | 0.1335 | 0.0845 | 0.0706 | 0.1037 |
| `GRU_Residual` | 0.0554 | 0.0819 | 0.0263 | 0.0451 | 0.0680 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.2 `agc_tomato_2019` (4 train + 1 holdout)

| # | Method | Track | Regime | Hardware | Train | Holdout | All | Horizons (1h/6h/24h) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `Chronos3_Small_Covariates` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2985 | 0.3336 | 0.3055 | 0.4505 / 0.2768 / 0.1892 | 1.000 | 2284.7s | +0.1382 |
| 2 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2629 | 0.2916 | 0.2686 | 0.4140 / 0.2154 / 0.1765 | 1.000 | 89.9s | +0.1013 |
| 3 | `Chronos2_Covariates` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2468 | 0.2976 | 0.2569 | 0.4018 / 0.2281 / 0.1409 | 1.000 | 594.3s | +0.0896 |
| 4 | `Online_Chronos2_BiasCal` | Track III (R3 Online) | `R3_online` | GPU (Tesla T4 (14.6GB)) | 0.2461 | 0.2975 | 0.2564 | 0.4003 / 0.2280 / 0.1409 | 1.000 | 668.1s | +0.0891 |
| 5 | `ChronosBolt_Base` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2440 | 0.2736 | 0.2499 | 0.3882 / 0.1963 / 0.1652 | 1.000 | 56.4s | +0.0826 |
| 6 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2402 | 0.2806 | 0.2483 | 0.3873 / 0.1995 / 0.1580 | 1.000 | 39.5s | +0.0809 |
| 7 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2394 ± 0.0006 | 0.2755 ± 0.0003 | 0.2466 ± 0.0004 | 0.3917 / 0.1911 / 0.1569 | 1.000 | 609.9s | +0.0793 |
| 8 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2389 | 0.2710 | 0.2454 | 0.3772 / 0.1895 / 0.1694 | 1.000 | 127.2s | +0.0780 |
| 9 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2330 | 0.2714 | 0.2407 | 0.3686 / 0.1857 / 0.1677 | 1.000 | 0.68s | +0.0733 |
| 10 | `Online_EWMA_Anomaly_Ridge` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2314 | 0.2723 | 0.2396 | 0.3758 / 0.1851 / 0.1578 | 1.000 | 45.5s | +0.0722 |
| 11 | `TimesFM25_XReg` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2253 | 0.2643 | 0.2331 | 0.3668 / 0.1761 / 0.1564 | 1.000 | 2411.1s | +0.0658 |
| 12 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2122 | 0.2632 | 0.2224 | 0.3615 / 0.1672 / 0.1384 | 1.000 | 195.3s | +0.0550 |
| 13 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2052 | 0.2572 | 0.2156 | 0.3615 / 0.1609 / 0.1244 | 1.000 | 0.12s | +0.0483 |
| 14 | `ExtraTrees_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2021 ± 0.0012 | 0.2492 ± 0.0004 | 0.2115 ± 0.0009 | 0.3709 / 0.1365 / 0.1271 | 1.000 | 51.3s | +0.0442 |
| 15 | `CatBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2022 ± 0.0025 | 0.2480 ± 0.0020 | 0.2113 ± 0.0018 | 0.3598 / 0.1398 / 0.1343 | 1.000 | 92.7s | +0.0440 |
| 16 | `TabM_Anomaly` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1982 ± 0.0015 | 0.2468 ± 0.0027 | 0.2079 ± 0.0017 | 0.3522 / 0.1407 / 0.1307 | 1.000 | 554.3s | +0.0406 |
| 17 | `XGBoost_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1954 ± 0.0032 | 0.2441 ± 0.0007 | 0.2051 ± 0.0026 | 0.3638 / 0.1266 / 0.1249 | 1.000 | 33.0s | +0.0378 |
| 18 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1919 | 0.2479 | 0.2031 | 0.3518 / 0.1297 / 0.1277 | 1.000 | 0.48s | +0.0358 |
| 19 | `LightGBM_Anomaly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1924 ± 0.0032 | 0.2439 ± 0.0012 | 0.2027 ± 0.0025 | 0.3570 / 0.1234 / 0.1277 | 1.000 | 20.0s | +0.0354 |
| 20 | `DHR_TargetOnly` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1825 | 0.2396 | 0.1939 | 0.3387 / 0.1258 / 0.1171 | 1.000 | 0.41s | +0.0266 |
| 21 | `expert_equal_history` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1586 | 0.2023 | 0.1673 | 0.3000 / 0.0991 / 0.1029 | 1.000 | 0.77s | +0.0000 |
| 22 | `PatchTST_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1430 ± 0.0010 | 0.2147 ± 0.0025 | 0.1574 ± 0.0008 | 0.3150 / 0.0774 / 0.0797 | 1.000 | 227.2s | -0.0099 |
| 23 | `DLinear_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1452 ± 0.0011 | 0.1972 ± 0.0009 | 0.1556 ± 0.0008 | 0.3259 / 0.0595 / 0.0815 | 1.000 | 190.9s | -0.0117 |
| 24 | `TabICLv2_Anomaly` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1385 ± 0.0009 | 0.2128 ± 0.0002 | 0.1534 ± 0.0007 | 0.3447 / 0.0775 / 0.0379 | 1.000 | 629.0s | -0.0139 |
| 25 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1407 | 0.1740 | 0.1473 | 0.2972 / 0.0634 / 0.0813 | 1.000 | 0.59s | -0.0200 |
| 26 | `iTransformer_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1354 ± 0.0029 | 0.1868 ± 0.0032 | 0.1457 ± 0.0028 | 0.3133 / 0.0601 / 0.0637 | 1.000 | 323.7s | -0.0216 |
| 27 | `TimeXer_RevIN` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.1124 ± 0.0015 | 0.1783 ± 0.0035 | 0.1255 ± 0.0017 | 0.2991 / 0.0511 / 0.0265 | 1.000 | 817.5s | -0.0418 |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1057 | 0.1309 | 0.1107 | 0.2011 / 0.0581 / 0.0730 | 1.000 | 0.75s | -0.0566 |
| 29 | `GRU_Residual` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.0495 ± 0.0018 | 0.0485 ± 0.0059 | 0.0493 ± 0.0021 | 0.1864 / -0.0478 / 0.0094 | 1.000 | 133.6s | -0.1180 |
| 30 | `naive` | Built-in | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 16.7s | -0.1673 |

#### Per-Episode Scores (`*` = holdout)

| Method | AICU | Automatoes | Digilog | TheAutomators | IUACAAS* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Small_Covariates` | 0.2979 | 0.2516 | 0.3295 | 0.3149 | 0.3336 |
| `Chronos3_Small_Univar` | 0.2731 | 0.2317 | 0.2765 | 0.2701 | 0.2916 |
| `Chronos2_Covariates` | 0.2491 | 0.2220 | 0.2593 | 0.2566 | 0.2976 |
| `Online_Chronos2_BiasCal` | 0.2486 | 0.2220 | 0.2580 | 0.2559 | 0.2975 |
| `ChronosBolt_Base` | 0.2630 | 0.2228 | 0.2388 | 0.2515 | 0.2736 |
| `Chronos2_Univar` | 0.2459 | 0.2168 | 0.2464 | 0.2517 | 0.2806 |
| `Online_ExtraTrees_Refit` | 0.2405 | 0.2069 | 0.2571 | 0.2529 | 0.2755 |
| `TimesFM25_Univar` | 0.2558 | 0.2086 | 0.2403 | 0.2510 | 0.2710 |
| `Online_EW4d_AdaptiveAR` | 0.2324 | 0.1986 | 0.2500 | 0.2508 | 0.2714 |
| `Online_EWMA_Anomaly_Ridge` | 0.2165 | 0.2105 | 0.2507 | 0.2478 | 0.2723 |
| `TimesFM25_XReg` | 0.2418 | 0.1958 | 0.2272 | 0.2363 | 0.2643 |
| `StatsForecast_MSTL_ARIMA` | 0.2198 | 0.1814 | 0.2101 | 0.2374 | 0.2632 |
| `EWMA_Diurnal_StaticAR` | 0.1985 | 0.1700 | 0.2340 | 0.2183 | 0.2572 |
| `ExtraTrees_Anomaly` | 0.2118 | 0.1718 | 0.2009 | 0.2239 | 0.2492 |
| `CatBoost_Anomaly` | 0.2050 | 0.1738 | 0.1989 | 0.2310 | 0.2480 |
| `TabM_Anomaly` | 0.1878 | 0.1858 | 0.1911 | 0.2279 | 0.2468 |
| `XGBoost_Anomaly` | 0.1909 | 0.1799 | 0.1828 | 0.2278 | 0.2441 |
| `Anomaly-Ridge` | 0.1807 | 0.1837 | 0.1843 | 0.2189 | 0.2479 |
| `LightGBM_Anomaly` | 0.1828 | 0.1770 | 0.1809 | 0.2290 | 0.2439 |
| `DHR_TargetOnly` | 0.1660 | 0.1771 | 0.1715 | 0.2152 | 0.2396 |
| `expert_equal_history` | 0.1658 | 0.1426 | 0.1539 | 0.1719 | 0.2023 |
| `PatchTST_RevIN` | 0.1234 | 0.1371 | 0.1244 | 0.1872 | 0.2147 |
| `DLinear_RevIN` | 0.1221 | 0.1363 | 0.1463 | 0.1762 | 0.1972 |
| `TabICLv2_Anomaly` | 0.1369 | 0.1207 | 0.0872 | 0.2094 | 0.2128 |
| `DLinear_Proxy` | 0.1511 | 0.1470 | 0.1043 | 0.1603 | 0.1740 |
| `iTransformer_RevIN` | 0.1051 | 0.1225 | 0.1290 | 0.1851 | 0.1868 |
| `TimeXer_RevIN` | 0.0988 | 0.1127 | 0.0649 | 0.1730 | 0.1783 |
| `recipe_seed_eq` | 0.1055 | 0.1031 | 0.0994 | 0.1147 | 0.1309 |
| `GRU_Residual` | 0.0101 | 0.0737 | 0.0045 | 0.1098 | 0.0485 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.3 `microcosm_algae_b1_2026` (3 train + 1 holdout)

| # | Method | Track | Regime | Hardware | Train | Holdout | All | Horizons (1d/2d/3d) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` | GPU (Tesla T4 (14.6GB)) | 0.4719 ± 0.0014 | 0.3440 ± 0.0009 | 0.4399 ± 0.0010 | 0.4152 / 0.4407 / 0.4639 | 1.000 | 1999.0s | +0.1138 |
| 2 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4622 ± 0.0027 | 0.3193 ± 0.0045 | 0.4265 ± 0.0030 | 0.4041 / 0.4308 / 0.4445 | 1.000 | 24.0s | +0.1003 |
| 3 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4364 ± 0.0003 | 0.2958 ± 0.0018 | 0.4013 ± 0.0006 | 0.3779 / 0.4093 / 0.4166 | 1.000 | 14.1s | +0.0751 |
| 4 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4351 ± 0.0029 | 0.2913 ± 0.0040 | 0.3991 ± 0.0031 | 0.3612 / 0.4111 / 0.4252 | 1.000 | 35.3s | +0.0730 |
| 5 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4264 ± 0.0005 | 0.2992 ± 0.0016 | 0.3946 ± 0.0008 | 0.3636 / 0.4088 / 0.4114 | 1.000 | 153.0s | +0.0684 |
| 6 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4094 ± 0.0024 | 0.3377 ± 0.0053 | 0.3915 ± 0.0010 | 0.3461 / 0.4048 / 0.4235 | 1.000 | 130.6s | +0.0653 |
| 7 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4261 ± 0.0010 | 0.2483 ± 0.0025 | 0.3816 ± 0.0007 | 0.3467 / 0.3958 / 0.4023 | 1.000 | 13.9s | +0.0555 |
| 8 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.3999 ± 0.0051 | 0.2939 ± 0.0060 | 0.3734 ± 0.0048 | 0.3457 / 0.3801 / 0.3942 | 1.000 | 324.7s | +0.0472 |
| 9 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3902 ± 0.0019 | 0.3064 ± 0.0030 | 0.3693 ± 0.0013 | 0.3332 / 0.3767 / 0.3979 | 1.000 | 36.8s | +0.0431 |
| 10 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3906 ± 0.0024 | 0.2900 ± 0.0041 | 0.3655 ± 0.0009 | 0.3390 / 0.3784 / 0.3790 | 1.000 | 17.3s | +0.0393 |
| 11 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.3959 ± 0.0070 | 0.2737 ± 0.0058 | 0.3653 ± 0.0056 | 0.3393 / 0.3697 / 0.3870 | 1.000 | 428.8s | +0.0392 |
| 12 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3895 ± 0.0009 | 0.2823 ± 0.0023 | 0.3627 ± 0.0012 | 0.3305 / 0.3807 / 0.3769 | 1.000 | 33.4s | +0.0365 |
| 13 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3864 ± 0.0014 | 0.2903 ± 0.0026 | 0.3624 ± 0.0007 | 0.3392 / 0.3737 / 0.3744 | 1.000 | 7.66s | +0.0363 |
| 14 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3689 | 0.2667 | 0.3433 | 0.3101 / 0.3539 / 0.3659 | 1.000 | 1.21s | +0.0172 |
| 15 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3836 | 0.2190 | 0.3425 | 0.3087 / 0.3519 / 0.3668 | 1.000 | 12.7s | +0.0163 |
| 16 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3884 | 0.1947 | 0.3400 | 0.3021 / 0.3597 / 0.3581 | 1.000 | 7.16s | +0.0138 |
| 17 | `expert_equal_history` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3683 | 0.1997 | 0.3262 | 0.2813 / 0.3598 / 0.3375 | 1.000 | 0.36s | +0.0000 |
| 18 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3390 | 0.2386 | 0.3139 | 0.2776 / 0.3391 / 0.3250 | 1.000 | 1.62s | -0.0123 |
| 19 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3592 | 0.1779 | 0.3139 | 0.2634 / 0.3386 / 0.3396 | 1.000 | 1.29s | -0.0123 |
| 20 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3547 ± 0.0001 | 0.1794 ± 0.0000 | 0.3109 ± 0.0001 | 0.2424 / 0.3377 / 0.3526 | 1.000 | 20.8s | -0.0153 |
| 21 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3432 | 0.1935 | 0.3057 | 0.2675 / 0.3182 / 0.3316 | 1.000 | 1.63s | -0.0204 |
| 22 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3459 | 0.1810 | 0.3047 | 0.2398 / 0.3182 / 0.3559 | 1.000 | 1.19s | -0.0215 |
| 23 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.3173 ± 0.0064 | 0.2248 ± 0.0041 | 0.2941 ± 0.0058 | 0.2659 / 0.3228 / 0.2937 | 1.000 | 177.6s | -0.0320 |
| 24 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3283 | 0.1596 | 0.2862 | 0.2744 / 0.2939 / 0.2902 | 1.000 | 24.6s | -0.0400 |
| 25 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.2647 ± 0.0120 | 0.1830 ± 0.0055 | 0.2443 ± 0.0097 | 0.2426 / 0.2647 / 0.2255 | 1.000 | 544.9s | -0.0819 |
| 26 | `recipe_seed_eq` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1844 | 0.1422 | 0.1739 | 0.1515 / 0.1851 / 0.1850 | 1.000 | 0.33s | -0.1523 |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1717 | 0.1046 | 0.1549 | 0.1032 / 0.1647 / 0.1968 | 1.000 | 0.08s | -0.1713 |
| 28 | `naive` | Built-in | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 0.28s | -0.3262 |
| 29 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | -0.1142 | -0.0913 | -0.1085 | -0.1003 / -0.1192 / -0.1060 | 1.000 | 14.7s | -0.4347 |

#### Per-Episode Scores (`*` = holdout)

| Method | B1_T25_L0 | B1_T35_L0 | B1_T25_L9 | B1_T35_L9* |
|---|---:|---:|---:|---:|
| `TabICLv2_Online` | 0.4544 | 0.3727 | 0.5886 | 0.3440 |
| `TabPFNv2_Pooled` | 0.4527 | 0.3445 | 0.5894 | 0.3193 |
| `Pooled_ET_Residual` | 0.4528 | 0.3008 | 0.5556 | 0.2958 |
| `TabICLv2_Pooled` | 0.4266 | 0.3214 | 0.5573 | 0.2913 |
| `ExtraTrees_Online` | 0.4329 | 0.2932 | 0.5530 | 0.2992 |
| `CatBoost_Online` | 0.4079 | 0.2847 | 0.5356 | 0.3377 |
| `Pooled_ET_Direct` | 0.4350 | 0.2943 | 0.5489 | 0.2483 |
| `TabM_Pooled` | 0.3969 | 0.2488 | 0.5538 | 0.2939 |
| `CatBoost_Pooled_Huber` | 0.4146 | 0.2376 | 0.5184 | 0.3064 |
| `XGBoost_Pooled` | 0.3968 | 0.2344 | 0.5407 | 0.2900 |
| `RealMLP_Pooled` | 0.3915 | 0.2786 | 0.5176 | 0.2737 |
| `CatBoost_Pooled_RMSE` | 0.3865 | 0.2477 | 0.5342 | 0.2823 |
| `LightGBM_Pooled` | 0.3930 | 0.2279 | 0.5385 | 0.2903 |
| `Pooled_Ridge` | 0.3815 | 0.2521 | 0.4730 | 0.2667 |
| `MDR_SMap_EN` | 0.3799 | 0.2584 | 0.5126 | 0.2190 |
| `EDM_SMap` | 0.3787 | 0.2657 | 0.5207 | 0.1947 |
| `expert_equal_history` | 0.3736 | 0.2601 | 0.4712 | 0.1997 |
| `gLV_Abundance_Pulse` | 0.3455 | 0.2116 | 0.4599 | 0.2386 |
| `Huber_a10` | 0.3723 | 0.2548 | 0.4505 | 0.1779 |
| `GPR_Matern_White` | 0.3607 | 0.2134 | 0.4900 | 0.1794 |
| `MAR1_Gompertz_Pulse` | 0.3875 | 0.2261 | 0.4159 | 0.1935 |
| `SVR_RBF` | 0.3461 | 0.2256 | 0.4660 | 0.1810 |
| `MiRNN_Masked` | 0.3289 | 0.2409 | 0.3821 | 0.2248 |
| `PySINDy_Discrete_Pulse` | 0.3792 | 0.1904 | 0.4154 | 0.1596 |
| `NSM_UDE_Pulse` | 0.3074 | 0.1808 | 0.3059 | 0.1830 |
| `recipe_seed_eq` | 0.1925 | 0.1404 | 0.2203 | 0.1422 |
| `Univar_AR1` | 0.1429 | 0.1042 | 0.2679 | 0.1046 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.1304 | -0.0720 | -0.1403 | -0.0913 |

### 4.4 `microcosm_algae_b2_2026` (5 train + 3 holdout)

| # | Method | Track | Regime | Hardware | Train | Holdout | All | Horizons (1d/2d/3d) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.5120 ± 0.0004 | 0.5258 ± 0.0014 | 0.5172 ± 0.0008 | 0.4744 / 0.5370 / 0.5401 | 1.000 | 208.4s | +0.0779 |
| 2 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.5105 ± 0.0007 | 0.5209 ± 0.0027 | 0.5144 ± 0.0014 | 0.4694 / 0.5384 / 0.5355 | 1.000 | 26.8s | +0.0751 |
| 3 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.5001 ± 0.0011 | 0.5280 ± 0.0026 | 0.5105 ± 0.0012 | 0.4625 / 0.5124 / 0.5567 | 1.000 | 43.3s | +0.0713 |
| 4 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4839 ± 0.0012 | 0.5204 ± 0.0008 | 0.4976 ± 0.0009 | 0.4568 / 0.5078 / 0.5282 | 1.000 | 26.8s | +0.0583 |
| 5 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4550 ± 0.0022 | 0.5217 ± 0.0015 | 0.4800 ± 0.0013 | 0.4272 / 0.4931 / 0.5196 | 1.000 | 143.6s | +0.0407 |
| 6 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4547 ± 0.0014 | 0.5197 ± 0.0007 | 0.4791 ± 0.0008 | 0.4258 / 0.4912 / 0.5203 | 1.000 | 66.9s | +0.0398 |
| 7 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4749 | 0.4774 | 0.4758 | 0.4460 / 0.4778 / 0.5037 | 1.000 | 21.3s | +0.0366 |
| 8 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4342 | 0.5180 | 0.4656 | 0.4067 / 0.4873 / 0.5029 | 1.000 | 2.11s | +0.0264 |
| 9 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4648 | 0.4649 | 0.4648 | 0.4242 / 0.4720 / 0.4984 | 1.000 | 13.4s | +0.0256 |
| 10 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` | GPU (Tesla T4 (14.6GB)) | 0.4707 ± 0.0026 | 0.4528 ± 0.0037 | 0.4640 ± 0.0010 | 0.4145 / 0.4782 / 0.4993 | 1.000 | 2090.9s | +0.0247 |
| 11 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4594 | 0.4699 | 0.4633 | 0.4047 / 0.4720 / 0.5133 | 1.000 | 2.38s | +0.0241 |
| 12 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4558 ± 0.0016 | 0.4727 ± 0.0039 | 0.4621 ± 0.0021 | 0.4199 / 0.4716 / 0.4948 | 1.000 | 60.7s | +0.0228 |
| 13 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4550 ± 0.0076 | 0.4724 ± 0.0085 | 0.4616 ± 0.0020 | 0.4272 / 0.4701 / 0.4874 | 1.000 | 862.9s | +0.0223 |
| 14 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4469 ± 0.0026 | 0.4837 ± 0.0021 | 0.4607 ± 0.0022 | 0.4128 / 0.4745 / 0.4948 | 1.000 | 65.5s | +0.0214 |
| 15 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4250 ± 0.0016 | 0.4733 ± 0.0009 | 0.4431 ± 0.0013 | 0.3945 / 0.4584 / 0.4766 | 1.000 | 38.6s | +0.0039 |
| 16 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4442 ± 0.0000 | 0.4398 ± 0.0001 | 0.4426 ± 0.0000 | 0.3766 / 0.4595 / 0.4916 | 1.000 | 33.5s | +0.0033 |
| 17 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4129 | 0.4832 | 0.4393 | 0.3886 / 0.4569 / 0.4724 | 1.000 | 2.08s | +0.0000 |
| 18 | `expert_equal_history` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4278 | 0.4584 | 0.4393 | 0.3935 / 0.4548 / 0.4696 | 1.000 | 0.70s | +0.0000 |
| 19 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4161 ± 0.0031 | 0.4645 ± 0.0031 | 0.4342 ± 0.0030 | 0.3920 / 0.4482 / 0.4625 | 1.000 | 16.5s | -0.0050 |
| 20 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4206 ± 0.0060 | 0.4553 ± 0.0064 | 0.4336 ± 0.0025 | 0.3636 / 0.4592 / 0.4780 | 1.000 | 1447.3s | -0.0057 |
| 21 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4148 ± 0.0054 | 0.4605 ± 0.0077 | 0.4319 ± 0.0022 | 0.3921 / 0.4344 / 0.4692 | 1.000 | 706.0s | -0.0073 |
| 22 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | GPU (Tesla T4 (14.6GB)) | 0.4364 ± 0.0104 | 0.4001 ± 0.0019 | 0.4227 ± 0.0064 | 0.3765 / 0.4382 / 0.4536 | 1.000 | 484.1s | -0.0165 |
| 23 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.4003 | 0.4556 | 0.4210 | 0.3842 / 0.4333 / 0.4455 | 1.000 | 2.34s | -0.0183 |
| 24 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3820 | 0.4546 | 0.4092 | 0.4011 / 0.4203 / 0.4063 | 1.000 | 18.2s | -0.0301 |
| 25 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.3742 | 0.4198 | 0.3913 | 0.3562 / 0.4039 / 0.4139 | 1.000 | 2.42s | -0.0480 |
| 26 | `recipe_seed_eq` | Built-in | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.2082 | 0.2505 | 0.2241 | 0.1940 / 0.2357 / 0.2425 | 1.000 | 0.61s | -0.2152 |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.1332 | 0.1507 | 0.1398 | 0.1121 / 0.1464 / 0.1608 | 1.000 | 0.13s | -0.2995 |
| 28 | `naive` | Built-in | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 8 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 0.56s | -0.4393 |
| 29 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | -0.1291 | -0.1737 | -0.1458 | -0.1296 / -0.1555 / -0.1523 | 1.000 | 2.33s | -0.5851 |

#### Per-Episode Scores (`*` = holdout)

| Method | B2_RD_N100 | B2_RD_N001 | B2_BU_N100 | B2_RB_N001 | B2_WT_L0_L3 | B2_BU_N001* | B2_RB_N100* | B2_WT_L6_L9* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ExtraTrees_Online` | 0.5653 | 0.5538 | 0.3009 | 0.5490 | 0.5909 | 0.5741 | 0.4095 | 0.5939 |
| `Pooled_ET_Direct` | 0.5693 | 0.5383 | 0.3239 | 0.5366 | 0.5844 | 0.5512 | 0.4158 | 0.5958 |
| `TabPFNv2_Pooled` | 0.5688 | 0.4647 | 0.2868 | 0.5453 | 0.6347 | 0.5770 | 0.4473 | 0.5597 |
| `Pooled_ET_Residual` | 0.5336 | 0.5033 | 0.2048 | 0.5977 | 0.5803 | 0.5472 | 0.4536 | 0.5605 |
| `CatBoost_Online` | 0.4603 | 0.4272 | 0.2882 | 0.5359 | 0.5631 | 0.5168 | 0.5051 | 0.5431 |
| `CatBoost_Pooled_Huber` | 0.4820 | 0.4112 | 0.2993 | 0.5269 | 0.5542 | 0.5102 | 0.4983 | 0.5506 |
| `MDR_SMap_EN` | 0.4982 | 0.4024 | 0.3483 | 0.5728 | 0.5529 | 0.5461 | 0.3243 | 0.5616 |
| `Huber_a10` | 0.4341 | 0.3600 | 0.3117 | 0.5206 | 0.5447 | 0.5283 | 0.4625 | 0.5631 |
| `EDM_SMap` | 0.4563 | 0.3751 | 0.3372 | 0.5778 | 0.5775 | 0.5427 | 0.2885 | 0.5636 |
| `TabICLv2_Online` | 0.4879 | 0.4462 | 0.2633 | 0.5489 | 0.6070 | 0.5454 | 0.2979 | 0.5152 |
| `SVR_RBF` | 0.4737 | 0.3742 | 0.3286 | 0.5700 | 0.5506 | 0.5176 | 0.3147 | 0.5774 |
| `TabICLv2_Pooled` | 0.5154 | 0.4273 | 0.2371 | 0.4837 | 0.6153 | 0.5350 | 0.3394 | 0.5438 |
| `RealMLP_Pooled` | 0.4541 | 0.4429 | 0.2687 | 0.5388 | 0.5707 | 0.5205 | 0.3642 | 0.5326 |
| `CatBoost_Pooled_RMSE` | 0.4874 | 0.4375 | 0.2698 | 0.4815 | 0.5582 | 0.4988 | 0.4349 | 0.5175 |
| `XGBoost_Pooled` | 0.4690 | 0.4311 | 0.2020 | 0.4620 | 0.5610 | 0.4628 | 0.4352 | 0.5220 |
| `GPR_Matern_White` | 0.4695 | 0.3406 | 0.3206 | 0.5338 | 0.5565 | 0.4956 | 0.2613 | 0.5626 |
| `Pooled_Ridge` | 0.4389 | 0.3743 | 0.2383 | 0.4782 | 0.5350 | 0.5234 | 0.4229 | 0.5034 |
| `expert_equal_history` | 0.4419 | 0.3431 | 0.2841 | 0.5310 | 0.5391 | 0.4927 | 0.3662 | 0.5163 |
| `LightGBM_Pooled` | 0.4509 | 0.4120 | 0.1978 | 0.4506 | 0.5691 | 0.4531 | 0.4190 | 0.5215 |
| `NSM_UDE_Pulse` | 0.4179 | 0.3514 | 0.3263 | 0.4764 | 0.5307 | 0.5024 | 0.3379 | 0.5258 |
| `TabM_Pooled` | 0.4661 | 0.4177 | 0.1985 | 0.4430 | 0.5486 | 0.4820 | 0.4438 | 0.4557 |
| `MiRNN_Masked` | 0.4856 | 0.3643 | 0.2637 | 0.5323 | 0.5359 | 0.4511 | 0.2882 | 0.4609 |
| `MAR1_Gompertz_Pulse` | 0.3596 | 0.3171 | 0.3346 | 0.4671 | 0.5229 | 0.5404 | 0.3866 | 0.4397 |
| `PySINDy_Discrete_Pulse` | 0.3576 | 0.3611 | 0.2520 | 0.3989 | 0.5403 | 0.4512 | 0.4206 | 0.4921 |
| `gLV_Abundance_Pulse` | 0.4055 | 0.2415 | 0.3036 | 0.4117 | 0.5088 | 0.4567 | 0.3931 | 0.4096 |
| `recipe_seed_eq` | 0.2548 | 0.1951 | 0.1373 | 0.2415 | 0.2123 | 0.2349 | 0.2538 | 0.2628 |
| `Univar_AR1` | 0.0302 | 0.1744 | 0.0457 | 0.1628 | 0.2531 | 0.1072 | -0.0075 | 0.3523 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.1535 | -0.0951 | -0.1064 | -0.1024 | -0.1880 | -0.1871 | -0.1691 | -0.1648 |

## 5. Skipped, Partial, or Failed Methods Audit

| Dataset | Method | Track | Regime | Hardware | Status | Min Cov | Reason / Error |
|---|---|---|---|---|---|---:|---|
| `agc_cucumber_2018` | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TiRex2_Multivar requires CUDA sm >= 8.0 (detected sm_75); pass --allow-cpu-fallback to force CPU. |
| `agc_cucumber_2018` | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TiRex2_Univar requires CUDA sm >= 8.0 (detected sm_75); pass --allow-cpu-fallback to force CPU. |
| `agc_tomato_2019` | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TiRex2_Multivar requires CUDA sm >= 8.0 (detected sm_75); pass --allow-cpu-fallback to force CPU. |
| `agc_tomato_2019` | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TiRex2_Univar requires CUDA sm >= 8.0 (detected sm_75); pass --allow-cpu-fallback to force CPU. |
| `microcosm_algae_b1_2026` | `TabPFN25_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your da |
| `microcosm_algae_b2_2026` | `TabPFN25_Pooled` | Track I (Foundation) | `R2_static` | GPU (Tesla T4 (14.6GB)) | `skipped` | 0.000 | TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your da |
