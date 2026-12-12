# EcologyRSI-DSH External Baselines Benchmark Summary

> **Generated (UTC)**: `2026-12-12T16:08:39Z` | **Stage**: `model_selection` (strict zero-leakage; sealed `validation` / `final_test` untouched) | **Hardware observed**: CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores), CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores), GPU (NVIDIA L4 (22.0GB))

## 1. Result Inventory & Coverage Audit

| Dataset | Suite | Valid (`ok`, 100% cov) | Skipped / Partial / Error | Total JSONs |
|---|---|---:|---:|---:|
| `agc_cucumber_2018` | `greenhouse.wide.climate@2` | 23 | 0 | 23 |
| `agc_tomato_2019` | `greenhouse.wide.climate@2` | 23 | 0 | 23 |
| `microcosm_algae_b1_2026` | `microcosm.community@1` | 26 | 1 | 27 |
| `microcosm_algae_b2_2026` | `microcosm.community@1` | 26 | 1 | 27 |

## 2. Suite-Level Leaderboards (External Baselines vs Evolution Milestones)

### 2.1 Suite `greenhouse.wide.climate@2` (8 train + 2 holdout)

| Method | Regime | Hardware | Train (8) | Holdout (2) | All (10) | 2018 (4 tr) | 2019 (4 tr) | Δ vs `expert_eq` (tr) | Wall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Chronos3_Covariates` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2621 | 0.2854 | 0.2667 | 0.2333 | 0.2909 | +0.1157 | 1488.7s |
| `Chronos2_Covariates` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2318 | 0.2529 | 0.2360 | 0.2107 | 0.2529 | +0.0853 | 463.1s |
| `Chronos3_Univar` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2261 | 0.2372 | 0.2283 | 0.1962 | 0.2560 | +0.0797 | 60.8s |
| **Evo Local 4-Run G9** | `R3_online` | Local CPU (evolution) | 0.2180 | 0.2160 | — | — | — | +0.0716 | — |
| `TiRex2` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2165 | 0.2272 | 0.2187 | 0.1907 | 0.2423 | +0.0701 | 884.4s |
| **Evo Colab V4 G7a (adopted)** | `R3_online` | Colab CPU (evolution) | 0.2067 | — | — | 0.1770 | 0.2364 | +0.0602 | — |
| `Chronos2_Univar` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2051 | 0.2252 | 0.2092 | 0.1746 | 0.2357 | +0.0587 | 20.1s |
| **Evo Colab V9 G6d (adopted)** | `R3_online` | Colab CPU (evolution) | 0.2023 | — | — | — | — | +0.0559 | — |
| `TimesFM25` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1995 | 0.2129 | 0.2022 | 0.1601 | 0.2389 | +0.0531 | 105.2s |
| `Online_EW4d_Diurnal` | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1856 | 0.2177 | 0.1921 | 0.1661 | 0.2052 | +0.0392 | 1.09s |
| **Evo Colab V4 Gen 0 (seed)** | `R3_online` | Colab CPU (evolution) | 0.1602 | — | — | 0.1390 | 0.1814 | +0.0137 | — |
| `Anomaly-Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1474 | 0.1643 | 0.1508 | 0.1386 | 0.1563 | +0.0010 | 0.87s |
| `DHR_TargetOnly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1468 | 0.1754 | 0.1525 | 0.1403 | 0.1533 | +0.0004 | 0.73s |
| `expert_equal_history` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1464 | 0.1696 | 0.1510 | 0.1343 | 0.1586 | +0.0000 | 1.43s |
| `ExtraTrees_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1400 | 0.1640 | 0.1448 | 0.1239 | 0.1561 | -0.0064 | 27.1s |
| `CatBoost_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1279 | 0.1625 | 0.1348 | 0.1084 | 0.1474 | -0.0185 | 27.3s |
| `TabM_Anomaly` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1253 | 0.1454 | 0.1293 | 0.1023 | 0.1483 | -0.0211 | 60.0s |
| `DLinear_Proxy` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1251 | 0.1526 | 0.1306 | 0.1172 | 0.1330 | -0.0213 | 2.46s |
| `XGBoost_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1196 | 0.1635 | 0.1284 | 0.1016 | 0.1377 | -0.0268 | 12.9s |
| `LightGBM_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1186 | 0.1625 | 0.1274 | 0.1012 | 0.1360 | -0.0278 | 6.41s |
| `recipe_seed_eq` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1045 | 0.1134 | 0.1063 | 0.1033 | 0.1057 | -0.0419 | 1.32s |
| `DLinear_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1023 | 0.1340 | 0.1086 | 0.0680 | 0.1366 | -0.0441 | 44.5s |
| `PatchTST_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0948 | 0.1448 | 0.1048 | 0.0738 | 0.1158 | -0.0516 | 32.5s |
| `StatsForecast_MSTL_ETS` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0819 | 0.1111 | 0.0878 | 0.0519 | 0.1119 | -0.0645 | 683.5s |
| `iTransformer_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0629 | 0.1080 | 0.0720 | 0.0376 | 0.0883 | -0.0835 | 32.3s |
| `TimeXer_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0170 | 0.0482 | 0.0233 | -0.0116 | 0.0457 | -0.1294 | 87.7s |
| `naive` | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.1464 | 27.4s |

- **Evo Colab V4 G7a (adopted)**: evo:f517a068ef03 G7a (pure template 100% keep, 8/8 wins) *(source: `~/.ecogym/colab-backups/evo-f517a068ef03-api-backup.tar.gz`)*
- **Evo Colab V4 Gen 0 (seed)**: evo:f517a068ef03 Gen 0 pre-evolution seed *(source: `~/.ecogym/colab-backups/evo-f517a068ef03-api-backup.tar.gz`)*
- **Evo Colab V9 G6d (adopted)**: evo:b01313f21b48 (unadopted G9c 0.2037; per-task archive not locally cached) *(source: `verified repo record`)*
- **Evo Local 4-Run G9**: 4-run local continuation (Run 4 G9 train 0.218; Run 3 2-holdout 0.216) *(source: `verified repo record`)*

### 2.2 Suite `microcosm.community@1` (8 train + 4 holdout)

| Method | Regime | Hardware | Train (8) | Holdout (4) | All (12) | B1 (3 tr) | B2 (5 tr) | Δ vs `expert_eq` (tr) | Wall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Evo Colab V9 G7a (adopted)** | `R3_online` | Colab CPU (evolution) | 0.4923 | — | — | — | — | +0.0868 | — |
| `ExtraTrees_Online` | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4797 | 0.4663 | 0.4753 | 0.4248 | 0.5127 | +0.0742 | 317.9s |
| `Pooled_ET_Direct` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4789 | 0.4498 | 0.4692 | 0.4262 | 0.5105 | +0.0734 | 17.8s |
| `Pooled_ET_Residual` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4658 | 0.4635 | 0.4650 | 0.4357 | 0.4839 | +0.0603 | 19.8s |
| `RealMLP_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4562 | 0.4361 | 0.4495 | 0.4087 | 0.4847 | +0.0507 | 652.1s |
| `TabICLv2_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4512 | 0.4211 | 0.4412 | 0.4316 | 0.4629 | +0.0457 | 35.8s |
| `CatBoost_Pooled_Huber` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.4406 | 0.4561 | 0.4458 | 0.4083 | 0.4600 | +0.0351 | 18.3s |
| `CatBoost_Pooled_RMSE` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4388 | 0.4322 | 0.4366 | 0.4155 | 0.4528 | +0.0333 | 18.6s |
| `MDR_SMap_EN` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4339 | 0.4072 | 0.4250 | 0.3816 | 0.4653 | +0.0284 | 10.9s |
| `EDM_SMap` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4290 | 0.3945 | 0.4175 | 0.3792 | 0.4588 | +0.0235 | 1.35s |
| **Evo Colab V8 G3a (unadopted)** | `R3_online` | Colab CPU (evolution) | 0.4256 | — | — | 0.4068 | 0.4369 | +0.0201 | — |
| `SVR_RBF` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4152 | 0.3947 | 0.4083 | 0.3412 | 0.4595 | +0.0096 | 1.62s |
| `XGBoost_Pooled` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4116 | 0.4165 | 0.4132 | 0.4059 | 0.4151 | +0.0061 | 5.94s |
| `GPR_Matern_White` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4106 | 0.3748 | 0.3987 | 0.3547 | 0.4442 | +0.0051 | 8.97s |
| `Huber_a10` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4061 | 0.4329 | 0.4150 | 0.3592 | 0.4342 | +0.0006 | 1.90s |
| `TabM_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4061 | 0.4074 | 0.4065 | 0.3931 | 0.4138 | +0.0005 | 113.4s |
| `expert_equal_history` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4055 | 0.3937 | 0.4016 | 0.3683 | 0.4278 | +0.0000 | 0.53s |
| `gLV_Pulse_Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4044 | 0.3880 | 0.3989 | 0.3613 | 0.4302 | -0.0012 | 1.04s |
| **Evo Colab V8 G2a (adopted)** | `R3_online` | Colab CPU (evolution) | 0.4033 | — | — | 0.3939 | 0.4090 | -0.0022 | — |
| `LightGBM_Pooled` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3944 | 0.4051 | 0.3980 | 0.3743 | 0.4064 | -0.0111 | 2.13s |
| `Poly_SINDy_Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3893 | 0.3688 | 0.3825 | 0.3161 | 0.4332 | -0.0162 | 0.81s |
| `PySINDy_Pulse` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.3892 | 0.3300 | 0.3695 | 0.3090 | 0.4374 | -0.0163 | 4.21s |
| `gLV_Iter_Pulse` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3881 | 0.3515 | 0.3759 | 0.3274 | 0.4246 | -0.0174 | 1.67s |
| **Evo Colab V8 Gen 0 (seed)** | `R3_online` | Colab CPU (evolution) | 0.3581 | — | — | 0.3553 | 0.3598 | -0.0474 | — |
| `NSM_UDE_Pulse` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.3569 | 0.3794 | 0.3644 | 0.2581 | 0.4161 | -0.0486 | 555.5s |
| `MiRNN_Masked` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.3499 | 0.3901 | 0.3633 | 0.2844 | 0.3891 | -0.0557 | 172.8s |
| `recipe_seed_eq` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1993 | 0.2234 | 0.2073 | 0.1844 | 0.2082 | -0.2062 | 0.50s |
| `Univar_AR1` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1476 | 0.1392 | 0.1448 | 0.1717 | 0.1332 | -0.2579 | 0.30s |
| `naive` | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.4055 | 0.52s |
| `Chronos2_ShortSeq_Control` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | -0.1229 | -0.1521 | -0.1327 | -0.1138 | -0.1284 | -0.5284 | 12.1s |

- **Evo Colab V9 G7a (adopted)**: evo:34c1dafba48d G7a 0.4923 (tpl 0.4938; unadopted G8a 0.4947; per-task archive not locally cached) *(source: `verified repo record`)*
- **Evo Colab V8 G3a (unadopted)**: evo:0ecf11c10dd9 G3a (tpl 0.4186; phosphorus unlocked) *(source: `reports/colab-evolution-review-and-delivery-2026-12-11.md`)*
- **Evo Colab V8 G2a (adopted)**: evo:0ecf11c10dd9 G2a (tpl 0.3951) *(source: `reports/colab-evolution-review-and-delivery-2026-12-11.md`)*
- **Evo Colab V8 Gen 0 (seed)**: evo:0ecf11c10dd9 Gen 0 pre-evolution seed *(source: `reports/colab-evolution-review-and-delivery-2026-12-11.md`)*

## 3. Paired Statistical Comparisons (`ecogym.evaluation.suite` Wilcoxon / Hodges-Lehmann / Paired-t)

### 3.1 `greenhouse.wide.climate@2`

#### Paired vs `expert_equal_history` (all 10 tasks)

| Method | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Covariates` | 10 | +0.1157 | +0.1158 | [+0.0966, +0.1348] | [+0.0962, +0.1352] | 0.0020 | 10/0/0 |
| `Chronos2_Covariates` | 10 | +0.0849 | +0.0842 | [+0.0737, +0.0966] | [+0.0745, +0.0953] | 0.0020 | 10/0/0 |
| `Chronos3_Univar` | 10 | +0.0773 | +0.0786 | [+0.0610, +0.0941] | [+0.0610, +0.0935] | 0.0020 | 10/0/0 |
| `TiRex2` | 10 | +0.0676 | +0.0662 | [+0.0567, +0.0793] | [+0.0547, +0.0805] | 0.0020 | 10/0/0 |
| `Chronos2_Univar` | 10 | +0.0581 | +0.0605 | [+0.0414, +0.0754] | [+0.0415, +0.0747] | 0.0020 | 10/0/0 |
| `TimesFM25` | 10 | +0.0511 | +0.0522 | [+0.0258, +0.0776] | [+0.0281, +0.0742] | 0.0039 | 9/1/0 |
| `Online_EW4d_Diurnal` | 10 | +0.0410 | +0.0411 | [+0.0274, +0.0537] | [+0.0272, +0.0548] | 0.0020 | 10/0/0 |
| `Anomaly-Ridge` | 10 | -0.0003 | +0.0008 | [-0.0124, +0.0127] | [-0.0128, +0.0123] | 1.0000 | 4/6/0 |
| `DHR_TargetOnly` | 10 | +0.0015 | +0.0019 | [-0.0112, +0.0164] | [-0.0121, +0.0150] | 0.9219 | 6/4/0 |
| `ExtraTrees_Anomaly` | 10 | -0.0062 | -0.0066 | [-0.0137, +0.0010] | [-0.0134, +0.0009] | 0.1055 | 2/8/0 |
| `CatBoost_Anomaly` | 10 | -0.0163 | -0.0159 | [-0.0301, -0.0019] | [-0.0290, -0.0035] | 0.0195 | 2/8/0 |
| `TabM_Anomaly` | 10 | -0.0217 | -0.0228 | [-0.0385, -0.0075] | [-0.0358, -0.0076] | 0.0098 | 1/9/0 |
| `DLinear_Proxy` | 10 | -0.0204 | -0.0183 | [-0.0356, -0.0045] | [-0.0366, -0.0043] | 0.0195 | 1/9/0 |
| `XGBoost_Anomaly` | 10 | -0.0227 | -0.0221 | [-0.0395, -0.0056] | [-0.0370, -0.0083] | 0.0059 | 1/9/0 |
| `LightGBM_Anomaly` | 10 | -0.0237 | -0.0225 | [-0.0379, -0.0071] | [-0.0387, -0.0087] | 0.0098 | 1/9/0 |
| `recipe_seed_eq` | 10 | -0.0448 | -0.0456 | [-0.0573, -0.0321] | [-0.0564, -0.0331] | 0.0020 | 0/10/0 |
| `DLinear_RevIN` | 10 | -0.0424 | -0.0425 | [-0.0631, -0.0188] | [-0.0630, -0.0218] | 0.0020 | 0/10/0 |
| `PatchTST_RevIN` | 10 | -0.0462 | -0.0481 | [-0.0685, -0.0241] | [-0.0678, -0.0246] | 0.0098 | 2/8/0 |
| `StatsForecast_MSTL_ETS` | 10 | -0.0633 | -0.0632 | [-0.0819, -0.0460] | [-0.0797, -0.0468] | 0.0020 | 0/10/0 |
| `iTransformer_RevIN` | 10 | -0.0791 | -0.0767 | [-0.1059, -0.0548] | [-0.1023, -0.0558] | 0.0020 | 0/10/0 |
| `TimeXer_RevIN` | 10 | -0.1278 | -0.1257 | [-0.1585, -0.1001] | [-0.1579, -0.0976] | 0.0020 | 0/10/0 |
| `naive` | 10 | -0.1510 | -0.1513 | [-0.1696, -0.1339] | [-0.1710, -0.1311] | 0.0020 | 0/10/0 |

#### Paired vs `Evo Colab V4 G7a (adopted)` (8 training tasks; negative Δ = evolution leads)

| External Method | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---:|---:|---:|---|---|---:|---:|
| `Chronos3_Covariates` | 8 | +0.0554 | +0.0552 | [+0.0449, +0.0676] | [+0.0438, +0.0670] | 0.0078 | 8/0/0 |
| `Chronos2_Covariates` | 8 | +0.0251 | +0.0263 | [+0.0155, +0.0382] | [+0.0156, +0.0346] | 0.0078 | 8/0/0 |
| `Chronos3_Univar` | 8 | +0.0194 | +0.0183 | [+0.0124, +0.0269] | [+0.0121, +0.0268] | 0.0078 | 8/0/0 |
| `TiRex2` | 8 | +0.0099 | +0.0081 | [-0.0027, +0.0232] | [-0.0029, +0.0226] | 0.0781 | 7/1/0 |
| `Chronos2_Univar` | 8 | -0.0015 | -0.0014 | [-0.0145, +0.0106] | [-0.0125, +0.0095] | 0.7422 | 4/4/0 |
| `TimesFM25` | 8 | -0.0072 | -0.0066 | [-0.0202, +0.0081] | [-0.0207, +0.0063] | 0.1953 | 2/6/0 |
| `Online_EW4d_Diurnal` | 8 | -0.0210 | -0.0217 | [-0.0348, -0.0096] | [-0.0314, -0.0106] | 0.0078 | 0/8/0 |
| `Anomaly-Ridge` | 8 | -0.0592 | -0.0578 | [-0.0908, -0.0304] | [-0.0862, -0.0322] | 0.0078 | 0/8/0 |
| `DHR_TargetOnly` | 8 | -0.0599 | -0.0548 | [-0.0909, -0.0365] | [-0.0880, -0.0317] | 0.0078 | 0/8/0 |
| `expert_equal_history` | 8 | -0.0602 | -0.0622 | [-0.0817, -0.0424] | [-0.0810, -0.0395] | 0.0078 | 0/8/0 |
| `ExtraTrees_Anomaly` | 8 | -0.0667 | -0.0658 | [-0.0897, -0.0443] | [-0.0882, -0.0451] | 0.0078 | 0/8/0 |
| `CatBoost_Anomaly` | 8 | -0.0788 | -0.0783 | [-0.1047, -0.0555] | [-0.1004, -0.0572] | 0.0078 | 0/8/0 |
| `TabM_Anomaly` | 8 | -0.0813 | -0.0786 | [-0.1022, -0.0587] | [-0.1000, -0.0627] | 0.0078 | 0/8/0 |
| `DLinear_Proxy` | 8 | -0.0816 | -0.0753 | [-0.1157, -0.0581] | [-0.1117, -0.0514] | 0.0078 | 0/8/0 |
| `XGBoost_Anomaly` | 8 | -0.0870 | -0.0877 | [-0.1135, -0.0627] | [-0.1093, -0.0647] | 0.0078 | 0/8/0 |
| `LightGBM_Anomaly` | 8 | -0.0881 | -0.0885 | [-0.1188, -0.0620] | [-0.1121, -0.0640] | 0.0078 | 0/8/0 |
| `recipe_seed_eq` | 8 | -0.1022 | -0.1044 | [-0.1374, -0.0648] | [-0.1331, -0.0712] | 0.0078 | 0/8/0 |
| `DLinear_RevIN` | 8 | -0.1044 | -0.1044 | [-0.1253, -0.0841] | [-0.1216, -0.0871] | 0.0078 | 0/8/0 |
| `PatchTST_RevIN` | 8 | -0.1118 | -0.1073 | [-0.1434, -0.0816] | [-0.1406, -0.0830] | 0.0078 | 0/8/0 |
| `StatsForecast_MSTL_ETS` | 8 | -0.1247 | -0.1248 | [-0.1415, -0.1086] | [-0.1397, -0.1098] | 0.0078 | 0/8/0 |
| `iTransformer_RevIN` | 8 | -0.1437 | -0.1418 | [-0.1782, -0.1119] | [-0.1733, -0.1141] | 0.0078 | 0/8/0 |
| `TimeXer_RevIN` | 8 | -0.1896 | -0.1858 | [-0.2292, -0.1466] | [-0.2278, -0.1515] | 0.0078 | 0/8/0 |
| `naive` | 8 | -0.2067 | -0.2070 | [-0.2430, -0.1630] | [-0.2398, -0.1735] | 0.0078 | 0/8/0 |

#### Suite-Level Δ vs `Evo Colab V9 G6d (adopted)` (`0.2023` on 8 train tasks; per-task V9 archive pending)

| External Method | Regime | Train Mean | Δ vs V9 (`method − V9`) |
|---|---|---:|---:|
| `Chronos3_Covariates` | `R2_static` | 0.2621 | +0.0598 |
| `Chronos2_Covariates` | `R2_static` | 0.2318 | +0.0295 |
| `Chronos3_Univar` | `R2_static` | 0.2261 | +0.0238 |
| `TiRex2` | `R2_static` | 0.2165 | +0.0142 |
| `Chronos2_Univar` | `R2_static` | 0.2051 | +0.0028 |
| `TimesFM25` | `R2_static` | 0.1995 | -0.0028 |
| `Online_EW4d_Diurnal` | `R3_online` | 0.1856 | -0.0167 |
| `Anomaly-Ridge` | `R2_static` | 0.1474 | -0.0549 |
| `DHR_TargetOnly` | `R2_static` | 0.1468 | -0.0555 |
| `expert_equal_history` | `R2_static` | 0.1464 | -0.0559 |
| `ExtraTrees_Anomaly` | `R2_static` | 0.1400 | -0.0623 |
| `CatBoost_Anomaly` | `R2_static` | 0.1279 | -0.0744 |

### 3.2 `microcosm.community@1`

#### Paired vs `expert_equal_history` (all 12 tasks)

| Method | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---:|---:|---:|---|---|---:|---:|
| `ExtraTrees_Online` | 12 | +0.0737 | +0.0653 | [+0.0393, +0.1120] | [+0.0389, +0.1085] | 0.0005 | 12/0/0 |
| `Pooled_ET_Direct` | 12 | +0.0676 | +0.0592 | [+0.0413, +0.1026] | [+0.0353, +0.0999] | 0.0010 | 11/1/0 |
| `Pooled_ET_Residual` | 12 | +0.0635 | +0.0666 | [+0.0392, +0.0927] | [+0.0273, +0.0996] | 0.0093 | 11/1/0 |
| `RealMLP_Pooled` | 12 | +0.0479 | +0.0461 | [+0.0345, +0.0607] | [+0.0335, +0.0623] | 0.0005 | 12/0/0 |
| `TabICLv2_Pooled` | 12 | +0.0396 | +0.0441 | [+0.0077, +0.0770] | [+0.0074, +0.0718] | 0.0210 | 9/3/0 |
| `CatBoost_Pooled_Huber` | 12 | +0.0442 | +0.0401 | [+0.0182, +0.0720] | [+0.0183, +0.0701] | 0.0024 | 11/1/0 |
| `CatBoost_Pooled_RMSE` | 12 | +0.0350 | +0.0318 | [+0.0035, +0.0613] | [+0.0073, +0.0628] | 0.0269 | 10/2/0 |
| `MDR_SMap_EN` | 12 | +0.0235 | +0.0264 | [+0.0062, +0.0403] | [+0.0077, +0.0392] | 0.0122 | 10/2/0 |
| `EDM_SMap` | 12 | +0.0159 | +0.0203 | [-0.0032, +0.0352] | [-0.0025, +0.0343] | 0.0771 | 9/3/0 |
| `SVR_RBF` | 12 | +0.0068 | +0.0059 | [-0.0154, +0.0339] | [-0.0157, +0.0292] | 0.6772 | 7/5/0 |
| `XGBoost_Pooled` | 12 | +0.0117 | +0.0184 | [-0.0375, +0.0554] | [-0.0322, +0.0556] | 0.3394 | 8/4/0 |
| `GPR_Matern_White` | 12 | -0.0029 | +0.0028 | [-0.0298, +0.0225] | [-0.0290, +0.0232] | 0.7910 | 7/5/0 |
| `Huber_a10` | 12 | +0.0135 | +0.0093 | [-0.0081, +0.0373] | [-0.0082, +0.0351] | 0.3804 | 6/6/0 |
| `TabM_Pooled` | 12 | +0.0049 | +0.0038 | [-0.0231, +0.0371] | [-0.0249, +0.0347] | 0.7910 | 6/6/0 |
| `gLV_Pulse_Ridge` | 12 | -0.0027 | -0.0041 | [-0.0153, +0.0103] | [-0.0145, +0.0091] | 0.5693 | 5/7/0 |
| `LightGBM_Pooled` | 12 | -0.0036 | +0.0039 | [-0.0535, +0.0387] | [-0.0484, +0.0412] | 0.7334 | 7/5/0 |
| `Poly_SINDy_Ridge` | 12 | -0.0191 | -0.0036 | [-0.0614, +0.0096] | [-0.0517, +0.0135] | 0.5693 | 6/6/0 |
| `PySINDy_Pulse` | 12 | -0.0321 | -0.0323 | [-0.0619, -0.0026] | [-0.0591, -0.0050] | 0.0342 | 3/9/0 |
| `gLV_Iter_Pulse` | 12 | -0.0257 | -0.0267 | [-0.0508, +0.0034] | [-0.0509, -0.0004] | 0.0771 | 4/8/0 |
| `NSM_UDE_Pulse` | 12 | -0.0372 | -0.0352 | [-0.0667, +0.0009] | [-0.0692, -0.0052] | 0.0522 | 4/8/0 |
| `MiRNN_Masked` | 12 | -0.0383 | -0.0406 | [-0.0676, -0.0119] | [-0.0643, -0.0123] | 0.0093 | 3/9/0 |
| `recipe_seed_eq` | 12 | -0.1942 | -0.1955 | [-0.2540, -0.1339] | [-0.2460, -0.1425] | 0.0005 | 0/12/0 |
| `Univar_AR1` | 12 | -0.2568 | -0.2621 | [-0.3271, -0.1796] | [-0.3242, -0.1893] | 0.0005 | 0/12/0 |
| `naive` | 12 | -0.4016 | -0.4056 | [-0.4905, -0.3208] | [-0.4742, -0.3290] | 0.0005 | 0/12/0 |
| `Chronos2_ShortSeq_Control` | 12 | -0.5342 | -0.5346 | [-0.6372, -0.4374] | [-0.6260, -0.4424] | 0.0005 | 0/12/0 |

#### Paired vs `Evo Colab V8 G3a (unadopted)` (8 training tasks; negative Δ = evolution leads)

| External Method | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---:|---:|---:|---|---|---:|---:|
| `ExtraTrees_Online` | 8 | +0.0541 | +0.0402 | [+0.0175, +0.1050] | [+0.0075, +0.1007] | 0.0078 | 8/0/0 |
| `Pooled_ET_Direct` | 8 | +0.0533 | +0.0500 | [+0.0159, +0.0938] | [+0.0088, +0.0977] | 0.0078 | 8/0/0 |
| `Pooled_ET_Residual` | 8 | +0.0402 | +0.0373 | [-0.0065, +0.0815] | [-0.0019, +0.0823] | 0.0781 | 7/1/0 |
| `RealMLP_Pooled` | 8 | +0.0305 | +0.0320 | [+0.0023, +0.0620] | [+0.0038, +0.0573] | 0.0234 | 7/1/0 |
| `TabICLv2_Pooled` | 8 | +0.0256 | +0.0276 | [-0.0031, +0.0519] | [+0.0012, +0.0499] | 0.0781 | 6/2/0 |
| `CatBoost_Pooled_Huber` | 8 | +0.0150 | +0.0092 | [-0.0075, +0.0406] | [-0.0092, +0.0392] | 0.3125 | 5/3/0 |
| `CatBoost_Pooled_RMSE` | 8 | +0.0132 | +0.0061 | [-0.0114, +0.0463] | [-0.0154, +0.0418] | 0.3828 | 5/3/0 |
| `MDR_SMap_EN` | 8 | +0.0083 | +0.0020 | [-0.0262, +0.0502] | [-0.0293, +0.0459] | 0.7422 | 4/4/0 |
| `EDM_SMap` | 8 | +0.0034 | -0.0020 | [-0.0314, +0.0425] | [-0.0324, +0.0392] | 0.7422 | 3/5/0 |
| `SVR_RBF` | 8 | -0.0105 | -0.0070 | [-0.0635, +0.0389] | [-0.0566, +0.0356] | 0.4609 | 2/6/0 |
| `XGBoost_Pooled` | 8 | -0.0140 | -0.0095 | [-0.0566, +0.0375] | [-0.0594, +0.0314] | 0.4609 | 2/6/0 |
| `GPR_Matern_White` | 8 | -0.0150 | -0.0211 | [-0.0500, +0.0322] | [-0.0521, +0.0221] | 0.3828 | 2/6/0 |
| `Huber_a10` | 8 | -0.0195 | -0.0200 | [-0.0516, +0.0218] | [-0.0553, +0.0162] | 0.1953 | 2/6/0 |
| `TabM_Pooled` | 8 | -0.0196 | -0.0206 | [-0.0455, +0.0101] | [-0.0439, +0.0047] | 0.0781 | 1/7/0 |
| `expert_equal_history` | 8 | -0.0201 | -0.0231 | [-0.0487, +0.0131] | [-0.0474, +0.0072] | 0.1484 | 2/6/0 |
| `gLV_Pulse_Ridge` | 8 | -0.0213 | -0.0286 | [-0.0540, +0.0222] | [-0.0558, +0.0133] | 0.1953 | 1/7/0 |
| `LightGBM_Pooled` | 8 | -0.0312 | -0.0308 | [-0.0825, +0.0223] | [-0.0816, +0.0191] | 0.1953 | 2/6/0 |
| `Poly_SINDy_Ridge` | 8 | -0.0363 | -0.0360 | [-0.0931, +0.0181] | [-0.0860, +0.0133] | 0.1953 | 2/6/0 |
| `PySINDy_Pulse` | 8 | -0.0364 | -0.0352 | [-0.0927, +0.0127] | [-0.0829, +0.0101] | 0.1484 | 2/6/0 |
| `gLV_Iter_Pulse` | 8 | -0.0375 | -0.0477 | [-0.0853, +0.0263] | [-0.0896, +0.0146] | 0.1484 | 1/7/0 |
| `NSM_UDE_Pulse` | 8 | -0.0688 | -0.0686 | [-0.1470, -0.0001] | [-0.1308, -0.0067] | 0.0391 | 1/7/0 |
| `MiRNN_Masked` | 8 | -0.0758 | -0.0754 | [-0.1230, -0.0292] | [-0.1172, -0.0343] | 0.0078 | 0/8/0 |
| `recipe_seed_eq` | 8 | -0.2264 | -0.2241 | [-0.3126, -0.1480] | [-0.2970, -0.1557] | 0.0078 | 0/8/0 |
| `Univar_AR1` | 8 | -0.2780 | -0.2721 | [-0.3606, -0.2024] | [-0.3546, -0.2014] | 0.0078 | 0/8/0 |
| `naive` | 8 | -0.4256 | -0.4230 | [-0.5333, -0.3142] | [-0.5252, -0.3260] | 0.0078 | 0/8/0 |
| `Chronos2_ShortSeq_Control` | 8 | -0.5486 | -0.5500 | [-0.6839, -0.4078] | [-0.6727, -0.4244] | 0.0078 | 0/8/0 |

#### Paired vs `Evo Colab V8 G2a (adopted)` (8 training tasks; negative Δ = evolution leads)

| External Method | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---:|---:|---:|---|---|---:|---:|
| `ExtraTrees_Online` | 8 | +0.0764 | +0.0572 | [+0.0246, +0.1339] | [+0.0189, +0.1339] | 0.0078 | 8/0/0 |
| `Pooled_ET_Direct` | 8 | +0.0756 | +0.0669 | [+0.0241, +0.1372] | [+0.0194, +0.1318] | 0.0078 | 8/0/0 |
| `Pooled_ET_Residual` | 8 | +0.0625 | +0.0584 | [+0.0058, +0.1274] | [+0.0096, +0.1154] | 0.0234 | 7/1/0 |
| `RealMLP_Pooled` | 8 | +0.0528 | +0.0526 | [+0.0122, +0.0943] | [+0.0171, +0.0886] | 0.0078 | 8/0/0 |
| `TabICLv2_Pooled` | 8 | +0.0479 | +0.0398 | [+0.0167, +0.0887] | [+0.0133, +0.0824] | 0.0078 | 8/0/0 |
| `CatBoost_Pooled_Huber` | 8 | +0.0373 | +0.0348 | [+0.0055, +0.0733] | [+0.0063, +0.0683] | 0.0156 | 7/1/0 |
| `CatBoost_Pooled_RMSE` | 8 | +0.0355 | +0.0294 | [+0.0023, +0.0712] | [+0.0013, +0.0697] | 0.0391 | 6/2/0 |
| `MDR_SMap_EN` | 8 | +0.0306 | +0.0289 | [-0.0189, +0.0816] | [-0.0132, +0.0744] | 0.2500 | 5/3/0 |
| `EDM_SMap` | 8 | +0.0257 | +0.0248 | [-0.0166, +0.0752] | [-0.0150, +0.0664] | 0.3125 | 5/3/0 |
| `SVR_RBF` | 8 | +0.0118 | +0.0131 | [-0.0492, +0.0820] | [-0.0425, +0.0662] | 0.5469 | 4/4/0 |
| `XGBoost_Pooled` | 8 | +0.0083 | +0.0073 | [-0.0379, +0.0625] | [-0.0393, +0.0559] | 0.7422 | 4/4/0 |
| `GPR_Matern_White` | 8 | +0.0073 | +0.0105 | [-0.0368, +0.0686] | [-0.0384, +0.0530] | 0.7422 | 3/5/0 |
| `Huber_a10` | 8 | +0.0028 | +0.0040 | [-0.0395, +0.0404] | [-0.0370, +0.0425] | 0.9453 | 3/5/0 |
| `TabM_Pooled` | 8 | +0.0027 | +0.0008 | [-0.0236, +0.0314] | [-0.0239, +0.0293] | 0.9453 | 4/4/0 |
| `expert_equal_history` | 8 | +0.0022 | +0.0034 | [-0.0358, +0.0482] | [-0.0321, +0.0365] | 1.0000 | 3/5/0 |
| `gLV_Pulse_Ridge` | 8 | +0.0010 | -0.0033 | [-0.0346, +0.0453] | [-0.0349, +0.0369] | 0.8438 | 4/4/0 |
| `LightGBM_Pooled` | 8 | -0.0089 | -0.0091 | [-0.0579, +0.0471] | [-0.0603, +0.0425] | 0.5469 | 3/5/0 |
| `Poly_SINDy_Ridge` | 8 | -0.0140 | -0.0096 | [-0.0796, +0.0507] | [-0.0710, +0.0430] | 0.8438 | 4/4/0 |
| `PySINDy_Pulse` | 8 | -0.0141 | -0.0159 | [-0.0778, +0.0521] | [-0.0708, +0.0426] | 0.7422 | 4/4/0 |
| `gLV_Iter_Pulse` | 8 | -0.0152 | -0.0199 | [-0.0729, +0.0489] | [-0.0705, +0.0401] | 0.4609 | 3/5/0 |
| `NSM_UDE_Pulse` | 8 | -0.0465 | -0.0426 | [-0.1324, +0.0277] | [-0.1176, +0.0247] | 0.2500 | 2/6/0 |
| `MiRNN_Masked` | 8 | -0.0535 | -0.0540 | [-0.1071, -0.0072] | [-0.0965, -0.0105] | 0.0391 | 1/7/0 |
| `recipe_seed_eq` | 8 | -0.2041 | -0.2020 | [-0.3012, -0.1207] | [-0.2813, -0.1268] | 0.0078 | 0/8/0 |
| `Univar_AR1` | 8 | -0.2557 | -0.2548 | [-0.3222, -0.1865] | [-0.3181, -0.1933] | 0.0078 | 0/8/0 |
| `naive` | 8 | -0.4033 | -0.3966 | [-0.5232, -0.2974] | [-0.5035, -0.3031] | 0.0078 | 0/8/0 |
| `Chronos2_ShortSeq_Control` | 8 | -0.5263 | -0.5327 | [-0.6630, -0.3946] | [-0.6505, -0.4020] | 0.0078 | 0/8/0 |

#### Suite-Level Δ vs `Evo Colab V9 G7a (adopted)` (`0.4923` on 8 train tasks; per-task V9 archive pending)

| External Method | Regime | Train Mean | Δ vs V9 (`method − V9`) |
|---|---|---:|---:|
| `ExtraTrees_Online` | `R3_online` | 0.4797 | -0.0126 |
| `Pooled_ET_Direct` | `R2_static` | 0.4789 | -0.0134 |
| `Pooled_ET_Residual` | `R2_static` | 0.4658 | -0.0265 |
| `RealMLP_Pooled` | `R2_static` | 0.4562 | -0.0361 |
| `TabICLv2_Pooled` | `R2_static` | 0.4512 | -0.0411 |
| `CatBoost_Pooled_Huber` | `R2_static` | 0.4406 | -0.0517 |
| `CatBoost_Pooled_RMSE` | `R2_static` | 0.4388 | -0.0535 |
| `MDR_SMap_EN` | `R2_static` | 0.4339 | -0.0584 |
| `EDM_SMap` | `R2_static` | 0.4290 | -0.0633 |
| `SVR_RBF` | `R2_static` | 0.4152 | -0.0771 |
| `XGBoost_Pooled` | `R2_static` | 0.4116 | -0.0807 |
| `GPR_Matern_White` | `R2_static` | 0.4106 | -0.0817 |

## 4. Per-Dataset Detailed Leaderboards

### 4.1 `agc_cucumber_2018` (4 train + 1 holdout)

| # | Method | Regime | Hardware | Train | Holdout | All | Horizons (1h/6h/24h) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `Chronos3_Covariates` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2333 | 0.2490 | 0.2364 | 0.3419 / 0.2213 / 0.1461 | 1.000 | 529.2s | +0.1016 |
| 2 | `Chronos2_Covariates` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2107 | 0.2179 | 0.2121 | 0.3015 / 0.1901 / 0.1448 | 1.000 | 177.7s | +0.0773 |
| 3 | `Chronos3_Univar` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1962 | 0.1947 | 0.1959 | 0.2982 / 0.1629 / 0.1267 | 1.000 | 24.8s | +0.0611 |
| 4 | `TiRex2` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1907 | 0.1899 | 0.1905 | 0.2798 / 0.1583 / 0.1335 | 1.000 | 356.7s | +0.0557 |
| 5 | `Chronos2_Univar` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1746 | 0.1782 | 0.1753 | 0.2734 / 0.1405 / 0.1120 | 1.000 | 8.92s | +0.0406 |
| 6 | `Online_EW4d_Diurnal` | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1661 | 0.1782 | 0.1685 | 0.2367 / 0.1392 / 0.1296 | 1.000 | 0.70s | +0.0337 |
| 7 | `TimesFM25` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1601 | 0.1548 | 0.1590 | 0.2564 / 0.1201 / 0.1006 | 1.000 | 41.7s | +0.0242 |
| 8 | `DHR_TargetOnly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1403 | 0.1424 | 0.1407 | 0.2198 / 0.1094 / 0.0930 | 1.000 | 0.21s | +0.0059 |
| 9 | `expert_equal_history` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1343 | 0.1368 | 0.1348 | 0.2041 / 0.1075 / 0.0927 | 1.000 | 0.80s | +0.0000 |
| 10 | `Anomaly-Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1386 | 0.1157 | 0.1340 | 0.2152 / 0.1033 / 0.0835 | 1.000 | 0.49s | -0.0008 |
| 11 | `ExtraTrees_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1239 | 0.1293 | 0.1250 | 0.2036 / 0.1048 / 0.0665 | 1.000 | 11.5s | -0.0098 |
| 12 | `DLinear_Proxy` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1172 | 0.1295 | 0.1196 | 0.1933 / 0.0825 / 0.0831 | 1.000 | 0.90s | -0.0151 |
| 13 | `CatBoost_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1084 | 0.1348 | 0.1136 | 0.1896 / 0.0845 / 0.0669 | 1.000 | 11.6s | -0.0211 |
| 14 | `LightGBM_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1012 | 0.1357 | 0.1081 | 0.1733 / 0.0830 / 0.0680 | 1.000 | 2.85s | -0.0267 |
| 15 | `XGBoost_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1016 | 0.1319 | 0.1076 | 0.1809 / 0.0799 / 0.0621 | 1.000 | 6.17s | -0.0271 |
| 16 | `TabM_Anomaly` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1023 | 0.1104 | 0.1040 | 0.1855 / 0.0779 / 0.0485 | 1.000 | 26.0s | -0.0308 |
| 17 | `recipe_seed_eq` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1033 | 0.0959 | 0.1018 | 0.1376 / 0.0836 / 0.0842 | 1.000 | 0.74s | -0.0330 |
| 18 | `PatchTST_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0738 | 0.0868 | 0.0764 | 0.1178 / 0.0664 / 0.0451 | 1.000 | 12.9s | -0.0584 |
| 19 | `DLinear_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0680 | 0.0885 | 0.0721 | 0.1079 / 0.0595 / 0.0488 | 1.000 | 15.4s | -0.0627 |
| 20 | `StatsForecast_MSTL_ETS` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0519 | 0.0655 | 0.0546 | 0.1867 / -0.0399 / 0.0172 | 1.000 | 266.0s | -0.0801 |
| 21 | `iTransformer_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0376 | 0.0632 | 0.0427 | 0.0318 / 0.0661 / 0.0302 | 1.000 | 11.9s | -0.0921 |
| 22 | `naive` | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 8.60s | -0.1348 |
| 23 | `TimeXer_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | -0.0116 | -0.0189 | -0.0131 | -0.0164 / 0.0057 / -0.0284 | 1.000 | 33.1s | -0.1478 |

#### Per-Episode Scores (`*` = holdout)

| Method | AiCU | DeepGreens | Croperators | iGrow | Sonoma* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Covariates` | 0.2148 | 0.2981 | 0.2259 | 0.1943 | 0.2490 |
| `Chronos2_Covariates` | 0.2018 | 0.2591 | 0.2063 | 0.1754 | 0.2179 |
| `Chronos3_Univar` | 0.1883 | 0.2420 | 0.1864 | 0.1682 | 0.1947 |
| `TiRex2` | 0.1970 | 0.2312 | 0.1784 | 0.1562 | 0.1899 |
| `Chronos2_Univar` | 0.1785 | 0.2238 | 0.1529 | 0.1433 | 0.1782 |
| `Online_EW4d_Diurnal` | 0.1552 | 0.2111 | 0.1574 | 0.1406 | 0.1782 |
| `TimesFM25` | 0.1548 | 0.2140 | 0.1420 | 0.1295 | 0.1548 |
| `DHR_TargetOnly` | 0.1212 | 0.1800 | 0.1368 | 0.1232 | 0.1424 |
| `expert_equal_history` | 0.1353 | 0.1611 | 0.1447 | 0.0959 | 0.1368 |
| `Anomaly-Ridge` | 0.1312 | 0.1574 | 0.1404 | 0.1254 | 0.1157 |
| `ExtraTrees_Anomaly` | 0.1260 | 0.1369 | 0.1299 | 0.1028 | 0.1293 |
| `DLinear_Proxy` | 0.0927 | 0.1595 | 0.1099 | 0.1067 | 0.1295 |
| `CatBoost_Anomaly` | 0.1033 | 0.1118 | 0.1147 | 0.1037 | 0.1348 |
| `LightGBM_Anomaly` | 0.0975 | 0.1015 | 0.1077 | 0.0982 | 0.1357 |
| `XGBoost_Anomaly` | 0.0989 | 0.1068 | 0.1023 | 0.0983 | 0.1319 |
| `TabM_Anomaly` | 0.1117 | 0.1060 | 0.1034 | 0.0883 | 0.1104 |
| `recipe_seed_eq` | 0.1015 | 0.1152 | 0.1215 | 0.0748 | 0.0959 |
| `PatchTST_RevIN` | 0.0673 | 0.0999 | 0.0762 | 0.0519 | 0.0868 |
| `DLinear_RevIN` | 0.0428 | 0.0833 | 0.0782 | 0.0677 | 0.0885 |
| `StatsForecast_MSTL_ETS` | 0.0668 | 0.0641 | 0.0478 | 0.0290 | 0.0655 |
| `iTransformer_RevIN` | 0.0339 | 0.0646 | 0.0284 | 0.0234 | 0.0632 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `TimeXer_RevIN` | -0.0221 | 0.0157 | -0.0106 | -0.0294 | -0.0189 |

### 4.2 `agc_tomato_2019` (4 train + 1 holdout)

| # | Method | Regime | Hardware | Train | Holdout | All | Horizons (1h/6h/24h) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `Chronos3_Covariates` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2909 | 0.3218 | 0.2971 | 0.4450 / 0.2694 / 0.1769 | 1.000 | 959.5s | +0.1297 |
| 2 | `Chronos3_Univar` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2560 | 0.2797 | 0.2607 | 0.4101 / 0.2064 / 0.1657 | 1.000 | 36.0s | +0.0934 |
| 3 | `Chronos2_Covariates` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2529 | 0.2879 | 0.2599 | 0.4040 / 0.2260 / 0.1496 | 1.000 | 285.4s | +0.0925 |
| 4 | `TiRex2` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2423 | 0.2645 | 0.2468 | 0.3863 / 0.1894 / 0.1646 | 1.000 | 527.7s | +0.0795 |
| 5 | `TimesFM25` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2389 | 0.2710 | 0.2454 | 0.3772 / 0.1895 / 0.1694 | 1.000 | 63.5s | +0.0780 |
| 6 | `Chronos2_Univar` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2357 | 0.2722 | 0.2430 | 0.3843 / 0.1936 / 0.1511 | 1.000 | 11.1s | +0.0757 |
| 7 | `Online_EW4d_Diurnal` | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.2052 | 0.2572 | 0.2156 | 0.3615 / 0.1609 / 0.1244 | 1.000 | 0.40s | +0.0483 |
| 8 | `Anomaly-Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1563 | 0.2128 | 0.1676 | 0.3062 / 0.0994 / 0.0971 | 1.000 | 0.38s | +0.0003 |
| 9 | `expert_equal_history` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1586 | 0.2023 | 0.1673 | 0.3000 / 0.0991 / 0.1029 | 1.000 | 0.63s | +0.0000 |
| 10 | `ExtraTrees_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1561 | 0.1987 | 0.1646 | 0.3053 / 0.1028 / 0.0858 | 1.000 | 15.6s | -0.0027 |
| 11 | `DHR_TargetOnly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1533 | 0.2083 | 0.1643 | 0.3019 / 0.0900 / 0.1010 | 1.000 | 0.52s | -0.0030 |
| 12 | `CatBoost_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1474 | 0.1902 | 0.1560 | 0.2944 / 0.0929 / 0.0806 | 1.000 | 15.7s | -0.0114 |
| 13 | `TabM_Anomaly` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1483 | 0.1803 | 0.1547 | 0.3095 / 0.0799 / 0.0747 | 1.000 | 34.0s | -0.0126 |
| 14 | `XGBoost_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1377 | 0.1952 | 0.1492 | 0.2888 / 0.0799 / 0.0788 | 1.000 | 6.73s | -0.0182 |
| 15 | `LightGBM_Anomaly` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.1360 | 0.1893 | 0.1466 | 0.2759 / 0.0821 / 0.0819 | 1.000 | 3.55s | -0.0207 |
| 16 | `DLinear_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1366 | 0.1795 | 0.1452 | 0.2883 / 0.0748 / 0.0725 | 1.000 | 29.2s | -0.0221 |
| 17 | `DLinear_Proxy` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1330 | 0.1757 | 0.1416 | 0.2995 / 0.0517 / 0.0734 | 1.000 | 1.56s | -0.0258 |
| 18 | `PatchTST_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.1158 | 0.2028 | 0.1332 | 0.2523 / 0.0732 / 0.0742 | 1.000 | 19.5s | -0.0341 |
| 19 | `StatsForecast_MSTL_ETS` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1119 | 0.1567 | 0.1209 | 0.3315 / 0.0122 / 0.0190 | 1.000 | 417.5s | -0.0464 |
| 20 | `recipe_seed_eq` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1057 | 0.1309 | 0.1107 | 0.2011 / 0.0581 / 0.0730 | 1.000 | 0.58s | -0.0566 |
| 21 | `iTransformer_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0883 | 0.1529 | 0.1012 | 0.2119 / 0.0508 / 0.0410 | 1.000 | 20.4s | -0.0661 |
| 22 | `TimeXer_RevIN` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.0457 | 0.1153 | 0.0596 | 0.1693 / 0.0163 / -0.0068 | 1.000 | 54.6s | -0.1077 |
| 23 | `naive` | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 18.8s | -0.1673 |

#### Per-Episode Scores (`*` = holdout)

| Method | AICU | Automatoes | Digilog | TheAutomators | IUACAAS* |
|---|---:|---:|---:|---:|---:|
| `Chronos3_Covariates` | 0.2908 | 0.2440 | 0.3222 | 0.3066 | 0.3218 |
| `Chronos3_Univar` | 0.2699 | 0.2230 | 0.2698 | 0.2611 | 0.2797 |
| `Chronos2_Covariates` | 0.2527 | 0.2254 | 0.2642 | 0.2691 | 0.2879 |
| `TiRex2` | 0.2621 | 0.2125 | 0.2422 | 0.2526 | 0.2645 |
| `TimesFM25` | 0.2558 | 0.2086 | 0.2403 | 0.2510 | 0.2710 |
| `Chronos2_Univar` | 0.2474 | 0.2118 | 0.2381 | 0.2454 | 0.2722 |
| `Online_EW4d_Diurnal` | 0.1985 | 0.1700 | 0.2340 | 0.2183 | 0.2572 |
| `Anomaly-Ridge` | 0.1478 | 0.1655 | 0.1339 | 0.1779 | 0.2128 |
| `expert_equal_history` | 0.1658 | 0.1426 | 0.1539 | 0.1719 | 0.2023 |
| `ExtraTrees_Anomaly` | 0.1652 | 0.1522 | 0.1414 | 0.1656 | 0.1987 |
| `DHR_TargetOnly` | 0.1424 | 0.1620 | 0.1260 | 0.1828 | 0.2083 |
| `CatBoost_Anomaly` | 0.1453 | 0.1428 | 0.1313 | 0.1702 | 0.1902 |
| `TabM_Anomaly` | 0.1270 | 0.1411 | 0.1625 | 0.1626 | 0.1803 |
| `XGBoost_Anomaly` | 0.1252 | 0.1409 | 0.1263 | 0.1582 | 0.1952 |
| `LightGBM_Anomaly` | 0.1223 | 0.1410 | 0.1239 | 0.1567 | 0.1893 |
| `DLinear_RevIN` | 0.1197 | 0.1340 | 0.1355 | 0.1572 | 0.1795 |
| `DLinear_Proxy` | 0.1397 | 0.1404 | 0.0901 | 0.1620 | 0.1757 |
| `PatchTST_RevIN` | 0.0899 | 0.1445 | 0.0773 | 0.1517 | 0.2028 |
| `StatsForecast_MSTL_ETS` | 0.1060 | 0.0945 | 0.1332 | 0.1141 | 0.1567 |
| `recipe_seed_eq` | 0.1055 | 0.1031 | 0.0994 | 0.1147 | 0.1309 |
| `iTransformer_RevIN` | 0.0505 | 0.1161 | 0.0519 | 0.1349 | 0.1529 |
| `TimeXer_RevIN` | 0.0041 | 0.0978 | -0.0106 | 0.0913 | 0.1153 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.3 `microcosm_algae_b1_2026` (3 train + 1 holdout)

| # | Method | Regime | Hardware | Train | Holdout | All | Horizons (1d/2d/3d) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `Pooled_ET_Residual` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4357 | 0.2937 | 0.4002 | 0.3751 / 0.4081 / 0.4174 | 1.000 | 7.36s | +0.0741 |
| 2 | `ExtraTrees_Online` | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4248 | 0.3001 | 0.3937 | 0.3633 / 0.4059 / 0.4118 | 1.000 | 146.2s | +0.0675 |
| 3 | `TabICLv2_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4316 | 0.2794 | 0.3936 | 0.3534 / 0.4037 / 0.4237 | 1.000 | 15.5s | +0.0674 |
| 4 | `CatBoost_Pooled_Huber` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.4083 | 0.3058 | 0.3827 | 0.3389 / 0.3927 / 0.4165 | 1.000 | 6.06s | +0.0565 |
| 5 | `Pooled_ET_Direct` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4262 | 0.2459 | 0.3812 | 0.3434 / 0.3954 / 0.4047 | 1.000 | 5.56s | +0.0550 |
| 6 | `CatBoost_Pooled_RMSE` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4155 | 0.2702 | 0.3791 | 0.3554 / 0.3844 / 0.3977 | 1.000 | 5.45s | +0.0530 |
| 7 | `RealMLP_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4087 | 0.2648 | 0.3727 | 0.3460 / 0.3745 / 0.3976 | 1.000 | 216.3s | +0.0465 |
| 8 | `XGBoost_Pooled` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4059 | 0.2655 | 0.3708 | 0.3497 / 0.3772 / 0.3855 | 1.000 | 1.50s | +0.0446 |
| 9 | `TabM_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.3931 | 0.2859 | 0.3663 | 0.3318 / 0.3778 / 0.3894 | 1.000 | 40.5s | +0.0402 |
| 10 | `LightGBM_Pooled` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3743 | 0.2445 | 0.3418 | 0.3171 / 0.3436 / 0.3647 | 1.000 | 0.76s | +0.0157 |
| 11 | `MDR_SMap_EN` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3816 | 0.2017 | 0.3367 | 0.3043 / 0.3582 / 0.3475 | 1.000 | 5.61s | +0.0105 |
| 12 | `EDM_SMap` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3792 | 0.1789 | 0.3291 | 0.2824 / 0.3505 / 0.3546 | 1.000 | 0.66s | +0.0030 |
| 13 | `expert_equal_history` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3683 | 0.1997 | 0.3262 | 0.2813 / 0.3598 / 0.3375 | 1.000 | 0.21s | +0.0000 |
| 14 | `gLV_Pulse_Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3613 | 0.1866 | 0.3176 | 0.2654 / 0.3487 / 0.3386 | 1.000 | 0.36s | -0.0086 |
| 15 | `Huber_a10` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3592 | 0.1779 | 0.3139 | 0.2634 / 0.3386 / 0.3396 | 1.000 | 0.70s | -0.0123 |
| 16 | `GPR_Matern_White` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3547 | 0.1794 | 0.3109 | 0.2424 / 0.3376 / 0.3526 | 1.000 | 3.30s | -0.0153 |
| 17 | `SVR_RBF` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3412 | 0.1771 | 0.3002 | 0.2310 / 0.3189 / 0.3506 | 1.000 | 0.44s | -0.0260 |
| 18 | `gLV_Iter_Pulse` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3274 | 0.1503 | 0.2831 | 0.2613 / 0.2870 / 0.3011 | 1.000 | 0.84s | -0.0430 |
| 19 | `MiRNN_Masked` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2844 | 0.2301 | 0.2709 | 0.2387 / 0.3004 / 0.2735 | 1.000 | 41.5s | -0.0553 |
| 20 | `PySINDy_Pulse` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.3090 | 0.1133 | 0.2601 | 0.1969 / 0.3134 / 0.2699 | 1.000 | 1.75s | -0.0661 |
| 21 | `Poly_SINDy_Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.3161 | 0.0845 | 0.2582 | 0.2169 / 0.2940 / 0.2637 | 1.000 | 0.31s | -0.0680 |
| 22 | `NSM_UDE_Pulse` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.2581 | 0.1909 | 0.2413 | 0.2319 / 0.2618 / 0.2302 | 1.000 | 139.1s | -0.0849 |
| 23 | `recipe_seed_eq` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1844 | 0.1422 | 0.1739 | 0.1515 / 0.1851 / 0.1850 | 1.000 | 0.24s | -0.1523 |
| 24 | `Univar_AR1` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1717 | 0.1046 | 0.1549 | 0.1032 / 0.1647 / 0.1968 | 1.000 | 0.17s | -0.1713 |
| 25 | `naive` | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 0.32s | -0.3262 |
| 26 | `Chronos2_ShortSeq_Control` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | -0.1138 | -0.0910 | -0.1081 | -0.0995 / -0.1189 / -0.1060 | 1.000 | 10.3s | -0.4343 |

#### Per-Episode Scores (`*` = holdout)

| Method | B1_T25_L0 | B1_T35_L0 | B1_T25_L9 | B1_T35_L9* |
|---|---:|---:|---:|---:|
| `Pooled_ET_Residual` | 0.4521 | 0.3011 | 0.5540 | 0.2937 |
| `ExtraTrees_Online` | 0.4286 | 0.2933 | 0.5526 | 0.3001 |
| `TabICLv2_Pooled` | 0.4332 | 0.3070 | 0.5547 | 0.2794 |
| `CatBoost_Pooled_Huber` | 0.4088 | 0.2880 | 0.5281 | 0.3058 |
| `Pooled_ET_Direct` | 0.4349 | 0.2965 | 0.5473 | 0.2459 |
| `CatBoost_Pooled_RMSE` | 0.3945 | 0.2996 | 0.5522 | 0.2702 |
| `RealMLP_Pooled` | 0.4097 | 0.2807 | 0.5356 | 0.2648 |
| `XGBoost_Pooled` | 0.4126 | 0.2541 | 0.5510 | 0.2655 |
| `TabM_Pooled` | 0.3974 | 0.2509 | 0.5311 | 0.2859 |
| `LightGBM_Pooled` | 0.3862 | 0.2218 | 0.5148 | 0.2445 |
| `MDR_SMap_EN` | 0.3665 | 0.2747 | 0.5037 | 0.2017 |
| `EDM_SMap` | 0.3705 | 0.2682 | 0.4990 | 0.1789 |
| `expert_equal_history` | 0.3736 | 0.2601 | 0.4712 | 0.1997 |
| `gLV_Pulse_Ridge` | 0.3687 | 0.2413 | 0.4738 | 0.1866 |
| `Huber_a10` | 0.3723 | 0.2548 | 0.4505 | 0.1779 |
| `GPR_Matern_White` | 0.3607 | 0.2134 | 0.4899 | 0.1794 |
| `SVR_RBF` | 0.3349 | 0.2253 | 0.4633 | 0.1771 |
| `gLV_Iter_Pulse` | 0.3743 | 0.1746 | 0.4332 | 0.1503 |
| `MiRNN_Masked` | 0.2812 | 0.1631 | 0.4090 | 0.2301 |
| `PySINDy_Pulse` | 0.3467 | 0.1621 | 0.4183 | 0.1133 |
| `Poly_SINDy_Ridge` | 0.3737 | 0.1258 | 0.4489 | 0.0845 |
| `NSM_UDE_Pulse` | 0.2651 | 0.1614 | 0.3477 | 0.1909 |
| `recipe_seed_eq` | 0.1925 | 0.1404 | 0.2203 | 0.1422 |
| `Univar_AR1` | 0.1429 | 0.1042 | 0.2679 | 0.1046 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.1308 | -0.0710 | -0.1398 | -0.0910 |

### 4.4 `microcosm_algae_b2_2026` (5 train + 3 holdout)

| # | Method | Regime | Hardware | Train | Holdout | All | Horizons (1d/2d/3d) | Cov | Wall | Δ vs `expert_eq` |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `ExtraTrees_Online` | `R3_online` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.5127 | 0.5217 | 0.5161 | 0.4726 / 0.5373 / 0.5383 | 1.000 | 171.7s | +0.0768 |
| 2 | `Pooled_ET_Direct` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.5105 | 0.5177 | 0.5132 | 0.4674 / 0.5378 / 0.5344 | 1.000 | 12.2s | +0.0739 |
| 3 | `Pooled_ET_Residual` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4839 | 0.5200 | 0.4974 | 0.4547 / 0.5077 / 0.5298 | 1.000 | 12.5s | +0.0581 |
| 4 | `RealMLP_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4847 | 0.4932 | 0.4879 | 0.4523 / 0.5069 / 0.5044 | 1.000 | 435.8s | +0.0486 |
| 5 | `CatBoost_Pooled_Huber` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.4600 | 0.5062 | 0.4773 | 0.4265 / 0.4797 / 0.5258 | 1.000 | 12.2s | +0.0381 |
| 6 | `MDR_SMap_EN` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4653 | 0.4757 | 0.4692 | 0.4350 / 0.4736 / 0.4990 | 1.000 | 5.26s | +0.0299 |
| 7 | `Huber_a10` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4342 | 0.5180 | 0.4656 | 0.4067 / 0.4873 / 0.5029 | 1.000 | 1.20s | +0.0264 |
| 8 | `CatBoost_Pooled_RMSE` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4528 | 0.4862 | 0.4653 | 0.4108 / 0.4787 / 0.5065 | 1.000 | 13.1s | +0.0261 |
| 9 | `TabICLv2_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4629 | 0.4683 | 0.4649 | 0.4191 / 0.4718 / 0.5039 | 1.000 | 20.2s | +0.0257 |
| 10 | `SVR_RBF` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4595 | 0.4672 | 0.4624 | 0.4009 / 0.4724 / 0.5140 | 1.000 | 1.19s | +0.0231 |
| 11 | `EDM_SMap` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4588 | 0.4664 | 0.4617 | 0.4228 / 0.4746 / 0.4877 | 1.000 | 0.69s | +0.0224 |
| 12 | `Poly_SINDy_Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4332 | 0.4635 | 0.4446 | 0.4178 / 0.4518 / 0.4642 | 1.000 | 0.49s | +0.0053 |
| 13 | `GPR_Matern_White` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4442 | 0.4399 | 0.4426 | 0.3766 / 0.4595 / 0.4917 | 1.000 | 5.67s | +0.0033 |
| 14 | `gLV_Pulse_Ridge` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4302 | 0.4551 | 0.4395 | 0.3958 / 0.4609 / 0.4619 | 1.000 | 0.68s | +0.0003 |
| 15 | `expert_equal_history` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4278 | 0.4584 | 0.4393 | 0.3935 / 0.4548 / 0.4696 | 1.000 | 0.32s | +0.0000 |
| 16 | `XGBoost_Pooled` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4151 | 0.4668 | 0.4345 | 0.3943 / 0.4331 / 0.4760 | 1.000 | 4.44s | -0.0048 |
| 17 | `TabM_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4138 | 0.4479 | 0.4266 | 0.3973 / 0.4213 / 0.4611 | 1.000 | 72.9s | -0.0127 |
| 18 | `LightGBM_Pooled` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4064 | 0.4587 | 0.4260 | 0.3765 / 0.4381 / 0.4634 | 1.000 | 1.37s | -0.0132 |
| 19 | `NSM_UDE_Pulse` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.4161 | 0.4422 | 0.4259 | 0.3507 / 0.4570 / 0.4700 | 1.000 | 416.4s | -0.0134 |
| 20 | `PySINDy_Pulse` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 12 cores) | 0.4374 | 0.4022 | 0.4242 | 0.3705 / 0.4468 / 0.4553 | 1.000 | 2.46s | -0.0151 |
| 21 | `gLV_Iter_Pulse` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.4246 | 0.4185 | 0.4223 | 0.3832 / 0.4327 / 0.4510 | 1.000 | 0.83s | -0.0170 |
| 22 | `MiRNN_Masked` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | 0.3891 | 0.4435 | 0.4095 | 0.3545 / 0.4315 / 0.4424 | 1.000 | 131.3s | -0.0298 |
| 23 | `recipe_seed_eq` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.2082 | 0.2505 | 0.2241 | 0.1940 / 0.2357 / 0.2425 | 1.000 | 0.26s | -0.2152 |
| 24 | `Univar_AR1` | `R2_static` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.1332 | 0.1507 | 0.1398 | 0.1121 / 0.1464 / 0.1608 | 1.000 | 0.13s | -0.2995 |
| 25 | `naive` | `R1_cal_fit` | CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 2 cores) | 0.0000 | 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 1.000 | 0.21s | -0.4393 |
| 26 | `Chronos2_ShortSeq_Control` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | -0.1284 | -0.1725 | -0.1449 | -0.1286 / -0.1547 / -0.1515 | 1.000 | 1.84s | -0.5842 |

#### Per-Episode Scores (`*` = holdout)

| Method | B2_RD_N100 | B2_RD_N001 | B2_BU_N100 | B2_RB_N001 | B2_WT_L0_L3 | B2_BU_N001* | B2_RB_N100* | B2_WT_L6_L9* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ExtraTrees_Online` | 0.5654 | 0.5577 | 0.3051 | 0.5469 | 0.5882 | 0.5674 | 0.4055 | 0.5922 |
| `Pooled_ET_Direct` | 0.5709 | 0.5393 | 0.3295 | 0.5287 | 0.5841 | 0.5471 | 0.4131 | 0.5930 |
| `Pooled_ET_Residual` | 0.5346 | 0.5067 | 0.2038 | 0.5959 | 0.5783 | 0.5485 | 0.4563 | 0.5553 |
| `RealMLP_Pooled` | 0.4981 | 0.4423 | 0.3265 | 0.5758 | 0.5808 | 0.5489 | 0.3800 | 0.5508 |
| `CatBoost_Pooled_Huber` | 0.4831 | 0.4553 | 0.2863 | 0.5046 | 0.5709 | 0.5322 | 0.4519 | 0.5345 |
| `MDR_SMap_EN` | 0.4753 | 0.3842 | 0.3447 | 0.5579 | 0.5644 | 0.5254 | 0.3375 | 0.5644 |
| `Huber_a10` | 0.4341 | 0.3600 | 0.3117 | 0.5206 | 0.5447 | 0.5283 | 0.4625 | 0.5631 |
| `CatBoost_Pooled_RMSE` | 0.4834 | 0.4665 | 0.2534 | 0.4963 | 0.5645 | 0.5153 | 0.4039 | 0.5394 |
| `TabICLv2_Pooled` | 0.5290 | 0.4376 | 0.2480 | 0.4868 | 0.6132 | 0.5358 | 0.3406 | 0.5284 |
| `SVR_RBF` | 0.4757 | 0.3779 | 0.3273 | 0.5607 | 0.5562 | 0.5140 | 0.3182 | 0.5694 |
| `EDM_SMap` | 0.4610 | 0.3752 | 0.3328 | 0.5602 | 0.5650 | 0.5144 | 0.3163 | 0.5686 |
| `Poly_SINDy_Ridge` | 0.4350 | 0.3718 | 0.2928 | 0.5357 | 0.5308 | 0.4966 | 0.3855 | 0.5086 |
| `GPR_Matern_White` | 0.4695 | 0.3406 | 0.3206 | 0.5338 | 0.5565 | 0.4956 | 0.2613 | 0.5627 |
| `gLV_Pulse_Ridge` | 0.4196 | 0.3686 | 0.3169 | 0.5057 | 0.5403 | 0.5041 | 0.3487 | 0.5125 |
| `expert_equal_history` | 0.4419 | 0.3431 | 0.2841 | 0.5310 | 0.5391 | 0.4927 | 0.3662 | 0.5163 |
| `XGBoost_Pooled` | 0.4615 | 0.4599 | 0.1734 | 0.4170 | 0.5634 | 0.4734 | 0.4066 | 0.5204 |
| `TabM_Pooled` | 0.4298 | 0.3638 | 0.2872 | 0.4640 | 0.5241 | 0.4753 | 0.4189 | 0.4494 |
| `LightGBM_Pooled` | 0.4468 | 0.4551 | 0.1769 | 0.3804 | 0.5730 | 0.4909 | 0.3934 | 0.4917 |
| `NSM_UDE_Pulse` | 0.4533 | 0.3342 | 0.2883 | 0.4807 | 0.5242 | 0.5033 | 0.2995 | 0.5237 |
| `PySINDy_Pulse` | 0.4635 | 0.3790 | 0.2871 | 0.5194 | 0.5380 | 0.4393 | 0.2957 | 0.4718 |
| `gLV_Iter_Pulse` | 0.4065 | 0.3493 | 0.3435 | 0.5081 | 0.5155 | 0.4966 | 0.2882 | 0.4707 |
| `MiRNN_Masked` | 0.3671 | 0.3511 | 0.2443 | 0.4765 | 0.5065 | 0.5015 | 0.3554 | 0.4734 |
| `recipe_seed_eq` | 0.2548 | 0.1951 | 0.1373 | 0.2415 | 0.2123 | 0.2349 | 0.2538 | 0.2628 |
| `Univar_AR1` | 0.0302 | 0.1744 | 0.0457 | 0.1628 | 0.2531 | 0.1072 | -0.0075 | 0.3523 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `Chronos2_ShortSeq_Control` | -0.1525 | -0.0944 | -0.1065 | -0.1007 | -0.1880 | -0.1852 | -0.1684 | -0.1638 |

## 5. Skipped, Partial, or Failed Methods Audit

| Dataset | Method | Regime | Hardware | Status | Min Cov | Reason / Error |
|---|---|---|---|---|---:|---|
| `microcosm_algae_b1_2026` | `TabPFN25_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | `skipped` | 0.000 | TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your da |
| `microcosm_algae_b2_2026` | `TabPFN25_Pooled` | `R2_static` | GPU (NVIDIA L4 (22.0GB)) | `skipped` | 0.000 | TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): TabPFNLicenseError: TabPFN requires a one-time license acceptance to download model weights for local inference. Your da |
