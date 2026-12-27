# EcologyRSI-DSH External Baselines — Control World Model @2 Physically Well-Disjoint (`v2_disjoint` / Schema v3) Summary

> **Generated (UTC)**: `2026-12-27T15:36:26Z` | **Protocol**: `v2_disjoint` (`ecogym.external_baseline/3`, `isolation_status=physically_well_disjoint`) | **Stage**: `model_selection` (strict zero-leakage; sealed `validation` / `final_test` untouched) | **Hardware observed**: CPU (Apple M2 Max, 12 cores)

## 1. Result Inventory & Coverage Audit (Control World Model)

| Dataset | Primary Suite | Isolation | Full Valid (`ok`, 100% cov) | Smoke / Partial (`ok` subset) | Skipped / Error | Total JSONs |
|---|---|---|---:|---:|---:|---:|
| `agc_cucumber_2018_v2` | `greenhouse.control.climate@1` | `compartment_disjoint` | 12 | 0 | 5 | 17 |
| `agc_tomato_2019_v2` | `greenhouse.control.climate@1` | `compartment_disjoint` | 12 | 0 | 5 | 17 |
| `microcosm_algae_b1_2026_v2_disjoint` | `microcosm.control.world_model@2` | `physically_well_disjoint` | 17 | 0 | 5 | 22 |
| `microcosm_algae_b2_2026_v2_disjoint` | `microcosm.control.world_model@2` | `physically_well_disjoint` | 17 | 0 | 5 | 22 |

## 2. Control World Model Suite Leaderboards (Gate-Feasible First, Accuracy, Active Control & Physics)

> **Evaluation Axes & Gate-Feasibility**: **Bounded Symmetric RMSE Skill** (Train / Holdout / All) · **Δ vs `past_only_eq`** (Known-Future Conditioning Lift over past-only expert) · **Strata** (`routine` vs `override` on Greenhouse; `routine` vs `override` dilution-shock on Microcosm) · **Total Probes** & **Active Control Probes (`expected_sign != 0`)** · **Pre-Clip Violation Rate** · **Gate Status**: `Gate-Feasible` requires `probe_pass_rate >= 70%`, `active_control_pass_rate >= 70%` (zero per-task collapse), and `max pre-clip violation <= 5%`. Test-time adaptation (`R3_online`) models are explicitly tagged `` `R3_online` *(TTA)* ``.

### 2.1 Suite `greenhouse.control.climate@1` (8 train + 2 holdout)

#### 2.1.A Gate-Feasible Leaderboard (1/12 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2321 | 0.2512 | 0.2359 | +0.0844 | 100% (49/49) | 100% (39/39) | 0.00% | **Gate-Feasible** | 0.97s |

#### 2.1.B Full Leaderboard (All 12 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3172 | 0.3444 | 0.3226 | +0.1711 | 0.2923 / 0.3287 | 67% (33/49) | 79% (31/39) | 0.05% | `Infeasible` | 68.8s |
| 2 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2877 | 0.2906 | 0.2883 | +0.1368 | 0.2646 / 0.2799 | 59% (29/49) | 62% (24/39) | 0.00% | `Infeasible` | 568.9s |
| 3 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2505 | 0.2655 | 0.2535 | +0.1020 | 0.2220 / 0.2528 | 67% (33/49) | 79% (31/39) | 0.09% | `Infeasible` | 0.94s |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2321 | 0.2512 | 0.2359 | +0.0844 | 0.2119 / 0.2252 | 100% (49/49) | 100% (39/39) | 0.00% | **Gate-Feasible** | 0.97s |
| 5 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2340 | 0.2385 | 0.2349 | +0.0834 | 0.2203 / 0.2081 | 65% (32/49) | 69% (27/39) | 0.01% | `Infeasible` | 35.1s |
| 6 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2125 | 0.1931 | 0.2086 | +0.0571 | 0.1916 / 0.1776 | 39% (19/49) | 23% (9/39) | 0.00% | `Infeasible` | 0.90s |
| 7 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1973 | 0.1820 | 0.1943 | +0.0428 | 0.1793 / 0.1669 | 39% (19/49) | 23% (9/39) | 0.02% | `Infeasible` | 0.33s |
| 8 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1860 | 0.1849 | 0.1858 | +0.0343 | 0.1712 / 0.1605 | 39% (19/49) | 23% (9/39) | 0.04% | `Infeasible` | 0.62s |
| 9 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1524 | 0.1479 | 0.1515 | +0.0000 | 0.1357 / 0.1195 | 39% (19/49) | 23% (9/39) | 0.01% | `Infeasible` | 0.75s |
| 10 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1344 | 0.1470 | 0.1369 | -0.0146 | 0.1149 / 0.1234 | 39% (19/49) | 23% (9/39) | 0.02% | `Infeasible` | 0.81s |
| 11 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1094 | 0.1007 | 0.1076 | -0.0438 | 0.0979 / 0.1000 | 39% (19/49) | 23% (9/39) | 0.00% | `Infeasible` | 0.75s |
| 12 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1515 | 0.0000 / 0.0000 | 38% (18/47) | 24% (9/38) | 0.00% | `Infeasible` | 0.64s |

#### 2.1.C Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3444 | +0.1966 | +0.0933 | 67% (33/49) | 79% (31/39) | 0.05% | `Infeasible` |
| 2 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2906 | +0.1427 | +0.0394 | 59% (29/49) | 62% (24/39) | 0.00% | `Infeasible` |
| 3 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2655 | +0.1176 | +0.0143 | 67% (33/49) | 79% (31/39) | 0.09% | `Infeasible` |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2512 | +0.1033 | +0.0000 | 100% (49/49) | 100% (39/39) | 0.00% | **Gate-Feasible** |
| 5 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2385 | +0.0906 | -0.0127 | 65% (32/49) | 69% (27/39) | 0.01% | `Infeasible` |
| 6 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1931 | +0.0453 | -0.0580 | 39% (19/49) | 23% (9/39) | 0.00% | `Infeasible` |
| 7 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1849 | +0.0371 | -0.0662 | 39% (19/49) | 23% (9/39) | 0.04% | `Infeasible` |
| 8 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1820 | +0.0342 | -0.0691 | 39% (19/49) | 23% (9/39) | 0.02% | `Infeasible` |
| 9 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1479 | +0.0000 | -0.1033 | 39% (19/49) | 23% (9/39) | 0.01% | `Infeasible` |
| 10 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1470 | -0.0008 | -0.1041 | 39% (19/49) | 23% (9/39) | 0.02% | `Infeasible` |
| 11 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1007 | -0.0471 | -0.1504 | 39% (19/49) | 23% (9/39) | 0.00% | `Infeasible` |
| 12 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1479 | -0.2512 | 38% (18/47) | 24% (9/38) | 0.00% | `Infeasible` |

#### 2.1.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | — | — | — | — |
| Track II · R2 From-Scratch | *None feasible* | `Control_Ridge` (`0.2535`) | `Control_Ridge` (`0.2655`) | `Control_Ridge` (79% (31/39)) |
| Track III · R3 Online Causal | *None feasible* | `Online_Control_Ridge` (`0.3226`) | `Online_Control_Ridge` (`0.3444`) | `Online_Control_Ridge` (79% (31/39)) |
| Built-in Reference | `expert_equal_history` (`0.2359`) | `expert_equal_history` (`0.2359`) | `expert_equal_history` (`0.2512`) | `expert_equal_history` (100% (39/39)) |

### 2.2 Suite `greenhouse.control.compact@1` (4 train + 2 holdout)

#### 2.2.A Gate-Feasible Leaderboard (2/12 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2273 | 0.2512 | 0.2352 | +0.0829 | 100% (29/29) | 100% (23/23) | 0.00% | **Gate-Feasible** | 0.57s |
| 2 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2129 | 0.2385 | 0.2214 | +0.0691 | 72% (21/29) | 78% (18/23) | 0.01% | **Gate-Feasible** | 20.2s |

#### 2.2.B Full Leaderboard (All 12 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3090 | 0.3444 | 0.3208 | +0.1685 | 0.2836 / 0.3220 | 59% (17/29) | 70% (16/23) | 0.06% | `Infeasible` | 40.1s |
| 2 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2853 | 0.2906 | 0.2871 | +0.1348 | 0.2588 / 0.2733 | 55% (16/29) | 57% (13/23) | 0.00% | `Infeasible` | 340.1s |
| 3 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2323 | 0.2655 | 0.2433 | +0.0910 | 0.2047 / 0.2406 | 59% (17/29) | 70% (16/23) | 0.10% | `Infeasible` | 0.56s |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2273 | 0.2512 | 0.2352 | +0.0829 | 0.2083 / 0.2183 | 100% (29/29) | 100% (23/23) | 0.00% | **Gate-Feasible** | 0.57s |
| 5 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2129 | 0.2385 | 0.2214 | +0.0691 | 0.2081 / 0.1879 | 72% (21/29) | 78% (18/23) | 0.01% | **Gate-Feasible** | 20.2s |
| 6 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2183 | 0.1931 | 0.2099 | +0.0576 | 0.1914 / 0.1664 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` | 0.54s |
| 7 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2021 | 0.1820 | 0.1954 | +0.0431 | 0.1783 / 0.1573 | 38% (11/29) | 22% (5/23) | 0.02% | `Infeasible` | 0.20s |
| 8 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1779 | 0.1849 | 0.1802 | +0.0279 | 0.1645 / 0.1451 | 38% (11/29) | 22% (5/23) | 0.03% | `Infeasible` | 0.37s |
| 9 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1546 | 0.1479 | 0.1523 | +0.0000 | 0.1311 / 0.1127 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` | 0.46s |
| 10 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1294 | 0.1470 | 0.1353 | -0.0170 | 0.1069 / 0.1168 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` | 0.49s |
| 11 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1073 | 0.1007 | 0.1051 | -0.0472 | 0.0925 / 0.0923 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` | 0.45s |
| 12 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1523 | 0.0000 / 0.0000 | 37% (10/27) | 23% (5/22) | 0.00% | `Infeasible` | 0.39s |

#### 2.2.C Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3444 | +0.1966 | +0.0933 | 59% (17/29) | 70% (16/23) | 0.06% | `Infeasible` |
| 2 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2906 | +0.1427 | +0.0394 | 55% (16/29) | 57% (13/23) | 0.00% | `Infeasible` |
| 3 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2655 | +0.1176 | +0.0143 | 59% (17/29) | 70% (16/23) | 0.10% | `Infeasible` |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2512 | +0.1033 | +0.0000 | 100% (29/29) | 100% (23/23) | 0.00% | **Gate-Feasible** |
| 5 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2385 | +0.0906 | -0.0127 | 72% (21/29) | 78% (18/23) | 0.01% | **Gate-Feasible** |
| 6 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1931 | +0.0453 | -0.0580 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` |
| 7 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1849 | +0.0371 | -0.0662 | 38% (11/29) | 22% (5/23) | 0.03% | `Infeasible` |
| 8 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1820 | +0.0342 | -0.0691 | 38% (11/29) | 22% (5/23) | 0.02% | `Infeasible` |
| 9 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1479 | +0.0000 | -0.1033 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` |
| 10 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1470 | -0.0008 | -0.1041 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` |
| 11 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1007 | -0.0471 | -0.1504 | 38% (11/29) | 22% (5/23) | 0.00% | `Infeasible` |
| 12 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1479 | -0.2512 | 37% (10/27) | 23% (5/22) | 0.00% | `Infeasible` |

#### 2.2.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | — | — | — | — |
| Track II · R2 From-Scratch | `ExtraTrees_Control` (`0.2214`) | `Control_Ridge` (`0.2433`) | `Control_Ridge` (`0.2655`) | `ExtraTrees_Control` (78% (18/23)) |
| Track III · R3 Online Causal | *None feasible* | `Online_Control_Ridge` (`0.3208`) | `Online_Control_Ridge` (`0.3444`) | `Online_Control_Ridge` (70% (16/23)) |
| Built-in Reference | `expert_equal_history` (`0.2352`) | `expert_equal_history` (`0.2352`) | `expert_equal_history` (`0.2512`) | `expert_equal_history` (100% (23/23)) |

### 2.3 Suite `microcosm.control.world_model@2` (4 train + 2 holdout · `physically_well_disjoint`)

#### 2.3.A Gate-Feasible Leaderboard (7/17 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2814 | 0.2871 | 0.2833 | +0.1520 | 94% (85/90) | 92% (58/63) | 0.00% | **Gate-Feasible** | 1.26s |
| 2 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2640 | 0.2882 | 0.2721 | +0.1407 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 17.9s |
| 3 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2571 | 0.2878 | 0.2673 | +0.1359 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 3.10s |
| 4 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2627 | 0.2680 | 0.2645 | +0.1331 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | 8.56s |
| 5 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2426 | 0.2952 | 0.2601 | +0.1287 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** | 2.61s |
| 6 | `expert_equal_history` | Built-in | `R2_static` | 0.2304 | 0.2820 | 0.2476 | +0.1162 | 100% (90/90) | 100% (63/63) | 0.00% | **Gate-Feasible** | 0.45s |
| 7 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2353 | 0.2470 | 0.2392 | +0.1078 | 81% (73/90) | 73% (46/63) | 0.00% | **Gate-Feasible** | 3.31s |

#### 2.3.B Full Leaderboard (All 17 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only_eq` | Routine / Dilution Shock | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3084 | 0.3259 | 0.3142 | +0.1829 | 0.2305 / 0.4938 | 57% (51/90) | 38% (24/63) | 0.00% | `Infeasible` | 52.9s |
| 2 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.3074 | 0.2946 | 0.3031 | +0.1717 | 0.2206 / 0.4668 | 50% (45/90) | 29% (18/63) | 0.00% | `Infeasible` | 5.82s |
| 3 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2814 | 0.2871 | 0.2833 | +0.1520 | 0.1993 / 0.4642 | 94% (85/90) | 92% (58/63) | 0.00% | **Gate-Feasible** | 1.26s |
| 4 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2640 | 0.2882 | 0.2721 | +0.1407 | 0.1783 / 0.4728 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 17.9s |
| 5 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2619 | 0.2916 | 0.2718 | +0.1404 | 0.1852 / 0.4540 | 58% (52/90) | 40% (25/63) | 0.00% | `Infeasible` | 6.02s |
| 6 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2571 | 0.2878 | 0.2673 | +0.1359 | 0.1699 / 0.4634 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** | 3.10s |
| 7 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2627 | 0.2680 | 0.2645 | +0.1331 | 0.1665 / 0.4789 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** | 8.56s |
| 8 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2426 | 0.2952 | 0.2601 | +0.1287 | 0.1688 / 0.4657 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** | 2.61s |
| 9 | `expert_equal_history` | Built-in | `R2_static` | 0.2304 | 0.2820 | 0.2476 | +0.1162 | 0.1503 / 0.4548 | 100% (90/90) | 100% (63/63) | 0.00% | **Gate-Feasible** | 0.45s |
| 10 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2353 | 0.2470 | 0.2392 | +0.1078 | 0.1253 / 0.4572 | 81% (73/90) | 73% (46/63) | 0.00% | **Gate-Feasible** | 3.31s |
| 11 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2294 | 0.2584 | 0.2391 | +0.1077 | 0.1306 / 0.4581 | 53% (48/90) | 33% (21/63) | 0.00% | `Infeasible` | 12.7s |
| 12 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2468 | 0.2193 | 0.2377 | +0.1063 | 0.1319 / 0.4750 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` | 17.3s |
| 13 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2233 | 0.2640 | 0.2369 | +0.1055 | 0.1371 / 0.4540 | 61% (55/90) | 44% (28/63) | 0.00% | `Infeasible` | 1.77s |
| 14 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1206 | 0.1529 | 0.1314 | +0.0000 | 0.0778 / 0.2246 | 70% (63/90) | 57% (36/63) | 0.00% | `Infeasible` | 0.35s |
| 15 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0807 | 0.1068 | 0.0894 | -0.0420 | 0.0591 / 0.1452 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 0.19s |
| 16 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0857 | 0.0954 | 0.0889 | -0.0424 | 0.0613 / 0.1329 | 70% (63/90) | 57% (36/63) | 100.00% | `Infeasible` | 0.24s |
| 17 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1314 | 0.0000 / 0.0000 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` | 0.14s |

#### 2.3.C Unseen Holdout Ranking (2 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3259 | +0.1729 | +0.0438 | 57% (51/90) | 38% (24/63) | 0.00% | `Infeasible` |
| 2 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2952 | +0.1423 | +0.0132 | 91% (82/90) | 87% (55/63) | 0.00% | **Gate-Feasible** |
| 3 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.2946 | +0.1416 | +0.0125 | 50% (45/90) | 29% (18/63) | 0.00% | `Infeasible` |
| 4 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2916 | +0.1387 | +0.0096 | 58% (52/90) | 40% (25/63) | 0.00% | `Infeasible` |
| 5 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2882 | +0.1353 | +0.0062 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** |
| 6 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2878 | +0.1349 | +0.0058 | 84% (76/90) | 78% (49/63) | 0.00% | **Gate-Feasible** |
| 7 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2871 | +0.1342 | +0.0051 | 94% (85/90) | 92% (58/63) | 0.00% | **Gate-Feasible** |
| 8 | `expert_equal_history` | Built-in | `R2_static` | 0.2820 | +0.1291 | +0.0000 | 100% (90/90) | 100% (63/63) | 0.00% | **Gate-Feasible** |
| 9 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2680 | +0.1151 | -0.0140 | 88% (79/90) | 83% (52/63) | 0.00% | **Gate-Feasible** |
| 10 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2640 | +0.1111 | -0.0180 | 61% (55/90) | 44% (28/63) | 0.00% | `Infeasible` |
| 11 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2584 | +0.1054 | -0.0237 | 53% (48/90) | 33% (21/63) | 0.00% | `Infeasible` |
| 12 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2470 | +0.0941 | -0.0350 | 81% (73/90) | 73% (46/63) | 0.00% | **Gate-Feasible** |
| 13 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2193 | +0.0664 | -0.0627 | 77% (69/90) | 67% (42/63) | 0.00% | `Infeasible` |
| 14 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1529 | +0.0000 | -0.1291 | 70% (63/90) | 57% (36/63) | 0.00% | `Infeasible` |
| 15 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1068 | -0.0462 | -0.1753 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` |
| 16 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0954 | -0.0575 | -0.1866 | 70% (63/90) | 57% (36/63) | 100.00% | `Infeasible` |
| 17 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1529 | -0.2820 | 30% (27/90) | 0% (0/63) | 0.00% | `Infeasible` |

#### 2.3.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | — | — | — | — |
| Track II · R2 From-Scratch | `Pooled_Ridge` (`0.2833`) | `Pooled_ET_Residual` (`0.3031`) | `Huber_a10` (`0.2952`) | `Pooled_Ridge` (92% (58/63)) |
| Track III · R3 Online Causal | *None feasible* | `ExtraTrees_Online` (`0.3142`) | `ExtraTrees_Online` (`0.3259`) | `ExtraTrees_Online` (38% (24/63)) |
| Built-in Reference | `expert_equal_history` (`0.2476`) | `expert_equal_history` (`0.2476`) | `expert_equal_history` (`0.2820`) | `expert_equal_history` (100% (63/63)) |

### 2.4 Suite `ecology.control.cross_domain@2` (8 train + 4 holdout · `physically_well_disjoint`)

#### 2.4.A Gate-Feasible Leaderboard (1/4 models pass Probes >= 70%, Active Control >= 70%, Pre-Clip Viol <= 5%)

| # | Method | Track | Regime | Train (8) | Holdout (4) | All | Δ vs `past_only_eq` | Total Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2288 | 0.2666 | 0.2414 | +0.0996 | 100% (119/119) | 100% (86/86) | 0.00% | **Gate-Feasible** | 1.02s |

#### 2.4.B Full Leaderboard (All 4 Methods incl. Gate-Infeasible & `R3_online` TTA)

| # | Method | Track | Regime | Train (8) | Holdout (4) | All | Δ vs `past_only_eq` | Routine / Override-Shock | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2288 | 0.2666 | 0.2414 | +0.0996 | 0.1793 / 0.3366 | 100% (119/119) | 100% (86/86) | 0.00% | **Gate-Feasible** | 1.02s |
| 2 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1376 | 0.1504 | 0.1419 | +0.0000 | 0.1044 / 0.1687 | 62% (74/119) | 48% (41/86) | 0.00% | `Infeasible` | 0.80s |
| 3 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0965 | 0.0981 | 0.0970 | -0.0448 | 0.0769 / 0.1126 | 62% (74/119) | 48% (41/86) | 50.00% (max 100.00%) | `Infeasible` | 0.69s |
| 4 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1419 | 0.0000 / 0.0000 | 32% (37/117) | 6% (5/85) | 0.00% | `Infeasible` | 0.53s |

#### 2.4.C Unseen Holdout Ranking (4 holdout tasks)

| Rank | Method | Track | Regime | Holdout | Δ vs `past_only_eq` (ho) | Δ vs `expert_eq` (ho) | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | Gate Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `expert_equal_history` | Built-in | `R2_static` | 0.2666 | +0.1162 | +0.0000 | 100% (119/119) | 100% (86/86) | 0.00% | **Gate-Feasible** |
| 2 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1504 | +0.0000 | -0.1162 | 62% (74/119) | 48% (41/86) | 0.00% | `Infeasible` |
| 3 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0981 | -0.0523 | -0.1685 | 62% (74/119) | 48% (41/86) | 50.00% (max 100.00%) | `Infeasible` |
| 4 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | -0.1504 | -0.2666 | 32% (37/117) | 6% (5/85) | 0.00% | `Infeasible` |

#### 2.4.D Best Method per Evaluation Track

| Evaluation Track | Best Gate-Feasible (All) | Best Overall (All) | Best on Holdout | Best Active Control Probes |
|---|---|---|---|---|
| Track I · Foundation (Zero-Shot/ICL) | — | — | — | — |
| Track II · R2 From-Scratch | — | — | — | — |
| Track III · R3 Online Causal | — | — | — | — |
| Built-in Reference | `expert_equal_history` (`0.2414`) | `expert_equal_history` (`0.2414`) | `expert_equal_history` (`0.2666`) | `expert_equal_history` (100% (86/86)) |

## 3. Paired Statistical Comparisons (Known-Future Lift & Expert Comparison)

### 3.1 `greenhouse.control.climate@1`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 10 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `Online_Control_Ridge` | Track III (R3 Online) | `Infeasible` | 10 | +0.1711 | +0.1664 | [+0.1316, +0.2143] | [+0.1319, +0.2103] | 0.0020 | 10/0/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | `Infeasible` | 10 | +0.1368 | +0.1334 | [+0.1025, +0.1649] | [+0.1061, +0.1674] | 0.0020 | 10/0/0 |
| `Control_Ridge` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.1020 | +0.1006 | [+0.0625, +0.1432] | [+0.0591, +0.1449] | 0.0039 | 9/1/0 |
| `expert_equal_history` | Built-in | **Gate-Feasible** | 10 | +0.0844 | +0.0829 | [+0.0506, +0.1186] | [+0.0481, +0.1207] | 0.0020 | 10/0/0 |
| `ExtraTrees_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0834 | +0.0859 | [+0.0489, +0.1090] | [+0.0544, +0.1124] | 0.0039 | 9/1/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `Infeasible` | 10 | +0.0571 | +0.0567 | [+0.0381, +0.0776] | [+0.0391, +0.0751] | 0.0020 | 10/0/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0428 | +0.0439 | [+0.0290, +0.0573] | [+0.0287, +0.0568] | 0.0020 | 10/0/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0343 | +0.0351 | [+0.0203, +0.0503] | [+0.0222, +0.0464] | 0.0020 | 10/0/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0146 | -0.0118 | [-0.0301, +0.0001] | [-0.0293, +0.0002] | 0.0645 | 3/7/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 10 | -0.0438 | -0.0465 | [-0.0533, -0.0348] | [-0.0534, -0.0343] | 0.0020 | 0/10/0 |
| `naive` | Built-in | `Infeasible` | 10 | -0.1515 | -0.1527 | [-0.1691, -0.1357] | [-0.1688, -0.1341] | 0.0020 | 0/10/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 10 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `Online_Control_Ridge` | Track III (R3 Online) | `Infeasible` | 10 | +0.0867 | +0.0881 | [+0.0613, +0.1118] | [+0.0621, +0.1113] | 0.0020 | 10/0/0 |
| `Online_ExtraTrees_Refit` | Track III (R3 Online) | `Infeasible` | 10 | +0.0523 | +0.0471 | [+0.0257, +0.0823] | [+0.0242, +0.0805] | 0.0039 | 9/1/0 |
| `Control_Ridge` | Track II (R2 Scratch) | `Infeasible` | 10 | +0.0176 | +0.0171 | [-0.0029, +0.0355] | [-0.0036, +0.0388] | 0.1602 | 7/3/0 |
| `ExtraTrees_Control` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0010 | -0.0032 | [-0.0339, +0.0295] | [-0.0301, +0.0280] | 0.8457 | 4/6/0 |
| `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `Infeasible` | 10 | -0.0273 | -0.0270 | [-0.0706, +0.0126] | [-0.0680, +0.0133] | 0.2754 | 4/6/0 |
| `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0416 | -0.0395 | [-0.0798, -0.0043] | [-0.0820, -0.0012] | 0.0273 | 1/9/0 |
| `Anomaly-Ridge` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0501 | -0.0515 | [-0.0894, -0.0156] | [-0.0885, -0.0117] | 0.0371 | 2/8/0 |
| `past_only_expert_equal_history` | Built-in | `Infeasible` | 10 | -0.0844 | -0.0829 | [-0.1186, -0.0506] | [-0.1207, -0.0481] | 0.0020 | 0/10/0 |
| `DLinear_Proxy` | Track II (R2 Scratch) | `Infeasible` | 10 | -0.0990 | -0.0963 | [-0.1361, -0.0568] | [-0.1395, -0.0585] | 0.0020 | 0/10/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 10 | -0.1283 | -0.1252 | [-0.1578, -0.0907] | [-0.1662, -0.0903] | 0.0020 | 0/10/0 |
| `naive` | Built-in | `Infeasible` | 10 | -0.2359 | -0.2336 | [-0.2755, -0.1982] | [-0.2764, -0.1954] | 0.0020 | 0/10/0 |

### 3.2 `microcosm.control.world_model@2`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 6 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `ExtraTrees_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.1829 | +0.1874 | [+0.0658, +0.3108] | [+0.0878, +0.2779] | 0.0312 | 6/0/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1717 | +0.1474 | [+0.0890, +0.3397] | [+0.0767, +0.2667] | 0.0312 | 6/0/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1520 | +0.1359 | [+0.0977, +0.2738] | [+0.0838, +0.2201] | 0.0312 | 6/0/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1407 | +0.1353 | [+0.0827, +0.2334] | [+0.0868, +0.1946] | 0.0312 | 6/0/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1404 | +0.1387 | [+0.0441, +0.2487] | [+0.0670, +0.2139] | 0.0312 | 6/0/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1359 | +0.1359 | [+0.0830, +0.1888] | [+0.0958, +0.1761] | 0.0312 | 6/0/0 |
| `EDM_SMap` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1331 | +0.1164 | [+0.0841, +0.2501] | [+0.0690, +0.1972] | 0.0312 | 6/0/0 |
| `Huber_a10` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1287 | +0.1311 | [+0.0700, +0.1870] | [+0.0860, +0.1715] | 0.0312 | 6/0/0 |
| `expert_equal_history` | Built-in | **Gate-Feasible** | 6 | +0.1162 | +0.1149 | [+0.0766, +0.1526] | [+0.0829, +0.1495] | 0.0312 | 6/0/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.1078 | +0.0866 | [+0.0720, +0.2362] | [+0.0409, +0.1747] | 0.0312 | 6/0/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1077 | +0.1054 | [+0.0359, +0.1691] | [+0.0511, +0.1643] | 0.0312 | 6/0/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1063 | +0.1018 | [+0.0323, +0.2131] | [+0.0437, +0.1689] | 0.0312 | 6/0/0 |
| `SVR_RBF` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.1055 | +0.1069 | [+0.0634, +0.1505] | [+0.0710, +0.1401] | 0.0312 | 6/0/0 |
| `Univar_AR1` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0420 | -0.0419 | [-0.0833, -0.0060] | [-0.0764, -0.0075] | 0.0312 | 0/6/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 6 | -0.0424 | -0.0452 | [-0.1144, +0.0164] | [-0.0915, +0.0066] | 0.0938 | 1/5/0 |
| `naive` | Built-in | `Infeasible` | 6 | -0.1314 | -0.1447 | [-0.2067, -0.0369] | [-0.1918, -0.0710] | 0.0312 | 0/6/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 6 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `ExtraTrees_Online` | Track III (R3 Online) | `Infeasible` | 6 | +0.0667 | +0.0616 | [-0.0114, +0.1581] | [-0.0001, +0.1335] | 0.0625 | 5/1/0 |
| `Pooled_ET_Residual` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0555 | +0.0395 | [+0.0089, +0.1871] | [-0.0163, +0.1273] | 0.0312 | 6/0/0 |
| `Pooled_Ridge` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0357 | +0.0268 | [-0.0123, +0.1212] | [-0.0114, +0.0829] | 0.0625 | 5/1/0 |
| `MDR_SMap_EN` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0245 | +0.0176 | [-0.0053, +0.0808] | [-0.0074, +0.0564] | 0.0625 | 5/1/0 |
| `Pooled_ET_Direct` | Track II (R2 Scratch) | `Infeasible` | 6 | +0.0242 | +0.0295 | [-0.0331, +0.0961] | [-0.0229, +0.0714] | 0.3125 | 4/2/0 |
| `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0197 | +0.0215 | [-0.0143, +0.0367] | [-0.0012, +0.0407] | 0.0938 | 5/1/0 |
| `EDM_SMap` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0169 | +0.0071 | [-0.0352, +0.0975] | [-0.0292, +0.0629] | 0.3125 | 5/1/0 |
| `Huber_a10` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | +0.0125 | +0.0132 | [-0.0072, +0.0344] | [-0.0045, +0.0296] | 0.2188 | 4/2/0 |
| `gLV_Abundance_Pulse` | Track II (R2 Scratch) | **Gate-Feasible** | 6 | -0.0084 | -0.0152 | [-0.0606, +0.0836] | [-0.0615, +0.0448] | 0.5625 | 2/4/0 |
| `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0085 | -0.0100 | [-0.0414, +0.0365] | [-0.0397, +0.0227] | 0.5625 | 2/4/0 |
| `GPR_Matern_White` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0099 | -0.0105 | [-0.0990, +0.0604] | [-0.0668, +0.0470] | 0.8438 | 2/4/0 |
| `SVR_RBF` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.0107 | -0.0138 | [-0.0638, +0.0317] | [-0.0501, +0.0288] | 0.6875 | 3/3/0 |
| `past_only_expert_equal_history` | Built-in | `Infeasible` | 6 | -0.1162 | -0.1149 | [-0.1526, -0.0766] | [-0.1495, -0.0829] | 0.0312 | 0/6/0 |
| `Univar_AR1` | Track II (R2 Scratch) | `Infeasible` | 6 | -0.1582 | -0.1596 | [-0.1980, -0.0892] | [-0.1986, -0.1178] | 0.0312 | 0/6/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 6 | -0.1586 | -0.1501 | [-0.2413, -0.1216] | [-0.2058, -0.1115] | 0.0312 | 0/6/0 |
| `naive` | Built-in | `Infeasible` | 6 | -0.2476 | -0.2343 | [-0.3336, -0.1895] | [-0.3011, -0.1941] | 0.0312 | 0/6/0 |

### 3.3 `ecology.control.cross_domain@2`

#### Paired vs `past_only_expert_equal_history` (Known-Future Conditioning Lift) (all 12 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `expert_equal_history` | Built-in | **Gate-Feasible** | 12 | +0.0996 | +0.0992 | [+0.0768, +0.1209] | [+0.0799, +0.1192] | 0.0005 | 12/0/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 12 | -0.0448 | -0.0473 | [-0.0578, -0.0232] | [-0.0651, -0.0245] | 0.0015 | 1/11/0 |
| `naive` | Built-in | `Infeasible` | 12 | -0.1419 | -0.1491 | [-0.1637, -0.1218] | [-0.1680, -0.1157] | 0.0005 | 0/12/0 |

#### Paired vs `expert_equal_history` (Control-Aware Expert Reference) (all 12 tasks)

| Method | Track | Gate Status | n | Mean Δ | HL Δ | Wilcoxon 95% CI | Paired-t 95% CI | Exact Wilcoxon p | W/L/T |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `past_only_expert_equal_history` | Built-in | `Infeasible` | 12 | -0.0996 | -0.0992 | [-0.1209, -0.0768] | [-0.1192, -0.0799] | 0.0005 | 0/12/0 |
| `recipe_seed_eq` | Built-in | `Infeasible` | 12 | -0.1444 | -0.1394 | [-0.1682, -0.1218] | [-0.1680, -0.1208] | 0.0005 | 0/12/0 |
| `naive` | Built-in | `Infeasible` | 12 | -0.2414 | -0.2362 | [-0.2650, -0.2199] | [-0.2650, -0.2178] | 0.0005 | 0/12/0 |

## 4. Per-Dataset Detailed Leaderboards (Control World Model Datasets)

### 4.1 `agc_cucumber_2018_v2` (4 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1h/6h/24h) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2754 | 0.3580 | 0.2920 | +0.1524 | 0.2506 / 0.2906 | 64% (16/25) | 80% (16/20) | 0.05% | `Infeasible` | 0.3423 / 0.2857 / 0.2479 | 29.0s |
| 2 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2472 | 0.2484 | 0.2474 | +0.1078 | 0.2041 / 0.2435 | 56% (14/25) | 70% (14/20) | 0.10% | `Infeasible` | 0.3048 / 0.2364 / 0.2010 | 0.43s |
| 3 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2378 | 0.2785 | 0.2460 | +0.1064 | 0.2180 / 0.2270 | 40% (10/25) | 50% (10/20) | 0.00% | `Infeasible` | 0.2907 / 0.2345 / 0.2127 | 260.5s |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2090 | 0.2538 | 0.2180 | +0.0784 | 0.1879 / 0.2159 | 100% (25/25) | 100% (20/20) | 0.00% | **Gate-Feasible** | 0.2696 / 0.2081 / 0.1763 | 0.45s |
| 5 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2096 | 0.2412 | 0.2159 | +0.0763 | 0.2041 / 0.1919 | 44% (11/25) | 55% (11/20) | 0.00% | `Infeasible` | 0.2640 / 0.2022 / 0.1815 | 20.1s |
| 6 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.1767 | 0.1827 | 0.1779 | +0.0384 | 0.1543 / 0.1613 | 40% (10/25) | 25% (5/20) | 0.00% | `Infeasible` | 0.2590 / 0.1407 / 0.1341 | 0.40s |
| 7 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1688 | 0.1827 | 0.1716 | +0.0320 | 0.1494 / 0.1559 | 40% (10/25) | 25% (5/20) | 0.00% | `Infeasible` | 0.2489 / 0.1386 / 0.1273 | 0.15s |
| 8 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1660 | 0.1669 | 0.1662 | +0.0266 | 0.1449 / 0.1557 | 40% (10/25) | 25% (5/20) | 0.02% | `Infeasible` | 0.2452 / 0.1351 / 0.1182 | 0.28s |
| 9 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1383 | 0.1446 | 0.1396 | +0.0000 | 0.1110 / 0.1361 | 40% (10/25) | 25% (5/20) | 0.00% | `Infeasible` | 0.2162 / 0.1093 / 0.0932 | 0.33s |
| 10 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1241 | 0.1396 | 0.1272 | -0.0124 | 0.0879 / 0.1373 | 40% (10/25) | 25% (5/20) | 0.00% | `Infeasible` | 0.2049 / 0.0907 / 0.0859 | 0.41s |
| 11 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1063 | 0.0960 | 0.1043 | -0.0353 | 0.0856 / 0.1088 | 40% (10/25) | 25% (5/20) | 0.00% | `Infeasible` | 0.1437 / 0.0843 / 0.0847 | 0.32s |
| 12 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1396 | 0.0000 / 0.0000 | 40% (10/25) | 25% (5/20) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 0.27s |

#### Per-Episode Scores (`*` = holdout)

| Method | AiCU | DeepGreens | Croperators | iGrow | Sonoma* |
|---|---:|---:|---:|---:|---:|
| `Online_Control_Ridge` | 0.2495 | 0.3369 | 0.2905 | 0.2249 | 0.3580 |
| `Control_Ridge` | 0.2465 | 0.2491 | 0.2812 | 0.2119 | 0.2484 |
| `Online_ExtraTrees_Refit` | 0.2349 | 0.2721 | 0.2515 | 0.1928 | 0.2785 |
| `expert_equal_history` | 0.2092 | 0.2301 | 0.2541 | 0.1427 | 0.2538 |
| `ExtraTrees_Control` | 0.2367 | 0.1665 | 0.2498 | 0.1854 | 0.2412 |
| `Online_EW4d_AdaptiveAR` | 0.1616 | 0.2325 | 0.1605 | 0.1523 | 0.1827 |
| `EWMA_Diurnal_StaticAR` | 0.1539 | 0.2228 | 0.1572 | 0.1414 | 0.1827 |
| `Anomaly-Ridge` | 0.1578 | 0.1930 | 0.1647 | 0.1486 | 0.1669 |
| `past_only_expert_equal_history` | 0.1366 | 0.1732 | 0.1453 | 0.0983 | 0.1446 |
| `DLinear_Proxy` | 0.0962 | 0.1733 | 0.1184 | 0.1084 | 0.1396 |
| `recipe_seed_eq` | 0.1018 | 0.1229 | 0.1248 | 0.0758 | 0.0960 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.2 `agc_tomato_2019_v2` (4 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Override | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1h/6h/24h) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3589 | 0.3309 | 0.3533 | +0.1899 | 0.3341 / 0.3667 | 71% (17/24) | 79% (15/19) | 0.05% | **Gate-Feasible** | 0.4448 / 0.3303 / 0.2847 | 39.8s |
| 2 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3375 | 0.3027 | 0.3305 | +0.1671 | 0.3111 / 0.3329 | 79% (19/24) | 74% (14/19) | 0.00% | **Gate-Feasible** | 0.4138 / 0.3105 / 0.2673 | 308.5s |
| 3 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2538 | 0.2826 | 0.2596 | +0.0962 | 0.2398 / 0.2621 | 79% (19/24) | 89% (17/19) | 0.09% | **Gate-Feasible** | 0.3911 / 0.2088 / 0.1788 | 0.52s |
| 4 | `expert_equal_history` | Built-in | `R2_static` | 0.2552 | 0.2485 | 0.2538 | +0.0904 | 0.2360 / 0.2345 | 100% (24/24) | 100% (19/19) | 0.00% | **Gate-Feasible** | 0.3576 / 0.2052 / 0.1987 | 0.52s |
| 5 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2583 | 0.2358 | 0.2538 | +0.0904 | 0.2365 / 0.2243 | 88% (21/24) | 84% (16/19) | 0.02% | **Gate-Feasible** | 0.3736 / 0.1949 / 0.1929 | 14.9s |
| 6 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2482 | 0.2036 | 0.2392 | +0.0758 | 0.2290 / 0.1938 | 38% (9/24) | 21% (4/19) | 0.00% | `Infeasible` | 0.3699 / 0.1811 / 0.1668 | 0.50s |
| 7 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.2259 | 0.1814 | 0.2170 | +0.0536 | 0.2092 / 0.1778 | 38% (9/24) | 21% (4/19) | 0.04% | `Infeasible` | 0.3658 / 0.1564 / 0.1287 | 0.18s |
| 8 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2060 | 0.2030 | 0.2054 | +0.0420 | 0.1974 / 0.1653 | 38% (9/24) | 21% (4/19) | 0.07% | `Infeasible` | 0.3545 / 0.1316 / 0.1301 | 0.34s |
| 9 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1665 | 0.1512 | 0.1634 | +0.0000 | 0.1603 / 0.1030 | 38% (9/24) | 21% (4/19) | 0.02% | `Infeasible` | 0.2999 / 0.0900 / 0.1003 | 0.43s |
| 10 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1447 | 0.1545 | 0.1466 | -0.0168 | 0.1419 / 0.1095 | 38% (9/24) | 21% (4/19) | 0.04% | `Infeasible` | 0.3047 / 0.0546 / 0.0806 | 0.39s |
| 11 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1124 | 0.1055 | 0.1110 | -0.0524 | 0.1103 / 0.0911 | 38% (9/24) | 21% (4/19) | 0.00% | `Infeasible` | 0.2058 / 0.0547 / 0.0726 | 0.42s |
| 12 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1634 | 0.0000 / 0.0000 | 36% (8/22) | 22% (4/18) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 0.37s |

#### Per-Episode Scores (`*` = holdout)

| Method | AICU | Digilog | IUACAAS | TheAutomators | Automatoes* |
|---|---:|---:|---:|---:|---:|
| `Online_Control_Ridge` | 0.2755 | 0.3739 | 0.3302 | 0.4558 | 0.3309 |
| `Online_ExtraTrees_Refit` | 0.2872 | 0.3471 | 0.3230 | 0.3927 | 0.3027 |
| `Control_Ridge` | 0.2195 | 0.2140 | 0.1861 | 0.3957 | 0.2826 |
| `expert_equal_history` | 0.2188 | 0.2510 | 0.1890 | 0.3619 | 0.2485 |
| `ExtraTrees_Control` | 0.2313 | 0.2170 | 0.2606 | 0.3243 | 0.2358 |
| `Online_EW4d_AdaptiveAR` | 0.2344 | 0.2446 | 0.2635 | 0.2502 | 0.2036 |
| `EWMA_Diurnal_StaticAR` | 0.2003 | 0.2312 | 0.2498 | 0.2221 | 0.1814 |
| `Anomaly-Ridge` | 0.1660 | 0.1948 | 0.2440 | 0.2193 | 0.2030 |
| `past_only_expert_equal_history` | 0.1543 | 0.1542 | 0.1883 | 0.1691 | 0.1512 |
| `DLinear_Proxy` | 0.1493 | 0.0989 | 0.1713 | 0.1593 | 0.1545 |
| `recipe_seed_eq` | 0.1042 | 0.1002 | 0.1302 | 0.1151 | 0.1055 |
| `naive` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 4.3 `microcosm_algae_b1_2026_v2_disjoint` (2 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1d/2d/3d) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2480 | 0.3594 | 0.2851 | +0.1165 | 0.1752 / 0.5014 | 75% (36/48) | 64% (21/33) | 0.00% | `Infeasible` | 0.2582 / 0.3140 / 0.2832 | 1.36s |
| 2 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.2521 | 0.3425 | 0.2822 | +0.1136 | 0.1814 / 0.4754 | 48% (23/48) | 24% (8/33) | 0.00% | `Infeasible` | 0.2640 / 0.3049 / 0.2777 | 2.65s |
| 3 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2459 | 0.3512 | 0.2810 | +0.1124 | 0.1699 / 0.5053 | 83% (40/48) | 76% (25/33) | 0.00% | **Gate-Feasible** | 0.2542 / 0.3010 / 0.2877 | 7.48s |
| 4 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.2409 | 0.3596 | 0.2805 | +0.1119 | 0.1773 / 0.4913 | 54% (26/48) | 33% (11/33) | 0.00% | `Infeasible` | 0.2518 / 0.3190 / 0.2707 | 32.1s |
| 5 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2533 | 0.3213 | 0.2759 | +0.1074 | 0.1755 / 0.4741 | 98% (47/48) | 97% (32/33) | 0.00% | **Gate-Feasible** | 0.2429 / 0.3122 / 0.2727 | 0.61s |
| 6 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2409 | 0.3407 | 0.2742 | +0.1056 | 0.1613 / 0.5076 | 88% (42/48) | 82% (27/33) | 0.00% | **Gate-Feasible** | 0.2449 / 0.2958 / 0.2819 | 2.49s |
| 7 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2354 | 0.3432 | 0.2713 | +0.1027 | 0.1478 / 0.5200 | 60% (29/48) | 42% (14/33) | 0.00% | `Infeasible` | 0.2320 / 0.3033 / 0.2786 | 0.74s |
| 8 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2344 | 0.3383 | 0.2691 | +0.1005 | 0.1569 / 0.4953 | 92% (44/48) | 88% (29/33) | 0.00% | **Gate-Feasible** | 0.2418 / 0.2877 / 0.2777 | 0.81s |
| 9 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2396 | 0.3072 | 0.2622 | +0.0936 | 0.1392 / 0.5192 | 73% (35/48) | 61% (20/33) | 0.00% | `Infeasible` | 0.2322 / 0.2956 / 0.2587 | 3.92s |
| 10 | `expert_equal_history` | Built-in | `R2_static` | 0.2264 | 0.3336 | 0.2621 | +0.0936 | 0.1537 / 0.4767 | 100% (48/48) | 100% (33/33) | 0.00% | **Gate-Feasible** | 0.2171 / 0.2918 / 0.2776 | 0.23s |
| 11 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2231 | 0.3202 | 0.2555 | +0.0869 | 0.1548 / 0.4601 | 56% (27/48) | 36% (12/33) | 0.00% | `Infeasible` | 0.2431 / 0.3023 / 0.2211 | 2.71s |
| 12 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2248 | 0.3067 | 0.2521 | +0.0835 | 0.1286 / 0.5016 | 77% (37/48) | 67% (22/33) | 0.00% | `Infeasible` | 0.2283 / 0.2810 / 0.2471 | 1.47s |
| 13 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2002 | 0.2953 | 0.2319 | +0.0633 | 0.1028 / 0.4887 | 40% (19/48) | 12% (4/33) | 0.00% | `Infeasible` | 0.2263 / 0.2568 / 0.2126 | 1.74s |
| 14 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1495 | 0.2067 | 0.1686 | +0.0000 | 0.0994 / 0.2766 | 69% (33/48) | 55% (18/33) | 0.00% | `Infeasible` | 0.1021 / 0.2033 / 0.2003 | 0.18s |
| 15 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.1015 | 0.1356 | 0.1129 | -0.0557 | 0.0538 / 0.2162 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | 0.0880 / 0.1273 / 0.1234 | 0.09s |
| 16 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0945 | 0.0923 | 0.0938 | -0.0748 | 0.0555 / 0.1617 | 69% (33/48) | 55% (18/33) | 100.00% | `Infeasible` | 0.0559 / 0.1063 / 0.1191 | 0.11s |
| 17 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1686 | 0.0000 / 0.0000 | 31% (15/48) | 0% (0/33) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 0.07s |

#### Per-Episode Scores (`*` = holdout)

| Method | B1_POOLED | B1_OOD_A | B1_OOD_B* |
|---|---:|---:|---:|
| `MAR1_Gompertz_Pulse` | 0.2276 | 0.2683 | 0.3594 |
| `Pooled_ET_Residual` | 0.2607 | 0.2434 | 0.3425 |
| `MDR_SMap_EN` | 0.2546 | 0.2371 | 0.3512 |
| `ExtraTrees_Online` | 0.2617 | 0.2202 | 0.3596 |
| `Pooled_Ridge` | 0.2545 | 0.2520 | 0.3213 |
| `EDM_SMap` | 0.2434 | 0.2385 | 0.3407 |
| `SVR_RBF` | 0.2530 | 0.2178 | 0.3432 |
| `Huber_a10` | 0.2445 | 0.2243 | 0.3383 |
| `GPR_Matern_White` | 0.2477 | 0.2315 | 0.3072 |
| `expert_equal_history` | 0.2213 | 0.2316 | 0.3336 |
| `Pooled_ET_Direct` | 0.2477 | 0.1985 | 0.3202 |
| `gLV_Abundance_Pulse` | 0.2178 | 0.2318 | 0.3067 |
| `PySINDy_Discrete_Pulse` | 0.2102 | 0.1902 | 0.2953 |
| `past_only_expert_equal_history` | 0.1447 | 0.1544 | 0.2067 |
| `Univar_AR1` | 0.1320 | 0.0711 | 0.1356 |
| `recipe_seed_eq` | 0.0791 | 0.1099 | 0.0923 |
| `naive` | 0.0000 | 0.0000 | 0.0000 |

### 4.4 `microcosm_algae_b2_2026_v2_disjoint` (2 train + 1 holdout)

| # | Method | Track | Regime | Train | Holdout | All | Δ vs `past_only_eq` | Routine / Dilution | Probes | Active Ctrl | Pre-Clip Viol | Gate Status | Horizons (1d/2d/3d) | Wall |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| 1 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` *(TTA)* | 0.3760 | 0.2921 | 0.3480 | +0.2538 | 0.2837 / 0.4963 | 60% (25/42) | 43% (13/30) | 0.00% | `Infeasible` | 0.3009 / 0.3522 / 0.3909 | 20.8s |
| 2 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.3627 | 0.2466 | 0.3240 | +0.2298 | 0.2599 / 0.4582 | 52% (22/42) | 33% (10/30) | 0.00% | `Infeasible` | 0.2585 / 0.3401 / 0.3734 | 3.18s |
| 3 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.3096 | 0.2529 | 0.2907 | +0.1966 | 0.2230 / 0.4543 | 90% (38/42) | 87% (26/30) | 0.00% | **Gate-Feasible** | 0.2530 / 0.3104 / 0.3087 | 0.65s |
| 4 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.3008 | 0.2630 | 0.2882 | +0.1940 | 0.2156 / 0.4480 | 60% (25/42) | 43% (13/30) | 0.00% | `Infeasible` | 0.2715 / 0.2863 / 0.3067 | 3.31s |
| 5 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2822 | 0.2252 | 0.2632 | +0.1690 | 0.1866 / 0.4403 | 86% (36/42) | 80% (24/30) | 0.00% | **Gate-Feasible** | 0.2329 / 0.2794 / 0.2773 | 10.4s |
| 6 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2845 | 0.1953 | 0.2547 | +0.1606 | 0.1717 / 0.4503 | 88% (37/42) | 83% (25/30) | 0.00% | **Gate-Feasible** | 0.2038 / 0.2709 / 0.2895 | 6.07s |
| 7 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2507 | 0.2521 | 0.2512 | +0.1570 | 0.1808 / 0.4361 | 90% (38/42) | 87% (26/30) | 0.00% | **Gate-Feasible** | 0.2324 / 0.2500 / 0.2711 | 1.80s |
| 8 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2662 | 0.2162 | 0.2495 | +0.1554 | 0.1646 / 0.4254 | 95% (40/42) | 93% (28/30) | 0.00% | **Gate-Feasible** | 0.2166 / 0.2654 / 0.2667 | 1.74s |
| 9 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2586 | 0.2214 | 0.2462 | +0.1520 | 0.1584 / 0.4276 | 69% (29/42) | 57% (17/30) | 0.00% | `Infeasible` | 0.2480 / 0.2517 / 0.2389 | 11.0s |
| 10 | `expert_equal_history` | Built-in | `R2_static` | 0.2343 | 0.2305 | 0.2330 | +0.1388 | 0.1469 / 0.4329 | 100% (42/42) | 100% (30/30) | 0.00% | **Gate-Feasible** | 0.1935 / 0.2376 / 0.2679 | 0.22s |
| 11 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2458 | 0.1873 | 0.2263 | +0.1321 | 0.1219 / 0.4129 | 86% (36/42) | 80% (24/30) | 0.00% | **Gate-Feasible** | 0.1865 / 0.2452 / 0.2472 | 1.84s |
| 12 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2540 | 0.1314 | 0.2131 | +0.1190 | 0.1245 / 0.4308 | 81% (34/42) | 73% (22/30) | 0.00% | **Gate-Feasible** | 0.1376 / 0.2291 / 0.2727 | 13.3s |
| 13 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2113 | 0.1849 | 0.2025 | +0.1083 | 0.1265 / 0.3880 | 62% (26/42) | 47% (14/30) | 0.00% | `Infeasible` | 0.1383 / 0.2221 / 0.2471 | 1.03s |
| 14 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.0917 | 0.0992 | 0.0942 | +0.0000 | 0.0561 / 0.1727 | 71% (30/42) | 60% (18/30) | 0.00% | `Infeasible` | 0.0696 / 0.0826 / 0.1304 | 0.17s |
| 15 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0769 | 0.0985 | 0.0841 | -0.0101 | 0.0671 / 0.1040 | 71% (30/42) | 60% (18/30) | 100.00% | `Infeasible` | 0.0658 / 0.0827 / 0.1038 | 0.12s |
| 16 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0599 | 0.0779 | 0.0659 | -0.0283 | 0.0643 / 0.0742 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | 0.0589 / 0.0664 / 0.0723 | 0.10s |
| 17 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.0942 | 0.0000 / 0.0000 | 29% (12/42) | 0% (0/30) | 0.00% | `Infeasible` | 0.0000 / 0.0000 / 0.0000 | 0.07s |

#### Per-Episode Scores (`*` = holdout)

| Method | B2_POOLED | B2_OOD_A | B2_OOD_B* |
|---|---:|---:|---:|
| `ExtraTrees_Online` | 0.3477 | 0.4042 | 0.2921 |
| `Pooled_ET_Residual` | 0.3767 | 0.3487 | 0.2466 |
| `Pooled_Ridge` | 0.3108 | 0.3085 | 0.2529 |
| `Pooled_ET_Direct` | 0.2856 | 0.3159 | 0.2630 |
| `MDR_SMap_EN` | 0.2703 | 0.2941 | 0.2252 |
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

## 5. Skipped, Partial, or Failed Methods Audit

| Dataset | Method | Track | Regime | Hardware | Status | Min Cov | Reason / Error |
|---|---|---|---|---|---|---:|---|
| `agc_cucumber_2018_v2` | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' unavailable (ModuleNotFoundError: No module named 'catboost') |
| `agc_cucumber_2018_v2` | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'lightgbm' unavailable (ModuleNotFoundError: No module named 'lightgbm') |
| `agc_cucumber_2018_v2` | `Online_CatBoost` | Track III (R3 Online) | `R3_online` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' unavailable (ModuleNotFoundError: No module named 'catboost') |
| `agc_cucumber_2018_v2` | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'statsforecast' unavailable (ModuleNotFoundError: No module named 'statsforecast') |
| `agc_cucumber_2018_v2` | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'xgboost' unavailable (ModuleNotFoundError: No module named 'xgboost') |
| `agc_tomato_2019_v2` | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' unavailable (ModuleNotFoundError: No module named 'catboost') |
| `agc_tomato_2019_v2` | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'lightgbm' unavailable (ModuleNotFoundError: No module named 'lightgbm') |
| `agc_tomato_2019_v2` | `Online_CatBoost` | Track III (R3 Online) | `R3_online` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' unavailable (ModuleNotFoundError: No module named 'catboost') |
| `agc_tomato_2019_v2` | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'statsforecast' unavailable (ModuleNotFoundError: No module named 'statsforecast') |
| `agc_tomato_2019_v2` | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'xgboost' unavailable (ModuleNotFoundError: No module named 'xgboost') |
| `microcosm_algae_b1_2026_v2_disjoint` | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' is not installed in this environment. |
| `microcosm_algae_b1_2026_v2_disjoint` | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' is not installed in this environment. |
| `microcosm_algae_b1_2026_v2_disjoint` | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' is not installed in this environment. |
| `microcosm_algae_b1_2026_v2_disjoint` | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'lightgbm' is not installed in this environment. |
| `microcosm_algae_b1_2026_v2_disjoint` | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'xgboost' is not installed in this environment. |
| `microcosm_algae_b2_2026_v2_disjoint` | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' is not installed in this environment. |
| `microcosm_algae_b2_2026_v2_disjoint` | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' is not installed in this environment. |
| `microcosm_algae_b2_2026_v2_disjoint` | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'catboost' is not installed in this environment. |
| `microcosm_algae_b2_2026_v2_disjoint` | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'lightgbm' is not installed in this environment. |
| `microcosm_algae_b2_2026_v2_disjoint` | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | CPU (Apple M2 Max, 12 cores) | `skipped` | 0.000 | Optional package 'xgboost' is not installed in this environment. |
