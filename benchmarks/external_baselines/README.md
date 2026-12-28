# EcologyRSI-DSH (`ecogym`) — External Baselines Suite (v3 Control World Model & v2.1-Final Archive)

Zero-leakage, Colab-ready external baseline benchmark covering both built-in ecological forecasting domains strictly on `stage == "model_selection"` (hard-blocking sealed `validation` and `final_test`).

- **Control World Model `@2` Physically Well-Disjoint (`--protocol v2_disjoint`, schema `ecogym.external_baseline/3`, RECOMMENDED — 120/120 `valid_ok`, 2026-12-28)**:
  - Summary & JSON: [`results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](results_v2_control_disjoint/BENCHMARK_SUMMARY.md) · [`results_v2_control_disjoint/benchmark_summary.json`](results_v2_control_disjoint/benchmark_summary.json) · [`results_v2_control_disjoint/_run_manifest.json`](results_v2_control_disjoint/_run_manifest.json)
  - Charts: [`results_v2_control_disjoint/plots/benchmark-control-v2-overview.png`](results_v2_control_disjoint/plots/benchmark-control-v2-overview.png) · [`results_v2_control_disjoint/plots/benchmark-control-v2-greenhouse.png`](results_v2_control_disjoint/plots/benchmark-control-v2-greenhouse.png) · [`results_v2_control_disjoint/plots/benchmark-control-v2-microcosm.png`](results_v2_control_disjoint/plots/benchmark-control-v2-microcosm.png) · [`results_v2_control_disjoint/plots/benchmark-control-v2-cross-domain.png`](results_v2_control_disjoint/plots/benchmark-control-v2-cross-domain.png)
  - Colab Notebook: [`notebooks/ecogym_baselines_v2_colab.ipynb`](notebooks/ecogym_baselines_v2_colab.ipynb) (supports `--protocol v2_disjoint` and legacy `--protocol v2`)
  - Evaluates Greenhouse (`agc_cucumber_2018_v2`, `agc_tomato_2019_v2`, HEAD `423be42+`) & Microcosm `@2` (`microcosm_algae_b1_2026_v2_disjoint`, `microcosm_algae_b2_2026_v2_disjoint`, `physically_well_disjoint`, V35+ `ecogym.loaders/6`) with explicit `active_control_pass_rate`, **Gate-Feasible Leaderboard** (`probe_pass_rate >= 70%`, `active_control_pass_rate >= 70%`, `pre_clip_violation <= 5%`), and explicit `` `R3_online` *(TTA)* `` tagging.
- **Phase 1 Control World Model Legacy `@1` Archive (`--protocol v2`, schema `ecogym.external_baseline/3`, `legacy_leaked_ood` on Microcosm `@1`, immutable 2026-12-16 archive)**:
  - Summary & JSON: [`results_v2_control/BENCHMARK_SUMMARY.md`](results_v2_control/BENCHMARK_SUMMARY.md) · [`results_v2_control/benchmark_summary.json`](results_v2_control/benchmark_summary.json)
  - Note: Retained strictly as an immutable historical archive (`pre-423be42` on Greenhouse; `legacy_leaked_ood` on Microcosm `@1`: 100% OOD `calibration_uq` leakage + 320-well train/holdout sharing; never compare directly against `@2` self-evolution runs).
  - Charts: [`../../docs/images/benchmark-control-v2-overview.png`](../../docs/images/benchmark-control-v2-overview.png) · [`../../docs/images/benchmark-control-v2-greenhouse.png`](../../docs/images/benchmark-control-v2-greenhouse.png) · [`../../docs/images/benchmark-control-v2-microcosm.png`](../../docs/images/benchmark-control-v2-microcosm.png) · [`../../docs/images/benchmark-control-v2-cross-domain.png`](../../docs/images/benchmark-control-v2-cross-domain.png)
- **v2.1-Final Historical Archive (`--protocol v1`, schema `ecogym.external_baseline/2`, immutable)**:
  - Summary & JSON: [`results/BENCHMARK_SUMMARY.md`](results/BENCHMARK_SUMMARY.md) · [`results/benchmark_summary.json`](results/benchmark_summary.json) · [`results/_run_manifest.json`](results/_run_manifest.json)
  - Charts: [`../../docs/images/benchmark-dual-domain-overview.png`](../../docs/images/benchmark-dual-domain-overview.png) · [`../../docs/images/benchmark-greenhouse-fair.png`](../../docs/images/benchmark-greenhouse-fair.png) · [`../../docs/images/benchmark-microcosm-fair.png`](../../docs/images/benchmark-microcosm-fair.png)

---

## 1. Control World Model `@2` Physically Well-Disjoint (`--protocol v2_disjoint` / `ecogym.external_baseline/3`, 2026-12-28) Verified Results

Evaluates models as **action-conditioned ecological control world models** using strictly causal known-future control schedules & NWP forecasts (`stage_stream(bench, "model_selection")`), measuring four orthogonal axes plus **Gate-Feasibility** (`probe_pass_rate >= 70%`, `active_control_pass_rate >= 70%` with zero per-task active-control collapse, and `max pre_clip_violation <= 5%`):
1. **Bounded Symmetric RMSE Skill** (Train / Unseen Holdout / All) and **Known-Future Lift (`Δ vs past_only_expert_equal_history`)**
2. **Regime Strata Skill** (`routine` vs `override` on Greenhouse; `routine` vs 25× `dilution_shock` override on Microcosm)
3. **Counterfactual Intervention Probe Pass Rate & Active Control Pass Rate (`expected_sign != 0`)** (`bench.run_counterfactual_probe`: heating/vent/CO2/lighting & 25× dilution/temp/light/phosphorus directional causality)
4. **Pre-Clip Physical Violation Rate** (`bench.evaluate_diagnostics`: lower is better; `0.00%` = zero physical constraint violations)

- **Execution Hardware & Protocol**: Google Colab **NVIDIA L4** (`22.0 GB` VRAM, `sm_89`, 12 vCPU, native `bf16` + native `TiRex2` sLSTM kernels) for Greenhouse on `HEAD 423be42+` + Google Colab **Tesla T4** (`14.6 GB` VRAM, `sm_75`) for Microcosm `@2` (`--protocol v2_disjoint --mode standard --domain all --seeds 0 1 2 --smart-seeds`).
- **Completeness**: **`120 / 120 valid_ok`** (`coverage_min = 1.000`, **`0 errors`**, `0` stage violations, `0` regime mismatches) across all 4 `v2_disjoint` datasets (`agc_cucumber_2018_v2` 30/30, `agc_tomato_2019_v2` 30/30, `microcosm_algae_b1_2026_v2_disjoint` 30/30 + 1 expected HF-gated `TabPFN25_Pooled` skip, `microcosm_algae_b2_2026_v2_disjoint` 30/30 + 1 expected HF-gated `TabPFN25_Pooled` skip).
- **Live Cross-Batch Leakage Guard**: Shape-altering `verify_batch_independence` passed with **`max_diff = 0.0`** on `Chronos-2`, `Chronos-3`, `TiRex2`, `TimesFM25_Univar`, `TabICLv2_Control`, `TabICLv2_Pooled`, `TabICLv2_Online`, `TabPFNv2_Pooled`, and `Chronos2_ShortSeq_Control`, and caught live cross-batch ridge coupling in **`TimesFM25_XReg_Future`** (`max_diff = 235.33` on `agc_cucumber_2018_v2`, `171.07` on `agc_tomato_2019_v2`), automatically forcing `effective_batch_size = 1` for 100% zero cross-origin leakage.

### Track Champions & Gate-Feasible Leaders (`results_v2_control_disjoint/benchmark_summary.json`)

| Domain / Suite | Track | Best Gate-Feasible (All: Train / Holdout) | Best Overall incl. Infeasible & TTA | Best Active Control Probes |
|---|---|---|---|---|
| **Greenhouse**<br>`greenhouse.control.climate@1`<br>(8 train + 2 holdout:<br>`Sonoma`, `Automatoes`)<br>*HEAD `423be42+` · **5/30 Gate-Feasible*** | **Track I (Foundation)** | *None feasible* | **`Chronos3_Small_FutureCov`** (`0.4258`: `0.4179` / **`0.4575`**, `Δ +0.2741`, `p=0.0020`)<br>#2 `Chronos2_FutureCov` (`0.3744`: `0.3701` / `0.3915`)<br>#5 `TiRex2_Multivar` (`0.3144`: `0.3018` / `0.3648`)<br>#6 `TimesFM25_XReg_Future` (`0.3110`: `0.3173` / `0.2859`) | `TiRex2_Multivar` (`76%`, 28/37; total `64%`)<br>`TimesFM25_XReg_Future` (`73%`, 27/37; total `57%`)<br>`Chronos3_Small_FutureCov` (`68%`, 25/37; total `55%`) |
| | **Track II (`R2_static`)** | **`TabM_Control`** (`0.2557 ± 0.0007`: `0.2510` / `0.2745`, `76%/89%`)<br>`Control_Ridge` (`0.2556`: `0.2530` / `0.2660`, `70%/84%`)<br>`DLinear_RevIN_Exog` (`0.1110`: `0.1071` / `0.1265`, `91%/95%`) | `TabM_Control` (`0.2557 ± 0.0007`)<br>`Control_Ridge` (`0.2556`) | **`DLinear_RevIN_Exog` (`95%`, 35/37)**<br>`TabM_Control` (`89%`, 33/37)<br>`Control_Ridge` (`84%`, 31/37) |
| | **Track III (`R3_online` *TTA*)** | **`Online_CatBoost`** (`0.2872 ± 0.0003`: `0.2830` / `0.3040`, `74%/81%`) | `Online_Chronos2_Future_BiasCal` (`0.3744`: `0.3702` / `0.3913`)<br>`Online_Control_Ridge` (`0.3245`: `0.3195` / `0.3444`) | **`Online_Control_Ridge` (`84%`, 31/37)**<br>`Online_CatBoost` (`81%`, 30/37) |
| | **Built-in Reference** | **`expert_equal_history`** (`0.2379`: `0.2346` / `0.2510`, `100%/100%`) | `expert_equal_history` (`0.2379`)<br>`past_only_expert_equal_history` (`0.1518`: `0.1526` / `0.1483`) | **`expert_equal_history` (`100%`, 37/37)**<br>`past_only_eq` & all 12 passive/univariate models (`0%`: 11 at 0/37 + `naive` 0/36) |
| **Greenhouse Compact**<br>`greenhouse.control.compact@1`<br>(4 train + 2 holdout · **6/30 GF**) | **Best Gate-Feasible & Overall** | **`TiRex2_Multivar`** (`0.3286`: `0.3105` / `0.3648`, `74%/86%`)<br>`Online_CatBoost` (`0.2867`) · `TabM_Control` (`0.2491`) | `Chronos3_Small_FutureCov` (`0.4356`: `0.4247` / `0.4575`, `Infeasible`) | `expert_equal_history` (`100%`, 21/21)<br>`DLinear_RevIN_Exog` (`90%`) · `TiRex2_Multivar` (`86%`) |
| **Microcosm `@2`**<br>`microcosm.control.world_model@2`<br>(4 train + 2 holdout:<br>`B1_OOD_B`, `B2_OOD_B`)<br>*`physically_well_disjoint` · **11/30 GF*** | **Track I (Foundation)** | *None feasible* | **`TabPFNv2_Pooled`** (`0.3174 ± 0.0036`: `0.3141` / `0.3239`, `73%/62%`)<br>`TabICLv2_Pooled` (`0.2903 ± 0.0006`: `0.2831` / `0.3046`, `74%/63%`) | `TabICLv2_Pooled` (`63%`, 40/63)<br>`TabPFNv2_Pooled` (`62%`, 39/63) |
| | **Track II (`R2_static`)** | **`Pooled_Ridge`** (`0.2833`: `0.2814` / `0.2871`, `94%/92%`)<br>`TabM_Pooled` (`0.2818 ± 0.0009`: `0.2801` / `0.2853`, `91%/87%`)<br>`LightGBM_Pooled` (`0.2724`) · `MDR_SMap_EN` (`0.2721`)<br>`XGBoost_Pooled` (`0.2721`) · `NSM_UDE_Pulse` (`0.2644`)<br>`Huber_a10` (`0.2601`, **GF Holdout #1 `0.2952`**) | `Pooled_ET_Residual` (`0.3037 ± 0.0004`: `0.3082` / `0.2948`, `51%/30%`, `Infeasible`)<br>`RealMLP_Pooled` (`0.2880 ± 0.0039`: `0.2878` / `0.2882`, `76%/66%`, `Infeasible`) | **`Pooled_Ridge` (`92%`, 58/63)**<br>`TabM_Pooled` & `Huber_a10` (`87%`, 55/63)<br>`LightGBM_Pooled` (`86%`, 54/63)<br>`NSM_UDE_Pulse` & `EDM_SMap` (`83%`, 52/63) |
| | **Track III (`R3_online` *TTA*)** | *None feasible* | **`TabICLv2_Online`** (`0.3390 ± 0.0002`: `0.3294` / `0.3582`, `73%/62%`)<br>`ExtraTrees_Online` (`0.3135`: `0.3072` / `0.3261`, `56%/37%`)<br>`CatBoost_Online` (`0.3084`: `0.3038` / `0.3175`, `77%/67%`) | `CatBoost_Online` (`67%`, 42/63)<br>`TabICLv2_Online` (`62%`, 39/63) |
| | **Built-in Reference** | **`expert_equal_history`** (`0.2476`: `0.2304` / `0.2820`, `100%/100%`) | `expert_equal_history` (`0.2476`)<br>`past_only_expert_equal_history` (`0.1314`: `0.1206` / `0.1529`) | **`expert_equal_history` (`100%`, 63/63)**<br>`past_only_eq` (`57%`, 36/63) |
| **Cross-Domain `@2`**<br>`ecology.control.cross_domain@2`<br>(8 train + 4 holdout) | **Built-in Reference** | **`expert_equal_history`** (`0.2415`: `0.2289` / `0.2665`, `100%/100%`) | `expert_equal_history` (`0.2415`, 12/12 wins, `p=0.0005`)<br>`past_only_expert_equal_history` (`0.1421`: `0.1378` / `0.1506`) | **`expert_equal_history` (`100%`, 84/84)**<br>`past_only_eq` (`43%`, 36/84) |

### Key Scientific Findings (`v2_disjoint` 120/120 Full CPU+GPU)
- **Strict Active-Control Gate Exposes Massive Observational Deficit**: Only **5/30** Greenhouse models and **11/30** Microcosm `@2` models pass the combined causal+physical gate (`probe >= 70%`, `active_ctrl >= 70%`, `pre_clip_viol <= 5%`). On Greenhouse (HEAD `423be42+`), all 12 passive/univariate baselines score strictly **`0%`** on active-control probes (`11` at `0/37` + `naive` at `0/36`), and every top TSFM (`Chronos3_Small_FutureCov`, `Chronos2_FutureCov`, `TiRex2_Multivar`, `TimesFM25_XReg_Future`) fails the full 10-task probe gate (`55%–64%`).
- **Quantified `@1 -> @2` Leakage Elimination on Microcosm**: Moving from legacy `@1` (`legacy_leaked_ood`) to `@2` (`physically_well_disjoint`) causes TabFM and non-parametric models to drop by **`-0.15` to `-0.18`** (`TabPFNv2_Pooled 0.4725 -> 0.3174`, `TabICLv2_Pooled 0.4443 -> 0.2903`, `RealMLP_Pooled 0.4404 -> 0.2880`, `Pooled_ET_Residual 0.4530 -> 0.3037`, `GPR_Matern_White 0.4125 -> 0.2373`), and **all top-7 overall Microcosm `@2` baselines fail active-control feasibility (`30%–67%`)**.
- **Pure-CPU Self-Evolution Dominates Gate-Feasible & Static Baselines on Microcosm `@2`**: Pure-CPU V34 Mode A (`8142e490`, Train `0.3275`, Holdout **`0.3355`**, `96.4%` probe / `95.0%` active ctrl, `0.00%` viol) beats **all 11/11 Gate-Feasible** CPU+GPU external baselines (by `+0.0403` to `+0.0885` on Holdout) AND **all 26/26 static (`R2_static`)** CPU+GPU baselines including Gate-Infeasible `TabPFNv2_Pooled` (`0.3239` ho) and `TabICLv2_Pooled` (`0.3046` ho).

### Quickstart (`--protocol v2_disjoint`, recommended)
```bash
# 0. Install Colab-safe GPU stack (incl. chronos-forecasting>=3.0, timesfm[torch,xreg], tirex-2, tabpfn, tabicl)
python benchmarks/external_baselines/env_setup.py --profile gpu --include-optional
python benchmarks/external_baselines/data_fetch.py --domain all --protocol v2_disjoint

# Gate 1: Fast v2_disjoint smoke check (isolated into smoke_results_v2_disjoint/)
python -m benchmarks.external_baselines.runner --protocol v2_disjoint --mode smoke --domain all --device auto

# Gate 2: Full @2 Physically Well-Disjoint Control World Model suite (resumable per-task checkpoints)
python -m benchmarks.external_baselines.runner --protocol v2_disjoint --mode standard --domain all --device auto \
  --seeds 0 1 2 --smart-seeds --results-dir benchmarks/external_baselines/results_v2_control_disjoint

# Aggregate v2_disjoint summary & regenerate benchmark-control-v2-*.png plots
python -m benchmarks.external_baselines.aggregate --protocol v2_disjoint \
  --results-dir benchmarks/external_baselines/results_v2_control_disjoint
python benchmarks/external_baselines/plot_benchmarks.py \
  --summary-json benchmarks/external_baselines/results_v2_control_disjoint/benchmark_summary.json \
  --out-dir benchmarks/external_baselines/results_v2_control_disjoint/plots
```

---

## 2. Historical Archive: Legacy `@1` Control World Model (`--protocol v2`, `2026-12-16`)

> Preserved intact in [`results_v2_control/`](results_v2_control/) (`pre-423be42` on Greenhouse; `legacy_leaked_ood` on Microcosm `@1`). Never compare `@1` Microcosm scores directly against `@2` self-evolution runs.

- **Execution Hardware & Protocol**: Google Colab **NVIDIA L4** (`22.0 GB` VRAM, `sm_89`, native `bf16` + native `TiRex2` sLSTM kernels) + Apple M2 Max / Colab Xeon Linux CPU (`--protocol v2 --mode full --domain all --seeds 0 1 2 --smart-seeds`).
- **Completeness**: **`118 / 118 valid_ok`** (`coverage_min = 1.000`, **`0 errors`**, `0` stage violations, `0` regime mismatches) across all 4 legacy v2 datasets (`agc_cucumber_2018_v2` 30/30, `agc_tomato_2019_v2` 30/30, `microcosm_algae_b1_2026_v2` 29/29 + 1 expected HF-gated `TabPFN25_Pooled` skip, `microcosm_algae_b2_2026_v2` 29/29).
- **Live Cross-Batch Leakage Guard**: Shape-altering `verify_batch_independence` passed with `max_diff = 0.0` on `Chronos-2`, `Chronos-3`, `TiRex2`, and `TimesFM25_Univar`, and caught live cross-batch ridge coupling in `TimesFM25_XReg_Future`, automatically forcing `batch_size = 1` for 100% zero cross-origin leakage.

### Track Champions (`results_v2_control/benchmark_summary.json`)

| Domain / Suite | Track | Best on All (Train / Holdout) | Δ vs `past_only_eq` | Best Counterfactual Probes |
|---|---|---|---|---|
| **Greenhouse**<br>`greenhouse.control.climate@1`<br>(8 train + 2 holdout:<br>`Sonoma`, `Automatoes`) | **Track I (Foundation)** | **`Chronos3_Small_FutureCov`** (`0.4239`: `0.4154` / **`0.4581`**)<br>#2 `Chronos2_FutureCov` (`0.3726`: `0.3678` / `0.3918`)<br>#5 `TiRex2_Multivar` (`0.3135`: `0.3007` / `0.3646`) | **`+0.2724`** (`p=0.0020`, 10/10)<br>`+0.2211` (`p=0.0020`)<br>`+0.1620` (`p=0.0020`) | `TimesFM25_XReg_Future` (`53%`, 26/49)<br>`TiRex2_Multivar` (`51%`, 25/49)<br>`Chronos3_Small_FutureCov` (`47%`, 23/49) |
| | **Track II (`R2_static`)** | `TabM_Control` (`0.2549 ± 0.0009`: `0.2498` / `0.2750`)<br>`Control_Ridge` (`0.2535`: `0.2505` / `0.2655`) | `+0.1034` (`p=0.0020`)<br>`+0.1020` (`p=0.0039`) | **`Control_Ridge` (`67%`, 33/49)**<br>`TabM_Control` (`65%`, 32/49) |
| | **Track III (`R3_online`)** | `Online_Chronos2_Future_BiasCal` (`0.3726`: `0.3678` / `0.3915`)<br>CPU: `Online_Control_Ridge` (`0.3226`: `0.3172` / `0.3444`) | `+0.2211` (`p=0.0020`)<br>`+0.1711` (`p=0.0020`) | **`Online_Control_Ridge` (`67%`, 33/49)**<br>`Online_CatBoost` (`53%`, 26/49) |
| | **Built-in Reference** | `expert_equal_history` (`0.2359`: `0.2321` / `0.2512`)<br>`past_only_expert_equal_history` (`0.1515`: `0.1524` / `0.1479`) | `+0.0844` (`p=0.0020`)<br>`+0.0000` (ref) | **`expert_equal_history` (`100%`, 49/49)**<br>`past_only_eq` (`39%`, 19/49) |
| **Greenhouse Compact**<br>`greenhouse.control.compact@1`<br>(4 train + 2 holdout) | **Best Overall** | `Chronos3_Small_FutureCov` (`0.4321`: `0.4192` / `0.4581`)<br>`Online_Chronos2_Future_BiasCal` (`0.3781`) · `TiRex2_Multivar` (`0.3271`) | `+0.2798` (`p=0.0312`) | `expert_equal_history` (`100%`, 29/29)<br>`Online_Control_Ridge` (`66%`, 19/29) |
| **Microcosm**<br>`microcosm.control.world_model@1`<br>(4 train + 2 holdout:<br>`B1_OOD_B`, `B2_OOD_B`) | **Track I (Foundation)** | **`TabPFNv2_Pooled`** (`0.4725 ± 0.0007`: **`0.4857`** / **`0.4459`**)<br>`TabICLv2_Pooled` (`0.4443 ± 0.0004`: `0.4454` / `0.4423`) | **`+0.2629`** (`p=0.0312`, 6/6)<br>`+0.2348` (`p=0.0312`, 6/6) | `TabICLv2_Pooled` (`63%`, 57/90)<br>`TabPFNv2_Pooled` (`58%`, 52/90) |
| | **Track II (`R2_static`)** | `Pooled_ET_Residual` (`0.4530 ± 0.0001`: `0.4620` / `0.4349`)<br>`RealMLP_Pooled` (`0.4404`) · `TabM_Pooled` (`0.4295`)<br>Mechanistic: `NSM_UDE_Pulse` (`0.3452`) · `MiRNN_Masked` (`0.3394`) | `+0.2434` (`p=0.0312`)<br>`+0.2309` / `+0.2200`<br>`+0.1357` / `+0.1298` | **`NSM_UDE_Pulse` (`98%`, 88/90)**<br>`gLV_Abundance_Pulse` (`91%`, 82/90)<br>`MAR1_Gompertz_Pulse` (`90%`, 81/90)<br>`MiRNN_Masked` (`89%`, 80/90) |
| | **Track III (`R3_online`)** | `ExtraTrees_Online` (`0.4461 ± 0.0002`: `0.4569` / `0.4247`)<br>`CatBoost_Online` (`0.4075 ± 0.0010`: `0.4129` / `0.3966`) | `+0.2366` (`p=0.0312`)<br>`+0.1980` (`p=0.0312`) | `CatBoost_Online` (`64%`, 58/90)<br>`ExtraTrees_Online` (`42%`, 38/90) |
| | **Built-in Reference** | `expert_equal_history` (`0.3443`: `0.3484` / `0.3361`)<br>`past_only_expert_equal_history` (`0.2095`: `0.2120` / `0.2046`) | `+0.1348` (`p=0.0312`)<br>`+0.0000` (ref) | **`expert_equal_history` (`100%`, 90/90)**<br>`past_only_eq` (`30%`, 27/90) |
| **Cross-Domain**<br>`ecology.control.cross_domain@1`<br>(8 train + 4 holdout) | **Built-in Reference** | `expert_equal_history` (`0.2898`: `0.2878` / `0.2936`)<br>`past_only_expert_equal_history` (`0.1809`: `0.1833` / `0.1762`) | `+0.1088` (12/12 wins)<br>`+0.0000` (ref) | **`expert_equal_history` (`100%`, 119/119)**<br>`past_only_eq` (`32%`, 38/119) |

### Key Scientific Finding: The Observational Accuracy vs. Counterfactual Causality Gap
- **Massive Known-Future Passive Skill Lift**: Conditioning on known-future control schedules & NWP forecasts yields dramatic RMSE skill gains over `past_only_expert_equal_history` across both domains — up to **`+0.2724`** (`Chronos3_Small_FutureCov`, 10/10 wins, `p=0.0020`) and **`+0.1620`** (`TiRex2_Multivar`, `+0.0891` over `TiRex2_Univar` on native L4 `sm_89`) on Greenhouse, and **`+0.2629`** (`TabPFNv2_Pooled`, 6/6 wins, `p=0.0312`, zero `HF_TOKEN`) on Microcosm.
- **Severe Causal Intervention Deficit in Purely Observational Models**: Despite dominating passive RMSE skill, zero-shot TSFMs, TabFMs, and GBDTs pass only **34%–67%** of counterfactual intervention probes (`Chronos3_Small_FutureCov` `47%`, `Chronos2_FutureCov` `41%`, `TiRex2_Multivar` `51%`, `TabPFNv2_Pooled` `58%`, `Pooled_ET_Residual` `34%`) because observational actuator-state confounding breaks directional interventions (e.g., `heating_to_temp` & `co2_to_temp_neutral`).
- **Physics-Informed & Mechanistic Dominance on Causal Probes**: Structured mechanistic/SciML models on Microcosm achieve near-perfect counterfactual intervention fidelity while maintaining zero physical violations (`0.00%` pre-clip viol): **`NSM_UDE_Pulse` `98% (88/90)`** (and beats `expert_equal_history` on RMSE skill `0.3452` vs `0.3443`), **`gLV_Abundance_Pulse` `91% (82/90)`**, **`MAR1_Gompertz_Pulse` `90% (81/90)`**, and **`MiRNN_Masked` `89% (80/90)`**, compared with **`expert_equal_history` `100%`** across all 119 cross-domain probes.

### Phase 1 v2 Quickstart (`--protocol v2`)
```bash
# 0. Install Colab-safe GPU stack (incl. chronos-forecasting>=3.0, timesfm[torch,xreg], tirex-2, tabpfn, tabicl)
python benchmarks/external_baselines/env_setup.py --profile gpu --include-optional
python benchmarks/external_baselines/data_fetch.py --domain all --protocol v2

# Gate 1: Fast v2 smoke check (isolated into smoke_results_v2/)
python -m benchmarks.external_baselines.runner --protocol v2 --mode smoke --domain all --device auto

# Gate 2: Full Phase 1 Control World Model suite (resumable per-task checkpoints)
python -m benchmarks.external_baselines.runner --protocol v2 --mode full --domain all --device auto \
  --seeds 0 1 2 --smart-seeds --results-dir benchmarks/external_baselines/results_v2_control

# Headless Colab L4 dispatch helper
python benchmarks/external_baselines/colab_dispatch.py run-v2 --mode full --domain all --seeds 0 1 2

# Aggregate v2/v3 summary & regenerate benchmark-control-v2-*.png charts
python -m benchmarks.external_baselines.aggregate --protocol v2 \
  --results-dir benchmarks/external_baselines/results_v2_control
python benchmarks/external_baselines/plot_benchmarks.py \
  --summary-json benchmarks/external_baselines/results_v2_control/benchmark_summary.json --out-dir docs/images
```

---

## 3. Historical Archive: Gate 3 (`v2.1-Final`, `--protocol v1`) Results Summary

> Preserved intact in [`results/`](results/) (schema `ecogym.external_baseline/2`) for backward comparison with past-only forecasting (`greenhouse.wide.climate@2` and `microcosm.community@1`).

- **Execution Hardware & Protocol**: Google Colab **Tesla T4 High-RAM** (`14.6 GB` VRAM `sm_75` + `8` vCPU Xeon), `--mode full --domain all --seeds 0 1 2 --smart-seeds` (deterministic/zero-shot models run 1 seed; stochastic/seeded models run 3 seeds `0, 1, 2` reporting exact paired `mean ± std`).
- **Completeness**: **`118 / 124 valid_ok`** (`coverage_min = 1.000`, **`0 errors`**, `0` stage violations, `0` regime mismatches) + **`6` expected skips**:
  - `TiRex2_Univar` & `TiRex2_Multivar` (`4` dataset JSONs): skipped cleanly by the `sm >= 8.0` guard on Tesla T4 (`sm_75`); run on Colab L4/A100 (`sm_89`/`sm_80`).
  - `TabPFN25_Pooled` (`2` dataset JSONs): HF-gated license; Apache-2.0 open-weights **`TabPFNv2_Pooled`** ran out-of-the-box with zero `HF_TOKEN` and ranked **#1 overall Holdout on Microcosm** (`0.4758 ± 0.0030`).
- **Live Cross-Batch Leakage Guard**: Shape-altering `verify_batch_independence` passed with `max_diff = 0.0` on all `Chronos-2`/`Chronos-3`/`Chronos-Bolt`/`TimesFM25_Univar` models and **caught live cross-batch ridge coupling in `TimesFM25_XReg` (`max_diff = 45.12` on 2018, `58.07` on 2019)**, automatically forcing `batch_size = 1` for 100% zero cross-origin leakage.

### Track Champions (`results/benchmark_summary.json`)

| Domain / Suite | Track | Best on Train Split | Best on Holdout Split |
|---|---|---|---|
| **Greenhouse**<br>`greenhouse.wide.climate@2`<br>(8 train + 2 holdout) | **Track I (Foundation)** | `Chronos3_Small_Covariates` (`0.2690`) | `Chronos3_Small_Covariates` (`0.2928`) |
| | **Track II (`R2_static`)** | `EWMA_Diurnal_StaticAR` (`0.1856`) | `EWMA_Diurnal_StaticAR` (`0.2177`) |
| | **Track III (`R3_online`)** | `Online_Chronos2_BiasCal` (`0.2306`)<br>CPU: `Online_EW4d_AdaptiveAR` (`0.2034`) | `Online_Chronos2_BiasCal` (`0.2587`)<br>CPU: `Online_EWMA_Anomaly_Ridge` (`0.2286`) |
| | **Track IV (Evolved)** | `Evo Local 4-Run G9` (`0.2180`) · `V4 G7a` (`0.2067`) | `Evo Local 4-Run G9` (`0.2160`) · V4/V9 `N/A (train-only)` |
| | **Built-in** | `expert_equal_history` (`0.1464`) | `expert_equal_history` (`0.1696`) |
| **Microcosm**<br>`microcosm.community@1`<br>(8 train + 4 holdout) | **Track I (Foundation)** | `TabPFNv2_Pooled` (`0.4859 ± 0.0013`) | **`TabPFNv2_Pooled` (`0.4758 ± 0.0030`)** |
| | **Track II (`R2_static`)** | `Pooled_ET_Direct` (`0.4788 ± 0.0008`) | `CatBoost_Pooled_Huber` (`0.4664 ± 0.0012`) |
| | **Track III (`R3_online`)** | `ExtraTrees_Online` (`0.4799 ± 0.0004`) | `CatBoost_Online` (`0.4757 ± 0.0011`) |
| | **Track IV (Evolved)** | **`Evo Colab V9 G7a` (`0.4923`)** | `N/A (train-only)` |
| | **Built-in** | `expert_equal_history` (`0.4055`) | `expert_equal_history` (`0.3937`) |

### Highlighted `v1 -> v2.1-Final` Empirical Gains
- **Greenhouse**: `StatsForecast_MSTL_ARIMA` **`+0.0896` tr / `+0.0820` ho** (`0.0819 -> 0.1715` / `0.1111 -> 0.1931`); `TimeXer_RevIN` **`+0.0853` tr / `+0.0927` ho** (`0.0170 -> 0.1024` / `0.0482 -> 0.1410`); `iTransformer_RevIN` **`+0.0563` tr / `+0.0276` ho**; `TabM_Anomaly` **`+0.0514` tr / `+0.0470` ho**; `XGBoost`/`LightGBM`/`CatBoost`/`ExtraTrees_Anomaly` **`+0.0369` to `+0.0512` tr** (with zero hardcoded exogenous column exclusion); `Chronos3_Small_Covariates` **`+0.0070` tr / `+0.0074` ho** (`0.2690 / 0.2928`).
- **Microcosm**: NEW `TabPFNv2_Pooled` **`0.4859 / 0.4758 ± 0.0030`** (#1 overall external & #1 Holdout); NEW `CatBoost_Online` **`0.4379 / 0.4757 ± 0.0011`** (#2 Holdout); NEW `TabICLv2_Online` **`0.4711 / 0.4256`**; `PySINDy_Discrete_Pulse` **`+0.0509` ho** (`0.3300 -> 0.3809`); `gLV_Abundance_Pulse` **`+0.0230` ho**; `LightGBM_Pooled` **`+0.0106` tr / `+0.0159` ho**; `TabM_Pooled` **`+0.0115` ho**; `MDR_SMap_EN` **`+0.0068` tr / `+0.0055` ho**; `NSM_UDE_Pulse` **`+0.0052` tr / `+0.0079` ho**.

---

## 4. Four-Track Evaluation Taxonomy

Every baseline is evaluated via `ecogym.evaluation.harness.Bench` + `ecogym.episodes.judge.score` (bit-for-bit identical physical clipping, fit-selected naive baselines, `-1.0` coverage penalty, bounded symmetric RMSE skill; plus `bench.evaluate_strata`, `bench.run_counterfactual_probe`, and `bench.evaluate_diagnostics` under `--protocol v2`) and grouped into four distinct tracks with **strict Train vs Holdout separation**:

| Track | ID | Description |
|---|---|---|
| **Built-in** | `builtin` | `ecogym` references (`naive`, `recipe_seed_eq`, `expert_equal_history`, plus v2 `past_only_expert_equal_history`) |
| **Track I** | `track1_foundation` | Pretrained zero-shot / ICL foundation models (TSFMs & TabFMs, frozen weights) |
| **Track II** | `track2_r2_scratch` | Single-task `R2_static` from-scratch models fitted once strictly on `t < stage_start` |
| **Track III** | `track3_r3_online` | Causal streaming `R3_online` competitors updating online during `model_selection` |
| **Track IV** | `track4_evo` | Cross-task self-evolved `ecogym` Harness milestones (train-only milestones explicitly tagged `N/A (train-only)` on holdout) |

---

## 5. Baseline Roster (`v2_disjoint` / `v2` Control World Model & `v1` Historical)

### Control World Model (`--protocol v2_disjoint` recommended / legacy `--protocol v2`)
- **Greenhouse (`agc_cucumber_2018_v2` + `agc_tomato_2019_v2`: 8 train + 2 holdout `Sonoma`, `Automatoes`, 30 models)**:
  - **Built-in**: `naive`, `recipe_seed_eq`, `past_only_expert_equal_history`, `expert_equal_history`
  - **Track I (GPU Foundation)**: `Chronos2_Univar`, `Chronos2_FutureCov`, `Chronos3_Small_Univar`, `Chronos3_Small_FutureCov`, `TimesFM25_Univar`, `TimesFM25_XReg_Future`, `TiRex2_Univar`, `TiRex2_Multivar` (native L4 `sm_89`), `TabICLv2_Control`
  - **Track II (`R2_static`)**: `EWMA_Diurnal_StaticAR`, `Anomaly-Ridge`, `DLinear_Proxy`, `StatsForecast_MSTL_ARIMA`, `Control_Ridge`, `ExtraTrees_Control`, `LightGBM_Control`, `XGBoost_Control`, `CatBoost_Control` (CPU); `DLinear_RevIN_Exog`, `TimeXer_RevIN_Future`, `TabM_Control` (GPU)
  - **Track III (`R3_online`)**: `Online_EW4d_AdaptiveAR`, `Online_Control_Ridge`, `Online_ExtraTrees_Refit`, `Online_CatBoost` (CPU); `Online_Chronos2_Future_BiasCal` (GPU)
- **Microcosm (`microcosm_algae_b1_2026_v2_disjoint` + `microcosm_algae_b2_2026_v2_disjoint` under `--protocol v2_disjoint` [legacy `@1` uses `microcosm_algae_b{1,2}_2026_v2`]: 4 train + 2 holdout `B1_OOD_B`, `B2_OOD_B`, 30 active models + optional HF-gated `TabPFN25_Pooled`)**:
  - **Built-in**: `naive`, `recipe_seed_eq`, `past_only_expert_equal_history`, `expert_equal_history`
  - **Track I (GPU Foundation)**: `TabPFNv2_Pooled` (Apache-2.0, zero `HF_TOKEN`), `TabICLv2_Pooled`, `Chronos2_ShortSeq_Control` (+ optional `TabPFN25_Pooled`)
  - **Track II (`R2_static` CPU & GPU/SciML)**: `Univar_AR1`, `Pooled_Ridge`, `Pooled_ET_Direct`, `Pooled_ET_Residual`, `CatBoost_Pooled_RMSE`, `CatBoost_Pooled_Huber`, `LightGBM_Pooled`, `XGBoost_Pooled`, `SVR_RBF`, `GPR_Matern_White`, `Huber_a10`, `EDM_SMap`, `MDR_SMap_EN`, `MAR1_Gompertz_Pulse`, `gLV_Abundance_Pulse`, `PySINDy_Discrete_Pulse`, `TabM_Pooled`, `RealMLP_Pooled`, `MiRNN_Masked`, `NSM_UDE_Pulse`
  - **Track III (`R3_online`)**: `ExtraTrees_Online`, `CatBoost_Online` (CPU); `TabICLv2_Online` (GPU, segment-batched causal well-boundary refit)

### Historical v1 Roster (`v2.1-Final`, `--protocol v1`)

### Greenhouse (`agc_cucumber_2018` + `agc_tomato_2019`: 8 train + 2 holdout `Sonoma`, `IUACAAS`)
- **Built-in**: `naive`, `recipe_seed`, `recipe_seed_eq`, `expert`, `expert_equal_history`
- **Track I (GPU)**: `Chronos2_Univar`, `Chronos2_Covariates`, `ChronosBolt_Base`, `TimesFM25_Univar`, `TiRex2_Univar` & `TiRex2_Multivar` (`sm>=8.0` guard), `TabICLv2_Anomaly`, plus `--mode full` / `--include-chronos3` gated `Chronos3_Small_Univar`, `Chronos3_Small_Covariates`, `TimesFM25_XReg`
- **Track II (CPU)**: `EWMA_Diurnal_StaticAR`, `Anomaly-Ridge`, `DHR_TargetOnly`, `DLinear_Proxy`, `StatsForecast_MSTL_ARIMA`, `ExtraTrees_Anomaly`, `LightGBM_Anomaly`, `XGBoost_Anomaly`, `CatBoost_Anomaly`
- **Track II (GPU)**: `DLinear_RevIN`, `PatchTST_RevIN`, `iTransformer_RevIN`, `TimeXer_RevIN`, `GRU_Residual`, `TabM_Anomaly`
- **Track III (`R3_online`)**: `Online_EW4d_AdaptiveAR`, `Online_EWMA_Anomaly_Ridge`, `Online_ExtraTrees_Refit` (CPU); `Online_Chronos2_BiasCal` (GPU, fast batched frozen Chronos-2 base + causal EWMA bias calibration)

### Microcosm (`microcosm_algae_b1_2026` + `microcosm_algae_b2_2026`: 8 train + 4 holdout; bundled in repo)
- **Built-in**: `naive`, `recipe_seed_eq`, `expert_equal_history`
- **Track I (GPU)**: `TabICLv2_Pooled`, `TabPFNv2_Pooled` (open Apache-2.0 weights, zero `HF_TOKEN`), `Chronos2_ShortSeq_Control` (+ optional HF-gated `TabPFN25_Pooled`)
- **Track II (CPU)**: `Univar_AR1`, `Pooled_Ridge`, `Pooled_ET_Direct`, `Pooled_ET_Residual`, group-CV `CatBoost_Pooled_RMSE` / `CatBoost_Pooled_Huber` / `LightGBM_Pooled` / `XGBoost_Pooled`, `SVR_RBF`, `GPR_Matern_White`, `Huber_a10`, canonical `EDM_SMap` & `MDR_SMap_EN`, `MAR1_Gompertz_Pulse`, `gLV_Abundance_Pulse`, `PySINDy_Discrete_Pulse`
- **Track II (GPU / SciML)**: `TabM_Pooled`, `RealMLP_Pooled`, `MiRNN_Masked`, `NSM_UDE_Pulse`
- **Track III (`R3_online`)**: `ExtraTrees_Online`, `CatBoost_Online` (CPU); `TabICLv2_Online` (GPU)

---

## 6. Summary of v2.1-Final & v3 Control World Model Engineering Fixes

1. **Zero-Leakage & Audit Hardening (`core.py`, `aggregate.py`)**:
   - Replaced constant-shift TSFM perturbation with **shape-altering** `verify_batch_independence` (sign-flip + non-symmetric wave) so instance-normalized models cannot produce false negatives; persists `batch_independence_max_diff` into JSONs.
   - Replaced hardcoded `humidity_deficit_setpoint` exclusion with strictly `fit_df`-only `select_safe_exog_columns` (including daily-resetting sawtooth cumulative detection).
   - Added atomic per-task checkpoints under `<results_dir>/<dataset>/.tasks/<method>/<episode>.json`, exact single/multi-seed cache matching, isolated per-task `runtime_meta`, averaged multi-seed `rmse`/`cells`, and exact paired per-seed suite std (`np.std(seed_suite_means, ddof=1)`).
2. **Algorithmic Fidelity Fixes**:
   - **Greenhouse**: Causal EWMA diurnal anchor + same-hour innovation anomaly features shared across Track II tabular models & `TabICLv2_Anomaly`/`TabM_Anomaly`; wide-IQR spike guard `[p01 - 3*IQR, p99 + 3*IQR]` preserving seasonal dynamics for RevIN/TSFMs; `StatsForecast_MSTL_ARIMA`; baseline-RMSE-weighted MSE + joint RevIN + embargoed validation + full-fit refit across RevIN DL & `GRU_Residual`; `TiRex2_Univar` & `TiRex2_Multivar` (`sm>=8.0`); honest Track II (`EWMA_Diurnal_StaticAR`) vs Track III (`Online_EW4d_AdaptiveAR`, `Online_EWMA_Anomaly_Ridge`, `Online_ExtraTrees_Refit`, fast batched `Online_Chronos2_BiasCal`).
   - **Microcosm**: Exact physical 25× Day 6→7 dilution operator across mechanistic/SciML baselines (`MAR1_Gompertz_Pulse`, `gLV_Abundance_Pulse`, `PySINDy_Discrete_Pulse`, `NSM_UDE_Pulse`, `MiRNN_Masked`); 5-fold community-grouped CV early stopping + bagging for all pooled GBDTs; calibrated `SVR_RBF` / `EDM_SMap` & vectorized `MDR_SMap_EN`; open-weights `TabPFNv2_Pooled` (zero `HF_TOKEN`); tiny-tensor CPU routing (`350` epochs) eliminating 200k CUDA kernel launches on `NSM_UDE_Pulse`/`MiRNN_Masked`; fair `R3_online` competitors (`ExtraTrees_Online`, `CatBoost_Online`, `TabICLv2_Online`).
3. **Google Colab Safety & Usability**:
   - `env_setup.py` + `requirements-colab-{cpu,gpu}.txt`: pins preinstalled Colab `torch`/`torchvision`/`torchaudio`/`numpy` cleanly (stripping `+cuNNN` local tags for PEP 440 PyPI resolution + emitting `--extra-index-url https://download.pytorch.org/whl/cuNNN`), enforces `scikit-learn>=1.6,<1.10` + `MPLBACKEND=Agg`, installs `timesfm[torch,xreg]`, `tirex-2`, `tabpfn` individually with `--include-optional` / `--no-optional`, removes dead `torchdiffeq`/`statsmodels`, and verifies `torch.cuda.is_available()` did not regress.
   - T4 (`sm_75`) safety: native bf16 detection (`including_emulation=False` -> `fp16` on T4, `bf16` on L4/A100), VRAM-scaled batch size (`16/32/64` at `<20 / >=20 / >=36 GB`), `TiRex2` `sm>=8.0` guard, `--mode full` gating for `Chronos3_Small_*` & `TimesFM25_XReg`.
   - `runner.py` smart multi-seed routing (`--smart-seeds`, default ON when multiple `--seeds` are provided; opt-out via `--all-methods-multiseed`): runs deterministic/zero-shot methods once (`seed=0`) and stochastic/seeded methods across all seeds (`0 1 2`), saving ~60+ min of GPU time with zero loss of statistical rigor.
   - Local NVMe HuggingFace cache: all 3 Colab notebooks keep `HF_HOME = /content/hf_cache` strictly on local NVMe (Google Drive FUSE breaks `safetensors` mmap / `torch.load`), while keeping `RESULTS_DIR` (`MyDrive/ecogym_bench/results_v21`) and code/data tarballs persisted on Google Drive.
   - `plot_benchmarks.py`: dynamic method rendering (zero `KeyError` on subsets/smoke runs), symmetric Train + Holdout panels for **both** Greenhouse and Microcosm, and English/ASCII-safe labels on Colab Linux (zero missing-glyph `□□□` boxes).

---

## 7. Quickstart — Google Colab Verification Gates (`Gate 1` -> `Gate 2` -> `Gate 3`)

Open one of the notebooks under `benchmarks/external_baselines/notebooks/` in Google Colab:
- **`ecogym_baselines_v2_colab.ipynb`** (recommended Control World Model unified notebook for L4/A100; `--protocol v2_disjoint` default + legacy `--protocol v2`)
- **`ecogym_baselines_colab.ipynb`** (historical `--protocol v1` unified notebook for both domains)
- **`microcosm_colab.ipynb`** (microcosm only — zero external data needed)
- **`greenhouse_colab.ipynb`** (greenhouse only)

### Three-Tier Data Strategy (`data_fetch.py`)
1. **Tier 1 (Bundled Microcosm)**: `src/ecogym/domains/microcosm/data/` (~804 KB) is inside the repo — ready immediately.
2. **Tier 2 (Real AGC Greenhouse CSVs)**: Auto-detected from `/content/ecogym_data`, `/content/ecogym_bench/ecogym_data`, `<repo>/ecogym_data`, Google Drive (`MyDrive/ecogym_bench/data` or `MyDrive/ecogym_data`), uploaded `ecogym_agc_data.tar.gz` (built via `package_data.py`), local `~/.ecologyrsi-dsh/data`, or downloaded directly from 4TU.ResearchData via `--download-agc`.
3. **Tier 3 (Synthetic Greenhouse Smoke Fixture)**: In `--mode smoke --allow-synthetic-smoke`, generates a deterministic 115-day multi-compartment greenhouse fixture into an isolated smoke directory (strictly flagged `synthetic_smoke=True` and refused in `standard`/`full` modes).

### Recommended Execution Ladder (Gates 1 / 2 / 3)

| Gate / Mode | Command / Colab Dropdown | Typical Runtime (Free T4 / L4 / A100) | Output Directory |
|---|---|---|---|
| **Gate 1 (Smoke)** | `--mode smoke --domain all` | **1.5–3 min** / 1–1.5 min / <1 min | `smoke_results/` (isolated) |
| **Gate 2 (Standard)** | `--mode standard --domain all` | 40–65 min (resumable) / **25–30 min** / 15–20 min | `results/` (or Drive) |
| **Gate 3 (Full)** | `--mode full --domain all` | Split across sessions / **~75–90 min** / ~45–55 min | `results/` (or Drive) |

### Local / Headless CLI Usage
```bash
# 0. Install/verify Colab-safe environment (CPU or GPU with optional TSFMs/TabPFN)
python benchmarks/external_baselines/env_setup.py --profile gpu --include-optional
python benchmarks/external_baselines/data_fetch.py --domain all

# Gate 1: Fast smoke verification (isolated into smoke_results/)
python -m benchmarks.external_baselines.runner --mode smoke --domain all --device auto

# Gate 2: Full reproducible standard suite (per-task checkpointed & resumable)
python -m benchmarks.external_baselines.runner --mode standard --domain all --device auto --results-dir /path/to/results

# Gate 3: Full suite (+ Chronos3_Small_* & TimesFM25_XReg, smart 3-seed routing)
python -m benchmarks.external_baselines.runner --mode full --domain all --device auto --seeds 0 1 2 --smart-seeds --results-dir /path/to/results

# Aggregate Four-Track summary & generate Colab-safe Train+Holdout plots
python -m benchmarks.external_baselines.aggregate --results-dir benchmarks/external_baselines/results
python benchmarks/external_baselines/plot_benchmarks.py --summary-json benchmarks/external_baselines/results/benchmark_summary.json --out-dir docs/images
# Regenerate curated README summary figures (v1 evolution vs SOTA & v2 accuracy vs causality)
python benchmarks/external_baselines/plot_benchmarks.py --readme-charts --lang en --out-dir docs/images
```

---

## 8. Baseline Method Families & Verified References (38 Papers)

### Seven Method Families Quick Reference

| Family | Representative Methods | Trained on Dataset? | Summary & Zero-Leakage Protocol |
| --- | --- | --- | --- |
| **1. Time-Series Foundation Models (TSFM)** | `Chronos3_Small_FutureCov/Cov/Univar`, `Chronos2_*`, `ChronosBolt_Base`, `TimesFM25_Univar/XReg`, `TiRex2_Univar/Multivar` (`sm >= 8.0`), `Chronos2_ShortSeq_Control` | **No (Zero-Shot)** | Frozen 512h causal inference, 9-quantile mean aligned to RMSE; `verify_batch_independence` cross-sample guard (`Chronos`/`TimesFM_Univar` `max_diff=0.0`; caught `TimesFM25_XReg` in-batch ridge leak at `max_diff=45.1–58.1` and forced `bs=1`). |
| **2. Tabular Foundation Models & Tabular DL** | `TabPFNv2_Pooled` (open Apache-2.0), `TabPFN25_Pooled` (HF gated `SKIP`), `TabICLv2_Pooled/Control/Online`, `RealMLP_Pooled`, `TabM_Pooled/Control` | TabFM **No** (ICL); RealMLP/TabM **Yes** | Zero-gradient in-context tabular regression with native NaN handling (`TabPFNv2`/`TabICLv2`); `RealMLP`/`TabM` (`pytabkit`) use 5-fold community-grouped CV on Microcosm and 3-fold `max(48, h+24)` embargoed CV on Greenhouse. |
| **3. From-Scratch Deep TS & Ecological SciML** | `DLinear/PatchTST/iTransformer/TimeXer_RevIN`, `GRU_Residual`, `NSM_UDE_Pulse`, `MiRNN_Masked` | **Yes (per-instance)** | Greenhouse deep models optimize baseline-RMSE-weighted MSE with anchor skip + full refit; Microcosm `NSM_UDE_Pulse` (exact 25x dilution + non-negative saturating medium + RK4) and `MiRNN_Masked` (preserves `dt_obs`). |
| **4. Tree Ensembles & GBDTs** | `ExtraTrees_Online`, `CatBoost_Online`, `Online_ExtraTrees_Refit`, `Pooled_ET_Direct/Residual`, `CatBoost/XGBoost/LightGBM` | **Yes** (`Online` adds causal refits) | Cross-species pooled 5-fold community-grouped early-stop bagging on Microcosm; causal EWMA anomaly + `horizon+24h` embargoed early stopping + full refit on Greenhouse. |
| **5. Ecological Dynamics & Sparse Identification** | `MDR_SMap_EN`, `EDM_SMap`, `MAR1_Gompertz_Pulse`, `gLV_Abundance_Pulse`, `PySINDy_Discrete_Pulse` | **Yes (per-instance)** | State-space local linear regression (Sugihara S-Map / multi-view Elastic-Net S-Map), exact 25x pulse dilution + log-linear MAR(1), generalized Lotka-Volterra, and discrete `PySINDy` STLSQ. |
| **6. Online Adaptive & Classical Statistical / Kernel** | `Online_Chronos2_BiasCal`, `Online_Control_Ridge`, `Online_EW4d_AdaptiveAR`, `Online_EWMA_Anomaly_Ridge`, `EWMA_Diurnal_StaticAR`, `Anomaly-Ridge`, `DHR_TargetOnly`, `StatsForecast_MSTL_ARIMA`, `Pooled_Ridge`, `SVR_RBF`, `GPR_Matern_White`, `Huber_a10`, `Univar_AR1` | **Yes** (Track III adds causal updates) | Causal James-Stein bias calibration over frozen Chronos-2, periodic causal ridge/AR refits, `MSTL(24)+ARIMA(2,0,0)`, hierarchical pooled ridge, RBF SVR, Matérn GP, Huber, and univariate AR(1). |
| **7. Built-in References & Optional AutoML** | `naive`, `recipe_seed_eq`, `past_only_expert_equal_history`, `expert_equal_history`; optional `AutoGluon` (`--include-automl`) | `naive` **No**; others **Yes** | Deterministic host baselines (with control-aware & past-only ablations on v2). |

### Verified References (38 Papers)

- **Ansari et al. (2024).** *Chronos: Learning the Language of Time Series* (`arXiv:2403.07815`, including Chronos-Bolt).
- **Ansari et al. (2025).** *Chronos-2: From Univariate to Universal Forecasting.* `arXiv:2510.15821` ([amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)).
- **Amazon Science (2026).** *Chronos-3 Open-Weight Time Series Foundation Model Family* (`amazon/chronos-3-small`, Apache-2.0; building on Ansari et al. 2024 & 2025).
- **Auer et al. (2025/2026).** *TiRex* (`arXiv:2505.23719`) & *TiRex-2* (`arXiv:2607.01204`, [NX-AI/tirex-2](https://github.com/NX-AI/tirex-2)).
- **Bandara, Hyndman & Bergmeir (2021).** *MSTL: A Seasonal-Trend Decomposition Algorithm.* `arXiv:2107.13462`.
- **Brunton, Proctor & Kutz (2016).** *Discovering governing equations from data by sparse identification of nonlinear dynamical systems.* *PNAS*, 113(15), 3932–3937.
- **Chang et al. (2021).** *Reconstructing large interaction networks from empirical time series data (MDR S-Map).* *Ecology Letters*, 24(12), 2763–2774.
- **Chen & Guestrin (2016).** *XGBoost: A Scalable Tree Boosting System.* *KDD 2016*.
- **Das et al. (2024).** *A decoder-only foundation model for time-series forecasting (TimesFM).* *ICML 2024*, `arXiv:2310.10688` ([google-research/timesfm](https://github.com/google-research/timesfm)).
- **Drucker et al. (1996).** *Support Vector Regression Machines.* *NeurIPS 1996*.
- **Garza et al. (2022).** *StatsForecast: Lightning fast forecasting with statistical and econometric models.* Nixtla.
- **Geurts, Ernst & Wehenkel (2006).** *Extremely randomized trees.* *Machine Learning*, 63(1), 3–42.
- **Gorishniy, Kotelnikov & Babenko (2025).** *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling.* *ICLR 2025*.
- **Grinsztajn et al. (2025).** *TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models.* `arXiv:2511.08667`.
- **Hoerl & Kennard (1970).** *Ridge Regression: Biased Estimation for Nonorthogonal Problems.* *Technometrics*, 12(1), 55–67.
- **Hollmann et al. (2025).** *Accurate predictions on small data with a tabular foundation model (TabPFN v2).* *Nature*, 637, 319–326.
- **Holzmüller, Grinsztajn & Steinwart (2024).** *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data (RealMLP / `pytabkit`).* *NeurIPS 2024*.
- **Huber (1964).** *Robust Estimation of a Location Parameter.* *Annals of Mathematical Statistics*, 35(1), 73–101.
- **Hyndman et al. (2002).** *A state space framework for automatic forecasting using exponential smoothing methods.* *Int. J. Forecasting*, 18(3), 439–454.
- **Ives et al. (2003).** *Estimating community stability and ecological interactions from time-series data (MAR(1)).* *Ecological Monographs*, 73(2), 301–330.
- **Kaptanoglu et al. (2022).** *PySINDy: A comprehensive Python package for robust sparse system identification.* *JOSS*, 7(69), 3994.
- **Ke et al. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* *NeurIPS 2017*.
- **Kim et al. (2022).** *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift (RevIN).* *ICLR 2022*.
- **Liu et al. (2024).** *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.* *ICLR 2024*.
- **Nie et al. (2023).** *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST).* *ICLR 2023*.
- **Prokhorenkova et al. (2018).** *CatBoost: unbiased boosting with categorical features.* *NeurIPS 2018*.
- **Qu, Holzmüller, Varoquaux & Le Morvan (2026).** *TabICLv2: A better, faster, scalable, and open tabular foundation model.* *ICML 2026*, `arXiv:2602.11139`.
- **Rackauckas et al. (2020).** *Universal Differential Equations for Scientific Machine Learning.* `arXiv:2001.04385`.
- **Rasmussen & Williams (2006).** *Gaussian Processes for Machine Learning.* MIT Press.
- **Sergeev et al. (2026).** *Forecasting Microbial Dynamics: Evaluation Protocol and Prior-Spectrum Benchmark (MicroCastBench).* *NeurIPS 2026*.
- **Shchur et al. (2023).** *AutoGluon-TimeSeries: AutoML for Probabilistic Time Series Forecasting.* *AutoML 2023*, `arXiv:2308.05566`.
- **Stein et al. (2013).** *Ecological Modeling from Time-Series Inference (gLV).* *PLOS Comp. Biol.*, 9(12), e1003388.
- **Sugihara (1994).** *Nonlinear forecasting for the classification of natural time series (S-Map).* *Phil. Trans. R. Soc. A*, 348(1688), 477–495.
- **Thompson, Zavala & Venturelli (2023).** *Integrating a tailored recurrent neural network with Bayesian experimental design (MiRNN).* *PLOS Comp. Biol.*, 19(9), e1011436.
- **Thompson et al. (2026).** *Physics-constrained neural ordinary differential equation models to discover and predict microbial community dynamics (NSM).* *PNAS*, 123(13), e2517661123.
- **Wang et al. (2024).** *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables.* *NeurIPS 2024*.
- **Young, Pedregal & Tych (1999).** *Dynamic harmonic regression.* *Journal of Forecasting*, 18(6), 369–394.
- **Zeng et al. (2023).** *Are Transformers Effective for Time Series Forecasting? (DLinear).* *AAAI 2023*.
