# EcologyRSI-DSH (`ecogym`) — Final External Baselines Suite (v2.1-Final)

Zero-leakage, Colab-ready external baseline benchmark covering both built-in ecological forecasting domains strictly on `stage == "model_selection"` (hard-blocking sealed `validation` and `final_test`).

Full promoted Gate 3 archive: [`results/BENCHMARK_SUMMARY.md`](results/BENCHMARK_SUMMARY.md) · [`results/benchmark_summary.json`](results/benchmark_summary.json) · [`results/_run_manifest.json`](results/_run_manifest.json) · Charts: [`../../docs/images/benchmark-dual-domain-overview.png`](../../docs/images/benchmark-dual-domain-overview.png), [`../../docs/images/benchmark-greenhouse-fair.png`](../../docs/images/benchmark-greenhouse-fair.png), [`../../docs/images/benchmark-microcosm-fair.png`](../../docs/images/benchmark-microcosm-fair.png).

---

## 1. Verified Gate 3 (`v2.1-Final`) Results Summary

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

## 2. Four-Track Evaluation Taxonomy

Every baseline is evaluated via `ecogym.evaluation.harness.Bench` + `ecogym.episodes.judge.score` (bit-for-bit identical physical clipping, fit-selected naive baselines, `-1.0` coverage penalty, bounded symmetric RMSE skill) and grouped into four distinct tracks with **strict Train vs Holdout separation**:

| Track | ID | Description |
|---|---|---|
| **Built-in** | `builtin` | `ecogym` references (`naive`, `recipe_seed_eq`, `expert_equal_history`) |
| **Track I** | `track1_foundation` | Pretrained zero-shot / ICL foundation models (TSFMs & TabFMs, frozen weights) |
| **Track II** | `track2_r2_scratch` | Single-task `R2_static` from-scratch models fitted once strictly on `t < stage_start` |
| **Track III** | `track3_r3_online` | Causal streaming `R3_online` competitors updating online during `model_selection` |
| **Track IV** | `track4_evo` | Cross-task self-evolved `ecogym` Harness milestones (train-only milestones explicitly tagged `N/A (train-only)` on holdout) |

---

## 3. Final Baseline Roster (v2.1-Final)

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

## 4. Summary of v2.1-Final Methodological & Colab Engineering Fixes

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

## 5. Quickstart — Google Colab Verification Gates (`Gate 1` -> `Gate 2` -> `Gate 3`)

Open one of the notebooks under `benchmarks/external_baselines/notebooks/` in Google Colab:
- **`ecogym_baselines_colab.ipynb`** (recommended unified notebook for both domains)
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
```
