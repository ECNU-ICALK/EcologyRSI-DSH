# V8 Colab 自动化项目真实数据与逐回合轨迹深度审计报告（2026-12-10）

## 1. 项目与数据来源
- **Colab Notebook**：`EcologyRSI_Colab_V8_Deliverable_DrivePersist_32Conc.ipynb`（commit `b36e0e4`，8 核 / 51 GB High-RAM CPU）
- **在线全量轨迹抓取**：共完整下载 442 个 JSON 产物（0 错误）：
  - **微宇宙藻类群落**（`microcosm.community@1` · `evo:0ecf11c10dd9`）：已完结（Gen 0–3，113 个回合 + 全部转录 + 3 次评审会话），逐回合明细见 [`microcosm_episodes_113.md`](./microcosm_episodes_113.md)
  - **温室气候**（`greenhouse.wide.climate@2` · `evo:de3b6808d394`）：运行至 Gen 3 Stage 2（98 个回合 + 全部已完成转录 + 7 次评审会话），逐回合明细见 [`greenhouse_episodes_98.md`](./greenhouse_episodes_98.md)
  - **全部 10 次评审会话逐条审计**：见 [`evolvers_10_sessions.md`](./evolvers_10_sessions.md)

---

## 2. 真实原始数据审计发现

### 2.1 温室气候（AGC 2018 黄瓜 & AGC 2019 番茄）
1. **严重外生列缺失跳变与单调累计漂移**：
   - `Automatoes`（2019）：`ventilation_temperature_setpoint` 在拟合期缺失 **92%**、隐藏期缺失 **0%** 且均值偏移 `z=3.8`；`co2_concentration` 标准差在 `fit (116.1) → uq (199.7) → ms (105.0)` 剧烈起伏——这是该隔间多次在 `uq` 过关后隐藏期暴跌至 `0.065 / 0.088` 的数据根因。
   - `2019:default (AICU)`：`ventilation_temperature_setpoint` 缺失 `76% → 48%`；`relative_humidity` 在 14 天 `uq` 窗均值为 `90.6 ± 3.1`（极窄方差），显著偏离 `fit (79.7 ± 8.9)`。
   - `DeepGreens`（2018）：`air_temperature` 在 `uq` 跳升至 `26.8°C`（`fit 23.9 / ms 25.4`）；累计产量列（`marketable_yield` / `production_value` / `total_yield`）呈现单调累计特征，隐藏期相对拟合期偏移 `z = 231–265`。
   - `iGrow`（2018）：`co2_concentration` 从 `fit 550.5 / uq 566.1` 跃升至 `ms 752.7`（+200 ppm 漂移）。
   - 2019 番茄全部 53 列中有 **24–25 列（约 46%）**在拟合期全常数或全缺失。

### 2.2 微宇宙藻类群落（Block 1 & Block 2）
1. **Block 1 高温组（35°C，`env 5/6/7/8`）偶奇日锯齿跌落**：
   - Day 9→10→11→12 呈现剧烈锯齿（如 `env 5`: `3.816 → 2.964 → 3.785 → 2.648`，未检出率 `6% → 26% → 8% → 30%`；`env 7`: 偶日未检出率飙升至 `30%–38%`），直接导致 `B1_T35_L0` 成为 Block 1 最难任务（专家仅 `0.193`）。
   - `GOLLO (S3)` 总零值率高达 **37.3%**（平均 log10 仅 1.65，其余 4 物种为 3.77–4.90），且 Block 1 存在 18 个全零孔日（16 个在 S3 单培养孔 3），而 `loader.py` 中 Block 1 设置 `failed_snapshot_is_missing=False`。
2. **Block 2 第 8 天显微采集异常集中**：
   - 全数据 129 个全失败孔日中 **47 个（36.4%）集中在 Day 8**（占 Day 8 全部孔日的 **17.0%**，已由 loader 转 `NaN`），但同时 Day 8 的**部分物种漏检率（`partial_zero`，仍保留为 `0.0`）也飙升至 3.4%**（平时约 0.3%–1.1%）。
3. **磷（`P=1` vs `P=100`）是最强可泛化机制驱动**：
   - 在全部 7 个 P 变化的配对工况中，稀释后（Day 7–12）`P=100` 比 `P=1` 稳定高 `+0.29` 至 **`+1.29` log10 单位**（`B2_RD_N100` 差 19 倍）；仅 `B2_WT_L0_L3` 两个处理均为 `P=100`，因此 Gen 3 `g3a` 解禁磷特征后在 7 个工况全正（`+0.006` 至 `+0.048`）、在 `B2_WT_L0_L3` 精准持平（`-0.0002`）。
4. **Block 2 隐藏期与本地子窗样本量极小**：
   - Block 2 隐藏期仅 **47–59 个计分起点**（8 孔）；`calibration_uq` 仅 48–64 起点，切成 3 个子窗后**每子窗仅 16–21 起点（2–3 个孔）**，导致固定的 `-0.025` 子窗退化红线噪声极高。

---

## 3. 逐条轨迹审计暴露的框架根因与代码修复

| 编号 | 轨迹实证（具体 Episode / Evolver） | 根因定位 | 本次落地修复 |
| --- | --- | --- | --- |
| **Fix 1** | 温室 Gen 2 Stage 2：`ep:e43d3ca245c2`（卡顿 1662s / 丢 1733s = 64%，补时 900s 后超时 0 提交回退 `0.0709` 杀掉 `g2r2a`）、`ep:5778e762dce7`（丢 1767s = 65%）、`ep:141097fd7336`（丢 1632s = 60%） | `src/ecogym/episodes/runner.py` `_provider_starved` 仅检查 `uncompensated > 50%` 或 `evals == 0`，补时 900s 后有 1–2 次被拒 eval 即逃过 `infra_failed` 重跑 | 新增 `NO_SUBMISSION_TIMEOUT_STALL_SHARE = 0.25` 与 `NO_SUBMISSION_TIMEOUT_LOST_SHARE = 0.45`：超时且无任何合格提交/通过评估，且未补偿损失 ≥25% + 总损失 ≥45% 时判 `infra_failed` 触发重跑 |
| **Fix 2A** | 微宇宙：`ep:7988732465a2`（`-0.030` 被拒，隐藏 `+0.088`）、`ep:7a14d57e3a51`（3/3 被 `-0.0278` 拒）、`ep:7292e6d29c70`（`-0.0271` 被拒） | `src/ecogym/episodes/tools.py` `walk_forward_selection` 对仅 16–21 起点（2–3 孔）的极小字窗套用与 88 起点小时数据相同的 `-0.025` 硬上限 | 新增 `_effective_window_loss_cap`：仅当最小子窗起点数 `< 35` 时按 `0.025 * sqrt(35 / min_origins)` 自适应放大至上限 `0.045`；大样本任务（≥35）严格保持 `0.025` 不变 |
| **Fix 2B** | 跨双域共 49 次 `uq_delta >= +0.015` 评估被 `pre_fold_regression` 误杀，含 `ep:fd172fccda9b`（`uq +0.1007, pre -0.0009, wf +0.0499`）、`ep:0c7db02a13a8`（`+0.1619 / -0.0045`）、`ep:5d95a026860b`（`+0.1672 / -0.0123`）、`ep:478f92514ff5`（`+0.0940 / -0.0102`） | `walk_forward_selection` 对极短 `calibration_pre` 折使用零容忍 `pre_delta >= 0.0`，哪怕微噪声 `-0.0009` 也一票否决双折均增 `+0.05` 的突破 | 新增 `WALK_FORWARD_PRE_NOISE_FLOOR = -0.015`：仅当 `pre_delta >= -0.015` 且 `wf_delta >= eff_margin` 且 `uq_delta >= 2 * eff_margin` 三条件同时满足时容忍前折微噪；真实过拟合（如 `-0.048` / `-0.128`）仍严格拦截 |
| **Fix 3** | 两条线 Gen 1 `discovery` 分别仅运行 **14.6s** / **10.7s** 即因搜索 API `401` 快速中止，但 `stalled_seconds` 却被外推成 **526.6s** / **1071.0s** 并经 `include_discovery` 灌入主评审会话 | `src/ecogym/evolution/discovery.py` 未在 `aborted_auth` 时截断 `agent.py:752` 向截止时间外推的假性卡顿 | `discover_methods` 在 `aborted_auth` 时将 `stalled_seconds` 与 `lost_seconds` 钳制为实际耗时 `session.seconds`，防止污染主评审卡顿账本与误触发 `crippled` |
| **Fix 4** | 温室 `g3_s1` Step 34–41：评审误改 `candidates/*/template/` 未同步回 `variants/`，调用 `screen_templates` 0.1s 命中缓存后写下错误经验“同名目录缓存陷阱”；`g3_s1` 候选 `b` 等到 `check_candidate` 剩 2.2m 才撞 `err_corr=0.9952`；`g2_s2` Step 43–51 四候选共享骨架等到最后才撞 93% 重叠被迫重置 `d` | `src/ecogym/evolution/evolver.py` `screen_templates` 未暴露 `cached` / `template_digest`，也未提前暴露停滞期高相关预警与变体间两两 `err_corr` | `screen_templates` 返回体为每个变体新增 `template_digest` 与 `cached` 标记，全命中或 0 分命中时输出明确同步提示；停滞期对 `err_corr >= 0.992` 提前附 `novelty_warning`；零额外耗时计算并输出变体间 `high_corr_pairs`（`>= 0.95`） |
