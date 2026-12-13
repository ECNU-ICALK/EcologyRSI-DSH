# EcologyRSI-DSH · ecogym

**让大模型研究智能体在生态预测任务上自主做研究，并在严格统计检验与可验证经验闭环下，一代代进化它的工作方式（Harness）。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![Domains: Greenhouse & Microcosm](https://img.shields.io/badge/domains-Greenhouse%20%26%20Microcosm-0e8a16)
![Tests: 558 passed](https://img.shields.io/badge/tests-558%20passed-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

ecogym 是一个面向生态与农业时间序列预测的**自进化研究训练场**。给定一组生态预测任务（如温室室内气候 1/6/24 小时预报，或微宇宙藻类群落 1–3 天多种群丰度预报），框架会持续运转两层闭环：

1. **研究智能体解题（内循环）**：DeepSeek Harness（DSH）研究智能体在隔离沙箱里读可见数据、分析特征、编写预测程序、通过双折因果前滚检验（`walk_forward/1`）并提交。
2. **宿主确定性裁判**：宿主在智能体完全不可见的**隐藏期**上逐时刻流式运行提交程序（`causal_stream/2`），按相对朴素基线的技能打分，全过程无大模型参与打分。
3. **评审智能体进化 Harness（外循环）**：评审智能体读取隐藏期成绩、零 LLM 分诊报告、全域数据图谱与可验证经验库（VEEL），改写研究智能体带进任务的 **Harness**（工作说明、技能、代码模板 `template/` 与经验），提出正交候选版本。
4. **严格统计门控采纳**：候选与在任版本在全部训练任务上做配对比较（符号秩检验 / t 区间 + 实用门槛 + 单任务否决 + Bonferroni 检验力保护）；只有可信地更好、且提升幅度足够大时才替换在任版本。
5. **独立验证**：进化结束后，最终版本在从未参与训练的**留出任务**和更晚的**封存期**（`validation` / `final_test`）上各做一次一次性独立验证。

整个过程沉淀两类核心资产：**可回溯、可跨任务迁移的进化版 Harness**，以及**带隐藏期客观结果标注的完整多轮轨迹**（可一键导出 SFT 样本与偏好对）。DSH 本身不改；ecogym 以插件形态嵌入 DSH 侧栏「生态进化」面板，并支持本地面板远程代理连接 Colab / Linux 服务器。

---

## 核心特性

- **进化对象是 Harness，模型权重冻结**：Harness 全部由普通文件构成（`instructions.md`、`skills/`、`template/`、`memory/lessons.md`、`harness.toml`），按内容摘要寻址存档，任意两版可逐行 `diff` 与回溯。
- **零泄漏因果评测与防自欺**：数据严格按时间切分为拟合期、本地检验期、隐藏期与两段封存期，相邻段设防泄漏隔离带；内循环默认启用双折因果前滚检验（含极小样本 `1/√n` 自适应子窗上限与有界前折微噪容忍）。
- **统计严谨的采纳与 Bonferroni 检验力保护**：支持小样本 N=8 符号秩检验的 `effective_relay_finalists` 自动终审名额收紧、负校准未复核亚军过滤、本地可见预筛（`select_local_finalists`）与单任务否决，防止多候选稀释检验力。
- **有限宽度 Top-K 束进化 × 代内小批接力**：`--beam-width 2..4` 将固定候选预算均分给 Top-K 互异精英父代并行推进而不膨胀回合数；`--relay-stages 2|3` 在互补小批任务上快筛并支持中间阶段踏脚石跨批复核，两者联用时自动预留携带槽位保活束宽。
- **可验证进化经验闭环（VEEL）**：每代自动生成分组数据图谱（`data_atlas.md`）、四维归因账本（`attribution_ledger.md`）、演化谱系（`lineage_chain.md`）、试验日志（`trial_journal.md`）与防幻觉经验库（`experience_bank.md`），内置冷启动基线错配检测（`local_baseline_mismatch`）防止误证伪核心机制。
- **双内置生态领域（微宇宙开箱即跑）**：框架代码严格零领域硬编码，内置**温室气候**（AGC 2018 黄瓜 + 2019 番茄）与**微宇宙藻类群落**（内嵌实验 CSV，零额外下载开箱即跑）两个领域及跨领域套件。
- **跨平台隔离沙箱与 Colab 远程代理**：支持 macOS `sandbox-exec` 与 Linux `bwrap` 隔离沙箱；所有模型调用经本机网关转发（支持 FIFO 排队、AIMD 429 退避、精确 `lost_seconds` 卡顿记账与超时重跑），真实密钥绝不进入沙箱；支持 `ecogym dsh remote` 直连远程 Colab/Linux `ecogym serve`。
- **哈希链账本与可视化诊断面板**：全部事件写入只追加、带哈希链的 SQLite 账本（`ecogym verify` 同时检测哈希篡改与序号空缺），支持随时中断与冻结计划续跑；DSH 面板提供按代曲线、逐任务热图、回合轨迹、代内接力表、版本谱系与实时进度视图。

---

## 目录

- [数据集、划分与评测指标](#数据集划分与评测指标)：用到的 4 份数据集、时间 × 任务双重训练/验证/测试划分、三层评测指标与判定标准
- [实测结果](#实测结果)：双域自主进化实测、温室长期封存期验证与双域外部 SOTA 基线横向对比
- [面板预览](#面板预览dsh生态进化插件)
- [快速开始](#快速开始)
- [核心概念](#核心概念)
- [工作原理](#工作原理)：两层循环、内循环回合、外循环（VEEL / Relay / Top-K Beam）与在任复用
- [系统架构](#系统架构)：运行时组成、代码分层、状态与恢复
- [使用](#使用)：DSH 面板、命令行、Colab 远程代理、服务接口、长时间运行
- [配置](#配置)
- [训练数据](#训练数据)
- [方法竞技](#方法竞技)
- [扩展到新领域](#扩展到新领域)
- [已知限制](#已知限制)
- [文档](#文档)
- [开发与验证](#开发与验证)

---

## 数据集、划分与评测指标

一句话概括任务：**给智能体生态系统的历史观测，让它写出严格因果的预测程序预测未来若干步指标；再在「时间 × 任务」双重防泄漏划分上，用相对朴素基线的误差降幅（`skill`）与统计检验评判每一代 Harness 的真实泛化能力。**

### 1. 内置数据集（2 大领域、4 份真实数据）

| 数据集 ID（领域） | 获取与步长 / 规模 | 实例（Episode） | 预测目标 × 时距（计分格） | 核心机制与难点 |
| --- | --- | --- | --- | --- |
| **`agc_cucumber_2018`**<br>温室气候 | [AGC 2018](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)（需下载）<br>`1h`，115 天（`2,754` 行） | **5 隔间**（`AiCU`/`DeepGreens`/`Croperators`/`Sonoma`/`iGrow`） | **3 × 3 = 9 格**：气温、湿度、CO₂；`h = 1, 6, 24h` | 23 列外生输入（排除 9 列 `outcome`）；强 24h 昼夜周期与控制设定值响应 |
| **`agc_tomato_2019`**<br>温室气候 | [AGC 2019](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)（需下载）<br>`1h`，166 天（`3,983` 行） | **5 隔间**（`AICU`/`Automatoes`/`Digilog`/`IUACAAS`/`TheAutomators`） | **3 × 3 = 9 格**：同上；`h = 1, 6, 24h` | 37 列外生输入（排除 13 列 `outcome`）；冬→春强跨季漂移，含夏令时跳表 |
| **`microcosm_algae_b1_2026`**<br>微宇宙藻类群落 | **已内嵌，开箱即跑**<br>`1d`，每工况 42 孔 × 12 天（`504` 有效行） | 温 × 光 × 磷配对 **4 工况**（`B1_T25/T35_L0/L9`） | **5 × 3 = 15 格**：5 种微藻 `log₁₀(1+计数)`；`h = 1, 2, 3d` | Day 6→7 已知 25× 脉冲稀释、未接种结构零、种间竞争；孔间插 3 天 `NaN` 防穿越 |
| **`microcosm_algae_b2_2026`**<br>微宇宙藻类群落 | **已内嵌，开箱即跑**<br>`1d`，每工况 40 活跃孔 × 12 天（`480` 有效行） | 光色 × N/P 与光强梯度 **8 工况**（`B2_RD/BU/RB_*`、`WT_*`） | **4 × 3 = 12 格**：Block 2 为 4 种活跃微藻（排除 S3）；`h = 1, 2, 3d` | 同上 + 约 `3.4%` 采图缺失记为 `NaN` |

> 加载温室低频表时自动叠加可用性延迟（`24h`/`168h`），杜绝提前读取汇总列；微宇宙每孔 12 天后插 3 天 `NaN` 隔离带，保证五段切分严格落在完整孔边界上。

### 2. 训练 / 验证 / 测试双重防泄漏划分

**维度 A（单任务内时间/轨迹五段切分）**：按时间先后切为 5 段，相邻段间强制设隔离带（温室 `24h`、微宇宙 `3d`）；同数据集所有实例共享日历，程序评测时严格按 `causal_stream/2` 仅在目标阶段开始前（`t < stage_start`）拟合、逐时刻因果推理：

```mermaid
flowchart LR
  S1["① calibration_fit<br/>本地训练（含早折 pre）"] -- 隔离带 --> S2["② calibration_uq<br/>本地验证（evaluate_local）"]
  S2 -- 隔离带 --> S3["③ model_selection<br/>隐藏期（进化打分与采纳）"]
  S3 -- 隔离带 --> S4["④ validation<br/>封存验证（一次验收）"]
  S4 -- 隔离带 --> S5["⑤ final_test<br/>封存终测（val 后开启）"]
```

| 阶段（角色 / 可见性） | 温室 2018 `AiCU` | 温室 2019 `AICU` | 微宇宙 B1（整孔/零切孔） | 微宇宙 B2（整孔/零切孔） |
| --- | --- | --- | --- | --- |
| **`calibration_fit`**（本地训练 · 智能体可见） | `576h`（`449` 起点） | `836h`（`765` 起点） | 10 孔 / 5 群落（`80` 起点） | 10 孔 / 5 群落（`50–69` 起点） |
| **`calibration_uq`**（本地验证 · 智能体可见） | `225h`（`154` 起点） | `336h`（`265` 起点） | 6 孔 / 3 群落（`48` 起点） | 8 孔 / 4 群落（`54–64` 起点） |
| **`model_selection`**（进化验证 · **仅宿主可见**） | `804h`（`683` 起点） | `1,172h`（`1,101` 起点） | 12 孔 / 6 群落（`96` 起点） | 8 孔 / 4 群落（`38–59` 起点） |
| **`validation`**（封存测试 1 · 验收前不可见） | `527h`（`406` 起点） | `772h`（`651` 起点） | 8 孔 / 4 群落（`64` 起点） | 8 孔 / 4 群落（`44–64` 起点） |
| **`final_test`**（封存终测 · `val` 后开启） | `528h`（`407` 起点） | `773h`（`702` 起点） | 6 孔 / 3 群落（`48` 起点） | 6 孔 / 3 群落（`34–48` 起点） |

**维度 B（任务套件训练 / 留出划分）**：进化只在 `train` 上迭代，结束后在未见过的 `holdout` 与封存期上做一次性配对验证（账本自动阻断跨套件留出泄漏）：

| 任务套件 ID | 划分规模 | 训练任务（`train`） | 留出任务（`holdout`） | 采纳检验 |
| --- | --- | --- | --- | --- |
| `greenhouse.wide.climate@2`（推荐） | **8 训练 / 2 留出** | 2018 `AiCU/DeepGreens/Croperators/iGrow` + 2019 `AICU/Automatoes/Digilog/TheAutomators` | 2018 `Sonoma`、2019 `IUACAAS` | `repeats=2`，符号秩 95% |
| `microcosm.community@1`（推荐·内嵌） | **8 训练 / 4 留出** | B1 `T25_L0/T35_L0/T25_L9` + B2 `RD_N100/RD_N001/BU_N100/RB_N001/WT_L0_L3` | B1 `T35_L9`、B2 `BU_N001/RB_N100/WT_L6_L9` | `repeats=2`，符号秩 95% |
| `ecology.cross_domain@1` | **8 训练（4 温室 + 4 微宇宙）/ 6 留出** | 两域各 4 核心任务 | 两域共 6 留出任务 | `repeats=2`，符号秩 95% |
| `ecology.all@1` / `greenhouse.climate@1` | `16 / 6`（全领域）与 `4 / 6`（轻量温室） | 合并全部训练任务 / 4 核心温室隔间 | 全部 6 留出 / 其余 6 隔间 | 符号秩 / 配对 t 95% |

### 3. 评测指标与三层门控

- **单任务得分（`score` = 逐格等权对称 RMSE 技能）**：预测先裁剪至物理有效区间，朴素基线在 `calibration_fit` 上逐格择优持续性 `y(t)` vs 24h 季节值（微宇宙全用持续性）：
  ```text
  skill_c = (RMSE_基线 - RMSE_模型) / max(RMSE_模型, RMSE_基线) ∈ [-1, 1]   # 缺测按 -1 罚分，总分取全部计分格均分
  ```
  直观读数：**`0.00`** 等同朴素基线，**`+0.20` / `+0.40`** 表示 RMSE 较基线降低约 **20% / 40%**，**`-1.00`** 为缺失/崩溃。核心参照线 `expert_equal_history`（与智能体完全等历史的人工专家）：温室 8 训 **`0.1464`**，微宇宙 8 训 **`0.4055`**。
- **内循环防过拟合（`walk_forward/1`）**：提交须满足 100% 覆盖、通过 `calibration_uq` 有效替换门槛（前 3 次健康检验免费，超出递增 Ladder 惩罚）、3 子窗无严重退化，并在更早折 `calibration_pre` 上保持一致正向增益。
- **外循环采纳与独立验收（`compare_suite`）**：常规采纳须同时满足平均增益 `delta > 0.005`、95% 符号秩/t 区间下限 `> 0`（多候选按 Bonferroni 校正）且无任一训练任务可信退化 `> 0.03`；确定性快通模式支持全任务零退化 `pareto_improvement`；结束后在 `--holdout` 与 `--sealed`（`validation → final_test`）一次性配对验证。

---

## 实测结果

### 1. 自主进化实测摘要（独立 `seed` 起点 & 长期封存验收）

| 领域 / 套件 | 代表运行 | 隐藏期 `model_selection`（起点 → 最终） | 关键进展 |
| --- | --- | --- | --- |
| **温室气候**<br>`greenhouse.wide.climate@2` | `Local 4-Run`（4 次接续，800+ 回合） | 封存 `validation`（10 隔间）：`0.093 → 0.150 → 0.166 →` **`0.175`**<br>Run 4 Gen 9 隐藏期达 **`0.2180`**（Run 3 2 留出 **`0.2160`**） | 3 轮封存期增益区间均严格 `> 0`；远超等历史专家 `0.1464` |
| **温室气候**<br>`greenhouse.wide.climate@2` | `evo:f517a068ef03`（Colab V4，单次峰值）<br>`evo:b01313f21b48`（Colab V9，最新实跑） | V4：`0.1602 →` **`0.2067`**（3 次采纳；纯模板 `0.2067`）<br>V9：`0.1569 →` **`0.2023`**（采纳 G6d；未采纳 G9c `0.2037`） | `k≤2` Bonferroni 保护促成 Colab V3 首代采纳、V4 G4a 7/8 胜出与 G7a 8/8 帕累托登顶 |
| **微宇宙藻类群落**<br>`microcosm.community@1` | `evo:34c1dafba48d`（**Colab V9，峰值**）<br>`evo:0ecf11c10dd9`（Colab V8，参照） | **V9：`0.3878 → 0.4923`**（3 次采纳 G7a；纯模板 **`0.4938`**；G8a `0.4947`）<br>V8：`0.3581 → 0.4033`（采纳 G2a；未采纳 G3a `0.4256`） | 较等历史专家（`0.4055`）高 **`+0.0868`**，**全面超越全部 26 项外部 CPU/GPU 基线** |

> 完整多代进化复盘见 [reports/colab-evolution-review-and-delivery-2026-12-11.md](reports/colab-evolution-review-and-delivery-2026-12-11.md) 与 [docs/evolution.md](docs/evolution.md)。

### 2. 双域外部 SOTA 基线公平对比（Colab CPU + NVIDIA L4 GPU，100 项零泄漏实测）

在统一零泄漏评测框架（[`benchmarks/external_baselines/core.py`](benchmarks/external_baselines/core.py)）下，我们在 **Google Colab CPU + NVIDIA L4 GPU** 上实测了全部 **4 份数据集、100 项**外部基线（98 项 `ok`、`coverage = 1.000` + 2 项 HF 受限权重 `SKIP`，0 报错）：

- **严格同数据公平**：主表均限定在完全相同的任务集与同一 `model_selection` 隐藏期，复用宿主评分器，代码层阻断 `validation`/`final_test`；所有批量基础模型均通过 2-样本扰动检验（`87/87` `max_diff = 0.0`），杜绝跨样本泄漏。
- **训练口径清晰**：表中明确标注**`需训练`**（`否` = 冻结权重零样本/上下文推理；`是（单实例）` = 仅用当前任务 `t < stage_start` 拟合/在线更新；`是（跨代进化）` = 本项目先在训练任务进化 Harness，推理时各实例仍独立因果拟合）。完整 100 项明细见 [`BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md)。

![双域同数据公平对比总览：温室 8 训练隔间与微宇宙 8 训练工况（model_selection）](docs/images/benchmark-dual-domain-overview.png)

#### 2.1 温室气候核心对比（同 8 训练隔间 + 同 2 留出隔间 `Sonoma` / `IUACAAS`）

![温室气候同数据公平对比：8 训练隔间与 2 留出隔间（Sonoma + IUACAAS）](docs/images/benchmark-greenhouse-fair.png)

*下表展示各方法家族代表与本项目里程碑（完整 27 项榜单见下方折叠区）：*

| 方法 | 家族 · 口径 · 硬件 | 需在数据集训练 | 8 训练隔间<br>（`2018` / `2019`） | 2 留出隔间<br>（`Sonoma` / `IUACAAS`） | Δ vs `Local G9`<br>（8 训 `0.2180`） |
| --- | --- | --- | ---: | ---: | ---: |
| **`Chronos3_Covariates`** | 预训练 TSFM · `R2` · L4 GPU | **否（零样本）** | **`0.2621`**（`0.2333`/`0.2909`） | **`0.2854`**（`0.2490`/`0.3218`） | `+0.0441` |
| **`Chronos2_Covariates`** | 预训练 TSFM · `R2` · L4 GPU | **否（零样本）** | `0.2318`（`0.2107`/`0.2529`） | `0.2529`（`0.2179`/`0.2879`） | `+0.0138` |
| **`Chronos3_Univar`** | 预训练 TSFM · `R2` · L4 GPU | **否（零样本）** | `0.2261`（`0.1962`/`0.2560`） | `0.2372`（`0.1947`/`0.2797`） | `+0.0081` |
| **★ `Evo Local 4-Run G9`（本项目最优）** | **自进化 · `R3` · CPU** | **是（跨代进化）** | **`0.2180`** | **`0.2160`**（Run 3 留出） | **`0.0000`** |
| **`TiRex2`** | 预训练 xLSTM · `R2` · L4 GPU | **否（零样本）** | `0.2165`（`0.1907`/`0.2423`） | `0.2272`（`0.1899`/`0.2645`） | `-0.0015` |
| **★ `Evo Colab V4 G7a`（单次最优）** | **自进化 · `R3` · CPU** | **是（跨代进化）** | **`0.2067`**（`0.1770`/`0.2364`） | — | `-0.0113` |
| **`Chronos2_Univar`** | 预训练 TSFM · `R2` · L4 GPU | **否（零样本）** | `0.2051`（`0.1746`/`0.2357`） | `0.2252`（`0.1782`/`0.2722`） | `-0.0129` |
| **★ `Evo Colab V9 G6d`（V9 采纳）** | **自进化 · `R3` · CPU** | **是（跨代进化）** | **`0.2023`**（G9c `0.2037`） | — | `-0.0157` |
| **`TimesFM25`** | 预训练 TSFM · `R2` · L4 GPU | **否（零样本）** | `0.1995`（`0.1601`/`0.2389`） | `0.2129`（`0.1548`/`0.2710`） | `-0.0185` |
| **`Online_EW4d_Diurnal`** | 在线统计 · `R3` · CPU | 是（拟合 + 在线） | `0.1856`（`0.1661`/`0.2052`） | `0.2177`（`0.1782`/`0.2572`） | `-0.0324` |
| **`Anomaly-Ridge` / `expert_eq`** | 静态线性 / 内置专家 · `R2` · CPU | 是（单实例拟合） | `0.1474` / `0.1464` | `0.1643` / `0.1696` | `-0.0706` |
| **`ExtraTrees` / `CatBoost` / `TabM`** | 树集成 / GBDT / 表格 DL · `R2` | 是（单实例拟合） | `0.1400` / `0.1279` / `0.1253` | `0.1640` / `0.1625` / `0.1454` | `-0.0780` |
| **`DLinear` / `PatchTST` / `iTransformer` / `TimeXer` (`RevIN`)** | 从零深度 TS · `R2` · L4 GPU | 是（单实例拟合） | `0.1023` / `0.0948` / `0.0629` / `0.0170` | `0.1340` / `0.1448` / `0.1080` / `0.0482` | `-0.1157` |
| **`naive`** | 朴素基线 · `R1` · CPU | 否（拟合期择优） | `0.0000` | `0.0000` | `-0.2180` |

<details>
<summary><strong>展开查看温室全部 23 项外部基线完整明细（含耗时与配对 Wilcoxon 检验）</strong></summary>

| 排名 | 方法 | 需在数据集训练 | 8 训练隔间（`2018`/`2019`） | Δ vs `V4 (0.2067)`（W/L, p） | 2 留出隔间（`Sonoma`/`IUACAAS`） | 耗时 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `Chronos3_Covariates` | 否（零样本） | `0.2621`（`0.2333`/`0.2909`） | `+0.0554`（8/0, `p=0.0078`） | `0.2854`（`0.2490`/`0.3218`） | `1488.7s` |
| 2 | `Chronos2_Covariates` | 否（零样本） | `0.2318`（`0.2107`/`0.2529`） | `+0.0251`（8/0, `p=0.0078`） | `0.2529`（`0.2179`/`0.2879`） | `463.1s` |
| 3 | `Chronos3_Univar` | 否（零样本） | `0.2261`（`0.1962`/`0.2560`） | `+0.0194`（8/0, `p=0.0078`） | `0.2372`（`0.1947`/`0.2797`） | `60.8s` |
| 4 | **★ `Evo Local 4-Run G9`** | 是（跨代进化） | **`0.2180`** | `+0.0113` | `0.2160`（Run 3） | 进化模板 |
| 5 | `TiRex2` | 否（零样本） | `0.2165`（`0.1907`/`0.2423`） | `+0.0099`（7/1, `p=0.0781`） | `0.2272`（`0.1899`/`0.2645`） | `884.4s` |
| 6 | **★ `Evo Colab V4 G7a`** | 是（跨代进化） | **`0.2067`**（`0.1770`/`0.2364`） | `0.0000` | — | 进化模板 |
| 7 | `Chronos2_Univar` | 否（零样本） | `0.2051`（`0.1746`/`0.2357`） | `-0.0015`（4/4, `p=0.7422`） | `0.2252`（`0.1782`/`0.2722`） | `20.1s` |
| 8 | **★ `Evo Colab V9 G6d`** | 是（跨代进化） | **`0.2023`**（G9c `0.2037`） | `-0.0044` | — | 进化模板 |
| 9 | `TimesFM25` | 否（零样本） | `0.1995`（`0.1601`/`0.2389`） | `-0.0072`（2/6, `p=0.1953`） | `0.2129`（`0.1548`/`0.2710`） | `105.2s` |
| 10 | `Online_EW4d_Diurnal` | 是（拟合+在线） | `0.1856`（`0.1661`/`0.2052`） | `-0.0210`（0/8, `p=0.0078`） | `0.2177`（`0.1782`/`0.2572`） | `1.1s` |
| 11 | *`Evo Colab V4 Gen 0`* | 是（未进化） | *`0.1602`*（`0.1390`/`0.1814`） | `-0.0465` | — | — |
| 12 | `Anomaly-Ridge` | 是（单实例） | `0.1474`（`0.1386`/`0.1563`） | `-0.0592`（0/8, `p=0.0078`） | `0.1643`（`0.1157`/`0.2128`） | `0.9s` |
| 13 | `DHR_TargetOnly` | 是（单实例） | `0.1468`（`0.1403`/`0.1533`） | `-0.0599`（0/8, `p=0.0078`） | `0.1754`（`0.1424`/`0.2083`） | `0.7s` |
| 14 | `expert_equal_history` | 是（单实例） | `0.1464`（`0.1343`/`0.1586`） | `-0.0602`（0/8, `p=0.0078`） | `0.1696`（`0.1368`/`0.2023`） | `1.4s` |
| 15 | `ExtraTrees_Anomaly` | 是（单实例） | `0.1400`（`0.1239`/`0.1561`） | `-0.0667`（0/8, `p=0.0078`） | `0.1640`（`0.1293`/`0.1987`） | `27.1s` |
| 16 | `CatBoost_Anomaly` | 是（单实例） | `0.1279`（`0.1084`/`0.1474`） | `-0.0788`（0/8, `p=0.0078`） | `0.1625`（`0.1348`/`0.1902`） | `27.3s` |
| 17 | `TabM_Anomaly` | 是（单实例） | `0.1253`（`0.1023`/`0.1483`） | `-0.0813`（0/8, `p=0.0078`） | `0.1454`（`0.1104`/`0.1803`） | `60.0s` |
| 18 | `DLinear_Proxy` | 是（单实例） | `0.1251`（`0.1172`/`0.1330`） | `-0.0816`（0/8, `p=0.0078`） | `0.1526`（`0.1295`/`0.1757`） | `2.5s` |
| 19 | `XGBoost_Anomaly` | 是（单实例） | `0.1196`（`0.1016`/`0.1377`） | `-0.0870`（0/8, `p=0.0078`） | `0.1635`（`0.1319`/`0.1952`） | `12.9s` |
| 20 | `LightGBM_Anomaly` | 是（单实例） | `0.1186`（`0.1012`/`0.1360`） | `-0.0881`（0/8, `p=0.0078`） | `0.1625`（`0.1357`/`0.1893`） | `6.4s` |
| 21 | `recipe_seed_eq` | 是（单实例） | `0.1045`（`0.1033`/`0.1057`） | `-0.1022`（0/8, `p=0.0078`） | `0.1134`（`0.0959`/`0.1309`） | `1.3s` |
| 22 | `DLinear_RevIN` | 是（单实例） | `0.1023`（`0.0680`/`0.1366`） | `-0.1044`（0/8, `p=0.0078`） | `0.1340`（`0.0885`/`0.1795`） | `44.5s` |
| 23 | `PatchTST_RevIN` | 是（单实例） | `0.0948`（`0.0738`/`0.1158`） | `-0.1118`（0/8, `p=0.0078`） | `0.1448`（`0.0868`/`0.2028`） | `32.5s` |
| 24 | `StatsForecast_MSTL_ETS` | 是（滑窗拟合） | `0.0819`（`0.0519`/`0.1119`） | `-0.1247`（0/8, `p=0.0078`） | `0.1111`（`0.0655`/`0.1567`） | `683.5s` |
| 25 | `iTransformer_RevIN` | 是（单实例） | `0.0629`（`0.0376`/`0.0883`） | `-0.1437`（0/8, `p=0.0078`） | `0.1080`（`0.0632`/`0.1529`） | `32.3s` |
| 26 | `TimeXer_RevIN` | 是（单实例） | `0.0170`（`-0.0116`/`0.0457`） | `-0.1896`（0/8, `p=0.0078`） | `0.0482`（`-0.0189`/`0.1153`） | `87.7s` |
| 27 | `naive` | 否（拟合择优） | `0.0000` | `-0.2067` | `0.0000` | `27.4s` |

</details>

#### 2.2 微宇宙群落核心对比（同 8 训练工况，含外部 4 留出参考）

![微宇宙群落同数据公平对比：8 训练工况（含 B1 与 B2 分集表现）](docs/images/benchmark-microcosm-fair.png)

*下表展示各方法家族代表与本项目 V9 冠军（完整 30 项榜单见下方折叠区；全部方法严格遵守结构零门控与 3 天 NaN 孔边界）：*

| 方法 | 家族 · 口径 · 硬件 | 需在数据集训练 | 8 训练工况<br>（`B1` / `B2`） | Δ vs `V9 G7a`<br>（`0.4923`） | 外部 4 留出参考<br>（`B1` / `B2`） |
| --- | --- | --- | ---: | ---: | ---: |
| **★ `Evo Colab V9 G7a`（本项目最优）** | **自进化 · `R3` · CPU** | **是（跨代进化）** | **`0.4923`**（模板 `0.4938` / G8a `0.4947`） | **`0.0000`** | — |
| **`ExtraTrees_Online`** | 在线随机树 · `R3` · CPU | 是（拟合 + 在线） | `0.4797`（`0.4248`/`0.5127`） | `-0.0126` | `0.4663`（`0.3001`/`0.5217`） |
| **`Pooled_ET_Direct`** | 池化随机树 · `R2` · CPU | 是（单实例拟合） | `0.4789`（`0.4262`/`0.5105`） | `-0.0134` | `0.4498`（`0.2459`/`0.5177`） |
| **`Pooled_ET_Residual`** | 池化残差树 · `R2` · CPU | 是（单实例拟合） | `0.4658`（`0.4357`/`0.4839`） | `-0.0265` | `0.4635`（`0.2937`/`0.5200`） |
| **`RealMLP_Pooled`** | 表格 DL · `R2` · L4 GPU | 是（单实例拟合） | `0.4562`（`0.4087`/`0.4847`） | `-0.0361` | `0.4361`（`0.2648`/`0.4932`） |
| **`TabICLv2_Pooled`** | 预训练 TabFM · `R2` · L4 GPU | **否（上下文推理）** | `0.4512`（`0.4316`/`0.4629`） | `-0.0411` | `0.4211`（`0.2794`/`0.4683`） |
| **`CatBoost_Pooled_Huber`** | 鲁棒 GBDT · `R2` · CPU | 是（单实例拟合） | `0.4406`（`0.4083`/`0.4600`） | `-0.0517` | `0.4561`（`0.3058`/`0.5062`） |
| **`MDR_SMap_EN`** | 生态动力学 · `R2` · CPU | 是（单实例拟合） | `0.4339`（`0.3816`/`0.4653`） | `-0.0584` | `0.4072`（`0.2017`/`0.4757`） |
| **`SVR_RBF` / `XGBoost` / `TabM`** | 核回归 / GBDT / 表格 DL · `R2` | 是（单实例拟合） | `0.4152` / `0.4116` / `0.4061` | `-0.0771` | `0.3947` / `0.4165` / `0.4074` |
| **`expert_equal_history`** | 内置专家 · `R2` · CPU | 是（单实例拟合） | `0.4055`（`0.3683`/`0.4278`） | `-0.0868` | `0.3937`（`0.1997`/`0.4584`） |
| **`gLV_Pulse` / `PySINDy_Pulse`** | 机理 ODE / 稀疏动力 · `R2` · CPU | 是（单实例拟合） | `0.4044` / `0.3892` | `-0.0879` | `0.3880` / `0.3300` |
| **`NSM_UDE_Pulse` / `MiRNN_Masked`** | 物理 Neural ODE / RNN · `R2` · L4 GPU | 是（单实例拟合） | `0.3569` / `0.3499` | `-0.1354` | `0.3794` / `0.3901` |
| **`Chronos2_ShortSeq_Control`** | TSFM 反证 · `R2` · L4 GPU | **否（零样本）** | `-0.1229`（`-0.1138`/`-0.1284`） | `-0.6152` | `-0.1521`（`-0.0910`/`-0.1725`） |
| **`TabPFN25_Pooled`** | 预训练 TabFM · `R2` · L4 GPU | **否（上下文推理）** | `SKIP`（HF 受限权重） | — | `SKIP` |

<details>
<summary><strong>展开查看微宇宙全部 27 项外部基线完整明细（含 V8 参照与耗时）</strong></summary>

| 排名 | 方法 | 需在数据集训练 | 8 训练工况（`B1`/`B2`） | Δ vs `V9 (0.4923)` | 外部 4 留出（`B1`/`B2`） | 耗时 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | **★ `Evo Colab V9 G7a`** | 是（跨代进化） | **`0.4923`**（模板 `0.4938`） | `0.0000` | — | 进化模板 |
| 2 | `ExtraTrees_Online` | 是（拟合+在线） | `0.4797`（`0.4248`/`0.5127`） | `-0.0126` | `0.4663`（`0.3001`/`0.5217`） | `317.9s` |
| 3 | `Pooled_ET_Direct` | 是（单实例） | `0.4789`（`0.4262`/`0.5105`） | `-0.0134` | `0.4498`（`0.2459`/`0.5177`） | `17.8s` |
| 4 | `Pooled_ET_Residual` | 是（单实例） | `0.4658`（`0.4357`/`0.4839`） | `-0.0265` | `0.4635`（`0.2937`/`0.5200`） | `19.8s` |
| 5 | `RealMLP_Pooled` | 是（单实例） | `0.4562`（`0.4087`/`0.4847`） | `-0.0361` | `0.4361`（`0.2648`/`0.4932`） | `652.1s` |
| 6 | `TabICLv2_Pooled` | 否（上下文推理） | `0.4512`（`0.4316`/`0.4629`） | `-0.0411` | `0.4211`（`0.2794`/`0.4683`） | `35.8s` |
| 7 | `CatBoost_Pooled_Huber` | 是（单实例） | `0.4406`（`0.4083`/`0.4600`） | `-0.0517` | `0.4561`（`0.3058`/`0.5062`） | `18.3s` |
| 8 | `CatBoost_Pooled_RMSE` | 是（单实例） | `0.4388`（`0.4155`/`0.4528`） | `-0.0535` | `0.4322`（`0.2702`/`0.4862`） | `18.6s` |
| 9 | `MDR_SMap_EN` | 是（单实例） | `0.4339`（`0.3816`/`0.4653`） | `-0.0584` | `0.4072`（`0.2017`/`0.4757`） | `10.9s` |
| 10 | `EDM_SMap` | 是（单实例） | `0.4290`（`0.3792`/`0.4588`） | `-0.0633` | `0.3945`（`0.1789`/`0.4664`） | `1.3s` |
| 11 | *`Evo Colab V8 G3a`* | 是（跨代进化） | *`0.4256`*（`0.4068`/`0.4369`） | `-0.0667` | — | 进化模板 |
| 12 | `SVR_RBF` | 是（单实例） | `0.4152`（`0.3412`/`0.4595`） | `-0.0771` | `0.3947`（`0.1771`/`0.4672`） | `1.6s` |
| 13 | `XGBoost_Pooled` | 是（单实例） | `0.4116`（`0.4059`/`0.4151`） | `-0.0807` | `0.4165`（`0.2655`/`0.4668`） | `5.9s` |
| 14 | `GPR_Matern_White` | 是（单实例） | `0.4106`（`0.3547`/`0.4442`） | `-0.0817` | `0.3748`（`0.1794`/`0.4399`） | `9.0s` |
| 15 | `Huber_a10` | 是（单实例） | `0.4061`（`0.3592`/`0.4342`） | `-0.0862` | `0.4329`（`0.1779`/`0.5180`） | `1.9s` |
| 16 | `TabM_Pooled` | 是（单实例） | `0.4061`（`0.3931`/`0.4138`） | `-0.0862` | `0.4074`（`0.2859`/`0.4479`） | `113.4s` |
| 17 | `expert_equal_history` | 是（单实例） | `0.4055`（`0.3683`/`0.4278`） | `-0.0868` | `0.3937`（`0.1997`/`0.4584`） | `0.5s` |
| 18 | `gLV_Pulse_Ridge` | 是（单实例） | `0.4044`（`0.3613`/`0.4302`） | `-0.0879` | `0.3880`（`0.1866`/`0.4551`） | `1.0s` |
| 19 | *`Evo Colab V8 G2a`* | 是（跨代进化） | *`0.4033`*（`0.3939`/`0.4090`） | `-0.0890` | — | 进化模板 |
| 20 | `LightGBM_Pooled` | 是（单实例） | `0.3944`（`0.3743`/`0.4064`） | `-0.0979` | `0.4051`（`0.2445`/`0.4587`） | `2.1s` |
| 21 | `Poly_SINDy_Ridge` | 是（单实例） | `0.3893`（`0.3161`/`0.4332`） | `-0.1030` | `0.3688`（`0.0845`/`0.4635`） | `0.8s` |
| 22 | `PySINDy_Pulse` | 是（单实例） | `0.3892`（`0.3090`/`0.4374`） | `-0.1031` | `0.3300`（`0.1133`/`0.4022`） | `4.2s` |
| 23 | `gLV_Iter_Pulse` | 是（单实例） | `0.3881`（`0.3274`/`0.4246`） | `-0.1042` | `0.3515`（`0.1503`/`0.4185`） | `1.7s` |
| 24 | *`Evo Colab V8 Gen 0`* | 是（未进化） | *`0.3581`*（`0.3553`/`0.3598`） | `-0.1342` | — | — |
| 25 | `NSM_UDE_Pulse` | 是（单实例） | `0.3569`（`0.2581`/`0.4161`） | `-0.1354` | `0.3794`（`0.1909`/`0.4422`） | `555.5s` |
| 26 | `MiRNN_Masked` | 是（单实例） | `0.3499`（`0.2844`/`0.3891`） | `-0.1424` | `0.3901`（`0.2301`/`0.4435`） | `172.8s` |
| 27 | `recipe_seed_eq` | 是（单实例） | `0.1993`（`0.1844`/`0.2082`） | `-0.2930` | `0.2234`（`0.1422`/`0.2505`） | `0.5s` |
| 28 | `Univar_AR1` | 是（单实例） | `0.1476`（`0.1717`/`0.1332`） | `-0.3447` | `0.1392`（`0.1046`/`0.1507`） | `0.3s` |
| 29 | `naive` | 否（零参数） | `0.0000` | `-0.4923` | `0.0000` | `0.5s` |
| 30 | `Chronos2_ShortSeq_Control` | 否（零样本） | `-0.1229`（`-0.1138`/`-0.1284`） | `-0.6152` | `-0.1521`（`-0.0910`/`-0.1725`） | `12.1s` |
| — | `TabPFN25_Pooled` | 否（上下文推理） | `SKIP`（HF 受限权重） | — | `SKIP` | `0.0s` |

</details>

#### 2.3 核心定位一句话总结

1. **同算力 / 零预训练赛道（CPU + 从零 GPU 深度学习）**：双域 **100% 领跑**——温室纯 CPU 自进化（`0.2180 / 0.2067`）全胜全部 17 项 CPU 及单隔间从零 GPU 基线（`p=0.0078`）；微宇宙 V9（**`0.4923`**）登顶全榜 **#1**。
2. **直面 2025–2026 GPU 预训练大模型**：在非标准科学短面板（微宇宙）上自进化显著胜出（压过 `TabICLv2 0.4512`，而 `Chronos-2` 跌至 `-0.1229`）；在长时序周期数据（温室）上优于/打平 `TimesFM25 / Chronos2_Univar / TiRex2`，落后于 512h 协变量大模型 `Chronos3_Cov (0.2621)`。
3. **下阶段方向**：通过 **Mode B（模型工具）**将开源 TSFM / TabFM 零样本先验与 `ecogym` 自主进化的在线残差校准、特征工程融合。

<details>
<summary><strong>展开查看外部 Baseline 方法家族速查与全部 36 篇参考文献</strong></summary>

#### 外部 Baseline 7 大方法家族速查

| 家族 | 包含方法 | 需在数据集训练 | 简要原理与零泄漏配置 |
| --- | --- | --- | --- |
| **① 时序基础模型（TSFM）** | `Chronos3_Cov/Univar`、`Chronos2_Cov/Univar`、`TiRex2`、`TimesFM25`、`Chronos2_ShortSeq_Control` | **否（零样本）** | 冻结权重 512h 因果推理（`cross_learning=False`、2-样本扰动 `max_diff=0.0`）；`Chronos3/2_Cov` 与 `TiRex2` 接入拟合期清洗后的过去传感器与未来时钟协变量；微宇宙 `Chronos2` 反证对照复现 MicroCastBench 结论。 |
| **② 表格基础模型与表格 DL** | `TabICLv2_Pooled`、`TabPFN25_Pooled`（`SKIP`）、`RealMLP_Pooled`、`TabM_Pooled/Anomaly` | TabFM **否**（上下文）；RealMLP/TabM **是** | `TabICLv2` 零梯度上下文回归、原生处理 NaN；`RealMLP` 与 `TabM`（`pytabkit`）在微宇宙用 5 折群落分组 CV 装袋、温室用 24h 隔离早停从零训练。 |
| **③ 从零深度时序与微生态 SciML** | `DLinear/PatchTST/iTransformer/TimeXer_RevIN`、`NSM_UDE_Pulse`、`MiRNN_Masked` | **是（单实例）** | 温室 4 类 RevIN 深度时序单隔间 96h 回看从零训练（受限于单隔间 779–1146h 易过拟合）；微宇宙 `NSM_UDE_Pulse`（分段 RK4 + Day 6→7 稀释跃变）与 `MiRNN_Masked`（掩码步长 RNN）配 4 折群落分组 CV 早停。 |
| **④ 树集成与 GBDT** | `ExtraTrees_Online`、`Pooled_ET_Direct/Residual`、`CatBoost/XGBoost/LightGBM`（`Pooled` / `Anomaly`） | **是**（`ExtraTrees_Online` 含孔边界在线重训） | 微宇宙跨物种池化放大样本 4–5× 并原生处理 Day 8 NaN（`CatBoost_Huber` 抑离群值）；温室在平稳化昼夜异常残差与差分特征上启用 24h 隔离早停。 |
| **⑤ 生态动力学与稀疏辨识** | `MDR_SMap_EN`、`EDM_SMap`、`gLV_Pulse/Iter`、`Poly_SINDy`、`PySINDy_Pulse` | **是（单实例）** | 状态空间局部线性回归（EDM / 多视角 Elastic-Net S-Map）、离散广义 Lotka-Volterra 种间竞争 + 25× 脉冲稀释，以及正则 `STLSQ` 稀疏多项式辨识。 |
| **⑥ 在线自适应与经典统计/核** | `Online_EW4d_Diurnal`、`Anomaly-Ridge`、`DHR_TargetOnly`、`DLinear_Proxy`、`StatsForecast_MSTL_ETS`、`SVR_RBF`、`GPR`、`Huber_a10`、`Univar_AR1` | **是**（`Online_EW4d` 含在线更新；`MSTL_ETS` 168h 滑窗） | 温室 `Online_EW4d_Diurnal` 逐时刻因果更新 4 天昼夜剖面（CPU 外部最强）；`Anomaly-Ridge` / `DHR` 抗外生漂移；微宇宙含 RBF 核回归、Matérn 高斯过程、Huber 鲁棒回归与单物种 AR(1) 下界。 |
| **⑦ 内置基准与可选 AutoML** | `naive`、`recipe_seed_eq`、`expert_equal_history`；可选 `AutoGluon`（`--include-automl`） | `naive` **否**；其余 **是** | 宿主确定性参照线；`AutoGluon_TimeSeries/Tabular` 在脚本中按需启用。 |

#### 核验参考文献（36 篇）

- **Ansari et al. (2025).** *Chronos-2: From Univariate to Universal Forecasting.* `arXiv:2510.15821` ([amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)).
- **Amazon Science (2026).** *Chronos-3 Open-Weight Time Series Foundation Model Family* (`amazon/chronos-3-small`, Apache-2.0; building on Ansari et al. 2024 `arXiv:2403.07815` & 2025).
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
- **Hollmann et al. (2025).** *Accurate predictions on small data with a tabular foundation model (TabPFN).* *Nature*, 637, 319–326.
- **Holzmüller, Grinsztajn & Steinwart (2024).** *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data (RealMLP / `pytabkit`).* *NeurIPS 2024*.
- **Huber (1964).** *Robust Estimation of a Location Parameter.* *Annals of Mathematical Statistics*, 35(1), 73–101.
- **Hyndman et al. (2002).** *A state space framework for automatic forecasting using exponential smoothing methods.* *Int. J. Forecasting*, 18(3), 439–454.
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

</details>

---

## 面板预览（DSH「生态进化」插件）

以下全部为当前版本 `client.js` 在 DSH 主题下渲染真实 `evo:f517a068ef03` 进化数据与新建配置页的实拍界面：

### 概览：结论摘要、KPI 诊断条与多视图进化曲线（按代进展 / 逐任务热图 / 回合轨迹）
![运行页概览：3 次采纳轨迹、KPI 条与成绩变化曲线](docs/images/panel-overview.png)

### 每一代：代内 2 阶段小批接力快筛表、上段胜出对照、单回合芯片与采纳门控
![运行页每一代：代内接力阶段快筛、上段胜出对照与逐回合芯片](docs/images/panel-generations.png)

### 版本与成绩：交互式演化谱系图与全任务热力成绩板
![版本与成绩：演化谱系图与各版本逐任务热力成绩表](docs/images/panel-versions.png)

### 新建进化：Top-K 束进化、代内接力自动槽位保活与预算实时估算
![新建进化：Top-K 精英束、代内接力与时间预算预设](docs/images/panel-new.png)

---

## 快速开始

### 准备

| 依赖 | 说明 |
| --- | --- |
| macOS / Linux | 智能体与被评分程序在隔离沙箱里运行（macOS `sandbox-exec` / Linux `bwrap`） |
| Python 3.11+ | 运行 ecogym 宿主与服务 |
| DeepSeek Harness（`dsh`） | 已在 `0.2.2-rc.5` 上验证；内循环与评审均通过 DSH 无头会话驱动 |
| 模型提供方 | DeepSeek 官方接口（`DEEPSEEK_API_KEY`），或 DSH 设置里任一 `openai-completions` 提供方 |
| 领域数据 | **微宇宙领域零下载开箱即跑**；温室领域需下载 Autonomous Greenhouse Challenge [2018 黄瓜](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)与 [2019 番茄](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7) |

### 安装

```bash
git clone https://github.com/ECNU-ICALK/EcologyRSI-DSH.git && cd EcologyRSI-DSH
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
ecogym setup          # 安装智能体用的 Python 3.12 科学计算环境（numpy/pandas/scipy/scikit-learn/statsmodels）
ecogym dsh install    # 将「生态进化」插件安装到 DSH 的 web profile
```

如需运行温室领域，将两份 AGC 数据解压到 `$ECOGYM_DATA_ROOT`（默认 `~/.ecogym/data`）下的 `greenhouse/agc_cucumber_2018/` 和 `greenhouse/agc_tomato_2019/`（每个团队一个子目录）。

### 第一次运行

**方式 1：DSH 网页端（推荐）**

```bash
dsh web               # 启动 DSH，ecogym 后端随插件自动启动
```

打开左侧栏「生态进化」，先查看「介绍」页，再点右上角「新建进化」。笔记本长时间运行建议“电脑负载”选“低”（并发 2）。

**方式 2：命令行开箱即跑（零数据下载，微宇宙领域）**

```bash
ecogym models                                                   # 检查可用模型路由
ecogym suites                                                   # 查看内置双域任务套件
ecogym episode run microcosm.b1.community@1                     # 单回合快速体验（无需下载外部数据）
ecogym evolve run --suite microcosm.community@1 --harness seed \
  --generations 6 --candidates 2 --relay-stages 1 --beam-width 1 \
  --concurrency 16 --minutes 45 --evolver-minutes 45 \
  --auto-fast-track --reuse-incumbent
```

**方式 3：温室气候 V9 推荐启动命令（2 阶段接力 + Top-2 精英束）**

```bash
ecogym evolve run --suite greenhouse.wide.climate@2 --harness seed \
  --generations 8 --candidates 2 --beam-width 2 \
  --relay-stages 2 --relay-candidates 4 \
  --concurrency 16 --minutes 45 --evolver-minutes 60 \
  --auto-fast-track --reuse-incumbent
```

> 模型写法为 `<提供方>/<模型>`（仅写 DeepSeek 模型名时走 DeepSeek 官方接口）。实时查看运行进度与每一代决定：`ecogym evolve show evo:<id>`。

---

## 核心概念

| 概念 | 说明 |
| --- | --- |
| **Harness** | 研究智能体带进每个任务的完整工作包：`instructions.md`（工作说明）、`skills/`（技能）、`template/`（起始预测程序与 `ecotk` 工具库）、`memory/lessons.md`（经验），以及 `harness.toml` 的 `[agent]` 配置。进化的对象就是它，按内容摘要寻址存档。 |
| **任务、任务组** | 任务卡定义数据集、目标与时距；`<任务卡>:<隔间/工况>` 实例化到具体子序列；任务组划分训练任务、留出任务并规定采纳统计门槛。 |
| **回合（Episode）** | 研究智能体按一版 Harness 独立解一个任务的一次完整沙箱会话，结束后由宿主确定性裁判打分。 |
| **代（Generation）** | 一次评审（或接力/多束评审），加上候选与在任版本在训练任务上的配对回合及统计门控比较。第 0 代只跑起点版本建立基线。 |
| **VEEL 经验闭环** | 由宿主基于隐藏期客观确认账本自动归纳的四维归因、谱系链、试验日志与防幻觉经验库（`evidence/experience_bank.md`）。 |
| **隐藏期 / 封存期** | 隐藏期（`model_selection`）仅宿主可见，用于代际比较；封存期（`validation` / `final_test`）在进化结束前谁都不可见，用于一次性独立验证。 |
| **账本（Ledger）** | 只追加、带哈希链的 SQLite 事件库（`ledger.sqlite3`）。所有前端视图、中断恢复与训练数据导出均由账本确定性重建。 |

---

## 工作原理

### 两层闭环

```mermaid
flowchart TB
  H[("在任 / Top-K 精英 Harness<br/>说明 · 技能 · template/ · 经验")]
  VEEL[("VEEL 可验证经验闭环<br/>data_atlas · triage · attribution<br/>experience_bank · innovations")]
  subgraph propose["① 外循环评审（支持 Top-K 束分支 × 代内小批接力）"]
    direction LR
    E["评审智能体<br/>读证据与经验库<br/>screen_templates 批量初筛<br/>改出候选 Harness"] --> X["宿主硬检查<br/>90s 耗时上限 · 死时距检测<br/>功能正交与克隆拦截"]
  end
  subgraph inner["② 内循环回合（独立沙箱 × 全部训练任务）"]
    direction LR
    A["研究智能体在沙箱里<br/>读数据 · 写程序<br/>walk_forward/1 双折检验 · submit"] --> J["宿主确定性裁判<br/>causal_stream/2 隐藏期逐时刻打分<br/>异常负载自动复判 judge_steady"]
  end
  CMP{{"③ 多任务配对统计门控<br/>符号秩 / t 区间 · Bonferroni · 单任务否决"}}
  ADOPT["采纳为新的在任版本<br/>更新 Top-K 前沿与 VEEL 账本"]
  KEEP["保留在任版本<br/>候选与归因入库"]
  NEXT(["进入下一代，回到 ①"])
  V["独立验证<br/>留出任务 + 封存期 validation / final_test"]

  H --> propose
  VEEL --> propose
  propose --> inner --> CMP
  CMP -- "可信地更好" --> ADOPT
  CMP -- "未过门槛" --> KEEP
  ADOPT --> VEEL
  KEEP --> VEEL
  ADOPT --> NEXT
  KEEP --> NEXT
  NEXT -. "全部代结束后" .-> V
```

### 一个回合（内循环）

- **工作区与沙箱**：包含 `TASK.md`、`AGENTS.md`、`data/`（可见数据、列说明、`profile.md`、`start_eval.json`、领域背景、专家意见）与 `submission/`（自动加入 `PYTHONPATH`）。macOS 下按需补齐 `timeout`/`md5sum`/`nproc` 垫片；Linux 下运行于 `bwrap` 用户隔离沙箱。
- **MCP 工具集**：`task_info`、`classical_reference`、`evaluate_local`、`submit`、`note`、`ask_expert`。每个工具调用均返回真实剩余分钟数 `minutes_left`；`evaluate_local` 和 `submit` 内置程序化审计，拦截空跑、单窗逐格置零与强模板纯标量微调。
- **双折因果前滚提交选择（`walk_forward/1`）**：
  - 本地提交必须通过完整覆盖、有效替换门槛（含前 `3` 次免费后的 Ladder 阶梯惩罚）、3 子窗一致性与早折 `calibration_pre` 前滚护栏，具体阈值见上文 [评测指标与判定标准](#3-评测指标与判定标准)；未通过则保留起始模板；
  - 无论正常结束还是到时结束，只要已有通过替换门槛的本地检验但尚未 `submit`，宿主自动保底选用最优通过版本（Auto-Ratchet）；若超时且无任何合格提交且未补偿失时 ≥ 25%、总失时 ≥ 45%，判 `infra_failed` 自动重跑。
- **续跑与确定性裁判**：剩余时间超过 25% 提前结束时最多自动续跑 3 次（按非缓存检验 `fresh_evaluations` 计数，强模板主动保留免强迫续跑）。裁判以 `causal_stream/2` 在隐藏期逐时刻评测，并发数不超过本机 CPU 数，遇到负载敏感异常自动复判一次（`judge_steady`）。

### 一代（外循环：VEEL · 接力 · Top-K 束进化 · 快速通道）

1. **证据包与 VEEL 闭环**：每代评审前宿主自动生成分层证据——必读层 `triage.md`（零 LLM 诊断）、`overview.md`、`data_atlas.md`（Stage 0–1 分组异质性/漂移与 Thresholdout 残差筛选），以及防踩坑层 `experience_bank.md`（严格区分已确认机制、边界分化、过拟合陷阱、已证伪死路、冷启动待复核信号与已合入主干）、`trial_journal.md`、`attribution_ledger.md`、`lineage_chain.md` 与 `innovations.md`（内循环踏脚石 Diff 池）。
2. **评审工具与硬门控**：
   - `screen_templates`：支持 `fast`（分组抽样）/ `full`（全任务）两级并行本地双折快筛，返回 `walk_forward_gain`、`horizons`、`group_gains`、`err_corr`、`blend_wf_gain`、内容摘要 `template_digest`/`cached` 透明度标记、死时距 `dead_horizons` 与变体间高相关对 `high_corr_pairs`。
   - `check_candidate`：验证加载、禁词/钩子/规则一致性，对除 `backtest.py` 外的全部 `template/` 运行时代码强制执行 `90s` 本地耗时硬上限、全零/死时距告警、AST `sort_index()` `O(T² log T)` 诊断，以及功能正交放行（`err_corr < 0.95` 或异族 `< 0.985`）与朴素冷启动非克隆成对放行。
   - 独立方法调研：第 1 代及连续停滞后自动开启独立预算（+30% 时间与 token，不扣减评审时间）的方法调研会话，遇搜索 401/403 自动跨代熔断并精确钳制卡顿计时。
3. **代内小批接力（`--relay-stages 2|3`）与 Top-K 束进化（`--beam-width 2..4`）**：
   - 接力模式在互补任务子批上快筛多个候选，中间阶段 0 严胜时允许最多 1 个正向踏脚石晋级下段跨批复核；全部阶段结束后经 `effective_relay_finalists` 按 N=8 符号秩检验力收紧名额，并过滤 `calibrated_delta ≤ 0` 的未复核早期亚军，保障终审 Bonferroni 满检验力。
   - Top-K 束进化将固定候选预算均分给 Top-K 互异精英父代独立并行进化，评估后严剪回 Top-K；与接力联用时自动按 `beam_width + 1` 分配阶段槽位，确保 Stage 2+ 预留上段携带对照后束宽不退化。
   - 非接力多候选场景自动经 `select_local_finalists`（仅用可见数据）预筛入围并保持束分支多样性。
4. **自动快速通道（`--auto-fast-track`，默认开启）**：当最近一个跑过智能体的已完成代中 ≥ 85%（`AUTO_FAST_TRACK_KEEP`）的可用回合保留了起始模板，或达到强模板饱和次判据（≥ 65% 保留、固定模板隐藏分 ≥ 0.25 且智能体相对固定模板净增 ≤ `+0.001`），且本代候选均只改 `template/` 时，跳过智能体回合直接对模板做确定性隐藏期评测；连续 3 代快通未采纳时自动回切 1 代全量智能体探针破局（最后一代始终跑智能体）。

### 在任对照复用与评测协议指针

- 完整的数据五段切分、任务训练/留出划分、单任务技能公式与三层统计门控详见上文 [数据集、划分与评测指标](#数据集划分与评测指标)。
- **在任对照与复用**：支持 `--reuse-incumbent` 在同测量条件下复用近期无偏在任回合（随机型采纳轮因 Winner's Curse 禁止直接复用且随机基线 2 代过期，确定性高保留模板复用上限 4 代）。

---

## 系统架构

### 运行时组成

```mermaid
flowchart TB
  subgraph dsh["DSH 网页端（本地或经 ecogym dsh remote 连远程）"]
    direction LR
    B["浏览器<br/>「生态进化」面板<br/>web/plugin/lib/client.js"] -- "/api/ecogym/*" --> P["插件宿主端<br/>启停本地服务 / 远程令牌代理<br/>web/plugin/lib/index.js"]
  end
  subgraph eco["ecogym 宿主（Python，本地或 Colab/Linux）"]
    direction LR
    S["HTTP + SSE 服务<br/>service.py：ROUTES / Broadcaster"] --> CORE["后台线程<br/>进化循环 · 接力/束调度<br/>VEEL 归因 · 独立验证 · 导出"]
    CLI["命令行<br/>cli.py"] --> CORE
    CORE --> L[("$ECOGYM_HOME<br/>哈希链账本 · Harness 库 · 轨迹")]
  end
  subgraph run["每个会话（回合 / 评审 / 调研）"]
    direction LR
    SB["隔离沙箱（macOS sandbox-exec / Linux bwrap）<br/>DSH 无头会话 · 仅读写自身目录"] -- "会话令牌" --> GW["本机模型网关<br/>FIFO/AIMD 限流 · 卡顿记账"]
    SB -- "会话令牌" --> T["MCP 工具服务<br/>evaluate_local · submit<br/>screen_templates · check_candidate"]
    GW -- "换上真实密钥" --> M["模型提供方<br/>DeepSeek / OpenAI 兼容接口"]
  end
  dsh -- "服务令牌转发" --> eco
  eco -- "启动隔离会话" --> run
```

前后端接口与数据流细节见 [docs/architecture.md](docs/architecture.md)。

### 代码分层

```text
src/ecogym/
  kernel/       规范 JSON 与摘要、严格配置解析、SQLite 哈希链账本、密钥解析
  data/         数据集规格、表格加载、稠密时间网格、原子缓存
  task/         任务卡、<任务卡>:<实例> 引用、任务组
  protocol/     五段因果时间分区、隔离带、计分起点、朴素基线
  solvers/      求解器注册、岭回归、特征配方
  evaluation/   评分、块自助法、符号秩/t 多任务配对门控、Bench
  harness/      内容寻址 Harness 库、差异比较与检查；起点种子 seed/
  episodes/     内循环：macOS/Linux 沙箱、FIFO/AIMD 网关、MCP 工具、续跑、裁判与导出
  evolution/    外循环：loop · evolver · relay · beam · atlas · experience · playbook · pareto · discovery · verify · ensemble · evidence · fold
  arena/        参数级方法竞技：基线搜索、封存评测、确定性重放
  agents/       方法竞技 LLM 提案者
  domains/
    greenhouse/ 温室领域：AGC 2018/2019 规格、任务卡/套件、专家模型与领域知识
    microcosm/  微宇宙藻类群落领域：内嵌实验 CSV、15 天孔槽加载器、套件（含跨领域套件）、专家模型与知识
  web/          DSH 插件安装与远程代理配置；plugin/（宿主端 index.js + 单文件 React 面板 client.js）
  cli.py · service.py · report.py
```

单向依赖分层与「框架零领域名称」不变量由 [tests/ecogym/test_layers.py](tests/ecogym/test_layers.py) 强制校验。

### 状态与恢复

- **账本唯一事实源**：全部运行、回合、接力阶段、VEEL 经验与曝光登记均以事件落盘，所有视图按需从账本折叠重建。
- **随时中断与冻结计划续跑**：每代开始前写入冻结计划（含代码/数据/运行时测量身份 `measurement`）；中断恢复时复用摘要一致的已完成回合、仅补缺项；若环境或代码变更则在同一批候选下安全重跑。

---

## 使用

### DSH 面板与插件管理

| 页面 | 功能 |
| --- | --- |
| **进化** | 全部运行与诊断标签；运行详情含**概览**（正在进行、结论、KPI 条、按代进展/逐任务热图/回合轨迹、独立验证）、**每一代**（代内接力表、评审阅读与 VEEL 证据、候选变更与检查、逐任务回合、配对比较）、**版本与成绩**（演化谱系图、逐任务热力表、在任 Harness Diff）、**设置** |
| **回合** | 隐藏期逐格技能矩阵、本地双折检验与提交时间线、笔记、最终回复与完整多轮会话记录 |
| **专家** | 回复智能体留下的问题，或主动注入领域提示供后续回合与评审阅读 |
| **训练数据** | 后台一键导出多轮 SFT 线程、偏好对与经验笔记，在线预览统计与样本 |
| **任务 / 介绍** | 全部任务组、采纳门槛、领域任务切分时间线与工作流说明 |

<details>
<summary>插件安装、远程代理（Colab/Linux）与卸载</summary>

```bash
ecogym dsh install                          # 安装进 DSH web profile；--profile / --home 可指定路径
ecogym dsh status                           # 查看安装路径、Python 运行时与当前连接模式
ecogym dsh remote <URL> --token <TOKEN>     # 本地 DSH 面板一键代理连接远程 Colab/Linux 的 ecogym serve
ecogym dsh remote --off                     # 切回本机 ecogym 服务
ecogym dsh uninstall                        # 移除插件与配置
```

插件以链接方式安装：修改 `src/ecogym/web/plugin/lib/client.js` 后刷新页面生效；修改 Python 代码重启后端生效；修改 `index.js` 重启 DSH 生效。

</details>

### 命令行

```bash
ecogym suites                                       # 查看全部内置及跨领域任务组
ecogym models                                       # 检查可用模型路由与鉴权状态
ecogym episode run <任务>                           # 单独运行一个沙箱回合
ecogym evolve run --suite <任务组> [选项]           # 启动进化；--resume evo:<id> 中断续跑
ecogym evolve list | show evo:<id>                  # 运行列表与逐代详情
ecogym evolve finish evo:<id>                       # 提前结束运行并以当前在任版本作为最终版本
ecogym evolve check-adoptions evo:<id>              # 补做采纳封存期复核
ecogym evolve verify evo:<id> --holdout             # 在留出任务上独立验证
ecogym evolve verify evo:<id> --sealed validation   # 在封存期 validation 上独立验证
ecogym harness show <版本> | diff <A> <B>           # 查看或比较 Harness 版本差异
ecogym expert list | answer | note                  # 专家问答与领域提示
ecogym export --out <目录>                          # 导出 SFT / 偏好对 / 笔记训练数据
ecogym verify                                       # 校验账本哈希链与事件序号完整性
```

`evolve run` 常用选项：`--harness`（默认 `seed` 独立起步；传入 `latest` 续接最新采纳版本或填目录/摘要）、`--generations`、`--candidates`、`--beam-width`（`1–4`）、`--relay-stages`（`1–3`）、`--relay-candidates`（`0` 为自动，束进化下自动 ≥ `beam_width + 1`）、`--relay-batch`、`--repeats`、`--minutes`、`--tokens`、`--model`、`--evolver-model`、`--evolver-models`（评审模型轮换）、`--evolver-minutes`、`--concurrency`、`--retries`、`--outage-minutes`、`--method-research autonomous|internal|supplied`、`--local-selection walk_forward/1|best_local/1|rolling_blocks/1|single_window/1`、`--auto-fast-track`（默认开启）、`--template-fast-track`、`--early-prune`（默认开启）、`--reuse-incumbent`、`--use-prior-runs`（默认关闭）、`--check-adoptions`、`--label`。

### 服务接口与长时间运行

- **HTTP / SSE 服务**：`ecogym serve` 提供完整 JSON API 与共享广播 SSE 流（`GET /api/events`），接口表见 `src/ecogym/service.py` 的 `ROUTES`（`GET /api/routes`）；绑定非回环地址时强制要求 `--token`，全部 `POST` 请求须带 `X-Ecogym: 1`。
- **后台自启与故障等待**：macOS 支持 `ecogym dsh autostart on|status` 与 `caffeinate` 防休眠；勾选自动继续的运行在重启或模型服务故障恢复后自动续跑。
- **并发与限流建议**：单进程对同一上游主机默认最大在途并发 16（`ECOGYM_UPSTREAM_MAX_INFLIGHT`），遇 429/5xx 自动降额并按 AIMD 平滑恢复；Colab 8 核 High-RAM 环境推荐 `--concurrency 16`（相比 32 并发显著降低排队与 SSL 抖动）。

---

## 配置

| 环境变量 | 作用 | 默认值 |
| --- | --- | --- |
| `ECOGYM_HOME` | 账本、Harness 库、轨迹与导出根目录 | `~/.ecogym` |
| `ECOGYM_DATA_ROOT` | 外部领域数据根目录（AGC 温室 CSV） | `~/.ecogym/data` |
| `ECOGYM_RUNTIME_PYTHON` | 智能体与被评分程序使用的 Python | `$ECOGYM_HOME/runtime/python/bin/python` |
| `DEEPSEEK_API_KEY` | DeepSeek 官方接口密钥（也可配在 `$ECOGYM_CREDENTIALS_FILE` 或 DSH 凭据） | — |
| `ECOGYM_DSH_BIN` | `dsh` 可执行文件路径 | `PATH` 上的 `dsh` |
| `ECOGYM_THREADS` | 沙箱内数值库线程数与 `joblib` 进程数 | `1` |
| `ECOGYM_MAX_JUDGES` | 同时运行的宿主裁判子进程上限 | 本机 CPU 核数 |
| `ECOGYM_CHECK_WORKERS` | 评审 `screen_templates`/`check_candidate` 并行评测任务数 | 运行并发数 |
| `ECOGYM_UPSTREAM_MAX_INFLIGHT` | 单上游主机最大在途 LLM 调用数（过载自动收紧，最低 4） | `16` |
| `ECOGYM_SCRATCH` | 回合与评审会话临时沙箱工作目录 | `/private/tmp/ecogym` |

---

## 训练数据

`ecogym export --out <目录>` 直接从账本与轨迹生成多轮训练数据，路径自动脱敏为 `/workspace`，令牌与密钥替换为 `<redacted>`，且**留出验证回合绝不进入默认训练集**：

| 文件 | 内容 |
| --- | --- |
| `sft.jsonl` | 完整多轮对话样本（system / user / 推理与工具调用 assistant / tool 结果）；默认仅收通过质量与归属过滤的回合及有效评审会话，`--all` 全收并标 `meta.passes_filters` |
| `preferences.jsonl` | 同任务隐藏期成绩可信拉开 ≥ `--margin` 的 chosen / rejected 偏好对（默认同提示配对，`--cross-prompt` 可跨提示） |
| `notes.jsonl` · `episodes.jsonl` · `manifest.json` | 经验笔记、回合索引、汇总计数与过滤条件 |

---

## 方法竞技

参数级经典基线评测工具，全部预测由宿主确定性计算并支持逐事件重放：

```bash
ecogym describe greenhouse.agc2018.cucumber.climate@1
ecogym evaluate greenhouse.agc2018.cucumber.climate@1 --preset expert
ecogym run greenhouse.agc2018.cucumber.climate@1 --preset expert --proposer sweep
ecogym seal <run> --stage validation
```

---

## 扩展到新领域

新增一个生态预测领域只需在 `src/ecogym/domains/<领域名>/` 提供数据集规格、任务卡与任务组 TOML（可选自定义加载器、专家求解器与领域知识），**无需修改任何框架代码**。完整接入步骤见 [docs/new-domain.md](docs/new-domain.md)。

---

## 已知限制

- **沙箱与部署定位**：隔离沙箱支持 macOS（`sandbox-exec`，已验证至 macOS 27.2.1）与 Linux（`bwrap`，已在 Colab Ubuntu 验证）；DSH 已在 `0.2.2-rc.5` 上验证；服务定位为单机/单用户研究工作台（远程访问通过带 token 的代理完成）。
- **小样本统计分辨率**：在强模板平台期，真实增益常在 `+0.005 ~ +0.015` 之间；8 任务 2 重复（N=8 符号秩）配合 `k≤2` 终审可有效确认此类增益，4 任务套件仅适合大幅跃升验证。
- **快速通道版本的封存评测模式**：纯快速通道采纳、未跑智能体回合的版本在封存验收时会自动以隔离曝光键的 `template_direct` 模式直接评测其 `template/` 程序（记为 `scope = template_direct`）；若需按智能体完整回合轨迹做封存验证，则须经过至少一代智能体运行（例如最后一代默认回归智能体；留出验证始终照常运行）。
- **外部数据覆盖范围**：微宇宙数据已内嵌开箱即跑；温室领域需用户自行下载 AGC 2018/2019 公开数据集，其留出隔间与训练隔间共享天气日历（主要检验跨控制策略迁移，跨时期泛化由封存期验证）。

---

## 文档

| 文档 | 内容 |
| --- | --- |
| [Colab V1–V9 进化复盘与最终可交付版说明](reports/colab-evolution-review-and-delivery-2026-12-11.md) | V1–V8 原始归档数据与双域实跑定量解剖、两轮代码审阅 15 项修复总账及 V9 推荐启动配置 |
| [V8 逐回合轨迹与评审会话审计](reports/v8-trajectory-audit-2026-12-10/README.md) | 211 个 V8 真实轨迹回合与 10 次评审会话全量数据明细 |
| [可验证进化经验闭环（VEEL）设计](docs/evolution-experience-veel.md) | 4D 归因账本、谱系链、试验日志与防幻觉经验库架构说明 |
| [Harness 自进化设计](docs/evolution.md) | 内外循环、多任务比较、独立验证、训练数据、成本与历次实测分析 |
| [前后端架构](docs/architecture.md) | DSH 面板、宿主插件与服务分工、接口表及状态流 |
| [新增领域指南](docs/new-domain.md) | 数据集规格、任务卡、任务组与领域求解器接入 |
| [AI for AI 与 RSI 文献调研](docs/rsi-survey-2026-11.md) | Harness 自进化、经验记忆、评测统计与轨迹训练文献逐条对照 |
| [温室专家模型研究](docs/greenhouse-forecasting-study-2026-10-28.md) | 内置温室专家基线模型来历 |
| [变更记录](CHANGELOG.md) | 每个版本与可交付里程碑的详细改动记录 |

---

## 开发与验证

```bash
make test                                              # 运行全部单元测试（当前宿主机实测 558 tests OK；缺外部 AGC 数据时自动跳过对应项）
make lint                                              # uvx ruff@0.16.7 check src tests（0 错误）
node --check src/ecogym/web/plugin/lib/client.js       # 面板单文件语法检查（另含 Node.js 无头虚拟 DOM 回归测试）
uv lock --check --offline                              # 校验依赖锁文件与包元数据一致
```

`ecogym` 是 EcologyRSI-DSH 0.10.33 的彻底重写版本，`tests/ecogym/golden/` 保留了 0.10.33 生成的金标准数据，`test_parity.py` 持续校验两份温室数据集的全部列、分区边界、逐格基线、计分起点以及专家/recipe 种子的逐格 RMSE（误差 `< 1e-12`）。

---

## 许可

版权所有 © 2026 EcologyRSI contributors，保留所有权利。见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
