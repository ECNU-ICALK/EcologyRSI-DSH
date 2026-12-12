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
- [实测结果](#实测结果)：双域自主进化实测与温室长期封存期验证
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

一句话概括我们在做的事情：**给智能体一个生态系统的历史观测，让它写出严格因果的预测程序来预测未来若干步的关键生态指标；再在防泄漏的「时间 × 任务」双重划分上，用相对朴素基线的误差降幅（`skill`）与严格统计检验，评判每一代进化出的 Harness 是否真正更强、能否跨工况与跨时间泛化。**

具体到单次预测任务长什么样：
- **温室气候**：给定某参赛团队隔间截至当前小时 `t` 的过去 48 小时室内传感器、共享室外气象与控制设定值，预测未来 **`1 / 6 / 24` 小时**的室内气温、相对湿度和 CO₂ 浓度。
- **微宇宙藻类群落**：给定 24 孔板中某微藻群落截至第 `t` 天的过去 2 天各物种密度、Day 0 接种配方、培养环境处理与预定稀释日程，预测未来 **`1 / 2 / 3` 天**各活跃藻种的对数密度。

### 1. 我们目前用到哪些数据集（2 大领域、4 份数据集）

当前内置 **2 个生态预测领域、4 份真实实验数据集**，覆盖**小时级受控物理微气候**与**日级多物种群落动态**两类生态时间序列问题：

| 数据集 ID（领域） | 来源与获取 | 步长与时长 / 规模 | 实例（Episode）构成 | 预测目标 × 时距（计分格） | 输入特征与排除列 |
| --- | --- | --- | --- | --- | --- |
| **`agc_cucumber_2018`**<br>温室气候 | Wageningen [AGC 2018 黄瓜挑战赛](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)（需自行下载） | `1h`（5 分钟/日/周表聚合）<br>`2018-08-14 ~ 12-07`<br>约 115 天，每隔间 `2,754` 行 | **5 参赛隔间**（`AiCU`、`DeepGreens`、`Croperators`、`Sonoma`、`iGrow`）+ 1 个 `Reference(Growers)` 外部对照（排除优化） | **3 目标 × 3 时距 = 9 格**<br>气温（°C）、相对湿度（%）、CO₂（ppm）；`h = 1, 6, 24h` | 23 列可用外生输入；**9 列 `outcome`（产量/产值/能耗/用水/人工）绝不作输入** |
| **`agc_tomato_2019`**<br>温室气候 | Wageningen [AGC 2019 番茄挑战赛](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)（需自行下载） | `1h`（5 分钟/日/周/双周表聚合）<br>`2019-12-16 ~ 2020-05-29`<br>约 166 天，参赛隔间各 `3,983` 行 | **5 参赛隔间**（`AICU`、`Automatoes`、`Digilog`、`IUACAAS`、`TheAutomators`）+ 1 个 `Reference` 外部对照（排除优化） | **3 目标 × 3 时距 = 9 格**<br>同上（冬春补光季，跨季漂移更强） | 37 列可用外生输入（新增 5 分钟根区含水量/EC、双周水肥化验）；**13 列 `outcome`（产量/品质/能耗/总用电/净用水）绝不作输入** |
| **`microcosm_algae_b1_2026`**<br>微宇宙藻类群落 | 2026 淡水微藻微宇宙实验 **Block 1**（**已内嵌，开箱即跑**） | `1d`；每工况 **42 孔 × 12 天**（`504` 有效行；15 天槽位含 3 天 `NaN` 间隔，稠密网格 `627` 天行） | 温度（25/35 °C）× 光强（L0/9ND）× 磷（1%/100% WC）共 8 环境，按高低磷配对成 **4 工况**：`B1_T25_L0`、`B1_T25_L9`、`B1_T35_L0`、`B1_T35_L9` | **5 物种 × 3 时距 = 15 格**<br>5 种微藻 `log₁₀(1 + 原始计数)`；`h = 1, 2, 3d` | 21 列可用外生输入（群落总对数密度、稀释日程、环境处理、丰富度与各藻种 Day 0 接种占比）；无排除列 |
| **`microcosm_algae_b2_2026`**<br>微宇宙藻类群落 | 2026 淡水微藻微宇宙实验 **Block 2**（**已内嵌，开箱即跑**） | `1d`；每工况 **40 活跃孔 × 12 天**（`480` 有效行，稠密 `597` 天行；约 `3.4%` 采图失败记为 `NaN`） | 光色（红/蓝/红+蓝）× 氮 × 磷（12 环境，按高低磷配对为 6 工况：`B2_RD/BU/RB_N001` 与 `N100`）+ 白光光强梯度（4 环境，配对为 `B2_WT_L0_L3`、`B2_WT_L6_L9`）共 **8 工况** | **4 活跃物种 × 3 时距 = 12 格**<br>Block 2 为 4 种活跃微藻 `log₁₀(1 + cells/mL)`（S3 未生长已排除）；`h = 1, 2, 3d` | 20 列可用外生输入（与 Block 1 对应，不含 S3 接种占比）；无排除列 |

**两类生态问题的核心特点与预测难点：**

- **温室小气候（AGC 2018 & 2019）**：各参赛团队用不同控制策略（供暖、通风、补光、CO₂ 补给设定值 `action`）独立管理各自温室隔间，同一赛季共享室外天气日历。加载时为低频表自动叠加可用性延迟（日频延迟 `24h`、2018 周频延迟 `168h`、2019 周/双周频延迟 `24h`），杜绝提前读取当日/当周汇总（2019 赛季因欧洲夏令时跳表在 `2020-03-29 02:00` 缺 1 小时）。核心难点在于**强 24 小时昼夜周期与明显跨季漂移**（如番茄从 12 月寒冬补光到 5 月暮春开窗通风）。
- **微宇宙淡水微藻群落（2026 Block 1 & Block 2）**：在 24 孔板中培养 5 种淡水微藻——`SYNWSP`（聚球藻/蓝藻）、`CHLRE`（莱茵衣藻）、`GOLLO`（多芒藻，Block 2 未生长）、`SCESP`（栅藻）与 `CHLVU`（普通小球藻）。每个环境含 **21 种群落组合**（5 单培养、10 双培养、5 四物种、1 五物种；Block 2 排除 S3 单种孔后剩 **20 个活跃群落**），每工况配对 **2 个环境**（Block 1 与 Block 2 光色×氮工况均配对 `P = 1% / 100% WC`；Block 2 白光梯度配对相邻减光等级 `L0+3ND` 与 `6ND+9ND`，均在 `25°C, N=100%, P=100%`）。核心机制与难点包括：
  1. **Day 6 → Day 7 预定 25 倍稀释传代**：第 6 天采样后取 500 µL 旧培养液转入 12 mL 新培养基，第 7 天密度断崖下跌并进入再生长期；稀释日程（`dilution_next_1d` 等）在起点严格已知；
  2. **接种结构零与种间竞争**：未接种物种在孔内恒为 `0`，共存物种存在资源竞争与拥挤效应；Block 2 另有约 `3.4%`（`129/3,840` 孔天）显微采图失败记为 `NaN`；
  3. **15 天孔槽防穿越设计**：每个 12 天孔轨迹后强制插入 3 天 `NaN` 隔离带（与最大预测时距 `h = 3` 匹配），既杜绝跨孔读取或预测，又使五段切分严格落在完整孔边界上。

---

### 2. 训练、验证与测试划分情况（时间 × 任务双重防泄漏）

ecogym 同时在**时间/轨迹维度**（单个任务内部）与**任务/工况维度**（套件中不同隔间或实验条件之间）做双重隔离，避免“用未来预测过去”或“在测试工况上过拟合 Harness”。

#### 维度 A：单个任务内部的时间 / 轨迹划分（五段严格因果切分）

每个任务按时间先后切分为 **5 个互不重叠的阶段**，相邻阶段之间强制留出**防泄漏隔离带（`embargo` ≥ 最大预测时距：温室 `24h`，微宇宙 `3d`）**；同一数据集的全部优化隔间共享公共切分日历，确保 A 隔间的测试日期绝不会落在 B 隔间的训练期内：

```mermaid
flowchart LR
  subgraph vis["研究智能体可见（本地开发与调优）"]
    direction LR
    S1["① calibration_fit<br/>拟合期<br/>（后段留出内部早折 calibration_pre）"]
    S2["② calibration_uq<br/>本地检验期<br/>（evaluate_local / submit）"]
    S1 -- "隔离带" --> S2
  end
  subgraph hid["仅宿主可见（外循环进化）"]
    S3["③ model_selection<br/>隐藏期<br/>（正式回合得分与采纳门控）"]
  end
  subgraph sea["进化结束前无人可见（一次性封存验收）"]
    direction LR
    S4["④ validation<br/>封存验证期<br/>（跨时间泛化验证）"]
    S5["⑤ final_test<br/>封存终测期<br/>（validation 验收后开启）"]
    S4 -- "隔离带" --> S5
  end
  S2 -- "隔离带" --> S3 -- "隔离带" --> S4
```

**五阶段与传统机器学习「训练 / 验证 / 测试」的对应关系：**

| 阶段名称 | 传统 ML 角色 | 谁可见 | 主要用途 | 评测时程序拟合数据范围 |
| --- | --- | --- | --- | --- |
| **`calibration_fit`**（拟合期） | **本地训练集** | 研究智能体 | 基础拟合、选定朴素基线与归一化尺度；后段划出内部早折 `calibration_pre`（前 55% + 隔离带之后） | 基础拟合集（评测 `calibration_pre` 时拟合 `t < pre_start`） |
| **`calibration_uq`**（本地检验期） | **本地验证集** | 研究智能体 | 回合内 `evaluate_local` / `submit` 及外循环模板快筛主窗口 | 该期开始前全部历史行（`t < uq_start`，含拟合期及紧随隔离带行） |
| **`model_selection`**（隐藏期） | **进化期验证集** | **仅宿主裁判** | 宿主正式打分、外循环代际配对比较与 Harness 采纳门控 | 该期开始前全部可见历史（`t < ms_start`，含前两段及其间行） |
| **`validation`**（封存验证期） | **封存独立测试集 1** | 验收前无人可见 | 进化结束后一次性验收跨时间 / 跨季节泛化（一次性曝光锁） | 该期开始前全部历史（`t < val_start`，含前三段及其间行） |
| **`final_test`**（封存终测期） | **最终锁定测试集** | 最终验收前无人可见 | 须先完成 `validation` 验收后一次性开启的最终测试 | 该期开始前全部历史（`t < test_start`，含前四段及其间行） |

> 注：以上「该期开始前全部历史（`t < stage_start`）」适用于所有智能体提交程序、模板及等历史专家基准 `expert_equal_history`（绝不含被评阶段及之后的任何行）；内置经典预设 `recipe_seed`、`expert`（及 `ecogym run` 方法竞技）为控制历史长度，始终仅在 `calibration_fit` 上拟合。

**各数据集五段实测切分规模：**

（温室按名义日历比例 `21% / 9% / 30% / 20% / 20%` 切分，扣除 4 段隔离带共 `94` 个观测小时后，实际各段占比与精确小时/合格起点数如下；其中 AGC 2018 `AiCU` 与 AGC 2019 `AICU` 均已与 `tests/ecogym/golden/` 精确校验一致）

| 阶段 | 温室黄瓜 2018（`AiCU`，`embargo=24h`） | 温室番茄 2019（`AICU`，`embargo=24h`） | 微宇宙 Block 1（`embargo=3d`） | 微宇宙 Block 2（`embargo=3d`） |
| --- | --- | --- | --- | --- |
| **`calibration_fit`** | `576h`（`20.9%`）· `08-14 ~ 09-07`<br>`449` 起点（早折 `124` 起点） | `836h`（`21.0%`）· `12-16 ~ 01-19`<br>`765` 起点（早折 `283` 起点） | **10 完整孔**（5 群落）<br>`120` 有效行 / `80` 起点（早折 `32`） | **10 完整孔**（5 群落）<br>`120` 有效行 / `50–69` 起点（早折 `17–31`） |
| **`calibration_uq`** | `225h`（`8.2%`）· `09-08 ~ 09-17`<br>`154` 起点 | `336h`（`8.4%`）· `01-20 ~ 02-03`<br>`265` 起点 | **6 完整孔**（3 群落）<br>`72` 有效行 / `48` 起点 | **8 完整孔**（4 群落）<br>`96` 有效行 / `54–64` 起点 |
| **`model_selection`** | `804h`（`29.2%`）· `09-18 ~ 10-21`<br>`683` 起点 | `1,172h`（`29.4%`）· `02-04 ~ 03-24`<br>`1,101` 起点 | **12 完整孔**（6 群落）<br>`144` 有效行 / `96` 起点 | **8 完整孔**（4 群落）<br>`96` 有效行 / `38–59` 起点 |
| **`validation`** | `527h`（`19.1%`）· `10-23 ~ 11-13`<br>`406` 起点 | `772h`（`19.4%`）· `03-25 ~ 04-26`<br>`651` 起点 | **8 完整孔**（4 群落）<br>`96` 有效行 / `64` 起点 | **8 完整孔**（4 群落）<br>`96` 有效行 / `44–64` 起点 |
| **`final_test`** | `528h`（`19.2%`）· `11-15 ~ 12-07`<br>`407` 起点 | `773h`（`19.4%`）· `04-27 ~ 05-29`<br>`702` 起点 | **6 完整孔**（3 群落）<br>`72` 有效行 / `48` 起点 | **6 完整孔**（3 群落）<br>`72` 有效行 / `34–48` 起点 |

> **关键防泄漏机制**：
> - **合格计分起点对齐**：每个阶段内仅对满足「前方在当前分区内拥有完整目标历史（温室 `history_steps=48h`、微宇宙 `2d`，`history_scope="partition"`）且全部目标 × 时距未来真值有限」的起点计分，所有方法共享完全一致的起点集合。
> - **微宇宙零切孔与群落泛化**：Block 1 每工况的 42 孔为 **21 种互不相同的物种组合 × 2 磷水平**（同一群落的高低磷两孔紧邻并同属同一阶段），按物种与丰富度平衡划入五段完整孔槽（`5/3/6/4/3` 群落，**零切孔**），五段之间物种组合互不重叠，天然检验对未见过群落组合的泛化；Block 2 每工况的 40 活跃孔为 **20 个活跃群落 × 2 配对环境**（`5/4/4/4/3` 群落，同样零切孔，因排除未生长的 S3 涵盖 15 种活跃物种集合及不同初始接种占比）。内部早折 `calibration_pre` 按 `calibration_fit` 前 55% + 隔离带切出，微宇宙中仅后 4 个完整孔贡献早折计分起点。
> - **严格因果流式评测（`causal_stream/2`）**：被评程序先在目标阶段开始前的历史数据上 `fit`，随后宿主逐时刻发送该阶段的观测并索取预报；程序运行在无网络隔离沙箱中，物理上无法窥见未来观测。

#### 维度 B：任务套件的训练任务与留出测试任务划分

一次 Harness 进化只在套件的**训练任务（`train`）**上反复迭代；进化结束后，再在从未参与训练的**留出任务（`holdout`）**上通过 `ecogym evolve verify --holdout` 做一次性独立验证（检验跨控制策略 / 跨环境胁迫工况的迁移能力）：

| 任务套件 ID | 领域与划分规模 | 训练任务明细（`train`） | 留出测试任务明细（`holdout`） | 重复与采纳检验 | 数据来源 |
| --- | --- | --- | --- | --- | --- |
| `greenhouse.wide.climate@2` | 温室气候（推荐）<br>**8 训练 / 2 留出** | 黄瓜 2018：`AiCU`、`DeepGreens`、`Croperators`、`iGrow`<br>番茄 2019：`AICU`、`Automatoes`、`Digilog`、`TheAutomators` | 黄瓜 2018：`Sonoma`<br>番茄 2019：`IUACAAS` | `repeats = 2`<br>符号秩（95%） | AGC 2018 + 2019 |
| `microcosm.community@1` | 微宇宙群落（推荐）<br>**8 训练 / 4 留出** | B1：`B1_T25_L0`、`B1_T35_L0`、`B1_T25_L9`<br>B2：`B2_RD_N100`、`B2_RD_N001`、`B2_BU_N100`、`B2_RB_N001`、`B2_WT_L0_L3` | B1：`B1_T35_L9`（高温强减光双胁迫）<br>B2：`B2_BU_N001`、`B2_RB_N100`、`B2_WT_L6_L9` | `repeats = 2`<br>符号秩（95%） | **已内嵌（开箱即跑）** |
| `ecology.cross_domain@1` | 均衡跨领域<br>**8 训练（4 温室 + 4 微宇宙）/ 6 留出** | 温室：黄瓜 `AiCU`/`DeepGreens`、番茄 `AICU`/`Automatoes`<br>微宇宙：B1 `T25_L0`/`T35_L0`、B2 `RD_N100`/`BU_N001` | 温室：黄瓜 `Sonoma`、番茄 `IUACAAS`<br>微宇宙：B1 `T35_L9`、B2 `RB_N100`/`WT_L0_L3`/`WT_L6_L9` | `repeats = 2`<br>符号秩（95%） | AGC + 内嵌微宇宙 |
| `ecology.all@1` | 全领域联合<br>**16 训练 / 6 留出** | 合并 `greenhouse.wide.climate@2` 全部 8 温室 + `microcosm.community@1` 全部 8 微宇宙训练任务 | 合并两者全部 6 个留出任务（温室 2 + 微宇宙 4） | `repeats = 1`<br>符号秩（95%） | AGC + 内嵌微宇宙 |
| `greenhouse.climate@1` | 温室气候（轻量）<br>**4 训练 / 6 留出** | 黄瓜 `AiCU`/`DeepGreens` + 番茄 `AICU`/`Automatoes` | 黄瓜 `Croperators`/`Sonoma`/`iGrow` + 番茄 `Digilog`/`IUACAAS`/`TheAutomators` | `repeats = 2`<br>t 区间（95%） | AGC 2018 + 2019 |

> 另保留历史套件 `greenhouse.wide.climate@1`（与 `@2` 相同 8/2 划分，采用 `repeats = 1` 与 t 区间，已被 `@2` 取代，仅用于旧运行续跑复核）。**防跨套件留出泄漏**：`verify_holdout` 会沿账本追溯种子及全部祖先 Harness 的训练历史（`holdout_leakage`），若任一祖先曾在当前套件的留出任务上训练过，直接拒绝验证。

---

### 3. 评测指标与判定标准

ecogym 的评测体系分为三层，从单任务预测打分、回合内防过拟合本地选拔，到外循环多任务进化采纳与独立验收，全过程由宿主确定性计算（无大模型主观打分）。

#### 第一层：单任务预测核心指标（`score` = 加权平均相对技能）

1. **先在 `calibration_fit` 上逐格选定朴素基线（`select_baselines`）**：
   每个「目标 × 时距」格在 `calibration_fit` 上比较**持续性基线** `ŷ(t+h) = y(t)` 与**季节基线** `ŷ(t+h) = y(t+h-S)`（仅当 `h ≤ S` 因果可用，且季节 RMSE 严格低于持续性超过 `1e-12` 时入选）：
   - **温室（`S = 24h`）**：按隔间在 `calibration_fit` 上逐格择优；`h = 24` 时持续性与昨日同时刻等价，按平局规则固定取持续性；典型结果（如 AGC 2018 `AiCU`）为 `1h`、`24h` 选持续性 `y(t)`，`6h` 选 24 小时季节值 `y(t-18)`；
   - **微宇宙（`S = 1d`）**：无昼夜周期，全部计分格均采用持续性 `y(t)`。
2. **物理裁剪、对称 RMSE 技能与覆盖率扣分**：
   所有预测先裁剪至目标物理有效区间（气温 `[-10, 60]°C`、相对湿度 `[0, 100]%`、CO₂ `[0, 5000] ppm`、微藻对数密度 `[0, 8]`），随后在模型给出有限预测的同一批 `n_c` 个起点上计算 `RMSE_模型` 与 `RMSE_基线`：
   ```text
   skill_c     = (RMSE_基线 - RMSE_模型) / max(RMSE_模型, RMSE_基线)    ∈ [-1, 1]（分母 ≤ 1e-12 时取 0）
   objective_c = q_c × skill_c + (1 - q_c) × (-1)                        （覆盖率 q_c = n_c / eligible_c；n_c = 0 取 -1）
   score       = Σ_c (w_c × objective_c) / Σ_c w_c                       （各目标等权并均分到各时距）
   ```
   - **权重分配**：温室 3 目标 × 3 时距 = **9 格各占 `1/9`**；微宇宙 Block 1 为 5 物种 × 3 时距 = **15 格各占 `1/15`**；Block 2 为 4 活跃物种 × 3 时距 = **12 格各占 `1/12`**。
   - **防作弊设计**：缺测/NaN 起点按最差罚分 `-1` 计入（防止只预测简单时刻刷分）；分母取 `max(RMSE_模型, RMSE_基线)` 使技能严格有界于 `[-1, 1]`，单个极端崩溃格不会把总分拉向 `-∞`。
3. **直观读懂分数（`score` / `skill`）**：

   | 分数值 | 物理含义（100% 覆盖时） |
   | --- | --- |
   | **`+1.00`** | 完美预测（`RMSE_模型 = 0`） |
   | **`+0.40`** | 预测误差（RMSE）比朴素基线**降低 40%**（如微宇宙进化版约 `0.40+`） |
   | **`+0.20`** | 预测误差（RMSE）比朴素基线**降低 20%**（如温室进化版约 `0.20+`） |
   | **`0.00`** | 与朴素基线（持续性 / 24h 季节值）打平 |
   | **`-0.20`** | 比朴素基线差（`RMSE_模型 = 1.25 × RMSE_基线`） |
   | **`-1.00`** | 未提交有效预测、覆盖率为 0 或数值崩溃 |

4. **附带诊断指标与内置参照基准**：
   - 每次裁判报告同时输出逐格 `RMSE`、`baseline_rmse`、`MAE`、`Bias`、`nRMSE`（除以 `calibration_fit` 目标标准差）、`coverage`、物理裁剪次数 `clipped`，以及保留时间自相关的 **95% 时间块自助法区间**（温室 24 小时 = 1 天块，微宇宙 5 天块，单任务 1000 次重抽样）。
   - **参照基准**：`naive`（恒为 `0.0000`）；`recipe_seed`（按任务配置的岭回归基线——温室用目标滞后+24h 季节/昼夜特征，微宇宙用目标滞后+稀释/培养日程/拥挤/磷特征，均仅在 `calibration_fit` 拟合）；`expert`（人工领域专家先验模型，仅在 `calibration_fit` 拟合）；**`expert_equal_history`（等历史专家基准）**——同一专家模型改用与智能体提交程序完全相同的被评阶段前全部历史拟合，是最公平的专家对照线（温室 8 训练隔间隐藏期 `0.1464`，微宇宙 8 训练工况隐藏期 `0.4055`）。

#### 第二层：内循环本地防自欺选拔（`walk_forward/1`）

为防止研究智能体反复调用 `evaluate_local` 过拟合仅 1–2 周的 `calibration_uq`，提交程序必须同时通过三道双折前滚门槛，否则宿主保底保留起始模板：

- **完整覆盖与有效替换门槛**：100% 覆盖全部计分格，且 `calibration_uq` 相对起始程序增益 ≥ 有效替换门槛（常规 `0.02`，强模板按剩余空间平滑放宽至最低 `0.008`；前 `3` 次不同代码健康检验免费，超出后每次 `+0.0025` Ladder 防刷分惩罚，上限 `+0.015`）；
- **3 子窗一致性**：将 `calibration_uq` 顺序分为 3 个子窗，任一子窗退化不超过 `-0.025`（极小样本子窗 `< 35` 起点按 `1/√n` 自适应放宽至最多 `-0.045`）；
- **早折前滚与时距护栏**：在 `calibration_fit` 内部切出的更早因果折 `calibration_pre` 上增益 `≥ 0.0`（若近期增益 `≥ 2×` 有效门槛且双折均增 `≥` 有效门槛，容忍有界微噪 `≥ -0.015`），双折均增 `≥ 75%` 有效门槛，且近期折及双折平均任一时距退化 `≤ 0.05`。

#### 第三层：外循环进化采纳门控与独立验证指标

| 判定场景 | 通过条件（全部满足才采纳 / 判定显著提升） |
| --- | --- |
| **常规进化采纳**<br>（`compare_suite`） | ① 全部训练任务平均增益 **`delta > min_delta`**（默认 `0.005`）；<br>② 各任务增益的 **95% 区间下限 `> 0`**（等价单侧 2.5%，同轮 `k` 个候选按 **Bonferroni** 校正为 `1 - 0.05/k`；推荐 8/16 任务套件用**精确 Wilcoxon 符号秩 / Hodges-Lehmann 区间**，4 任务套件用**配对 t 区间**，1–2 任务用共享日历块的层级自助法区间）；<br>③ **单任务否决**：无任一训练任务可信退化超过 **`task_cap = 0.03`**（单任务 95% 区间上限 `< 0` 且 `-delta > 0.03`；随机智能体回合须双方均有 `≥ 2` 次重复才触发否决，确定性模板对比 1 次即生效）。 |
| **快速通道确定性采纳**<br>（`pareto_improvement`） | 纯 `template/` 确定性对比（无智能体方差）、且无任务/时距否决时，满足以下任一分支即采纳：<br>① `delta > min_delta` 且全任务无退化超过 `0.0005`；<br>② 区间下限 `> 0`、`delta > max(0.001, 0.2 × min_delta)` 且全任务无退化超过 `0.002`（用于强模板平台期的全任务帕累托微步推进）。 |
| **独立验收**<br>（`--holdout` / `--sealed`） | 进化结束后将最终版本与起点版本一次性配对检验（同条件每版本仅评一次）：<br>① **`--holdout`（留出任务）**：每版本每留出任务跑 1 回合（不触发双重复单任务否决）；当留出任务 `< 3`（如 `greenhouse.wide.climate@2` 的 2 留出隔间）时自动采用共享日历**块自助法区间**，当任务数不足以支持 95% 符号秩检验（如 `microcosm.community@1` 的 4 留出工况，`2⁻⁴ = 0.0625 > 0.025`）时自动退回**配对 t 区间**；<br>② **`--sealed`（封存期 `validation` → `final_test`）**：覆盖全套件全部任务（含留出任务，故完整验收须先跑完 `--holdout`），`final_test` 复用 `validation` 所评程序；纯快速通道采纳且无智能体回合的版本自动通过隔离曝光键的 `template_direct` 模式直接评测其 `template/`。 |

---

## 实测结果

成绩统一按上文第一层指标定义，为各「目标 × 时距」格相对朴素基线的平均技能（`0` 等同朴素预报，`+0.2` 表示误差较朴素基线降低约 20%，`+0.4` 约降低 40%）。

### 1. 双域最新 Colab 自主进化实测（2026-12，独立 `seed` 起点）

| 领域与任务套件 | 代表运行 ID | 配置与回合规模 | 起点 → 最终隐藏期均分 | 模板直评隐藏分 | 进化轨迹与关键机制发现 |
| --- | --- | --- | --- | --- | --- |
| **温室气候**<br>`greenhouse.wide.climate@2` | `evo:f517a068ef03`<br>（Colab V4） | 2 阶段接力 + 自动快速通道，`k≤2` 终审；**468 回合**（Gen 0–7） | `0.1602` → **`0.2067`**<br>（相对 Gen 1 在任 **`+0.0629`**，**3 次正式采纳**；等历史专家基准 `0.1464`，原 `calibration_fit` 参照 `0.1395`） | `0.0000` → **`0.2067`** | Gen 1 `g1b` 采纳 **`+0.0507`**（8/8 全胜 → `0.1945`）→ Gen 4 `g4a` 采纳 **`+0.0132`**（7/8 胜 → `0.2032`，keep 93.75%）→ Gen 5–6 自动快通零方差微步打磨 → Gen 7 `g7a` 以 **`+0.0041` `pareto_improvement`**（8/8 全胜，keep 100%）登顶 |
| **微宇宙藻类群落**<br>`microcosm.community@1` | `evo:0ecf11c10dd9`<br>（Colab V8） | 单段全量 + 独立 `seed` 起点；**113 回合**（Gen 0–3 完结） | `0.3581` → **`0.4033`**（正式采纳 G2a，净增 **`+0.0452`**；未采纳候选 `g3a` 达 `0.4256`，6/8 任务为正，下限 `-0.00080` 跨 0；等历史专家基准 `0.4055`，原 `calibration_fit` 参照 `0.3216`） | `0.0000` → **`0.3951`**（G2a 采纳模板；未采纳 `g3a` 模板 `0.4186`） | 基于 `knowledge.md` 提供的 12 天孔轨迹、Day 6→7 稀释、接种结构零与磷因子背景说明，自主建模并组合实现孔槽分段、稀释跳变响应、结构零门控、跨目标池化与磷营养（`P=1` vs `P=100`）分异特征；`g3a` 解禁磷特征后在 6/8 任务为正（下限 `-0.00080` 跨 0，未采纳） |

> **关键对照组实证（Bonferroni 检验力保护）**：在温室实跑中，`Colab V2`（`evo:bf0c6c988b25`，`k=4` 终审，468 回合）共 16 个候选即便按 `k=2` 折算，符号秩区间下限仍全为负（0/4 采纳，不能单独归因于 `k=4` 悬崖）；真正体现 `effective_relay_finalists` 收紧至 `k≤2` 带来检验力保护的实证来自 `Colab V3` G1a（`evo:49ad7dfb2550`，首代即采纳 `+0.0375` → `0.1865`）、`Colab V4` G4a（`evo:f517a068ef03`，7/8 正任务采纳 `+0.0132` → `0.2032`，全运行 3 次正式采纳登顶 **`0.2067`**）以及 `Colab V8` 微宇宙 G2a（`evo:0ecf11c10dd9`，正式采纳至 **`0.4033`**）。完整 V1–V9 多代数据复盘与 V8 逐轨迹根因闭环见 [Colab V1–V9 进化复盘与最终可交付版说明](reports/colab-evolution-review-and-delivery-2026-12-11.md)。

### 2. 温室气候长期封存期验证（本地 4 次接续运行，800+ 回合）

在进化全过程任何人都看不见的封存 `validation` 期（全部 10 个隔间，方括号为增益 95% 区间）上，连续 3 次接续进化将封存期成绩从 `0.093` 稳步提升至 **`0.175`**，每一步区间均严格大于 0；第 4 次运行第 9 代训练隔间隐藏期达 **`0.218`**（同期补齐全部历史的人工专家参照为 `0.146`）：

| 运行 | 代数 | 训练隔间 | 每次采纳的隐藏期增益 | 留出隔间 | 封存 `validation`（10 隔间） |
| --- | ---: | ---: | --- | --- | --- |
| 1 | 2 | 4 | `+0.075` | 6 个：`0.109 → 0.171` | `0.093 →` **`0.150`** (`+0.057 [+0.028, +0.086]`) |
| 2 | 2 | 8 | `+0.014` | 2 个：`0.170 → 0.190` | `0.150 →` **`0.166`** (`+0.016 [+0.005, +0.027]`) |
| 3 | 7 | 8 | `+0.007`、`+0.006` | 2 个：`0.190 → 0.216` | `0.166 →` **`0.175`** (`+0.009 [+0.0003, +0.018]`) |
| 4 | 9 | 8 | `+0.010`、`+0.011`、`+0.005` | 未运行 | 3 次采纳训练隔间封存复核均 > 0（`+0.011`、`+0.014`、`+0.004`） |

> 详细历史过程、版本协议差异与审计说明见 [docs/evolution.md](docs/evolution.md) 第 5、14、19–29 节。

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
