# EcologyRSI-DSH · ecogym

**让大模型研究智能体在生态预测任务上自主做研究，并在严格统计检验与可验证经验闭环下，一代代进化它的工作方式（Harness）。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![Domains: 5 Ecological Domains](https://img.shields.io/badge/domains-5%20Ecological%20Domains-0e8a16)
![Tests: 900+ passed](https://img.shields.io/badge/tests-900%2B%20passed-2ea44f)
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
- **五大内置生态领域（微宇宙开箱即跑，15 个任务套件）**：框架代码严格零领域硬编码，内置**温室气候**（AGC 2018/2019）、**微宇宙藻类群落**（内嵌 CSV 零下载开箱即跑）、**淡水水域 Aquatics**（USGS 连续小时河流 + NEON EFI 湖河/NOAA GEFS）、**水文水库 Hydrology**（ResOpsUS + Caravan/CARS）与**污水处理生物反应器 Bioreactor**（Jena WWTP 曝气控制，原生 LODO 零样本留出域）五大领域及多域 LODO 联合套件。
- **v2 可控生态世界模型与多域进化门控（v1 零破坏）**：完整保留全部 v1 数据集与 `@1` 基准（`ecogym.frame/1` 与 `tests/ecogym/golden/*.json` SHA-256 金标准逐位锁定），新增统一世界模型范式（`当前状态 + 未来控制序列 known_future -> 未来状态`），支持 3D `vintages` 预报账本、零泄漏边界掩码、目标时刻/`interval_any` 分层、反事实探针、失效/未通知控制压测、物理/生态不变量诊断与 TSFM `col_{ci}` 协变量键对齐；外循环同步接入 **`SuiteGates` 探针与诊断违约硬门控**（`require_probes` / `max_diagnostic_violation_rate`）、**多域动态 `data_atlas.md`（含可见集 `known_future` 探查）**，以及 **Mode B 跨领域独立模型每任务 `season_steps` 与角色语义 + `fit_future` 特征表示**。
- **跨平台隔离沙箱与 Colab 远程代理**：支持 macOS `sandbox-exec` 与 Linux `bwrap` 隔离沙箱；所有模型调用经本机网关转发（支持 FIFO 排队、AIMD 429 退避、精确 `lost_seconds` 卡顿记账与超时重跑），真实密钥绝不进入沙箱；支持 `ecogym dsh remote` 直连远程 Colab/Linux `ecogym serve`。
- **哈希链账本与可视化诊断面板**：全部事件写入只追加、带哈希链的 SQLite 账本（`ecogym verify` 同时检测哈希篡改与序号空缺），支持随时中断与冻结计划续跑；DSH 面板提供按代曲线、逐任务热图、回合轨迹、代内接力表、版本谱系与实时进度视图。

---

## 目录

- [数据集、划分与评测指标](#数据集划分与评测指标)：5 大领域 12 份数据集（4 份 v1 预测 + 8 份 v2 可控世界模型）、15 个任务套件、双重防泄漏划分与三层门控
- [实测结果](#实测结果)：双域自主进化实测、v1 外部基线（124 项）与 v2 可控世界模型 L4 外部基线（118 项）及反事实探针实证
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

### 1. 内置数据集（5 大领域、v1 预测 + v2 可控世界模型，共 12 份）

#### 1.1 v1 生态时间序列预测数据集（SHA-256 金标准逐位锁定，零破坏）

| 数据集 ID（领域） | 获取与步长 / 规模 | 实例（Episode） | 预测目标 × 时距（计分格） | 核心机制与难点 |
| --- | --- | --- | --- | --- |
| **`agc_cucumber_2018`**<br>温室气候 | [AGC 2018](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)（需下载）<br>`1h`，115 天（`2,754` 行） | **5 隔间**（`AiCU`/`DeepGreens`/`Croperators`/`Sonoma`/`iGrow`） | **3 × 3 = 9 格**：气温、湿度、CO₂；`h = 1, 6, 24h` | 23 列外生输入（排除 9 列 `outcome`）；强 24h 昼夜周期与控制设定值响应 |
| **`agc_tomato_2019`**<br>温室气候 | [AGC 2019](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)（需下载）<br>`1h`，166 天（`3,983` 行） | **5 隔间**（`AICU`/`Automatoes`/`Digilog`/`IUACAAS`/`TheAutomators`） | **3 × 3 = 9 格**：同上；`h = 1, 6, 24h` | 37 列外生输入（排除 13 列 `outcome`）；冬→春强跨季漂移，含夏令时跳表 |
| **`microcosm_algae_b1_2026`**<br>微宇宙藻类群落 | **已内嵌，开箱即跑**<br>`1d`，每工况 42 孔 × 12 天（`504` 有效行） | 温 × 光 × 磷配对 **4 工况**（`B1_T25/T35_L0/L9`） | **5 × 3 = 15 格**：5 种微藻 `log₁₀(1+计数)`；`h = 1, 2, 3d` | Day 6→7 已知 25× 脉冲稀释、未接种结构零、种间竞争；孔间插 3 天 `NaN` 防穿越 |
| **`microcosm_algae_b2_2026`**<br>微宇宙藻类群落 | **已内嵌，开箱即跑**<br>`1d`，每工况 40 活跃孔 × 12 天（`480` 有效行） | 光色 × N/P 与光强梯度 **8 工况**（`B2_RD/BU/RB_*`、`WT_*`） | **4 × 3 = 12 格**：Block 2 为 4 种活跃微藻（排除 S3）；`h = 1, 2, 3d` | 同上 + 约 `3.4%` 采图缺失记为 `NaN` |

> 加载温室低频表时自动叠加可用性延迟（`24h`/`168h`），杜绝提前读取汇总列；微宇宙每孔 12 天后插 3 天 `NaN` 隔离带，保证五段切分严格落在完整孔边界上。全部 v1 数据集、`@1` 基准与 `ecogym.frame/1` 缓存格式保持零破坏，由 `tests/ecogym/golden/*.json` SHA-256 金标准逐位锁定。

#### 1.2 v2 可控生态世界模型数据集（`当前状态 + 未来控制序列 known_future -> 未来状态`）

| 数据集 ID（领域） | 获取与步长 / 规模 | 实例（Episode） | 预测目标 × 时距（计分格） | `known_future` 控制序列与核心机制 |
| --- | --- | --- | --- | --- |
| **`agc_cucumber_2018_v2`**<br>温室控制世界模型 | [AGC 2018](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)（需下载）<br>`1h`（5 分钟预聚合清洗），115 天 | **5 隔间**（`AiCU`/`DeepGreens`/`Croperators`/`Sonoma`/`iGrow`） | **3 × 3 = 9 格**：`air_temperature`、`vpd_kpa`、`co2_concentration`；`h = 1, 6, 24h` | 4 原子设定值 `action` + 4 通道 6h 周期 3D `vintages` NWP；`HumDef_Vip` 单位对齐与 `Routine/Override` 目标时刻分层 |
| **`agc_tomato_2019_v2`**<br>温室控制世界模型 | [AGC 2019](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)（需下载）<br>`1h`（5 分钟预聚合清洗），166 天 | **5 隔间**（`AICU`/`Automatoes`/`Digilog`/`IUACAAS`/`TheAutomators`） | **3 × 3 = 9 格**：同上；`h = 1, 6, 24h` | 同上 4 原子 `*_sp` + 3D NWP；严格隔离 `*_vip`（`controller_vip`）与辐射联锁 `lighting_setpoint`（`reactive_action`）仅作历史输入 |
| **`microcosm_algae_b1_2026_v2`**<br>微宇宙控制世界模型 | **已内嵌，开箱即跑**<br>`1d`，每实例 168 孔（21 群落 × 8 处理，零切孔 `48/32/32/32/24`） | **3 等长实例**：`B1_POOLED` + 互补正交 `B1_OOD_A` / `B1_OOD_B` | **5 × 3 = 15 格**：5 种微藻 `log₁₀(1+计数)`；`h = 1, 2, 3d` | 统一原子逐日 `dilution_event`（Day 7 为 1）+ 未来温×光×磷 `environment`；`B1_OOD_A/B` 测 100% 未知控制组合外推 |
| **`microcosm_algae_b2_2026_v2`**<br>微宇宙控制世界模型 | **已内嵌，开箱即跑**<br>`1d`，每实例 320 孔（20 活跃群落 × 16 处理，零切孔 `96/64/48/64/48`） | **3 等长实例**：`B2_POOLED` + 互补正交 `B2_OOD_A` / `B2_OOD_B` | **4 × 3 = 12 格**：4 活跃微藻 `log₁₀(1+cells/mL)`（排除 S3）；`h = 1, 2, 3d` | 同上原子逐日 `dilution_event` + 光色×N/P×光强未来控制；`B2_OOD_A/B` 测未知组合与 `3ND/6ND` 插值 / `9ND` 外推 |
| **`usgs_river_hourly`**<br>淡水水域 · USGS 河流 | [USGS OGC API](https://api.waterdata.usgs.gov/ogcapi/v0/)（`fetch.py`）<br>`1h` UTC（15m 预清洗、零 DST 跳表） | **10 独立实测低冰流域站**（`01463500`/`01646500`/`02110500`/`02301500`/`02336300`/`03378500`/`08062500`/`11447650` + 留出 `06934500`/`14211720`） | **3 × 3 = 9 格**：`water_temperature`、`dissolved_oxygen`、`log1p_discharge`；`h = 1, 6, 24h` | 3D NWP `(N, 24)` + 可选上游大坝下泄 `upstream_release_log1p`（自流站自动跳过）；`storm_flow_flag` 分层与亨利定律 `water_physics@1` 诊断 |
| **`neon_aquatics_daily`**<br>淡水水域 · NEON 湖河 | [NEON EFI + NOAA GEFS](https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/targets/project_id=neon4cast/duration=P1D/aquatics-targets.csv.gz)（`fetch.py`）<br>`1d` | **10 实测 `chla` 站点**（7 湖泊 + 3 非涉水河流；涉水溪流 `NEON_POSE` 仅 2 目标，绝不伪造 `chla`） | **3 × 3 = 9 格**（`lakes@1`：`T/DO/chla`）或 **2 × 3 = 6 格**（`thermal_do@1`）；`h = 1, 3, 7d` | 真实 NOAA GEFS 3D `(N, 7)` 预报（自动 `K→°C` 与降水通量换算）+ 年周期日历；`aquatic_event_flag` 分层与 `water_physics@1` 诊断 |
| **`resopsus_reservoir_daily`**<br>水文水库 · ResOpsUS | [ResOpsUS](https://doi.org/10.5281/zenodo.5893641) + [Caravan/CARS](https://doi.org/10.5281/zenodo.6578598)（`fetch.py`）<br>`1d` | **10 座跨气候美国水库**（`RES_SHASTA`..`RES_HOOVER`） | **2 × 3 = 6 格**：`inflow_m3s` + `storage_mcm`（入库流量严禁进未来）；`h = 1, 3, 7d` | 人工下泄决策 `outflow_m3s`（`action`）+ 7 天 3D NWP `(N, 7)`；`interval_any` `high_release_flag` 分层与 `water_balance@1` 诊断 |
| **`jena_wwtp_hourly`**<br>生物反应器 · Jena WWTP | [Jena WWTP](https://doi.org/10.5281/zenodo.24832738)（CC-BY-4.0，`fetch.py`）<br>`1h` UTC（15m 预清洗、零 DST） | **原生 LODO 零样本留出域**（`WWTP_JENA_MAIN`） | **3 × 3 = 9 格**：`dissolved_oxygen`、`ammonium_n`、`nitrate_n`；`h = 1, 6, 24h` | 原子曝气供气 `aeration_airflow`（`action`；进水流量 `influent_flow` 严禁进未来）；`aeration_override_flag` 目标时刻分层与 `nitrification@1` 诊断 |

- **温室 v2 世界模型机制**：`greenhouse_tables` 加载器在小时聚合前完成 **5 分钟预聚合清洗**（`CO₂` `0/300 ppm` 关闭哨兵、`PipeLow=0°C` 关闭管温、2019 `Cum_irr` 午夜归零与跨作物单位对齐）；Wageningen 6 小时同化周期（`00/06/12/18 Europe/Amsterdam`）+ **晴空指数 $k_t$ 物理有界**（夜间严零、周期内逐位一致防滑动均值作弊、1/6/24h RMSE 单调退化）的 3D NWP `vintages`；跨作物统一 **4 个原子设定值动作**（`heating_setpoint`/`ventilation_setpoint`/`humidity_deficit_setpoint`/`co2_setpoint_effective`，`reactive_action`/`controller_vip`/`crop_state`/`outcome`/`audit` 严格隔离）；主目标 `T / VPD / CO₂` 配套 `greenhouse.psychrometrics@1` **非共线重构 `RH` / 守恒 `AH` 与裁剪前热力学违约（$0 \le \text{VPD} \le e_s(T)$）诊断**；`override_flag` 目标时刻 **`Routine/Override` 分层**、5 项**反事实物理单调性探针**与 **`Stale-Schedule`（昨日设定值替换）突袭压测**；内置 TSFM 工具层（Chronos-2/3）通过 **`col_{ci}` 历史↔未来协变量键对齐**保留配对通道并规避冬季分位缩尾断崖。详见 [温室 v2 领域说明](src/ecogym/domains/greenhouse/knowledge_control.md)。
- **微宇宙 v2 世界模型机制**：移除 v1 时距硬编码前瞻列，统一为单列原子逐日 **`dilution_event`**（`role="action"`）+ 未来实验环境控制（`role="environment"`）；采用社区外层、处理内层的 15 天孔槽（12 天有效 + 3 天 `NaN` 隔离带），提供**零切孔跨工况联合**（`B1_POOLED`/`B2_POOLED`）与 **100% 未知控制组合外推**（Resolution III $2^{3-1}$ 互补半因子 `B1_OOD_A/B` 与满秩 8-vs-8 `B2_OOD_A/B`），完整保持 v1 封存群落隔离且五段均覆盖全部物种；启用 **`strata_mode="interval_any"` 跨时距稀释冲击分层**（`h=1` Day 6、`h=2` Days 5–6、`h=3` Days 4–6）；配套 **`perturb_mode="step_1"` 单步稀释脉冲与 `condition_gt`/`condition_eq` 接种条件过滤**的生态反事实探针（B1 16 项 / B2 14 项）、`microcosm.ecology@1` **裁剪前越界/未接种严零与群落总密度重构诊断**，以及 `Bench.evaluate_future_ablation` **未通知稀释（Unannounced-Dilution）压测**。详见 [微宇宙 v2 领域说明](src/ecogym/domains/microcosm/knowledge_control.md)。
- **水域 / 水文 / 生物反应器三新域机制**：全部共享同一零泄漏 `known_future` 契约与物理探针体系——**Aquatics**（`aquatics.hydro_thermal@1` + `aquatics.water_physics@1`）打通小时级 USGS 河流（打破“仅温室为 1h”频域混淆）与日尺度 NEON 真实 NOAA GEFS 3D 预报；**Hydrology**（`hydrology.reservoir_balance@1` + `hydrology.water_balance@1`）将入库径流与库容联合建模且严格隔离未来入库流量，检验防洪混杂下的真实下泄因果方向（`outflow → storage -1`、`outflow → inflow 0`、`precip → inflow +1`）；**Bioreactor**（`bioreactor.aeration_control@1` + `bioreactor.nitrification@1`）以市政污水处理厂活性污泥曝气过程作为跨领域 **LODO 零样本留出域**，校验 PID 闭环混杂下的硝化化学计量单调性（`airflow → DO +1 / NH4 -1 / NO3 +1`）与 DIN 守恒。详见 [水域](src/ecogym/domains/aquatics/knowledge.md)、[水文](src/ecogym/domains/hydrology/knowledge.md) 与 [生物反应器](src/ecogym/domains/bioreactor/knowledge.md) 领域说明。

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

**维度 B（任务套件训练 / 留出划分，共 15 个内置套件）**：进化只在 `train` 上迭代，结束后在未见过的 `holdout`（含跨领域原生 LODO 零样本未见域）与封存期上做一次性配对验证（账本自动阻断跨套件留出泄漏）：

| 任务套件 ID | 划分规模 | 训练任务（`train`） | 留出任务（`holdout`） | 采纳检验与门控 |
| --- | --- | --- | --- | --- |
| `greenhouse.wide.climate@2`（v1 推荐） | **8 训练 / 2 留出** | 2018 `AiCU/DeepGreens/Croperators/iGrow` + 2019 `AICU/Automatoes/Digilog/TheAutomators` | 2018 `Sonoma`、2019 `IUACAAS` | `repeats=2`，符号秩 95% |
| `microcosm.community@1`（v1 推荐·内嵌） | **8 训练 / 4 留出** | B1 `T25_L0/T35_L0/T25_L9` + B2 `RD_N100/RD_N001/BU_N100/RB_N001/WT_L0_L3` | B1 `T35_L9`、B2 `BU_N001/RB_N100/WT_L6_L9` | `repeats=2`，符号秩 95% |
| `ecology.cross_domain@1`（v1 双域） | **8 训练（4 温室 + 4 微宇宙）/ 6 留出** | 两域各 4 核心任务 | 两域共 6 留出任务 | `repeats=2`，符号秩 95% |
| `ecology.all@1` / `greenhouse.wide.climate@1` / `greenhouse.climate@1`（v1 其余） | `16/6`、`8/2`、`4/6` | 全领域合并 / 8 隔间 t 版 / 4 隔间轻量版 | 6 留出 / 2 留出 / 6 留出 | 符号秩 / 配对 t 95% |
| `greenhouse.control.climate@1`（v2 温室） | **8 训练 / 2 高动态留出** | 2018 `AiCU/DeepGreens/Croperators/iGrow` + 2019 `AICU/Digilog/IUACAAS/TheAutomators` | 2018 `Sonoma`、2019 `Automatoes` | 符号秩 95% + 探针 + 诊断≤5% |
| `greenhouse.control.compact@1`（v2 温室精简） | **4 训练 / 2 高动态留出** | 2018 `AiCU/DeepGreens` + 2019 `AICU/Digilog` | 2018 `Sonoma`、2019 `Automatoes` | 配对 t 95% + 探针 + 诊断≤5% |
| `microcosm.control.world_model@1`（v2 微宇宙·内嵌） | **4 训练 / 2 OOD 留出** | `B1_POOLED`、`B1_OOD_A`、`B2_POOLED`、`B2_OOD_A` | `B1_OOD_B`、`B2_OOD_B` | 配对 t 95% + 探针 + 诊断≤5% |
| `aquatics.usgs.hourly@1`（v2 水域·小时河流） | **8 训练 / 2 留出流域** | 8 座实测 2023–2024 连续水文站（`01463500`/`01646500`/`02110500`/`02301500`/`02336300`/`03378500`/`08062500`/`11447650`） | `USGS_06934500`、`USGS_14211720` | 符号秩 95% + 探针 + 诊断≤5% |
| `aquatics.neon.daily@1`（v2 水域·日尺度湖河） | **8 训练 / 2 寒带湖留出** | 8 座实测 `chla` 站点（`BARC/SUGG/BLWA/FLNT/TOMB/CRAM/LIRO/PRPO`） | `NEON_PRLA`、`NEON_TOOK` | 符号秩 95% + 探针 + 诊断≤5% |
| `hydrology.resopsus.control@1`（v2 水文水库） | **8 训练 / 2 水库留出** | 8 座跨气候水库（`RES_SHASTA`..`RES_ELEPHANT_BUTTE`） | `RES_FOLSOM`、`RES_HOOVER` | 符号秩 95% + 探针 + 诊断≤5% |
| `ecology.control.cross_domain@1`（v2 双域） | **8 训练（4 温室 + 4 微宇宙）/ 4 留出** | 温室 4 隔间 + 微宇宙 4 池化/OOD 折 | `Sonoma`、`Automatoes`、`B1_OOD_B`、`B2_OOD_B` | 符号秩 95% + 探针 + 诊断≤5% |
| `ecology.world_model.4domain@1`（Config A·4 域 LODO） | **8 训练（4 域×2）/ 10 留出** | 温室×2 + 微宇宙 OOD×2 + NEON 湖×2 + ResOpsUS×2 | 8 域内 OOD + **2 原生 LODO 未见域**（`bioreactor.jena.aeration@1`、`aquatics.usgs.river@1`） | 符号秩 95% + 探针 + 诊断≤5% |
| `ecology.world_model.5domain@1`（Config B 旗舰·5 域 LODO） | **10 训练（5 域×2）/ 11 留出** | Config A + **USGS 1h 河流×2**（`USGS_01463500`/`USGS_02301500`，4 个 1h + 6 个 1d） | 10 域内 OOD（含 `USGS_06934500`/`14211720`）+ **原生 LODO 域** `bioreactor.jena.aeration@1` | 符号秩 95%（支持 `k≤4`）+ 探针 + 诊断≤5% |

### 3. 评测指标与三层门控

- **单任务得分（`score` = 逐格等权对称 RMSE 技能）**：预测先裁剪至物理有效区间，朴素基线在 `calibration_fit` 上逐格择优持续性 `y(t)` vs 24h 季节值（微宇宙全用持续性）：
  ```text
  skill_c = (RMSE_基线 - RMSE_模型) / max(RMSE_模型, RMSE_基线) ∈ [-1, 1]   # 缺测按 -1 罚分，总分取全部计分格均分
  ```
  直观读数：**`0.00`** 等同朴素基线，**`+0.20` / `+0.40`** 表示 RMSE 较基线降低约 **20% / 40%**，**`-1.00`** 为缺失/崩溃。核心参照线 `expert_equal_history`（与智能体完全等历史的人工专家）：温室 8 训 **`0.1464`**，微宇宙 8 训 **`0.4055`**。
- **内循环防过拟合（`walk_forward/1`）**：提交须满足 100% 覆盖、通过 `calibration_uq` 有效替换门槛（前 3 次健康检验免费，超出递增 Ladder 惩罚）、3 子窗无严重退化，并在更早折 `calibration_pre` 上保持一致正向增益。
- **外循环采纳与独立验收（`compare_suite`）**：常规采纳须同时满足平均增益 `delta > 0.005`、95% 符号秩/t 区间下限 `> 0`（多候选按 Bonferroni 校正）且无任一训练任务可信退化 `> 0.03`；确定性快通模式支持全任务零退化 `pareto_improvement`；当套件启用 v2 硬门控 `require_probes = true` 或 `max_diagnostic_violation_rate`（如 `0.05`）时，任一任务反事实探针失败/崩溃（strict fail-closed）或裁剪前诊断违约率超限均直接拒收（并阻断帕累托绕过）；结束后在 `--holdout` 与 `--sealed`（`validation → final_test`）一次性配对验证。

---

## 实测结果

### 1. 自主进化实测摘要（独立 `seed` 起点 & 长期封存验收）

| 领域 / 套件 | 代表运行 | 隐藏期 `model_selection`（起点 → 最终） | 关键进展 |
| --- | --- | --- | --- |
| **温室气候**<br>`greenhouse.wide.climate@2` | `Local 4-Run`（4 次接续，800+ 回合） | 封存 `validation`（10 隔间）：`0.093 → 0.150 → 0.166 →` **`0.175`**<br>Run 4 Gen 9 隐藏期达 **`0.2180`**（Run 3 2 留出 **`0.2160`**） | 3 轮封存期增益区间均严格 `> 0`；远超等历史专家 `0.1464` |
| **温室气候**<br>`greenhouse.wide.climate@2` | `evo:f517a068ef03`（Colab V4，单次峰值）<br>`evo:b01313f21b48`（Colab V9，最新实跑） | V4：`0.1602 →` **`0.2067`**（3 次采纳；纯模板 `0.2067`）<br>V9：`0.1569 →` **`0.2023`**（采纳 G6d；未采纳 G9c `0.2037`） | `k≤2` Bonferroni 保护促成 Colab V3 首代采纳、V4 G4a 7/8 胜出与 G7a 8/8 帕累托登顶 |
| **微宇宙藻类群落**<br>`microcosm.community@1` | `evo:34c1dafba48d`（**Colab V9，峰值**）<br>`evo:0ecf11c10dd9`（Colab V8，参照） | **V9：`0.3878 → 0.4923`**（3 次采纳 G7a；纯模板 **`0.4938`**；G8a `0.4947`）<br>V8：`0.3581 → 0.4033`（采纳 G2a；未采纳 G3a `0.4256`，下限 `-0.00080` 跨 0） | 较等历史专家（`0.4055`）高 **`+0.0868`**，**全面超越全部 29 项外部 CPU/GPU 基线** |

> 完整多代进化复盘见 [reports/colab-evolution-review-and-delivery-2026-12-11.md](reports/colab-evolution-review-and-delivery-2026-12-11.md) 与 [docs/evolution.md](docs/evolution.md)。

### 2. 双域四轨外部 SOTA 基线公平对比（`v2.1-Final` Gate 3，Google Colab Tesla T4 High-RAM，124 项零泄漏实测）

在统一零泄漏评测框架（[`benchmarks/external_baselines/core.py`](benchmarks/external_baselines/core.py)）下，我们在 **Google Colab Tesla T4 High-RAM（14.6 GB VRAM `sm_75` + 8 vCPU Xeon）** 上以 Gate 3 全量多随机种子模式（`--mode full --domain all --seeds 0 1 2 --smart-seeds`：确定性/零样本方法跑 1 种子、随机/带种子方法跑 3 种子 `0/1/2` 报 `mean ± std`）实测了全部 **4 份数据集、124 项**外部基线（**118 项 `ok`、`coverage = 1.000`、0 报错** + **6 项预期架构/授权跳过**：`TiRex2_Univar/Multivar` 4 项要求 L4/A100 `sm ≥ 8.0`、`TabPFN25_Pooled` 2 项为 HF 受限权重，而开源 Apache-2.0 的 **`TabPFNv2_Pooled`** 无 `HF_TOKEN` 直接跑通并登顶微宇宙留出榜 **#1**）：

- **四轨公平分类（Four-Track Taxonomy）**：**Track I** = 冻结权重预训练基础模型（TSFM / TabFM，零样本或上下文推理）；**Track II** = 单任务 `R2_static` 从零模型（严格仅在 `t < stage_start` 拟合一次，零硬编码外生剔除）；**Track III** = 严格因果流式 `R3_online` 在线基线；**Track IV** = 本项目跨任务自进化 Harness（仅训练期里程碑在留出榜严格标注 `N/A（仅训练）` 而不混排）。
- **防泄漏实证与跨批耦合守卫**：主表严格限定同一 `model_selection` 隐藏期，代码层阻断 `validation`/`final_test`；所有批量 TSFM 均执行**改形跨样本扰动检验**（`verify_batch_independence`）——`Chronos-2/3/Bolt` 与 `TimesFM25_Univar` 全部 `max_diff = 0.0` 通过，而守卫在实跑中**现场捕获了 `TimesFM25_XReg` 的批内岭回归耦合泄漏（CO₂ 峰值 `max_diff = 45.1–58.1`）并自动强制降为 `batch_size = 1`**，确保 100% 零跨起点泄漏。完整 124 项明细与一键 Colab 复现见 [`BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md) 与 [`benchmarks/external_baselines/README.md`](benchmarks/external_baselines/README.md)。

![双域四轨同数据公平对比总览：温室 8 训练隔间与微宇宙 8 训练工况（model_selection）](docs/images/benchmark-dual-domain-overview.png)

#### 2.1 温室气候核心对比（同 8 训练隔间 + 同 2 留出隔间 `Sonoma` / `IUACAAS`）

![温室气候四轨同数据公平对比：8 训练隔间与 2 留出隔间（Sonoma + IUACAAS）](docs/images/benchmark-greenhouse-fair.png)

*下表展示四轨各方法家族代表与本项目里程碑（完整 30 项实测 + 2 项 T4 `sm_80` 跳过明细见下方折叠区）：*

| 方法 | 轨道 · 家族 · 硬件 | 需在数据集训练 | 8 训练隔间<br>（`2018` / `2019`） | 2 留出隔间<br>（`Sonoma` / `IUACAAS`） | Δ vs `Local G9`<br>（8 训 `0.2180`） |
| --- | --- | --- | ---: | ---: | ---: |
| **`Chronos3_Small_Covariates`** | Track I · TSFM · T4 GPU | **否（零样本）** | **`0.2690`**（`0.2396`/`0.2985`） | **`0.2928`**（`0.2521`/`0.3336`） | `+0.0510` |
| **`Chronos3_Small_Univar`** | Track I · TSFM · T4 GPU | **否（零样本）** | `0.2315`（`0.2002`/`0.2629`） | `0.2437`（`0.1958`/`0.2916`） | `+0.0135` |
| **`Chronos2_Covariates`** | Track I · TSFM · T4 GPU | **否（零样本）** | `0.2311`（`0.2155`/`0.2468`） | `0.2592`（`0.2207`/`0.2976`） | `+0.0131` |
| **`Online_Chronos2_BiasCal`** | Track III · 在线 TSFM · T4 GPU | 冻结底座 + 因果偏置 | `0.2306`（`0.2150`/`0.2461`） | `0.2587`（`0.2200`/`0.2975`） | `+0.0126` |
| **★ `Evo Local 4-Run G9`（本项目最优）** | **Track IV · 自进化 `R3` · CPU** | **是（跨代进化）** | **`0.2180`** | **`0.2160`**（Run 3 留出） | **`0.0000`** |
| **`ChronosBolt_Base` / `Chronos2_Univar`** | Track I · TSFM · T4 GPU | **否（零样本）** | `0.2143` / `0.2104` | `0.2316` / `0.2330` | `-0.0037` |
| **★ `Evo Colab V4 G7a`（单次最优）** | **Track IV · 自进化 `R3` · CPU** | **是（跨代进化）** | **`0.2067`**（`0.1770`/`0.2364`） | `N/A`（仅训练） | `-0.0113` |
| **`Online_EW4d_AdaptiveAR` / `Online_ET_Refit`** | Track III · 在线统计/树 · CPU | 是（拟合 + 在线） | `0.2034` / `0.2031±0.0001` | `0.2258` / `0.2266±0.0009` | `-0.0146` |
| **★ `Evo Colab V9 G6d`（V9 采纳）** | **Track IV · 自进化 `R3` · CPU** | **是（跨代进化）** | **`0.2023`**（G9c `0.2037`） | `N/A`（仅训练） | `-0.0157` |
| **`Online_EWMA_Anomaly_Ridge`** | Track III · 在线岭回归 · CPU | 是（拟合 + 在线） | `0.2016`（`0.1718`/`0.2314`） | `0.2286`（`0.1849`/`0.2723`） | `-0.0164` |
| **`TimesFM25_Univar` / `TimesFM25_XReg`** | Track I · TSFM · T4 GPU | **否（零样本）** | `0.1995` / `0.1952` | `0.2129` / `0.2111` | `-0.0185` |
| **`EWMA_Diurnal_StaticAR`** | Track II · 静态 EWMA · CPU | 是（单实例拟合） | `0.1856`（`0.1661`/`0.2052`） | `0.2177`（`0.1782`/`0.2572`） | `-0.0324` |
| **`Anomaly-Ridge` / `ExtraTrees` / `TabM`** | Track II · 线性 / 树 / 表格 DL | 是（单实例拟合） | `0.1785` / `0.1769±0.0006` / `0.1767±0.0003` | `0.2042` / `0.2084±0.0002` / `0.1923±0.0018` | `-0.0395` |
| **`CatBoost` / `MSTL_ARIMA` / `XGB` / `LGBM`** | Track II · GBDT / 统计 · CPU | 是（单实例拟合） | `0.1744` / `0.1715` / `0.1708` / `0.1678` | `0.2059` / `0.1931` / `0.2034` / `0.2033` | `-0.0436` |
| **`expert_equal_history`** | Built-in · 内置专家 · CPU | 是（单实例拟合） | `0.1464`（`0.1343`/`0.1586`） | `0.1696`（`0.1368`/`0.2023`） | `-0.0716` |
| **`PatchTST` / `DLinear` / `iTrans.` / `TimeXer` (`RevIN`)** | Track II · 从零深度 TS · T4 GPU | 是（单实例拟合） | `0.1303` / `0.1291` / `0.1192` / `0.1024` | `0.1723` / `0.1592` / `0.1357` / `0.1410` | `-0.0877` |
| **`TabICLv2_Anomaly` / `GRU_Residual`** | Track I TabFM / Track II RNN | TabFM 否 / GRU 是 | `0.1219±0.0004` / `0.0509±0.0041` | `0.1696±0.0011` / `0.0583±0.0015` | `-0.0961` |
| **`naive`** | Built-in · 朴素基线 · CPU | 否（拟合期择优） | `0.0000` | `0.0000` | `-0.2180` |
| **`TiRex2_Univar` / `TiRex2_Multivar`** | Track I · xLSTM · L4/A100 GPU | **否（零样本）** | `SKIP`（T4 `sm_75 < 8.0`；需 L4/A100） | `SKIP` | — |

<details>
<summary><strong>展开查看温室全部 30 项实测外部基线完整明细（含 3 种子标准差、耗时与配对 Wilcoxon 检验）</strong></summary>

| 排名 | 方法 | 轨道（口径） | 种子 | 8 训练隔间（`2018`/`2019`） | Δ vs `V4 (0.2067)`（W/L, p） | 2 留出隔间（`Sonoma`/`IUACAAS`） | 耗时 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `Chronos3_Small_Covariates` | Track I（`R2`） | 1 | `0.2690`（`0.2396`/`0.2985`） | `+0.0624`（8/0, `p=0.0078`） | `0.2928`（`0.2521`/`0.3336`） | `3599.1s` |
| 2 | `Chronos3_Small_Univar` | Track I（`R2`） | 1 | `0.2315`（`0.2002`/`0.2629`） | `+0.0249`（8/0, `p=0.0078`） | `0.2437`（`0.1958`/`0.2916`） | `147.7s` |
| 3 | `Chronos2_Covariates` | Track I（`R2`） | 1 | `0.2311`（`0.2155`/`0.2468`） | `+0.0245`（8/0, `p=0.0078`） | `0.2592`（`0.2207`/`0.2976`） | `949.3s` |
| 4 | `Online_Chronos2_BiasCal` | Track III（`R3`） | 1 | `0.2306`（`0.2150`/`0.2461`） | `+0.0239`（8/0, `p=0.0078`） | `0.2587`（`0.2200`/`0.2975`） | `1083.8s` |
| 5 | **★ `Evo Local 4-Run G9`** | Track IV（`R3`） | — | **`0.2180`** | `+0.0113` | `0.2160`（Run 3） | 进化模板 |
| 6 | `ChronosBolt_Base` | Track I（`R2`） | 1 | `0.2143`（`0.1845`/`0.2440`） | `+0.0076`（5/3, `p=0.3125`） | `0.2316`（`0.1896`/`0.2736`） | `93.4s` |
| 7 | `Chronos2_Univar` | Track I（`R2`） | 1 | `0.2104`（`0.1807`/`0.2402`） | `+0.0038`（4/4, `p=0.3125`） | `0.2330`（`0.1854`/`0.2806`） | `66.9s` |
| 8 | **★ `Evo Colab V4 G7a`** | Track IV（`R3`） | — | **`0.2067`**（`0.1770`/`0.2364`） | `0.0000` | `N/A`（仅训练） | 进化模板 |
| 9 | `Online_EW4d_AdaptiveAR` | Track III（`R3`） | 1 | `0.2034`（`0.1738`/`0.2330`） | `-0.0033`（1/7, `p=0.0547`） | `0.2258`（`0.1801`/`0.2714`） | `1.1s` |
| 10 | `Online_ExtraTrees_Refit` | Track III（`R3`） | 3 | `0.2031±0.0001`（`0.1668`/`0.2394`） | `-0.0036`（3/5, `p=0.2500`） | `0.2266±0.0009`（`0.1777`/`0.2755`） | `978.2s` |
| 11 | **★ `Evo Colab V9 G6d`** | Track IV（`R3`） | — | **`0.2023`**（G9c `0.2037`） | `-0.0044` | `N/A`（仅训练） | 进化模板 |
| 12 | `Online_EWMA_Anomaly_Ridge` | Track III（`R3`） | 1 | `0.2016`（`0.1718`/`0.2314`） | `-0.0051`（1/7, `p=0.0547`） | `0.2286`（`0.1849`/`0.2723`） | `73.8s` |
| 13 | `TimesFM25_Univar` | Track I（`R2`） | 1 | `0.1995`（`0.1601`/`0.2389`） | `-0.0072`（2/6, `p=0.1953`） | `0.2129`（`0.1548`/`0.2710`） | `210.0s` |
| 14 | `TimesFM25_XReg` | Track I（`R2`） | 1 | `0.1952`（`0.1651`/`0.2253`） | `-0.0115`（2/6, `p=0.0781`） | `0.2111`（`0.1578`/`0.2643`） | `3931.6s` |
| 15 | `EWMA_Diurnal_StaticAR` | Track II（`R2`） | 1 | `0.1856`（`0.1661`/`0.2052`） | `-0.0210`（0/8, `p=0.0078`） | `0.2177`（`0.1782`/`0.2572`） | `0.2s` |
| 16 | `Anomaly-Ridge` | Track II（`R2`） | 1 | `0.1785`（`0.1652`/`0.1919`） | `-0.0281`（0/8, `p=0.0078`） | `0.2042`（`0.1605`/`0.2479`） | `0.8s` |
| 17 | `ExtraTrees_Anomaly` | Track II（`R2`） | 3 | `0.1769±0.0006`（`0.1516`/`0.2021`） | `-0.0298`（0/8, `p=0.0078`） | `0.2084±0.0002`（`0.1677`/`0.2492`） | `91.3s` |
| 18 | `TabM_Anomaly` | Track II（`R2`） | 3 | `0.1767±0.0003`（`0.1553`/`0.1982`） | `-0.0300`（0/8, `p=0.0078`） | `0.1923±0.0018`（`0.1378`/`0.2468`） | `914.9s` |
| 19 | `CatBoost_Anomaly` | Track II（`R2`） | 3 | `0.1744±0.0005`（`0.1466`/`0.2022`） | `-0.0323`（0/8, `p=0.0078`） | `0.2059±0.0023`（`0.1638`/`0.2480`） | `158.1s` |
| 20 | `DHR_TargetOnly` | Track II（`R2`） | 1 | `0.1719`（`0.1614`/`0.1825`） | `-0.0348`（0/8, `p=0.0078`） | `0.2068`（`0.1739`/`0.2396`） | `0.7s` |
| 21 | `StatsForecast_MSTL_ARIMA` | Track II（`R2`） | 1 | `0.1715`（`0.1309`/`0.2122`） | `-0.0352`（0/8, `p=0.0078`） | `0.1931`（`0.1231`/`0.2632`） | `327.6s` |
| 22 | `XGBoost_Anomaly` | Track II（`R2`） | 3 | `0.1708±0.0013`（`0.1463`/`0.1954`） | `-0.0359`（0/8, `p=0.0078`） | `0.2034±0.0004`（`0.1627`/`0.2441`） | `63.9s` |
| 23 | `LightGBM_Anomaly` | Track II（`R2`） | 3 | `0.1678±0.0017`（`0.1431`/`0.1924`） | `-0.0389`（0/8, `p=0.0078`） | `0.2033±0.0023`（`0.1626`/`0.2439`） | `35.6s` |
| 24 | *`Evo Colab V4 Gen 0`* | Track IV（种子） | — | *`0.1602`*（`0.1390`/`0.1814`） | `-0.0465` | `N/A`（仅训练） | — |
| 25 | `expert_equal_history` | Built-in（`R2`） | 1 | `0.1464`（`0.1343`/`0.1586`） | `-0.0602`（0/8, `p=0.0078`） | `0.1696`（`0.1368`/`0.2023`） | `1.4s` |
| 26 | `PatchTST_RevIN` | Track II（`R2`） | 3 | `0.1303±0.0007`（`0.1176`/`0.1430`） | `-0.0763`（0/8, `p=0.0078`） | `0.1723±0.0020`（`0.1299`/`0.2147`） | `382.4s` |
| 27 | `DLinear_Proxy` | Track II（`R2`） | 1 | `0.1297`（`0.1188`/`0.1407`） | `-0.0769`（0/8, `p=0.0078`） | `0.1547`（`0.1355`/`0.1740`） | `1.3s` |
| 28 | `DLinear_RevIN` | Track II（`R2`） | 3 | `0.1291±0.0006`（`0.1129`/`0.1452`） | `-0.0776`（0/8, `p=0.0078`） | `0.1592±0.0007`（`0.1212`/`0.1972`） | `288.9s` |
| 29 | `TabICLv2_Anomaly` | Track I（`R2`） | 3 | `0.1219±0.0004`（`0.1054`/`0.1385`） | `-0.0847`（0/8, `p=0.0078`） | `0.1696±0.0011`（`0.1263`/`0.2128`） | `1162.2s` |
| 30 | `iTransformer_RevIN` | Track II（`R2`） | 3 | `0.1192±0.0024`（`0.1030`/`0.1354`） | `-0.0875`（0/8, `p=0.0078`） | `0.1357±0.0055`（`0.0845`/`0.1868`） | `473.6s` |
| 31 | `recipe_seed_eq` | Built-in（`R2`） | 1 | `0.1045`（`0.1033`/`0.1057`） | `-0.1022`（0/8, `p=0.0078`） | `0.1134`（`0.0959`/`0.1309`） | `1.3s` |
| 32 | `TimeXer_RevIN` | Track II（`R2`） | 3 | `0.1024±0.0008`（`0.0923`/`0.1124`） | `-0.1043`（0/8, `p=0.0078`） | `0.1410±0.0025`（`0.1037`/`0.1783`） | `1219.5s` |
| 33 | `GRU_Residual` | Track II（`R2`） | 3 | `0.0509±0.0041`（`0.0522`/`0.0495`） | `-0.1558`（0/8, `p=0.0078`） | `0.0583±0.0015`（`0.0680`/`0.0485`） | `199.0s` |
| 34 | `naive` | Built-in（`R1`） | 1 | `0.0000` | `-0.2067`（0/8, `p=0.0078`） | `0.0000` | `25.4s` |
| — | `TiRex2_Univar` / `TiRex2_Multivar` | Track I（`R2`） | — | `SKIP`（需 `sm ≥ 8.0`，L4/A100） | — | `SKIP` | `0.0s` |

</details>

#### 2.2 微宇宙群落核心对比（同 8 训练工况 + 同 4 留出工况）

![微宇宙群落四轨同数据公平对比：8 训练工况与 4 留出工况（含 B1 与 B2 分集表现）](docs/images/benchmark-microcosm-fair.png)

*下表展示四轨各方法家族代表与本项目 V9 冠军（完整 29 项实测 + 1 项 HF 受限跳过明细见下方折叠区；全部方法严格遵守结构零门控、精确 25× Day 6→7 稀释算子与 3 天 NaN 孔边界）：*

| 方法 | 轨道 · 家族 · 硬件 | 需在数据集训练 | 8 训练工况<br>（`B1` / `B2`） | Δ vs `V9 G7a`<br>（`0.4923`） | 4 留出工况<br>（`B1` / `B2`） |
| --- | --- | --- | ---: | ---: | ---: |
| **★ `Evo Colab V9 G7a`（本项目最优）** | **Track IV · 自进化 `R3` · CPU** | **是（跨代进化）** | **`0.4923`**（模板 `0.4938` / G8a `0.4947`） | **`0.0000`** | `N/A`（仅训练） |
| **`TabPFNv2_Pooled`** | Track I · 开源 TabFM · T4 GPU | **否（上下文推理）** | `0.4859±0.0013`（`0.4622`/`0.5001`） | `-0.0064` | **`0.4758±0.0030`**（`0.3193`/`0.5280`） |
| **`ExtraTrees_Online`** | Track III · 在线随机树 · CPU | 是（拟合 + 在线） | `0.4799±0.0004`（`0.4264`/`0.5120`） | `-0.0124` | `0.4692±0.0014`（`0.2992`/`0.5258`） |
| **`Pooled_ET_Direct`** | Track II · 池化随机树 · CPU | 是（单实例拟合） | `0.4788±0.0008`（`0.4261`/`0.5105`） | `-0.0135` | `0.4528±0.0021`（`0.2483`/`0.5209`） |
| **`TabICLv2_Online`** | Track III · 在线 TabFM · T4 GPU | 上下文 + 孔边界更新 | `0.4711±0.0021`（`0.4719`/`0.4707`） | `-0.0212` | `0.4256±0.0026`（`0.3440`/`0.4528`） |
| **`Pooled_ET_Residual`** | Track II · 池化残差树 · CPU | 是（单实例拟合） | `0.4661±0.0008`（`0.4364`/`0.4839`） | `-0.0262` | `0.4643±0.0008`（`0.2958`/`0.5204`） |
| **`TabICLv2_Pooled`** | Track I · 开源 TabFM · T4 GPU | **否（上下文推理）** | `0.4480±0.0019`（`0.4351`/`0.4558`） | `-0.0443` | `0.4273±0.0036`（`0.2913`/`0.4727`） |
| **`MDR_SMap_EN` / `EDM_SMap`** | Track II · 生态动力学 · CPU | 是（单实例拟合） | `0.4407` / `0.4361` | `-0.0516` | `0.4128` / `0.3974` |
| **`CatBoost_Online`** | Track III · 在线 GBDT · CPU | 是（拟合 + 在线） | `0.4379±0.0016`（`0.4094`/`0.4550`） | `-0.0544` | **`0.4757±0.0011`**（`0.3377`/`0.5217`） |
| **`RealMLP_Pooled` / `CatBoost_Huber`** | Track II · 表格 DL / GBDT | 是（单实例拟合） | `0.4329±0.0060` / `0.4305±0.0009` | `-0.0594` | `0.4227±0.0078` / `0.4664±0.0012` |
| **`SVR_RBF` / `XGBoost` / `TabM`** | Track II · 核 / GBDT / 表格 DL | 是（单实例拟合） | `0.4168` / `0.4121±0.0015` / `0.4092±0.0052` | `-0.0755` | `0.3977` / `0.4275±0.0013` / `0.4189±0.0066` |
| **`expert_equal_history`** | Built-in · 内置专家 · CPU | 是（单实例拟合） | `0.4055`（`0.3683`/`0.4278`） | `-0.0868` | `0.3937`（`0.1997`/`0.4584`） |
| **`LightGBM` / `Pooled_Ridge`** | Track II · GBDT / 分层线性 · CPU | 是（单实例拟合） | `0.4050±0.0016` / `0.3964` | `-0.0873` | `0.4210±0.0028` / `0.4291` |
| **`MiRNN_Masked` / `MAR1_Gompertz`** | Track II · RNN / 对数 MAR(1) | 是（单实例拟合） | `0.3917±0.0067` / `0.3789` | `-0.1006` | `0.3562±0.0023` / `0.3900` |
| **`NSM_UDE` / `PySINDy` / `gLV_Abund.`** | Track II · 机理 ODE / SINDy | 是（单实例拟合） | `0.3621±0.0008` / `0.3619` / `0.3610` | `-0.1302` | `0.3873±0.0046` / `0.3809` / `0.3745` |
| **`Chronos2_ShortSeq_Control`** | Track I · TSFM 反证 · T4 GPU | **否（零样本）** | `-0.1235`（`-0.1142`/`-0.1291`） | `-0.6158` | `-0.1531`（`-0.0913`/`-0.1737`） |
| **`TabPFN25_Pooled`** | Track I · 授权 TabFM · T4 GPU | **否（上下文推理）** | `SKIP`（HF 受限权重；开源 `TabPFNv2` 已实测） | — | `SKIP` |

<details>
<summary><strong>展开查看微宇宙全部 29 项实测外部基线完整明细（含 3 种子标准差、V8 参照与耗时）</strong></summary>

| 排名 | 方法 | 轨道（口径） | 种子 | 8 训练工况（`B1`/`B2`） | Δ vs `V9 (0.4923)` | 4 留出工况（`B1`/`B2`） | 耗时 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **★ `Evo Colab V9 G7a`** | Track IV（`R3`） | — | **`0.4923`**（模板 `0.4938`） | `0.0000` | `N/A`（仅训练） | 进化模板 |
| 2 | `TabPFNv2_Pooled` | Track I（`R2`） | 3 | `0.4859±0.0013`（`0.4622`/`0.5001`） | `-0.0064` | **`0.4758±0.0030`**（`0.3193`/`0.5280`） | `67.3s` |
| 3 | `ExtraTrees_Online` | Track III（`R3`） | 3 | `0.4799±0.0004`（`0.4264`/`0.5120`） | `-0.0124` | `0.4692±0.0014`（`0.2992`/`0.5258`） | `361.4s` |
| 4 | `Pooled_ET_Direct` | Track II（`R2`） | 3 | `0.4788±0.0008`（`0.4261`/`0.5105`） | `-0.0135` | `0.4528±0.0021`（`0.2483`/`0.5209`） | `40.7s` |
| 5 | `TabICLv2_Online` | Track III（`R3`） | 3 | `0.4711±0.0021`（`0.4719`/`0.4707`） | `-0.0212` | `0.4256±0.0026`（`0.3440`/`0.4528`） | `4089.9s` |
| 6 | `Pooled_ET_Residual` | Track II（`R2`） | 3 | `0.4661±0.0008`（`0.4364`/`0.4839`） | `-0.0262` | `0.4643±0.0008`（`0.2958`/`0.5204`） | `40.9s` |
| 7 | `TabICLv2_Pooled` | Track I（`R2`） | 3 | `0.4480±0.0019`（`0.4351`/`0.4558`） | `-0.0443` | `0.4273±0.0036`（`0.2913`/`0.4727`） | `95.9s` |
| 8 | `MDR_SMap_EN` | Track II（`R2`） | 1 | `0.4407`（`0.3836`/`0.4749`） | `-0.0516` | `0.4128`（`0.2190`/`0.4774`） | `34.0s` |
| 9 | `CatBoost_Online` | Track III（`R3`） | 3 | `0.4379±0.0016`（`0.4094`/`0.4550`） | `-0.0544` | `0.4757±0.0011`（`0.3377`/`0.5217`） | `274.2s` |
| 10 | `EDM_SMap` | Track II（`R2`） | 1 | `0.4361`（`0.3884`/`0.4648`） | `-0.0562` | `0.3974`（`0.1947`/`0.4649`） | `20.6s` |
| 11 | `RealMLP_Pooled` | Track II（`R2`） | 3 | `0.4329±0.0060`（`0.3959`/`0.4550`） | `-0.0594` | `0.4227±0.0078`（`0.2737`/`0.4724`） | `1291.7s` |
| 12 | `CatBoost_Pooled_Huber` | Track II（`R2`） | 3 | `0.4305±0.0009`（`0.3902`/`0.4547`） | `-0.0618` | `0.4664±0.0012`（`0.3064`/`0.5197`） | `103.7s` |
| 13 | *`Evo Colab V8 G3a`* | Track IV（`R3`） | — | *`0.4256`*（`0.4068`/`0.4369`） | `-0.0667` | `N/A`（仅训练） | 进化模板 |
| 14 | `CatBoost_Pooled_RMSE` | Track II（`R2`） | 3 | `0.4253±0.0019`（`0.3895`/`0.4469`） | `-0.0670` | `0.4334±0.0022`（`0.2823`/`0.4837`） | `98.9s` |
| 15 | `SVR_RBF` | Track II（`R2`） | 1 | `0.4168`（`0.3459`/`0.4594`） | `-0.0755` | `0.3977`（`0.1810`/`0.4699`） | `3.6s` |
| 16 | `XGBoost_Pooled` | Track II（`R2`） | 3 | `0.4121±0.0015`（`0.3906`/`0.4250`） | `-0.0802` | `0.4275±0.0013`（`0.2900`/`0.4733`） | `55.9s` |
| 17 | `GPR_Matern_White` | Track II（`R2`） | 3 | `0.4106±0.0000`（`0.3547`/`0.4442`） | `-0.0817` | `0.3747±0.0000`（`0.1794`/`0.4398`） | `54.3s` |
| 18 | `TabM_Pooled` | Track II（`R2`） | 3 | `0.4092±0.0052`（`0.3999`/`0.4148`） | `-0.0831` | `0.4189±0.0066`（`0.2939`/`0.4605`） | `1030.7s` |
| 19 | `Huber_a10` | Track II（`R2`） | 1 | `0.4061`（`0.3592`/`0.4342`） | `-0.0862` | `0.4329`（`0.1779`/`0.5180`） | `3.4s` |
| 20 | `expert_equal_history` | Built-in（`R2`） | 1 | `0.4055`（`0.3683`/`0.4278`） | `-0.0868` | `0.3937`（`0.1997`/`0.4584`） | `1.1s` |
| 21 | `LightGBM_Pooled` | Track II（`R2`） | 3 | `0.4050±0.0016`（`0.3864`/`0.4161`） | `-0.0873` | `0.4210±0.0028`（`0.2903`/`0.4645`） | `24.2s` |
| 22 | *`Evo Colab V8 G2a`* | Track IV（`R3`） | — | *`0.4033`*（`0.3939`/`0.4090`） | `-0.0890` | `N/A`（仅训练） | 进化模板 |
| 23 | `Pooled_Ridge` | Track II（`R2`） | 1 | `0.3964`（`0.3689`/`0.4129`） | `-0.0959` | `0.4291`（`0.2667`/`0.4832`） | `3.3s` |
| 24 | `MiRNN_Masked` | Track II（`R2`） | 3 | `0.3917±0.0067`（`0.3173`/`0.4364`） | `-0.1006` | `0.3562±0.0023`（`0.2248`/`0.4001`） | `661.7s` |
| 25 | `MAR1_Gompertz_Pulse` | Track II（`R2`） | 1 | `0.3789`（`0.3432`/`0.4003`） | `-0.1134` | `0.3900`（`0.1935`/`0.4556`） | `4.0s` |
| 26 | `NSM_UDE_Pulse` | Track II（`R2`） | 3 | `0.3621±0.0008`（`0.2647`/`0.4206`） | `-0.1302` | `0.3873±0.0046`（`0.1830`/`0.4553`） | `1992.3s` |
| 27 | `PySINDy_Discrete_Pulse` | Track II（`R2`） | 1 | `0.3619`（`0.3283`/`0.3820`） | `-0.1304` | `0.3809`（`0.1596`/`0.4546`） | `42.8s` |
| 28 | `gLV_Abundance_Pulse` | Track II（`R2`） | 1 | `0.3610`（`0.3390`/`0.3742`） | `-0.1313` | `0.3745`（`0.2386`/`0.4198`） | `4.0s` |
| 29 | *`Evo Colab V8 Gen 0`* | Track IV（种子） | — | *`0.3581`*（`0.3553`/`0.3598`） | `-0.1342` | `N/A`（仅训练） | — |
| 30 | `recipe_seed_eq` | Built-in（`R2`） | 1 | `0.1993`（`0.1844`/`0.2082`） | `-0.2930` | `0.2234`（`0.1422`/`0.2505`） | `0.9s` |
| 31 | `Univar_AR1` | Track II（`R2`） | 1 | `0.1476`（`0.1717`/`0.1332`） | `-0.3447` | `0.1392`（`0.1046`/`0.1507`） | `0.2s` |
| 32 | `naive` | Built-in（`R1`） | 1 | `0.0000` | `-0.4923` | `0.0000` | `0.8s` |
| 33 | `Chronos2_ShortSeq_Control` | Track I（`R2`） | 1 | `-0.1235`（`-0.1142`/`-0.1291`） | `-0.6158` | `-0.1531`（`-0.0913`/`-0.1737`） | `17.1s` |
| — | `TabPFN25_Pooled` | Track I（`R2`） | — | `SKIP`（HF 受限权重） | — | `SKIP` | `0.0s` |

</details>

#### 2.3 核心定位与 `v2.1-Final` 实测亮点

1. **四轨同口径定位**：
   - **Track II（单任务 `R2_static` 从零基线）**：双域自进化 Harness 全面领跑——温室 `Local G9`（`0.2180`）/ `V4 G7a`（`0.2067`）8/8 显著战胜全部 16 项静态 CPU 及从零 GPU 基线（`p = 0.0078`）；微宇宙 `V9 G7a`（**`0.4923`**）登顶全榜 **#1**。
   - **Track III（严格因果 `R3_online` 在线流式）**：新增纯 CPU 因果竞争者大幅拉近差距——温室 `Online_EW4d_AdaptiveAR`（`0.2034` / 留出 `0.2258`，仅 `1.1s`）、`Online_ExtraTrees_Refit`（`0.2031±0.0001` / 留出 `0.2266`）与 `Online_EWMA_Anomaly_Ridge`（`0.2016` / 留出 `0.2286`）；微宇宙 `CatBoost_Online` 留出飙升至 **`0.4757±0.0011`**（几乎并列全榜留出第一）。
   - **Track I（2025–2026 GPU 预训练基础模型）**：长时序温室由协变量 TSFM 领跑（`Chronos3_Small_Covariates` **`0.2690 / 0.2928`**、`Online_Chronos2_BiasCal` **`0.2306 / 0.2587`**）；短面板非标准科学数据微宇宙上，开源 Apache-2.0 **`TabPFNv2_Pooled`** 跃升至 **`0.4859 / 0.4758 ± 0.0030`**（留出全榜 **#1**），而 `Chronos-2` 短序列反证低至 `-0.1235`。
2. **`v2.1-Final` 方法学重构实测提升**：移除温室全部硬编码外生列剔除、引入因果 EWMA 异常特征、基线 RMSE 加权 MSE 损失与精确 25× 物理稀释算子后，温室 `StatsForecast_MSTL_ARIMA` 提升 **`+0.0896` 训 / `+0.0820` 留**、`TimeXer_RevIN` 提升 **`+0.0853` / `+0.0927`**、`iTransformer_RevIN` **`+0.0563`**、`TabM_Anomaly` **`+0.0514`**、`XGBoost/LightGBM/CatBoost/ExtraTrees` 普涨 **`+0.037 ~ +0.051`**；微宇宙 `PySINDy_Discrete_Pulse` 留出提升 **`+0.0509`**、`gLV_Abundance_Pulse` 留出 **`+0.0230`**、`LightGBM/TabM/XGBoost` 留出均提升 **`+0.011 ~ +0.016`**。
3. **一键 Google Colab 复现**：完整外部基线套件支持在 Google Colab T4/L4/A100 上通过统一笔记本 [`benchmarks/external_baselines/notebooks/ecogym_baselines_colab.ipynb`](benchmarks/external_baselines/notebooks/ecogym_baselines_colab.ipynb)（含 `smoke` 2 分钟快检 → `standard` → `full` Gate 3、自动断点续跑与本地 NVMe `HF_HOME`）或命令行 `python -m benchmarks.external_baselines.runner` 一键复现，详见 [`benchmarks/external_baselines/README.md`](benchmarks/external_baselines/README.md)。

<details>
<summary><strong>展开查看外部 Baseline 方法家族速查与全部 38 篇参考文献</strong></summary>

#### 外部 Baseline 7 大方法家族速查

| 家族 | 包含方法 | 需在数据集训练 | 简要原理与零泄漏配置 |
| --- | --- | --- | --- |
| **① 时序基础模型（TSFM）** | `Chronos3_Small_Cov/Univar`、`Chronos2_Cov/Univar`、`ChronosBolt_Base`、`TimesFM25_Univar/XReg`、`TiRex2_Univar/Multivar`（需 `sm≥8.0`）、`Chronos2_ShortSeq_Control` | **否（零样本）** | 冻结权重 512h 因果推理、9 分位点均值对齐 RMSE；改形跨样本扰动守卫（`Chronos`/`TimesFM_Univar` `max_diff=0.0`，`TimesFM25_XReg` 捕获跨批泄漏（峰值 `max_diff=45.1–58.1`）自动降为 `bs=1`）；宽 IQR 尖刺防护保留完整跨季动态。 |
| **② 表格基础模型与表格 DL** | `TabPFNv2_Pooled`（开源）、`TabPFN25_Pooled`（`SKIP`）、`TabICLv2_Pooled/Anomaly/Online`、`RealMLP_Pooled`、`TabM_Pooled/Anomaly` | TabFM **否**（上下文）；RealMLP/TabM **是** | `TabPFNv2`（Apache-2.0 免令牌）与 `TabICLv2` 零梯度上下文回归、原生处理 NaN；`RealMLP` 与 `TabM`（`pytabkit`）在微宇宙用 5 折群落分组 CV 装袋、温室用 3 折 `max(48, h+24)` 隔离 CV 装袋。 |
| **③ 从零深度时序与微生态 SciML** | `DLinear/PatchTST/iTransformer/TimeXer_RevIN`、`GRU_Residual`、`NSM_UDE_Pulse`、`MiRNN_Masked` | **是（单实例）** | 温室 5 类深度模型优化基线 RMSE 加权 MSE + 锚点残差跳跃 + 100% 满训回拟合；微宇宙 `NSM_UDE_Pulse`（精确 25× 稀释 + 非负饱和介质 + 紧凑残差 RK4）与 `MiRNN_Masked`（保留 `dt_obs` 缺失步长）采用微张量自动 CPU 路由。 |
| **④ 树集成与 GBDT** | `ExtraTrees_Online`、`CatBoost_Online`、`Online_ExtraTrees_Refit`、`Pooled_ET_Direct/Residual`、`CatBoost/XGBoost/LightGBM`（`Pooled` / `Anomaly`） | **是**（Online 含因果在线重训） | 微宇宙跨物种池化 + 5 折群落分组 CV 早停装袋；温室在拟合期安全清洗后的因果 EWMA 异常特征上启用 `horizon+24h` 隔离早停 + 100% 满训回拟合。 |
| **⑤ 生态动力学与稀疏辨识** | `MDR_SMap_EN`、`EDM_SMap`、`MAR1_Gompertz_Pulse`、`gLV_Abundance_Pulse`、`PySINDy_Discrete_Pulse` | **是（单实例）** | 状态空间局部线性回归（Sugihara S-Map / Simplex 排名多视角 Elastic-Net S-Map）、精确 25× 脉冲稀释 + 对数线性 MAR(1) / 丰度广义 Lotka-Volterra / 离散 `PySINDy` STLSQ 稀疏辨识。 |
| **⑥ 在线自适应与经典统计/核** | `Online_Chronos2_BiasCal`、`Online_EW4d_AdaptiveAR`、`Online_EWMA_Anomaly_Ridge`、`EWMA_Diurnal_StaticAR`、`Anomaly-Ridge`、`DHR_TargetOnly`、`DLinear_Proxy`、`StatsForecast_MSTL_ARIMA`、`Pooled_Ridge`、`SVR_RBF`、`GPR_Matern_White`、`Huber_a10`、`Univar_AR1` | **是**（Track III 含因果在线更新） | 温室 `Online_Chronos2_BiasCal` 在冻结 Chronos-2 底座上做 2σ 重叠修正 James-Stein 因果偏置校准；`Online_EW4d_AdaptiveAR` / `Online_EWMA_Anomaly_Ridge` 周期因果重训；`MSTL(24)+ARIMA(2,0,0)` 替代无阻尼 ETS；微宇宙含分层 `Pooled_Ridge`、RBF 核、Matérn GP、Huber 与单物种 AR(1)。 |
| **⑦ 内置基准与可选 AutoML** | `naive`、`recipe_seed_eq`、`expert_equal_history`；可选 `AutoGluon`（`--include-automl`） | `naive` **否**；其余 **是** | 宿主确定性参照线；`AutoGluon_TimeSeries/Tabular` 在脚本中按需启用。 |

#### 核验参考文献（38 篇）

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

</details>

### 3. v2 可控生态世界模型实测与四轨外部基线对比（Phase 1，Colab L4 GPU，118 项零泄漏实测）

> **零泄漏声明**：以下全部实测均严格限定在**开发期 `model_selection` 隐藏期**（`ecogym.external_baseline/3` 协议，`118/118 valid_ok`、`coverage = 1.000`、`0 errors` + 1 项预期 HF 受限 `TabPFN25_Pooled` 跳过），**全程未触碰 `validation` / `final_test` 封存期**。完整 118 项明细、配对 Wilcoxon 检验与一键 Colab L4 复现见 [`results_v2_control/BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md) 与 [`ecogym_baselines_v2_colab.ipynb`](benchmarks/external_baselines/notebooks/ecogym_baselines_v2_colab.ipynb)。

![v2 可控生态世界模型四轨外部基线总览：被动预测技能 vs 反事实探针通过率（model_selection）](docs/images/benchmark-control-v2-overview.png)

- **核心实证发现（被动技能 vs 反事实干预保真度断层）**：引入已知未来控制序列与 NWP 后，被动预测 RMSE 技能在双域均大幅跃升（温室最高 **`+0.2724`**、微宇宙最高 **`+0.2629`**）；但**纯观测训练的 ML 与基础模型在反事实物理/生态干预探针上仅通过 `34%–67%`**，而**物理/机理约束模型达到 `89%–100%`**（`NSM_UDE_Pulse` **`98%`**、`gLV_Abundance_Pulse` **`91%`**、`MAR1_Gompertz_Pulse` **`90%`**、`expert_equal_history` **`100%`**）——直接印证了 v2 套件启用 `require_probes = true` 与 `max_diagnostic_violation_rate = 0.05` 硬采纳门控的必要性。

#### 3.1 温室 v2 可控世界模型（`greenhouse.control.climate@1`：8 训练 + 2 高动态留出 `Sonoma`/`Automatoes`，30/30 `ok`）

![温室 v2 可控世界模型四轨外部基线对比（8 训练隔间与 2 高动态留出隔间）](docs/images/benchmark-control-v2-greenhouse.png)

| 方法 | 轨道 · 口径 | 8 训练隔间 | 2 留出隔间<br>（`Sonoma`/`Automatoes`） | 10 隔间均分 | Δ vs `past_only_eq` | 反事实探针 | 裁剪前违约 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Chronos3_Small_FutureCov`** | Track I · TSFM · L4 GPU | **`0.4154`** | **`0.4581`** | **`0.4239`** | **`+0.2724`**（10/10, `p=0.0020`） | `47%`（23/49） | `0.00%` |
| **`Chronos2_FutureCov`** | Track I · TSFM · L4 GPU | `0.3678` | `0.3918` | `0.3726` | `+0.2211`（10/10, `p=0.0020`） | `41%`（20/49） | `0.00%` |
| **`Online_Chronos2_Future_BiasCal`** | Track III · 在线 TSFM · L4 | `0.3678` | `0.3915` | `0.3726` | `+0.2211`（10/10, `p=0.0020`） | `41%`（20/49） | `0.00%` |
| **`Online_Control_Ridge`** | Track III · 在线岭回归 · CPU | `0.3172` | `0.3444` | `0.3226` | `+0.1711`（10/10, `p=0.0020`） | **`67%`**（33/49） | `0.05%` |
| **`TiRex2_Multivar`** | Track I · xLSTM · L4 `sm_89` | `0.3007` | `0.3646` | `0.3135` | `+0.1620`（较 `Univar` `+0.0891`） | `51%`（25/49） | `0.00%` |
| **`TimesFM25_XReg_Future`** | Track I · TSFM（`bs=1` 守卫） | `0.3123` | `0.2509` | `0.3000` | `+0.1485`（10/10, `p=0.0020`） | `53%`（26/49） | `0.14%` |
| **`Online_ExtraTrees_Refit` / `Online_CatBoost`** | Track III · 在线树 · CPU | `0.2876` / `0.2814` | `0.2904` / `0.3046` | `0.2882` / `0.2860` | `+0.1367` / `+0.1345` | `41%` / `53%` | `0.00%` |
| **`TabM_Control` / `Control_Ridge`** | Track II · 表格 DL / 岭回归 | `0.2498` / `0.2505` | `0.2750` / `0.2655` | `0.2549±0.0009` / `0.2535` | `+0.1034` / `+0.1020` | `65%` / **`67%`** | `0.00%` / `0.09%` |
| **`TabICLv2_Control`** | Track I · 开源 TabFM · L4 | `0.2310±0.0012` | `0.2820±0.0012` | `0.2412±0.0008` | `+0.0897`（9/1, `p=0.0039`） | `49%`（24/49） | `0.00%` |
| **`Chronos3_Small_Univar` / `TiRex2_Univar`** | Track I · 无协变量 TSFM | `0.2417` / `0.2279` | `0.2207` / `0.2103` | `0.2375` / `0.2244` | `+0.0860` / `+0.0729` | `39%`（19/49） | `0.00%` |
| **`expert_equal_history`**（`control_profile@1`） | Built-in · 物理符号约束专家 | `0.2321` | `0.2512` | `0.2359` | `+0.0844`（10/10, `p=0.0020`） | **`100%`（49/49）** | **`0.00%`** |
| **`past_only_expert_equal_history`** | Built-in · 纯历史对照 | `0.1524` | `0.1479` | `0.1515` | `0.0000` | `39%`（19/49） | `0.01%` |

> 精简套件 `greenhouse.control.compact@1`（4 训 + 2 高动态留出）：`Chronos3_Small_FutureCov` **`0.4321`**（留出 `0.4581`）、`TiRex2_Multivar` `0.3271`、`Online_Control_Ridge` `0.3208`、`expert_equal_history` `0.2352`（**100% 29/29 探针**）vs `past_only_eq` `0.1523`。

#### 3.2 微宇宙 v2 可控世界模型（`microcosm.control.world_model@1`：4 训 + 2 OOD 留出 `B1_OOD_B`/`B2_OOD_B`，29/29 `ok` + 1 跳过）

![微宇宙 v2 可控世界模型四轨外部基线对比（跨处理池化与 100% 未知控制组合 OOD 留出）](docs/images/benchmark-control-v2-microcosm.png)

| 方法 | 轨道 · 口径 | 4 训练实例 | 2 OOD 留出<br>（`B1/B2_OOD_B`） | 6 实例均分 | Δ vs `past_only_eq` | 反事实探针 | 裁剪前违约 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`TabPFNv2_Pooled`** | Track I · 开源 TabFM · L4 | **`0.4857±0.0010`** | **`0.4459±0.0010`** | **`0.4725±0.0007`** | **`+0.2629`**（6/6, `p=0.0312`） | `58%`（52/90） | `0.00%` |
| **`Pooled_ET_Residual`** | Track II · 池化残差树 · CPU | `0.4620±0.0002` | `0.4349±0.0007` | `0.4530±0.0001` | `+0.2434`（6/6, `p=0.0312`） | `34%`（31/90） | `0.00%` |
| **`ExtraTrees_Online`** | Track III · 在线树 · CPU | `0.4569±0.0003` | `0.4247±0.0004` | `0.4461±0.0002` | `+0.2366`（6/6, `p=0.0312`） | `42%`（38/90） | `0.00%` |
| **`TabICLv2_Pooled`** | Track I · 开源 TabFM · L4 | `0.4454±0.0009` | **`0.4423±0.0008`** | `0.4443±0.0004` | `+0.2348`（6/6, `p=0.0312`） | `63%`（57/90） | `0.00%` |
| **`RealMLP_Pooled` / `TabM_Pooled`** | Track II · 表格 DL · L4 | `0.4533` / `0.4369` | `0.4147` / `0.4148` | `0.4404` / `0.4295` | `+0.2309` / `+0.2200` | `58%` / `66%` | `0.00%` |
| **`EDM_SMap` / `CatBoost_Online`** | Track II 生态 / Track III 在线 | `0.4219` / `0.4129` | `0.3916` / `0.3966` | `0.4118` / `0.4075` | `+0.2023` / `+0.1980` | `68%` / `64%` | `0.00%` |
| **`NSM_UDE_Pulse`**（SciML 探针冠军） | Track II · 机理神经 ODE | `0.3528` | `0.3300` | `0.3452` | `+0.1357`（超越 `expert_eq`） | **`98%`（88/90）** | **`0.00%`** |
| **`expert_equal_history`**（`control_growth@1`） | Built-in · 生态符号约束专家 | `0.3484` | `0.3361` | `0.3443` | `+0.1348`（6/6, `p=0.0312`） | **`100%`（90/90）** | **`0.00%`** |
| **`MiRNN_Masked` / `MAR1_Gompertz_Pulse` / `gLV`** | Track II · 机理生态模型 | `0.3423`/`0.3417`/`0.3237` | `0.3336`/`0.3322`/`0.3119` | `0.3394`/`0.3386`/`0.3198` | `+0.1298` ~ `+0.1102` | **`89%`/`90%`/`91%`** | **`0.00%`** |
| **`past_only_expert_equal_history`** | Built-in · 纯历史对照 | `0.2120` | `0.2046` | `0.2095` | `0.0000` | `30%`（27/90） | `0.00%` |
| **`Chronos2_ShortSeq_Control` / `TabPFN25_Pooled`** | Track I · 短序列反证 / HF 受限 | `-0.0874` / `SKIP` | `-0.1004` / `SKIP` | `-0.0917` / `SKIP` | `-0.3013` / — | `30%` / — | `0.00%` / — |

#### 3.3 跨领域 v2 联合套件与内置条件专家验证（`ecology.control.cross_domain@1`）

![跨领域 v2 可控世界模型对比总览（ecology.control.cross_domain@1）](docs/images/benchmark-control-v2-cross-domain.png)

| 领域 / v2 套件 | 内置条件专家 vs 纯历史参照 | 控制条件增益（相对 `past_only_expert`） | 反事实探针通过率 | 非共线 / 生态违约 | 压测退化验证 |
| --- | --- | --- | --- | --- | --- |
| **温室 v2（10 隔间）**<br>`greenhouse.control.climate@1` | `greenhouse.control_profile@1`<br>vs `past_only_expert` | **10/10 隔间全胜**<br>离线缓存 8 训 **`+0.2307`** vs `+0.1465`（`+0.0841`）；原表 `expert_eq` 10 隔间 **`0.2359`** vs `0.1515`（`+0.0844`） | **10/10 隔间 0 失败**<br>（`100%` 49/49，`Automatoes` `ventilation_to_temp` 规范跳过） | **0 次热力学违约**<br>（重构 `RH` `+0.068 ~ +0.269`、守恒 `AH` `+0.062 ~ +0.252`） | `Stale-Schedule` 突袭在 Override 层显著掉分（最高 `2019 AICU` `+0.2764`） |
| **微宇宙 v2（6 实例）**<br>`microcosm.control.world_model@1` | `microcosm.control_growth@1`<br>vs `past_only_expert` | **6/6 实例全胜（含 100% 未知 OOD 折）**<br>4 训 **`+0.3023`** vs `+0.1599`（套件采纳 `+0.1423`）；等历史 6 实例 **`0.3443`** vs `0.2095`（`+0.1348`） | **6/6 实例 100% 通过**<br>（`100%` 90/90：B1 `16/16`、B2 `14/14`） | **0 次越界 / 未接种零泄漏违约**<br>（重构 `log_total_density` 技能 `+0.223 ~ +0.453`） | 未通知稀释在 `dilution_shock` 层掉分 **`+0.3300 ~ +0.5222`**，`growth` 层精确 `0.0000` |
| **跨领域 v2 联合套件**<br>`ecology.control.cross_domain@1` | 4 温室 v2 + 4 微宇宙 v2 联合（8 训 / 4 留出） | 8 训 95% 符号秩采纳 **`+0.1117`**；等历史全 12 任务 `expert_eq` **`0.2898`**（留出 `0.2936`）vs `past_only_eq` `0.1809`（`+0.1088`, `p=0.0005`） | **`100%`（119/119）** | **`0.00%` 裁剪前违约**<br>（`recipe_seed_eq` 违约 `50.00%`） | 双域分别对应 `Stale-Schedule` 与未通知稀释压测 |

<details>
<summary><strong>展开查看 v2 开发期基线逐隔间 / 逐实例验证明细（仅 model_selection）</strong></summary>

#### 温室 v2（10 隔间，`greenhouse.control_profile@1` vs `past_only_expert`）

| 隔间（角色） | `Expert` | `PastOnly` | 控制增益 | `Routine` | `Override`（n） | `Stale` Override 掉分 | 反事实探针 | `RH` 技能 | `AH` 技能 | 热力学违约 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 `AiCU`（训） | `+0.2098` | `+0.1315` | `+0.0783` | `+0.1959` | `+0.2124`（1710） | `-0.0004` | `5/5` | `+0.116` | `+0.062` | `0` |
| 2018 `DeepGreens`（训） | `+0.1962` | `+0.1604` | `+0.0358` | `+0.1236` | `+0.2068`（3786） | `+0.1274` | `5/5` | `+0.174` | `+0.193` | `0` |
| 2018 `Croperators`（训） | `+0.2521` | `+0.1435` | `+0.1086` | `+0.2354` | `+0.2795`（888） | `+0.0785` | `5/5` | `+0.180` | `+0.119` | `0` |
| 2018 `iGrow`（训） | `+0.1289` | `+0.0980` | `+0.0308` | `+0.1315` | `+0.0965`（891） | `+0.0283` | `5/5` | `+0.137` | `+0.093` | `0` |
| 2019 `AICU`（训） | `+0.2826` | `+0.1547` | `+0.1279` | `+0.2252` | `+0.3549`（1596） | `+0.2764` | `5/5` | `+0.236` | `+0.179` | `0` |
| 2019 `Digilog`（训） | `+0.2163` | `+0.1337` | `+0.0825` | `+0.2253` | `+0.0404`（378） | `+0.0607` | `5/5` | `+0.105` | `+0.104` | `0` |
| 2019 `IUACAAS`（训） | `+0.2077` | `+0.1882` | `+0.0195` | `+0.2082` | `+0.1501`（312） | `+0.0322` | `5/5` | `+0.114` | `+0.252` | `0` |
| 2019 `TheAutomators`（训） | `+0.3518` | `+0.1623` | `+0.1895` | `+0.2952` | `+0.3861`（2721） | `+0.1662` | `5/5` | `+0.269` | `+0.169` | `0` |
| 2018 `Sonoma`（留出） | `+0.2382` | `+0.1208` | `+0.1174` | `+0.1027` | `+0.2583`（3342） | `+0.0518` | `5/5` | `+0.197` | `+0.098` | `0` |
| 2019 `Automatoes`（留出） | `+0.2178` | `+0.1497` | `+0.0681` | `+0.1886` | `+0.2553`（2670） | `+0.0896` | `4/5`（1 跳过） | `+0.068` | `+0.191` | `0` |

#### 微宇宙 v2（6 实例，`microcosm.control_growth@1` vs `past_only_expert`）

| 实例（角色） | `Expert` | `PastOnly` | 控制增益 | `dilution_shock` 技能 | 未通知稀释 Shock 掉分（Growth 掉分） | 反事实探针 | `log_total_density` 技能 | 生态违约 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_POOLED`（训） | `+0.2636` | `+0.1442` | `+0.1194` | `+0.4956` | `+0.4212`（`0.0000`） | `16/16` | `+0.223` | `0` |
| `B1_OOD_A`（训） | `+0.2841` | `+0.1851` | `+0.0990` | `+0.5093` | `+0.4818`（`0.0000`） | `16/16` | `+0.453` | `0` |
| `B1_OOD_B`（OOD 留出） | `+0.2949` | `+0.1698` | `+0.1251` | `+0.5027` | `+0.4133`（`0.0000`） | `16/16` | `+0.362` | `0` |
| `B2_POOLED`（训） | `+0.3701` | `+0.1770` | `+0.1930` | `+0.5653` | `+0.5038`（`0.0000`） | `14/14` | `+0.413` | `0` |
| `B2_OOD_A`（训） | `+0.2913` | `+0.1334` | `+0.1579` | `+0.4733` | `+0.5222`（`0.0000`） | `14/14` | `+0.332` | `0` |
| `B2_OOD_B`（OOD 留出） | `+0.2845` | `+0.1268` | `+0.1577` | `+0.4458` | `+0.3300`（`0.0000`） | `14/14` | `+0.278` | `0` |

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
| 领域数据 | **微宇宙领域零下载开箱即跑**；温室需下载 AGC [2018 黄瓜](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)与 [2019 番茄](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)；水域/水文/生物反应器提供纯标准库一键下载脚本 `fetch.py` |

### 安装

```bash
git clone https://github.com/ECNU-ICALK/EcologyRSI-DSH.git && cd EcologyRSI-DSH
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
ecogym setup          # 安装智能体用的 Python 3.12 科学计算环境（numpy/pandas/scipy/scikit-learn/statsmodels）
ecogym dsh install    # 将「生态进化」插件安装到 DSH 的 web profile
```

如需运行温室领域，将两份 AGC 数据解压到 `$ECOGYM_DATA_ROOT`（默认 `~/.ecogym/data`）下的 `greenhouse/agc_cucumber_2018/` 和 `greenhouse/agc_tomato_2019/`（每个团队一个子目录）。如需获取**淡水水域（USGS / NEON + NOAA GEFS）**、**水文水库（ResOpsUS + Caravan）**或**生物反应器（Jena WWTP）**真实公开数据，直接运行内置纯标准库下载命令：

```bash
python -m ecogym.domains.aquatics.fetch --dataset all --include-gefs   # 下载 USGS 河流 + NEON 湖河 + NOAA GEFS（支持 --dry-run）
python -m ecogym.domains.hydrology.fetch                               # 下载 ResOpsUS 水库（支持 --archive / --caravan-dir）
python -m ecogym.domains.bioreactor.fetch                              # 下载 Jena WWTP 15m 曝气数据（支持 --source-csv）
```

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

1. **证据包与 VEEL 闭环**：每代评审前宿主自动生成分层证据——必读层 `triage.md`（零 LLM 诊断）、`overview.md`、`data_atlas.md`（Stage 0–1 分组异质性/漂移、Thresholdout 残差筛选、按数据集组数动态扩展的 `atlas_max_lines` `90–240` 行预算，以及仅限可见集的 `known_future` 目标相关性探查），以及防踩坑层 `experience_bank.md`（严格区分已确认机制、边界分化、过拟合陷阱、已证伪死路、冷启动待复核信号与已合入主干）、`trial_journal.md`、`attribution_ledger.md`、`lineage_chain.md` 与 `innovations.md`（内循环踏脚石 Diff 池）。
2. **评审工具、V15 探针加速/硬门控与跨领域 Mode B 训练**：
   - `screen_templates` / `check_candidate`：并行本地双折快筛、90s 本地耗时上限、死时距/AST 诊断与功能正交放行；对启用探针/诊断的 v2 任务采用**同扰动签名分组 + 单次 `fit()` 子进程批执行**（`run_predictor_scenarios` 将反事实调用次数缩减 3–4×）与**稀疏探针起点 GPU TSFM 推理**（`warmup_probe_tsfm`，严禁触碰封存期），并在外循环 `compare_suite` 中执行 strict fail-closed 探针与裁剪前诊断违约率门控（明确区分合法 `skipped_inactive` 与执行/提取异常；v1 任务零开销）。
   - `train_standalone_model`（Mode B 跨领域加固）：按任务独立计算并持久化 `season_steps` 与季节时距（零填充对齐 `S=1` 日尺度任务，消除 `S=24` 跨任务污染）；单域沿用共享列特征，异构跨领域自动切换为领域无关的**角色语义统计**（`action`/`environment`/`state`/`other`）+ 多时距（`step1`/`path_mean`/`far`）**`fit_future` 已知未来增量**与均摊 `O(1)` 推理缓存，直接支持多域 LODO 推理；同步提供跨 CPU/平台（AVX-512 / AVX2 / Apple arm64）确定性 `_canonical_float_bytes` `Frame.digest` 量化校验。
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
  evaluation/   评分、块自助法、符号秩/t 多任务配对门控、Bench、分层/反事实探针/压测与诊断注册（probes.py）
  harness/      内容寻址 Harness 库、差异比较与检查；起点种子 seed/
  episodes/     内循环：macOS/Linux 沙箱、FIFO/AIMD 网关、MCP 工具、TSFM 协变量键对齐、续跑、裁判与导出
  evolution/    外循环：loop · evolver · relay · beam · atlas · experience · playbook · pareto · discovery · verify · ensemble · evidence · fold
  arena/        参数级方法竞技：基线搜索、封存评测、确定性重放
  agents/       方法竞技 LLM 提案者
  domains/
    greenhouse/ 温室领域：AGC 2018/2019 v1/v2 规格、5 分钟清洗加载器、6h NWP vintages、控制专家、热力学诊断与套件（含精简套件）
    microcosm/  微宇宙藻类群落领域：内嵌实验 CSV、v1/v2 15 天孔槽与 OOD 加载器、控制专家、生态诊断与双域套件
    aquatics/   淡水水域领域：USGS 小时河流 + NEON 湖河/NOAA GEFS 加载器、水热物理专家与诊断、fetch.py 与套件
    hydrology/  水文水库领域：ResOpsUS + Caravan/CARS 加载器、水量平衡专家与诊断、fetch.py、独立及 4/5 域 LODO 套件
    bioreactor/ 生物反应器领域：Jena WWTP 15m UTC 清洗加载器、曝气硝化专家与诊断、fetch.py（原生 LODO 留出域）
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
| **任务 / 介绍** | 按「综合总任务组 / 单领域任务组 / 可选历史旧版 v1 与变体」分组展示全部 15 个套件与本地数据就绪状态（含缺失数据 `fetch.py` 拉取提示及新建进化前 HTTP 400 预检拦截）、采纳门槛与工作流说明 |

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
ecogym suites                                       # 查看全部内置 v1 预测与 v2 控制世界模型任务组
ecogym models                                       # 检查可用模型路由与鉴权状态
ecogym evaluate microcosm.b1.control@1 --preset expert                       # 内嵌开箱即跑：微宇宙 v2 条件控制专家（对比 --preset past_only_expert）
ecogym evaluate microcosm.b2.control@1:B2_OOD_A --preset expert              # 微宇宙 v2 正交未知控制组合外推验证（开发期 model_selection）
ecogym evaluate greenhouse.agc2018.cucumber.control_climate@1 --preset expert # 温室 v2 条件控制专家（需 AGC 数据）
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
| `ECOGYM_DATA_ROOT` | 外部领域数据根目录（AGC 温室 / Aquatics / Hydrology / Bioreactor） | `~/.ecogym/data` |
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
ecogym evaluate microcosm.b1.control@1 --preset expert          # v2 微宇宙控制世界模型（对比 --preset past_only_expert）
ecogym evaluate greenhouse.agc2018.cucumber.control_climate@1 --preset expert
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
| [温室 v2 控制世界模型说明](src/ecogym/domains/greenhouse/knowledge_control.md) | 温室 v2 原子设定值、6h NWP、非共线湿空气诊断、闭环天气相关性与缺失率迁移披露 |
| [微宇宙 v2 控制世界模型说明](src/ecogym/domains/microcosm/knowledge_control.md) | 微宇宙 v2 统一逐日稀释控制、零切孔池化/OOD 切分、生态不变量与反事实探针方向 |
| [淡水水域领域说明（Aquatics）](src/ecogym/domains/aquatics/knowledge.md) | USGS 小时河流、NEON 10 站点实测 `chla` 约束、NOAA GEFS 3D 预报与水物理诊断 |
| [水文水库领域说明（Hydrology）](src/ecogym/domains/hydrology/knowledge.md) | ResOpsUS + Caravan 入库径流与库容联合建模、水量平衡诊断与防洪混杂因果探针 |
| [生物反应器领域说明（Bioreactor）](src/ecogym/domains/bioreactor/knowledge.md) | Jena WWTP 曝气控制、PID 闭环混杂下的硝化化学计量单调性与 LODO 留出设定 |
| [v2 控制世界模型四轨外部基线总账（118 项）](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md) | Phase 1 Colab L4 四轨外部基线精度、分层、反事实探针通过率、裁剪前违约率与配对 Wilcoxon 检验明细 |
| [变更记录](CHANGELOG.md) | 每个版本与可交付里程碑的详细改动记录 |

---

## 开发与验证

```bash
make test                                              # 运行全部单元测试（核心 src/ecogym/ 全量测试套件 936+ 项 OK；缺外部 AGC/torch 数据依赖时自动跳过对应项）
PYTHONPATH=src .venv/bin/python -m unittest tests/ecogym/test_layers.py tests/ecogym/test_domains.py tests/ecogym/test_greenhouse_v2_control.py tests/ecogym/test_microcosm_v2_control.py tests/ecogym/test_evolution_v2_multidomain.py tests/ecogym/test_p0_evo_fixes.py tests/ecogym/test_domain_fetchers_real_schemas.py tests/ecogym/test_service_ui_readiness.py  # 运行分层、5 域注册、v2 控制、多域进化、V15 P0/P1 加固、真实 Schema 下载器与 UI 就绪预检测试
make lint                                              # uvx ruff@0.16.7 check src tests（0 错误）
node --check src/ecogym/web/plugin/lib/client.js       # 面板单文件语法检查（另含 Node.js 无头虚拟 DOM 回归测试）
uv lock --check --offline                              # 校验依赖锁文件与包元数据一致
```

`ecogym` 是 EcologyRSI-DSH 0.10.33 的彻底重写版本，`tests/ecogym/golden/` 保留了 0.10.33 生成的金标准数据，`test_parity.py` 持续校验两份温室数据集的全部列、分区边界、逐格基线、计分起点以及专家/recipe 种子的逐格 RMSE（误差 `< 1e-12`）。

---

## 许可

版权所有 © 2026 EcologyRSI contributors，保留所有权利。见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
