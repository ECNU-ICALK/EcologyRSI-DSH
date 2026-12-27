# 数据集、任务套件与防泄漏评测协议明细

本文档收纳 `ecogym` 全部 **5 大生态领域、14 份内置数据集（4 份 v1 预测 + 10 份 v2 可控世界模型，含微宇宙 `@2` 物理孔严格零交集协议）与 19 个任务套件**的完整规格、时间/任务/物理单元三重防泄漏切分与三层评测门控细则。

---

## 1. 内置数据集明细（14 份）

### 1.1 v1 生态时间序列预测数据集（SHA-256 金标准逐位锁定，零破坏）

| 数据集 ID（领域） | 获取与步长 / 规模 | 实例（Episode） | 预测目标 × 时距（计分格） | 核心机制与难点 |
| --- | --- | --- | --- | --- |
| **`agc_cucumber_2018`**<br>温室气候 | [AGC 2018](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)（需下载）<br>`1h`，115 天（`2,754` 行） | **5 隔间**（`AiCU`/`DeepGreens`/`Croperators`/`Sonoma`/`iGrow`） | **3 × 3 = 9 格**：气温、湿度、CO₂；`h = 1, 6, 24h` | 23 列外生输入（排除 9 列 `outcome`）；强 24h 昼夜周期与控制设定值响应 |
| **`agc_tomato_2019`**<br>温室气候 | [AGC 2019](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)（需下载）<br>`1h`，166 天（`3,983` 行） | **5 隔间**（`AICU`/`Automatoes`/`Digilog`/`IUACAAS`/`TheAutomators`） | **3 × 3 = 9 格**：同上；`h = 1, 6, 24h` | 37 列外生输入（排除 13 列 `outcome`）；冬→春强跨季漂移，含夏令时跳表 |
| **`microcosm_algae_b1_2026`**<br>微宇宙藻类群落 | **已内嵌，开箱即跑**<br>`1d`，每工况 42 孔 × 12 天（`504` 有效行） | 温 × 光 × 磷配对 **4 工况**（`B1_T25/T35_L0/L9`） | **5 × 3 = 15 格**：5 种微藻 `log₁₀(1+计数)`；`h = 1, 2, 3d` | Day 6→7 已知 25× 脉冲稀释、未接种结构零、种间竞争；孔间插 3 天 `NaN` 防穿越 |
| **`microcosm_algae_b2_2026`**<br>微宇宙藻类群落 | **已内嵌，开箱即跑**<br>`1d`，每工况 40 活跃孔 × 12 天（`480` 有效行） | 光色 × N/P 与光强梯度 **8 工况**（`B2_RD/BU/RB_*`、`WT_*`） | **4 × 3 = 12 格**：Block 2 为 4 种活跃微藻（排除 S3）；`h = 1, 2, 3d` | 同上 + 约 `3.4%` 采图缺失记为 `NaN` |

> 加载温室低频表时自动叠加可用性延迟（`24h`/`168h`），杜绝提前读取汇总列；微宇宙每孔 12 天后插 3 天 `NaN` 隔离带，保证五段切分严格落在完整孔边界上。全部 v1 数据集、`@1` 基准与 `ecogym.frame/1` 缓存格式由 `tests/ecogym/golden/*.json` SHA-256 金标准逐位锁定。

### 1.2 v2 可控生态世界模型数据集（`当前状态 + 未来控制序列 known_future -> 未来状态`）

| 数据集 ID（领域） | 获取与步长 / 规模 | 实例（Episode） | 预测目标 × 时距（计分格） | `known_future` 控制序列与核心机制 |
| --- | --- | --- | --- | --- |
| **`agc_cucumber_2018_v2`**<br>温室控制世界模型 | [AGC 2018](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)（需下载）<br>`1h`（5 分钟预聚合清洗），115 天 | **5 隔间**（`AiCU`/`DeepGreens`/`Croperators`/`Sonoma`/`iGrow`） | **3 × 3 = 9 格**：`air_temperature`、`vpd_kpa`、`co2_concentration`；`h = 1, 6, 24h` | 4 原子设定值 `action` + 4 通道 6h 周期 3D `vintages` NWP；`HumDef_Vip` 单位对齐与 `Routine/Override` 目标时刻分层 |
| **`agc_tomato_2019_v2`**<br>温室控制世界模型 | [AGC 2019](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)（需下载）<br>`1h`（5 分钟预聚合清洗），166 天 | **5 隔间**（`AICU`/`Automatoes`/`Digilog`/`IUACAAS`/`TheAutomators`） | **3 × 3 = 9 格**：同上；`h = 1, 6, 24h` | 同上 4 原子 `*_sp` + 3D NWP；严格隔离 `*_vip`（`controller_vip`）与辐射联锁 `lighting_setpoint`（`reactive_action`）仅作历史输入 |
| **`microcosm_algae_b1_2026_v2`**<br>微宇宙控制世界模型（`@1` 兼容） | **已内嵌，开箱即跑**<br>`1d`，每实例 168 孔（21 群落 × 8 处理，零切孔 `48/32/32/32/24`） | **3 等长实例**：`B1_POOLED` + 互补正交 `B1_OOD_A` / `B1_OOD_B` | **5 × 3 = 15 格**：5 种微藻 `log₁₀(1+计数)`；`h = 1, 2, 3d` | 统一原子逐日 `dilution_event`（Day 7 为 1）+ 未来温×光×磷 `environment`；`B1_OOD_A/B` 测 100% 未知控制组合外推（保留 `@1` 历史可比性） |
| **`microcosm_algae_b2_2026_v2`**<br>微宇宙控制世界模型（`@1` 兼容） | **已内嵌，开箱即跑**<br>`1d`，每实例 320 孔（20 活跃群落 × 16 处理，零切孔 `96/64/48/64/48`） | **3 等长实例**：`B2_POOLED` + 互补正交 `B2_OOD_A` / `B2_OOD_B` | **4 × 3 = 12 格**：4 活跃微藻 `log₁₀(1+cells/mL)`（排除 S3）；`h = 1, 2, 3d` | 同上原子逐日 `dilution_event` + 光色×N/P×光强未来控制；`B2_OOD_A/B` 测未知组合与 `3ND/6ND` 插值 / `9ND` 外推（保留 `@1` 历史可比性） |
| **`microcosm_algae_b1_2026_v2_disjoint`**<br>微宇宙控制世界模型（`@2` 物理孔隔离） | **已内嵌，开箱即跑**<br>`1d`，每实例 **96 孔**（V34/V35 零切孔 **`12/8/20/32/24`**；训练/留出群落池严格不相交） | **3 等长实例**：`B1_POOLED` + `B1_OOD_A`（训） / `B1_OOD_B`（留） | **5 × 3 = 15 格**：5 种微藻 `log₁₀(1+计数)`；`h = 1, 2, 3d` | 同上控制序列；训练群落池 `{1,2,9,10,12,13,18,19,21}`（`POOLED`: fit `{1,12,13,21}` / uq `{2,19}` / ms `{9,10,18}`）vs 留出 `{4,6,8,14,17}`；经 `task/isolation.py` Check #1–#4 强制训练/留出、开发/封存、OOD 及同侧跨任务 `(fit∪uq) ∩ ms == ∅` 四重零交集（V35 `ecogym.loaders/6`） |
| **`microcosm_algae_b2_2026_v2_disjoint`**<br>微宇宙控制世界模型（`@2` 物理孔隔离） | **已内嵌，开箱即跑**<br>`1d`，每实例 **192 孔**（V34/V35 零切孔 **`24/16/40/64/48`**；训练/留出群落池严格不相交） | **3 等长实例**：`B2_POOLED` + `B2_OOD_A`（训） / `B2_OOD_B`（留） | **4 × 3 = 12 格**：4 活跃微藻 `log₁₀(1+cells/mL)`（排除 S3）；`h = 1, 2, 3d` | 同上四重物理孔零交集与净 OOD 协议（训练 8 群落池 `{1,6,8,12,14,18,20,21}`：`POOLED` fit `{8,12,21}` / uq `{1,20}` / ms `{6,14,18}` vs 留出 `{4,5,7,11,17}`；V35 `ecogym.loaders/6`）；受 **8 群落零泄漏 4:1 守恒上界**约束：`B2_OOD_A.ms` 占去 `5×8=40` 个 `E_unseen` 孔后，全训练池仅余 `≤24/80` 开发孔（`{6,14,21}×E_unseen`）可无泄漏落于 `B2_OOD_A.ms` 之外，故 `B2_POOLED` 可见期 `fit+uq`（40 孔）呈 `32 E_seen : 8 E_unseen`（4:1）分布 |
| **`usgs_river_hourly`**<br>淡水水域 · USGS 河流 | [USGS OGC API](https://api.waterdata.usgs.gov/ogcapi/v0/)（`fetch.py`）<br>`1h` UTC（15m 预清洗、零 DST 跳表） | **10 独立实测低冰流域站**（8 训 + 留出 `06934500`/`14211720`） | **3 × 3 = 9 格**：`water_temperature`、`dissolved_oxygen`、`log1p_discharge`；`h = 1, 6, 24h` | 3D NWP `(N, 24)` + 可选上游大坝下泄 `upstream_release_log1p`（自流站自动跳过）；`storm_flow_flag` 分层与亨利定律 `water_physics@1` 诊断 |
| **`neon_aquatics_daily`**<br>淡水水域 · NEON 湖河 | [NEON EFI + NOAA GEFS](https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/targets/project_id=neon4cast/duration=P1D/aquatics-targets.csv.gz)（`fetch.py`）<br>`1d` | **10 实测 `chla` 站点**（7 湖泊 + 3 非涉水河流；涉水溪流不伪造 `chla`） | **3 × 3 = 9 格**（`lakes@1`：`T/DO/chla`）或 **2 × 3 = 6 格**（`thermal_do@1`）；`h = 1, 3, 7d` | 真实 NOAA GEFS 3D `(N, 7)` 预报（自动 `K→°C` 与降水通量换算）+ 年周期日历；`aquatic_event_flag` 分层与 `water_physics@1` 诊断 |
| **`resopsus_reservoir_daily`**<br>水文水库 · ResOpsUS | [ResOpsUS](https://doi.org/10.5281/zenodo.5893641) + [Caravan/CARS](https://doi.org/10.5281/zenodo.6578598)（`fetch.py`）<br>`1d` | **10 座跨气候美国水库**（`RES_SHASTA`..`RES_HOOVER`） | **2 × 3 = 6 格**：`inflow_m3s` + `storage_mcm`（入库流量严禁进未来）；`h = 1, 3, 7d` | 人工下泄决策 `outflow_m3s`（`action`）+ 7 天 3D NWP `(N, 7)`；`interval_any` `high_release_flag` 分层与 `water_balance@1` 诊断 |
| **`jena_wwtp_hourly`**<br>生物反应器 · Jena WWTP | [Jena WWTP](https://doi.org/10.5281/zenodo.24832738)（CC-BY-4.0，`fetch.py`）<br>`1h` UTC（15m 预清洗、零 DST） | **原生 LODO 零样本留出域**（`WWTP_JENA_MAIN`） | **3 × 3 = 9 格**：`dissolved_oxygen`、`ammonium_n`、`nitrate_n`；`h = 1, 6, 24h` | 原子曝气供气 `aeration_airflow`（`action`；进水流量严禁进未来）；`aeration_override_flag` 分层与 `nitrification@1` 诊断 |

各领域详细机理、控制语义与反事实探针定义见源码内领域文档：
- 温室 v2：[`src/ecogym/domains/greenhouse/knowledge_control.md`](../src/ecogym/domains/greenhouse/knowledge_control.md)
- 微宇宙 v2：[`src/ecogym/domains/microcosm/knowledge_control.md`](../src/ecogym/domains/microcosm/knowledge_control.md)
- 淡水水域：[`src/ecogym/domains/aquatics/knowledge.md`](../src/ecogym/domains/aquatics/knowledge.md)
- 水文水库：[`src/ecogym/domains/hydrology/knowledge.md`](../src/ecogym/domains/hydrology/knowledge.md)
- 生物反应器：[`src/ecogym/domains/bioreactor/knowledge.md`](../src/ecogym/domains/bioreactor/knowledge.md)

---

## 2. 五段防泄漏时间切分（示例规模）

相邻段之间强制插入隔离带（温室 `24h`、微宇宙 `3d`），程序评测时严格按 `causal_stream/2` 仅在目标阶段开始前（`t < stage_start`）拟合、逐时刻因果推理：

| 阶段（角色 / 可见性） | 温室 2018 `AiCU` | 温室 2019 `AICU` | 微宇宙 B1（整孔/零切孔） | 微宇宙 B2（整孔/零切孔） |
| --- | --- | --- | --- | --- |
| **`calibration_fit`**（本地训练 · 智能体可见） | `576h`（`449` 起点） | `836h`（`765` 起点） | 10 孔 / 5 群落（`80` 起点） | 10 孔 / 5 群落（`50–69` 起点） |
| **`calibration_uq`**（本地验证 · 智能体可见） | `225h`（`154` 起点） | `336h`（`265` 起点） | 6 孔 / 3 群落（`48` 起点） | 8 孔 / 4 群落（`54–64` 起点） |
| **`model_selection`**（隐藏期 · **仅宿主可见**） | `804h`（`683` 起点） | `1,172h`（`1,101` 起点） | 12 孔 / 6 群落（`96` 起点） | 8 孔 / 4 群落（`38–59` 起点） |
| **`validation`**（封存测试 1 · 验收前不可见） | `527h`（`406` 起点） | `772h`（`651` 起点） | 8 孔 / 4 群落（`64` 起点） | 8 孔 / 4 群落（`44–64` 起点） |
| **`final_test`**（封存终测 · `val` 后开启） | `528h`（`407` 起点） | `773h`（`702` 起点） | 6 孔 / 3 群落（`48` 起点） | 6 孔 / 3 群落（`34–48` 起点） |

---

## 3. 全部 19 个内置任务套件（训练 / 留出与门控）

进化仅在 `train` 集合上迭代，结束后在未见过的 `holdout`（含跨领域原生 LODO 零样本未见域）与封存期上一次性配对验证；`task/isolation.py` 与账本自动阻断跨套件留出及跨运行/制品物理单元走私泄漏。

### 3.1 v2 可控生态世界模型套件

共 13 个套件（含 4 个微宇宙 `@2` 物理孔严格零交集套件），全部默认启用反事实探针（`require_probes = true`）与裁剪前诊断违约率 `≤ 5%` 硬门控：

| 任务套件 ID | 规模（训 / 留） | 训练任务（`train`） | 留出任务（`holdout`） | 统计与物理门控 |
| --- | --- | --- | --- | --- |
| `ecology.control.cross_domain@2`（v2 双域联合·**`@2` 物理孔隔离推荐**） | **8 / 4** | 温室 4 隔间 + 微宇宙 `@2` 4 物理孔隔离折（`B1/B2_POOLED`、`B1/B2_OOD_A`） | `Sonoma`、`Automatoes`、`microcosm.b1/b2.control@2:B1/B2_OOD_B` | 符号秩 95% + 探针 + 诊断≤5% + 物理孔零交集 |
| `ecology.world_model.5domain@2`（旗舰·5 域 LODO·**`@2` 物理孔隔离推荐**） | **10 / 11** | 温室×2 + 微宇宙 `@2` OOD×2 + NEON 湖×2 + ResOpsUS×2 + USGS 1h 河流×2 | 10 域内 OOD（含微宇宙 `@2` 物理孔隔离）+ **原生 LODO 域** `bioreactor.jena.aeration@1` | 符号秩 95% + 探针 + 诊断≤5% + 物理孔零交集 |
| `ecology.world_model.4domain@2`（Config A·4 域 LODO·**`@2` 物理孔隔离推荐**） | **8 / 10** | 温室×2 + 微宇宙 `@2` OOD×2 + NEON 湖×2 + ResOpsUS×2 | 8 域内 OOD（含微宇宙 `@2` 物理孔隔离）+ **2 原生 LODO 未见域**（`bioreactor`、`usgs`） | 符号秩 95% + 探针 + 诊断≤5% + 物理孔零交集 |
| `ecology.world_model.5domain@1`（旗舰·5 域 LODO·`@1` 兼容） | **10 / 11** | 温室×2 + 微宇宙 `@1` OOD×2 + NEON 湖×2 + ResOpsUS×2 + USGS 1h 河流×2 | 10 域内 OOD + **原生 LODO 域** `bioreactor.jena.aeration@1` | 符号秩 95% + 探针 + 诊断≤5% |
| `ecology.world_model.4domain@1`（Config A·4 域 LODO·`@1` 兼容） | **8 / 10** | 温室×2 + 微宇宙 `@1` OOD×2 + NEON 湖×2 + ResOpsUS×2 | 8 域内 OOD + **2 原生 LODO 未见域**（`bioreactor`、`usgs`） | 符号秩 95% + 探针 + 诊断≤5% |
| `ecology.control.cross_domain@1`（v2 双域联合·`@1` 兼容） | **8 / 4** | 温室 4 隔间 + 微宇宙 `@1` 4 池化/OOD 折 | `Sonoma`、`Automatoes`、`B1_OOD_B`、`B2_OOD_B` | 符号秩 95% + 探针 + 诊断≤5% |
| `greenhouse.control.climate@1`（v2 温室） | **8 / 2** | 2018 4 隔间 + 2019 4 隔间 | 高动态 `Sonoma`、`Automatoes` | 符号秩 95% + 探针 + 诊断≤5% |
| `greenhouse.control.compact@1`（v2 温室精简） | **4 / 2** | 2018 `AiCU/DeepGreens` + 2019 `AICU/Digilog` | 高动态 `Sonoma`、`Automatoes` | 配对 t 95% + 探针 + 诊断≤5% |
| `microcosm.control.world_model@2`（v2 微宇宙·**`@2` 物理孔隔离·内嵌推荐**） | **4 / 2** | `microcosm.b1/b2.control@2`（`POOLED`、`OOD_A`） | `microcosm.b1/b2.control@2`（`B1_OOD_B`、`B2_OOD_B`） | 配对 t 95% + 探针 + 诊断≤5% + 物理孔零交集 |
| `microcosm.control.world_model@1`（v2 微宇宙·`@1` 兼容·内嵌） | **4 / 2** | `B1_POOLED`、`B1_OOD_A`、`B2_POOLED`、`B2_OOD_A` | `B1_OOD_B`、`B2_OOD_B` | 配对 t 95% + 探针 + 诊断≤5% |
| `aquatics.usgs.hourly@1`（v2 小时河流） | **8 / 2** | 8 座连续水文站 | `USGS_06934500`、`USGS_14211720` | 符号秩 95% + 探针 + 诊断≤5% |
| `aquatics.neon.daily@1`（v2 日尺度湖河） | **8 / 2** | 8 座实测 `chla` 站点 | 寒带湖 `NEON_PRLA`、`NEON_TOOK` | 符号秩 95% + 探针 + 诊断≤5% |
| `hydrology.resopsus.control@1`（v2 水文水库） | **8 / 2** | 8 座跨气候水库 | `RES_FOLSOM`、`RES_HOOVER` | 符号秩 95% + 探针 + 诊断≤5% |

### 3.2 v1 生态时间序列预测套件

共 6 个套件，全部保持 SHA-256 金标准零破坏兼容：

| 任务套件 ID | 规模（训 / 留） | 训练任务（`train`） | 留出任务（`holdout`） | 采纳检验 |
| --- | --- | --- | --- | --- |
| `greenhouse.wide.climate@2`（v1 推荐） | **8 / 2** | 2018 `AiCU/DeepGreens/Croperators/iGrow` + 2019 `AICU/Automatoes/Digilog/TheAutomators` | 2018 `Sonoma`、2019 `IUACAAS` | `repeats=2`，符号秩 95% |
| `microcosm.community@1`（v1 推荐·内嵌） | **8 / 4** | B1 `T25_L0/T35_L0/T25_L9` + B2 `RD_N100/RD_N001/BU_N100/RB_N001/WT_L0_L3` | B1 `T35_L9`、B2 `BU_N001/RB_N100/WT_L6_L9` | `repeats=2`，符号秩 95% |
| `ecology.cross_domain@1`（v1 双域） | **8 / 6** | 4 温室 + 4 微宇宙 | 两域共 6 留出 | `repeats=2`，符号秩 95% |
| `ecology.all@1` / `greenhouse.wide.climate@1` / `greenhouse.climate@1` | `16/6`、`8/2`、`4/6` | 全域合并 / 8 隔间 t 版 / 4 隔间轻量版 | 6 / 2 / 6 留出 | 符号秩 / 配对 t 95% |

---

## 4. 评分公式与三层门控细则

1. **单任务得分（有界对称 RMSE 技能）**：
   ```text
   skill_c = (RMSE_基线 - RMSE_模型) / max(RMSE_模型, RMSE_基线) ∈ [-1, 1]   # 缺测按 -1 罚分，总分取全部计分格均分
   ```
   朴素基线在 `calibration_fit` 上逐格择优持续性 `y(t)` vs 季节值（微宇宙全用持续性）；预测先裁剪至物理有效区间（v2 诊断在裁剪前计算违约率）。
2. **内循环防过拟合（`walk_forward/1`）**：提交须满足 100% 覆盖、超过 `calibration_uq` 有效替换门槛（前 3 次检验免费，超出递增 Ladder 惩罚）、3 子窗无严重退化，并在早折 `calibration_pre` 上保持一致正向增益。
3. **外循环采纳门控（`compare_suite`）**：常规采纳须同时满足平均增益 `delta > 0.005`、95% 符号秩/t 区间下限 `> 0`（多候选按 Bonferroni 校正）且无任一训练任务可信退化 `> 0.03`；确定性快通模式支持全任务零退化 `pareto_improvement`；v2 套件额外执行 strict fail-closed 反事实探针门控（`require_probes = true`）与裁剪前诊断违约率门控（`max_diagnostic_violation_rate = 0.05`），任一失败直接拒收并阻断帕累托绕过。
