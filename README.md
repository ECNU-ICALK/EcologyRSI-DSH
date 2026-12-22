# EcologyRSI-DSH · ecogym

**让大模型研究智能体在生态预测与可控世界模型任务上自主做研究，在零泄漏因果评测与严格统计门控下，一代代进化自己的工作方式（Harness）。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![Domains: 5 Ecological Domains](https://img.shields.io/badge/domains-5%20Ecological%20Domains-0e8a16)
![Tests: 1895 OK](https://img.shields.io/badge/tests-1895%20OK-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

> **一句话看懂**：大模型本身权重冻结，进化的对象是智能体带进任务的 **Harness**（普通文件构成的工作说明、技能、代码模板 `template/` 与经验库）。框架支持 **Mode A（纯 CPU 进化 Harness）** 与 **Mode B（零预下载自主 GPU 建模与训练 + 智能体按需动态获取开源 PyPI 框架与 HuggingFace 权重，支持从零自主设计架构或离线封装微调）**，持续沉淀可跨任务迁移的 Harness 资产与带客观结果标注的多轮训练轨迹。

## 目录

- [它怎么工作](#它怎么工作)
- [核心实验结果](#核心实验结果)
- [内置领域与评测协议](#内置领域与评测协议)
- [快速开始](#快速开始)
- [系统架构与常用命令](#系统架构与常用命令)
- [文档导航与开发验证](#文档导航与开发验证)

---

## 它怎么工作

给定一组生态预测或可控世界模型任务（`当前状态 + 未来控制序列 -> 未来状态`），`ecogym` 持续运转两层闭环：

```mermaid
flowchart LR
  H["在任 Harness<br/>说明 · 技能 · template/ · 经验"] --> A["① 内循环解题<br/>隔离沙箱读可见数据<br/>写因果程序 · 双折前滚提交"]
  A --> J["② 宿主确定性裁判<br/>隐藏期流式打分（无 LLM）<br/>v2 同步跑反事实探针与不变量"]
  J --> E["③ 外循环进化<br/>评审读分诊/图谱/经验库 VEEL<br/>提出正交候选（束搜索 × 接力）"]
  E --> G{"④ 统计与物理门控<br/>95% 区间严正 · 无单任务崩溃<br/>v2 须过探针与违约硬门控"}
  G -- "采纳替换" --> H
  G -. "进化结束后" .-> V["独立验收<br/>留出任务 + 封存期"]
```

- **研究与裁判完全隔离**：研究智能体运行在隔离沙箱（macOS `sandbox-exec` / Linux `bwrap`），真实密钥只留在宿主网关；隐藏期成绩全部由宿主逐时刻因果流式计算，杜绝未来泄漏与大模型自评自嗨。
- **可追溯、防幻觉进化**：每版 Harness 按内容摘要存档、逐行可 `diff`；外循环内置可验证经验库（VEEL）、代内小批接力、Top-K 束搜索与强模板自动快速通道，所有事件写入带哈希链的 SQLite 账本（随时中断续跑）。
- **开箱即用的可视化插件**：不改动 DeepSeek Harness（DSH）本体，以侧栏「生态进化」插件嵌入，支持本地直连远程 Colab / Linux 服务器实时看曲线、热力图与回合轨迹。

![DSH「生态进化」面板概览：多代进化曲线、采纳结论与 KPI 诊断条](docs/images/panel-overview.png)

<details>
<summary>展开查看面板其他界面（逐代接力快筛 / 版本谱系热图 / 新建进化配置）</summary>

**每一代（接力快筛与单回合芯片）**

![每一代](docs/images/panel-generations.png)

**版本与成绩（交互式演化谱系图与全任务热图）**

![版本与成绩](docs/images/panel-versions.png)

**新建进化（Top-K 束进化、接力槽位与预算估算）**

![新建进化](docs/images/panel-new.png)

</details>

---

## 核心实验结果

### 怎么读懂下面的结果？（2 把尺子 + 当前真实水平）

- **看“准不准”——预测技能分 `skill`（`[-1, 1]`，越高越好）**：`0.00` = 照搬当前值的傻瓜基线，`+0.20 / +0.45` ≈ 预测误差（RMSE）比傻瓜基线降低约 **20% / 45%**；**人类手工专家线 `expert_equal_history`** 是“及格线”（v1 温室 `0.1464` / 微宇宙 `0.4055`，v2 微宇宙 `@2` `0.2391` / 跨领域 `@1` `0.2878`），**明显超过它才说明自动进化强于人手写机理模型**。
- **看“真懂假懂”——反事实探针通过率（v2 专属，`0%–100%`）**：人为改动未来控制（如调高暖气设定值、加 25× 脉冲稀释）时，模型预测的变化方向符合自然规律的比例。`40%–50%` 意味着只靠相关性猜、一改控制就反方向；**`≥90%` 且裁剪前物理违约 `0.00%`** 才算真懂物理/生态因果。
- **我们目前做到哪一步（强项 vs 短板）**：
  - **已证实强项**：
    - **v1 双域打平/登顶 SOTA**：纯 CPU 进化在微宇宙以 **`0.4923`** 力压全部 29 项外部 CPU/GPU 基线拿总榜 #1；温室 GPU Mode B 跃升至 **`0.2542`** 逼近零样本榜首 `Chronos-3`，且纯 CPU 长期版在完全未见的**封存未来期（`validation`）从 `0.093 → 0.175` 实打实翻倍**（非刷训练集过拟合）。
    - **v2 微宇宙 `@2` 严格物理孔隔离（4 路 10 代全完结）**：V21/V23 全部 4 路进化均在 **4/4 训练任务全胜手工控制专家（`0.2391`）**，裁剪前物理违约全线 **`0.00%`**——**Mode A 纯 CPU 达 `0.2895–0.2948`（`+0.050~+0.056`，探针 `94.1%–99.2%`），Mode B GPU 达 `0.2738–0.2803`（探针 `95.3%–100.0%`）**；其中 V23 Mode B（G9a）**首次把自主训练的双 CUDA 序列制品（`dlinear_revin` + `timexer_revin`）采纳入模并保持 `100.0%` 探针**（同轮对照无制品兄弟候选净胜 `+0.0055`）。
    - **v2 跨领域 `@1` 突破 `≥90%` 因果 + 超越专家**：开启硬探针与不变量门控后，V16-Final Mode A 达 **`0.3420`**（较双域专家 `+0.0542`，8/8 全胜，探针 **`92.5%`**；G7a 候选达 `0.3442` / **`95.0%`**）；V21 Mode B（G4a）达 **`0.3065`**（8/8 全胜，探针 **`93.0%`**，违约 `0.00%`；温室探针 **`95.0%`**、微宇宙 `@1` 技能 **`0.4221`** 超专家 `+0.0737`）。
  - **当前短板（下一步靶心）**：
    - **v2 进化尚未做留出与封存独立验收**：V16–V23 全部 v2 成绩目前均仅来自 `model_selection` 训练集，尚未运行 `ecogym evolve verify --holdout` / `--sealed validation` 验证未见任务与未来期泛化。
    - **跨领域温室精度与预训练权重接入仍滞后**：跨领域联合运行时，温室被动技能（`~0.19`）仍落后于温室专家（`0.2273`）与零样本 `Chronos-3`（`0.4192`）；Mode B 已能自主下载 `TimesFM-2.5` / `Granite-TTM` / `TiRex-2` 权重，但尚未接入已采纳 v2 模板，且 `@2` 上 Mode B 总分（`0.2738–0.2803`）暂落后 Mode A（`0.2895–0.2948`）约 `0.015`（V24/V25 已针对这两点完成闭环修复与加固）。
    - **外部基线待按现行口径补齐**：现有 118 项外部 v2 基线运行于 `2026-12-16` 的 `@1` 旧探针口径，尚未覆盖 `@2` 物理孔隔离套件、现行 `probes.py` 及 3 个新领域（水域 / 水文 / 生物反应器）。

下面用**三个递进实验**展开完整证据：

| 实验主线 | 评测规模与口径 | 一句话核心结论 |
| --- | --- | --- |
| [**实验一 · v1 双域自进化 vs 外部 SOTA**](#实验一自主进化能否持续变强并挑战外部-sotav1-双域mode-a-纯-cpu--mode-b-gpu-工具) | 温室 + 微宇宙 · 118 项有效零泄漏基线（T4） + V9/V14 自进化 | 纯 CPU 进化在微宇宙以 **`0.4923`** 夺总榜 #1；接入 GPU 工具（Mode B）后温室跃升至 **`0.2542`**，超越 `Chronos-2` 与 `Chronos-3 Univar` |
| [**实验二 · v2 精度与因果断层**](#实验二v2-可控世界模型为什么被动精度高--懂因果118-项有效基线实测) | 温室 v2 + 微宇宙 v2 `@1` · 118 项有效零泄漏基线（`2026-12-16` 严格探针口径） | 引入未来控制使被动技能暴涨 **`+0.26~+0.27`**，但纯观测模型在旧严格口径下探针仅 **`24%–70%`**（温室即便按现行宽松探针仍停在 `≤71%`，`Chronos-3` 仅 `≤53%`） |
| [**实验三 · v2 自进化最新实跑（V16-V23）**](#实验三v2-可控世界模型自主进化实跑v16-v23-完结与跨领域突破) | `microcosm@2` 4 路 10 代全完结 + `cross_domain@1` 联合长跑 | `@2` 4 路全胜专家（Mode A **`0.2948` / `0.2895`**，Mode B **`0.2803` / `0.2738`**，探针 **`94.1%–100.0%`**，违约 `0.00%`）且首纳双 GPU 序列制品；跨领域达 **`0.3420`**（`92.5%` 探针），但温室被动技能与留出/封存验收仍待补强 |

> **统一评测口径**：除长期封存验收专项外，全部主表均严格限定在**隐藏期 `model_selection`** 零泄漏同口径评测，**绝不触碰封存期 `validation` / `final_test`**。

### 实验一：自主进化能否持续变强并挑战外部 SOTA？（v1 双域：Mode A 纯 CPU × Mode B GPU 工具）

**核心结论**：从朴素 `seed` 独立起步，**纯 CPU 进化（Mode A）**即可显著超越全部传统统计、树集成与在线 CPU 基线，并在微宇宙群落以 **`0.4923`** 力压全部 29 项外部 CPU/GPU 基线登顶 #1；接入 **GPU 模型工具（Mode B）** 后，温室进化一举跃升至 **`0.2542`**，超越 `Chronos-2` 与 `Chronos-3 Univar`，逼近零样本榜首 `Chronos-3 Covariates`（`0.2690`）。

![v1 双域自主进化（Mode A / Mode B）与外部 SOTA 四轨代表对比](docs/images/readme-v1-evolution-vs-sota.png)

*读图提示：红色柱为本项目自进化结果，柱内白点 `○` → 柱右端（金色连线）即从第 0 代起点到采纳版本的真实跃升幅度；竖直虚线为人类手工专家线。*

#### 1. 代表自主进化轨迹（全部独立 `seed` 起步，含最新 Colab V14 实跑）

| 领域 / 套件 | 代表运行与模式 | 起点 → 最终采纳（8 训练任务） | 核心亮点 |
| --- | --- | --- | --- |
| **温室气候**<br>`greenhouse.wide.climate@2` | **V14 Mode B（L4 GPU 工具）**<br>`evo:96b307eb56ea`（停于第 7/8 代） | `0.1372 → 0.2464`（第 1 代）→ **`0.2542`**（第 5 代采纳*）<br>*（第 7 代候选达 `0.2547`，7/8 胜出）* | 自主将 `chronos3_cov` 融入锚点+残差模板，超越 `Chronos-2 Cov`（`0.2311`）与 `Chronos-3 Univar`（`0.2315`） |
| **温室气候**<br>`greenhouse.wide.climate@2` | **V14 Mode A（纯 CPU 单次最新）**<br>`evo:94d45c01d94b`（停于第 9/10 代） | `0.1419 → 0.2028`（第 1 代）→ **`0.2109`**（第 6 代采纳）<br>*（累计 4 次采纳，第 9 代候选达 `0.2117`）* | 刷新纯 CPU 单次进化记录（超越 V4 `0.2067` / V9 `0.2023`）与全部 CPU 静态/在线基线 |
| **温室气候**<br>`greenhouse.wide.climate@2` | **Local 4-Run（纯 CPU 长期验收）**<br>4 次接续，800+ 回合 | 隐藏期 **`0.2180`** · 留出 **`0.2160`**<br>封存 `validation`（10 隔间）：`0.093 →` **`0.175`** | 连续 3 轮封存期增益区间均严格 `> 0`，证实跨时期真实泛化 |
| **微宇宙群落**<br>`microcosm.community@1` | **Colab V9 Mode A（纯 CPU 峰值）**<br>`evo:34c1dafba48d` | `0.3878 →` **`0.4923`**（第 7 代采纳，累计 3 次）<br>*（纯模板 `0.4938` / 第 8 代候选 `0.4947`）* | 较等历史专家（`0.4055`）高 **`+0.0868`**，**力压全部 29 项 CPU/GPU 外部基线登顶 #1** |
| **微宇宙群落**<br>`microcosm.community@1` | **V14 Mode B（L4 GPU 工具，完结）**<br>`evo:0139a044b0f2`（8/8 代） | `0.3321 → 0.4288`（第 1 代）→ **`0.4573`**（第 2 代采纳）<br>*（第 6 代候选达 `0.4662`）* | 仅用 **2 代** 即自主引入 `tabpfn_v2` 融合树集成突破 `0.45+`（较 Mode A 显著提速） |

> \*注：`evo:96b307eb56ea` 第 5 代采纳版本（`e580097c8d21`）在第 5/6 代因单任务 `agc2018` 触发预热回退录得 `0.2460`，第 7 代全部 8 任务完整恢复后实测为 **`0.2542`**；表中标为“仅训”的里程碑不参与留出榜混排。

<details>
<summary>展开查看早期历史里程碑与统计门控校准对照（Colab V3 / V4 / V8）</summary>

- **温室早期对照（Colab V3 → V4）**：引入 `k≤2` Bonferroni 检验力保护后，Colab V3 实现首代采纳，V4（`evo:f517a068ef03`）经 G4a 7/8 胜出与 G7a 8/8 帕累托登顶 `0.2067`（3 次采纳）。
- **微宇宙早期对照（Colab V8）**：`evo:0ecf11c10dd9` 从 `0.3581` 经 G2a 采纳升至 `0.4033`；未采纳候选 G3a 虽达 `0.4256`，但 95% 区间下限 `-0.00080` 跨 0 被统计门控拦截，体现门控防过拟合约束。
- **v1 跨领域套件（`ecology.cross_domain@1`）**：`8 训练（4 温室 + 4 微宇宙）/ 6 留出`，全部 19 个套件明细见 [`docs/datasets-and-suites.md`](docs/datasets-and-suites.md)。

</details>

#### 2. 四轨外部 SOTA 冠军速查（118 项有效零泄漏实测 + 6 项硬件/授权跳过，Colab T4 Gate 3）

| 评估轨道 | 温室（8 训 / 2 留出） | 微宇宙（8 训 / 4 留出） |
| --- | --- | --- |
| **Track IV · 本项目自进化** | GPU 工具 Mode B **`0.2542`**（仅训）<br>纯 CPU Mode A **`0.2180 / 0.2160`** | 纯 CPU Mode A **`0.4923`**（#1，仅训）<br>GPU 工具 Mode B **`0.4573`**（仅训） |
| **Track I · 预训练基础模型（GPU 零样本）** | `Chronos3_Small_Covariates` **`0.2690 / 0.2928`** | `TabPFNv2_Pooled` **`0.4859 / 0.4758`**（留出 #1） |
| **Track III · 严格因果在线流式** | GPU `Online_Chronos2_BiasCal` `0.2306 / 0.2587`<br>CPU `Online_EW4d_AdaptiveAR` `0.2034 / 0.2258` | CPU `ExtraTrees_Online` `0.4799 / 0.4692`<br>CPU `CatBoost_Online` `0.4379 / 0.4757` |
| **Track II · 单任务从零静态基线** | CPU `EWMA_Diurnal_StaticAR` `0.1856 / 0.2177` | CPU `Pooled_ET_Direct` `0.4788 / 0.4528` |
| **Built-in · 内置等历史专家** | `expert_equal_history` `0.1464 / 0.1696` | `expert_equal_history` `0.4055 / 0.3937` |

> 完整外部基线明细（含 3 种子标准差、配对检验与跨批泄漏守卫实证）见 [`results/BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md)；V9–V14 逐代复盘见 [`reports/v9-v14-evolution-audit-2026-12-15.md`](reports/v9-v14-evolution-audit-2026-12-15.md)。

---

### 实验二：v2 可控世界模型——为什么“被动精度高 ≠ 懂因果”？（118 项有效基线实测）

v2 将任务升级为**可控生态世界模型（`当前状态 + 未来控制序列 known_future -> 未来状态`）**。我们在双域 `@1` 上完成了 **118 项有效零泄漏外部基线评测**（GPU 项跑于 Colab L4，CPU 项跑于本地/Colab CPU；另 1 项受限权重 `TabPFN25` 跳过，运行基线 `2026-12-16` / `7a967e6`），揭示了一个关键结构性断层：

**核心结论**：引入未来控制与天气预报后，被动预测技能暴涨 **`+0.26 ~ +0.27`**；但在 `2026-12-16` 严格全时距探针口径下，**全部纯观测训练的基础模型与机器学习模型反事实探针仅通过 `24%–70%`**（温室最高 `67%`、微宇宙最高 `70%`；双域被动精度 Top-5 仅 **`34%–67%`**），而**带物理/机理结构约束的模型达到 `89%–100%`**——纯外部基线在右上角“高精度 × 高因果保真”区域呈现明显空白。

![v2 可控世界模型：被动预测技能 vs 反事实干预探针通过率二维分布](docs/images/readme-v2-accuracy-vs-causality.png)

*读图提示：越靠右 = 预测越准，越靠上 = 改控制时方向越对（图中为 `2026-12-16` `@1` 严格全时距探针快照下的外部基线分布）。右下角是“高分但假懂”，左上角是“懂因果但不够准”，右上角绿色虚线框为纯外部基线尚未进入的目标区（最新自进化进展见实验三）。*

| 领域（套件） | 代表方法（轨道） | 全任务均分（留出） | 相对纯历史增益 | 反事实探针（Dec 16 口径） | 裁剪前物理违约 |
| --- | --- | ---: | ---: | ---: | ---: |
| **温室 v2**<br>`greenhouse.control.climate@1`<br>（10 隔间，30 项实测） | `Chronos3_Small_FutureCov`（Track I · GPU） | **`0.4239`**（`0.4581`） | **`+0.2724`** | `47%`（23/49） | `0.00%` |
| | `Online_Control_Ridge`（Track III · CPU） | `0.3226`（`0.3444`） | `+0.1711` | `67%`（33/49） | `0.05%` |
| | `TiRex2_Multivar`（Track I · L4 `sm_89`） | `0.3135`（`0.3646`） | `+0.1620` | `51%`（25/49） | `0.00%` |
| | `TabM_Control`（Track II · 表格 DL） | `0.2549`（`0.2750`） | `+0.1034` | `65%`（32/49） | `0.00%` |
| | `expert_equal_history`（Built-in 物理约束） | `0.2359`（`0.2512`） | `+0.0844` | **`100%`（49/49）** | **`0.00%`** |
| | `past_only_expert_equal_history`（纯历史对照） | `0.1515`（`0.1479`） | `0.0000` | `39%`（19/49）\* | `0.01%` |
| **微宇宙 v2**<br>`microcosm.control.world_model@1`<br>（6 实例含 OOD，29 项实测） | `TabPFNv2_Pooled`（Track I · GPU） | **`0.4725`**（`0.4459`） | **`+0.2629`** | `58%`（52/90） | `0.00%` |
| | `Pooled_ET_Residual`（Track II · CPU 树） | `0.4530`（`0.4349`） | `+0.2434` | `34%`（31/90） | `0.00%` |
| | `ExtraTrees_Online`（Track III · 在线树） | `0.4461`（`0.4247`） | `+0.2366` | `42%`（38/90） | `0.00%` |
| | `Pooled_Ridge`（Track II · 纯 ML 探针最高） | `0.3530`（`0.3400`） | `+0.1434` | `70%`（63/90） | `0.00%` |
| | `NSM_UDE_Pulse`（Track II · 机理神经 ODE） | `0.3452`（`0.3300`） | `+0.1357` | **`98%`（88/90）** | **`0.00%`** |
| | `expert_equal_history`（Built-in 生态约束） | `0.3443`（`0.3361`） | `+0.1348` | **`100%`（90/90）** | **`0.00%`** |
| | `past_only_expert_equal_history`（纯历史对照） | `0.2095`（`0.2046`） | `0.0000` | `30%`（27/90）\* | `0.00%` |

> **基线正确性审计与口径对齐说明（核查截至当前 `HEAD`）**：
> 1. **被动预测精度（RMSE Skill）零泄漏已核验**：v1/v2 全部外部基线的因果对齐、跨批独立性校验（`max_diff = 0.0`；`TimesFM25_XReg` 检出批内耦合后自动退化 `bs=1`）与微宇宙社区分组 CV 均严格无泄漏；内置专家被动分在当前 `HEAD` 与 `2026-12-16` 结果逐位一致（`max|Δ| = 0`）。
> 2. **探针规则演进（不可跨口径直接横比）**：上表探针为 `2026-12-16`（`7a967e6`）**全时距严格通过**口径；主干随后放宽了方向探针跨时距聚合（`22dc7e9`/`2ede89f`）并对微宇宙恒定处理实行历史同步扰动（`2b663a7`/`1cc7a1e`）。在现行 `HEAD` 下：**温室因果断层依然稳固**（`Chronos3_Small_FutureCov` 至多 `47% → ≤53%`，`Online_Control_Ridge` 仍 `67%`，`TabM_Control` `65% → ≤71%`）；但**微宇宙 `@1` 探针会显著上移**（`past_only` 由 `30% → 70.0%`，`TabPFNv2` 至多 `≤81%`，`Pooled_Ridge`/`EDM_SMap` 至多 `≤91%`）。此外，温室 `ventilation_to_temp` 设 `min_abs_delta = 0.0`，使无控制响应的 `past_only`/`naive` 亦可录得 `38%–39%`。
> 3. **个别外部基准实现备注**：上表 `2026-12-16` 归档 JSON 产出时，温室 `TimeXer_RevIN_Future`（`0.1095`）与 `DLinear_RevIN_Exog`（`0.0093`）受基准脚本中通道身份嵌入缺失、季节锚点错配及 `uses_exog` 漏配影响而偏低，`Online_Chronos2_Future_BiasCal` 报告的 `1.63s` 耗时为同进程缓存复用（因果合法，不含首次推理耗时），且微宇宙 B2 部分 GPU 模型为单一种子（`seeds=[0]`）。上述 `benchmarks/external_baselines/{core,greenhouse_gpu,microcosm_gpu,microcosm_cpu,greenhouse_cpu}.py` 中的基准脚本缺陷（含 `probe_stage_values` 历史处理透传、`R3_online` 严格逐时刻因果探针回放、通道嵌入/季节锚点对齐/`uses_exog`/缓存耗时透明化、微宇宙脉冲稀释状态追踪与在线空重拟合守卫）均已在现行 `HEAD` 完成闭环修复供后续重跑，上表数值仍如实保留 `2026-12-16` 实跑归档。
> 4. **套件边界**：现有 118 项外部 v2 基线仅覆盖 `@1` 温室与 `@1` 微宇宙，**不可与下表微宇宙 `@2`（物理孔严格零交集，专家 6 任务均分由 `0.3443` 降至 `0.2641`）的进化绝对分直接混比**；完整 118 项明细见 [`results_v2_control/BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md)。

---

### 实验三：v2 可控世界模型自主进化实跑（V16-V23 完结与跨领域突破）

在主干对全部 13 个 v2 套件强制开启 **`require_probes = true` + `max_diagnostic_violation_rate = 0.05`** 硬门控后，我们分别在**微宇宙 `@2` 物理孔严格零交集套件**与**跨领域 `@1` 联合套件**上完成了多轮 Mode A（纯 CPU）与 Mode B（自主 L4 GPU）长跑（`@2` 与 `@1` 物理切分与基准线不同，分表独立汇报）：

#### 1. 微宇宙 `@2` 物理孔严格零交集（`microcosm.control.world_model@2` · 4 训 / 2 留出，4 路 10/10 代全部完结）

**核心结论**：4 路 10 代完结运行全部从 `seed` 独立起步，**无一例外在 4/4 训练任务上全胜手工控制专家（`0.2391`），且保持 `94.1%–100.0%` 反事实探针与 `0.00%` 物理违约**。纯 CPU Mode A 最高达 **`0.2948`**（`+0.0557`）与 **`0.2895` / `99.2%` 探针**；V23 Mode B 达成**首个将独立 GPU 序列制品采纳入 v2 模板的里程碑**（G9a 融合 `dlinear_revin` + `timexer_revin` 双 CUDA 制品，以 `100.0%` 探针净胜同轮无制品兄弟候选 G9b `+0.0055`），不过总体被动技能（`0.2738–0.2803`）暂落后 Mode A 约 `0.015`。

| 方法 / 运行（`microcosm.control.world_model@2` · 4 训任务） | 状态与采纳 | 起点 → 最终在任（G10 复评） | 较专家增益 | 反事实探针（HEAD） | 诊断违约 | 关键亮点 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `past_only_expert_equal_history`（纯历史对照） | 基准 | `0.1229` *（留出 `0.1555`）* | `-0.1162` | `70.1%`（`42/60`）\* | `0.00%` | 缺稀释控制（每任务 5/4 项稀释探针全败） |
| `expert_equal_history`（手工控制专家） | 基准 | `0.2391` *（留出 `0.3142`）* | `0.0000` | **`100.0%`**（`60/60`） | `0.00%` | 物理机理基线（`0.1984 / 0.2559 / 0.2457 / 0.2566`） |
| **V21 Mode A CPU**（`evo:66985e3d65dc`） | **完结（10/10 代，4 采纳）** | `0.1797 →` **`0.2948`**<br>*（G6b 采纳 `0.2940`）* | **`+0.0557`**<br>*（4/4 胜）* | `94.1%` | **`0.00%`** | 当前 `@2` 精度峰值（`0.2219 / 0.2715 / 0.3197 / 0.3659`） |
| **V23 Mode A CPU**（`evo:f2f8c2284af7`） | **完结（10/10 代，4 采纳）** | `0.2240 →` **`0.2895`**<br>*（G9b 采纳 `0.2887`）* | **`+0.0504`**<br>*（4/4 胜）* | **`99.2%`** | **`0.00%`** | 机理稀释锚 + 异质三族残差集成；3/4 任务探针 `100%`（B1 `96.9%`） |
| **V21 Mode B L4**（`evo:8e104ef1a536`） | **完结（10/10 代，2 采纳）** | `0.2277 →` **`0.2803`**<br>*（G7a 采纳 `0.2803`）* | **`+0.0412`**<br>*（4/4 胜）* | `95.3%` | **`0.00%`** | 自主获取 `TiRex-2`/`neuralforecast` 并训 `timexer_revin`（未入模） |
| **V23 Mode B L4**（`evo:018380aca2b2`） | **完结（10/10 代，2 采纳）** | `0.1868 →` **`0.2738`**<br>*（G9a 采纳 `0.2735`）* | **`+0.0347`**<br>*（4/4 胜）* | **`100.0%`** | **`0.00%`** | **首纳双 CUDA 序列制品**（`dlinear_revin` + `timexer_revin` + OOF 门控），胜同轮无制品 G9b（`0.2680`）`+0.0055`，4/4 任务探针全满 |

#### 2. 跨领域可控世界模型（`ecology.control.cross_domain@1` · 4 温室 v2 + 4 微宇宙 v2 `@1`，8 训 / 4 留出）

**核心结论**：开启硬探针门控后，跨领域进化首次同时跨越**高于双域专家**与 **`≥90%` 因果探针**门槛——V16-Final Mode A 采纳成绩达 **`0.3420`**（8/8 全胜，探针 **`92.5%`**；G7a 候选 `0.3442` / **`95.0%`**），V21 Mode B（G4a）达 **`0.3065`**（8/8 全胜，探针 **`93.0%`**，微宇宙 `@1` 跃升至 **`0.4221`**、温室探针 **`95.0%`**）。同时，分域诊断也暴露了当前最核心短板：**跨领域单模板下的温室被动技能（`~0.19`）仍低于温室专家（`0.2273`）与零样本 `Chronos-3`（`0.4192`）**。

| 方法 / 运行（`ecology.control.cross_domain@1` · 8 训任务） | 状态 | 8 任务均分 | 温室 v2 (4) | 微宇宙 v2 `@1` (4) | 反事实探针（8 训均率） | 诊断违约 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `past_only_expert_equal_history`（纯历史对照） | 基准 | `0.1833` | `0.1546` | `0.2120` | `55.0%`\*（GH `40.0%` / MC `70.1%`） | `0.00%` |
| `expert_equal_history`（双域手工控制专家） | 基准 | `0.2878` | `0.2273` | `0.3484` | **`100.0%`**（`80/80`） | `0.00%` |
| **V16-Final Mode A CPU**（`evo:5c57fd1ed636`） | 停于第 9 代（1 采纳） | `0.2809 →` **`0.3420`**<br>*（G3a `+0.0695`, 8/8 胜）* | —\* | —\* | **`92.5%`**（G7a `0.3442` / **`95.0%`**） | 门控达标\* |
| **V21 Mode B L4**（`evo:c70344731012`） | 停于第 6 代（G4a 采纳\*） | `0.2619 →` **`0.3065`**<br>*（G4a `+0.0416`, 8/8 胜）* | `0.1908`（探针 **`95.0%`**） | **`0.4221`**（探针 `91.1%`） | **`93.0%`** | **`0.00%`** |
| **V23 Mode A CPU**（`evo:35569f83f15f`） | 运行中（第 5/10 代，0 采纳） | `0.2642 →` G4a `0.2914`<br>*（`+0.0256`, CI 跨 0）* | `0.1879`（探针 `90.0%`） | `0.3948`（探针 `90.7%`） | `90.4%` | **`0.00%`** |
| *(历史对照)* **V15 Mode A CPU**（`evo:3ea29ec3b82d`） | 早期无硬门控（G1 采纳） | `0.2361 → 0.2925` | `0.2302` | `0.3548` | `65.2%`（GH `72.5%` / MC `57.9%`） | `0.00%` |

> \*注：① 表 1/2 中 `past_only` 探针均按现行 `HEAD` 口径实测（微宇宙恒定环境列历史同步扰动使 `past_only` 达 4 任务均率 `70.1%`、汇总 `42/60 = 70.0%`，但全部稀释探针仍 `0%`；跨领域 `past_only` 现行 8 任务均率 `55.0%` 对应 `2026-12-16` 旧口径 `35.0%`）。② `evo:5c57fd1ed636` 数据源自 [`reports/v16-4runs-live-audit-2026-12-18.md`](reports/v16-4runs-live-audit-2026-12-18.md) 法医审计（报告未单列 G3a 分域均分；G3a 在硬探针与不变量门控下采纳）。③ `evo:c70344731012` 第 5 代候选 G5a（`0.3002`）系在任任务欠复本超时引发的假阳性采纳，已在 **V24 Manski 最坏洁净任务复核**中回放拦截（同时保留 G4a 真胜 `0.3065`），故本表仅认 G4a 为有效采纳。④ 上述全部 v2 进化运行均**尚未执行** `ecogym evolve verify --holdout` / `--sealed validation` 独立验收，当前成绩仅反映 `model_selection` 训练集隐藏期水平；Mode B 自主下载的 `TimesFM-2.5` / `Granite-TTM` / `TiRex-2` 权重尚未接入已采纳模板（V24/V25 已补齐离线发现、`unused_acquired` 调度、权重目录验真与 HF Hub 回退）。

---

## 内置领域与评测协议

框架代码严格**零领域硬编码**（由单元测试强制校验），内置 **5 大生态领域、14 份数据集与 19 个任务套件**（含 4 个 `@2` 微宇宙物理孔严格零交集套件：`microcosm.control.world_model@2`、`ecology.control.cross_domain@2`、`ecology.world_model.4domain@2` 与 `ecology.world_model.5domain@2`，完整保留 `@1` 向后兼容）：

| 生态领域 | 步长与核心目标 | 核心控制序列与机制亮点 | 数据获取 |
| --- | --- | --- | --- |
| **温室气候（Greenhouse）** | `1h` · 气温、VPD/湿度、CO₂ | 4 原子控制设定值 + 6h 周期 3D NWP + 湿空气热力学诊断 + `Stale-Schedule` 压测 | 需下载 AGC 2018/2019 |
| **微宇宙群落（Microcosm）** | `1d` · Block 1 为 5 种、Block 2 为 4 种活跃微藻 | 25× 脉冲稀释 + 100% 未知组合 OOD 留出 + 未接种结构零守恒 + `@2` 物理孔严格零交集协议 | **已内嵌，零下载开箱即跑** |
| **淡水水域（Aquatics）** | `1h`/`1d` · 水温、溶氧、径流/叶绿素 | USGS 10 站连续河流 + NEON 10 站湖河（真实 NOAA GEFS 预报）+ 亨利定律诊断 | 一键 `fetch.py` 下载 |
| **水文水库（Hydrology）** | `1d` · 入库径流 + 库容 | 人工下泄决策 + 7 天 NWP（严禁泄露未来入库），检验防洪混杂下真实因果方向 | 一键 `fetch.py` 下载 |
| **生物反应器（Bioreactor）** | `1h` · 溶氧、氨氮、硝态氮 | Jena WWTP 曝气控制与硝化计量单调性，作为多域联合套件的**原生 LODO 零样本留出域** | 一键 `fetch.py` 下载 |

### 双重防泄漏切分与三层门控

```mermaid
flowchart LR
  S1["① calibration_fit<br/>本地训练（可见）"] -- 隔离带 --> S2["② calibration_uq<br/>本地检验（可见）"]
  S2 -- 隔离带 --> S3["③ model_selection<br/>隐藏期（进化打分）"]
  S3 -- 隔离带 --> S4["④ validation<br/>封存验证（一次验收）"]
  S4 -- 隔离带 --> S5["⑤ final_test<br/>封存终测（val 后开启）"]
```

- **时间 × 任务 × 物理单元三重隔离**：时间上 5 段间强制隔离带（温室 `24h`、微宇宙 `3d`）；任务上严格划分 `train` 与未见 `holdout`（含跨领域原生 LODO 域），并通过域无关物理单元隔离注册中心（`task/isolation.py`）在全部 4 个 `@2` 套件（`microcosm.control.world_model@2`、`ecology.control.cross_domain@2`、`ecology.world_model.4domain@2`、`ecology.world_model.5domain@2`）与 `verify.py` 账本审计中强制校验训练/留出及开发/封存物理孔零交集，阻断跨运行与 Mode B 制品物理孔走私。
- **内循环防过拟合（`walk_forward/1`）**：须满足 100% 覆盖、通过本地替换门槛（含超次数阶梯惩罚）、3 子窗一致且早折不退化。
- **外循环统计与物理门控（`compare_suite`）**：须同时满足均值增益 `> 0.005`、95% 配对区间严正（Bonferroni 校正）、无单任务退化 `> 0.03`；v2 套件额外执行反事实探针与裁剪前诊断违约率 ≤ 5% 硬门控。

> 全部 14 份数据集规格、19 个任务套件（含 4 个 `@2` 物理孔隔离套件）训练/留出名单与详细评分公式见 [**docs/datasets-and-suites.md**](docs/datasets-and-suites.md)。

---

## 快速开始

**环境依赖**：macOS（`sandbox-exec`）或 Linux（`bwrap`）、Python 3.11+、DeepSeek Harness（`dsh`，已验证 `0.2.2-rc.5`）、`DEEPSEEK_API_KEY`（或任一 OpenAI 兼容接口）。

### 1. 安装

```bash
git clone https://github.com/ECNU-ICALK/EcologyRSI-DSH.git && cd EcologyRSI-DSH
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
ecogym setup          # 安装智能体用的 Python 3.12 科学计算运行时
ecogym dsh install    # 将「生态进化」插件安装到 DSH web profile
```

### 2. 三种上手方式

- **方式 A · DSH 网页端（推荐）**：启动 `dsh web`，在左侧栏打开「生态进化」即可新建与监控运行（自带数据就绪预检）。
- **方式 B · 命令行零下载体验（内置微宇宙领域）**：
  ```bash
  ecogym episode run microcosm.b1.control@2          # 单回合快速体验（无需下载外部数据，@2 物理孔隔离协议）
  ecogym evolve run --suite microcosm.control.world_model@2 --harness seed \
    --generations 6 --candidates 2 --concurrency 8 --minutes 30 --evolver-minutes 45 \
    --auto-fast-track --reuse-incumbent
  ```
- **方式 C · Google Colab 云端长跑（内置全 5 域 19/19 套件数据缓存、Drive 持久化与远程面板）**：直接打开 [`colab/`](colab/) 中的 **最终交付笔记本（已同步至 V25 基线）**——纯 CPU Mode A（[`EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb`](colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb)）或 L4 GPU Mode B（[`EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb`](colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb)，零预下载、自动回放动态获取资源与轨迹/验收持久化），本地可用 `ecogym dsh remote <URL> --token=<TOKEN>` 直连监控。

<details>
<summary>展开查看外部公开数据一键拉取命令（水域 / 水文 / 生物反应器 / 温室 AGC）</summary>

```bash
# 纯标准库一键拉取淡水水域、水文水库与生物反应器公开数据（默认写入 ~/.ecogym/data）
python -m ecogym.domains.aquatics.fetch --dataset all --include-gefs
python -m ecogym.domains.hydrology.fetch
python -m ecogym.domains.bioreactor.fetch
```

温室领域需将 [AGC 2018](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a) 与 [AGC 2019](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7) 解压到 `$ECOGYM_DATA_ROOT/greenhouse/agc_cucumber_2018/` 与 `agc_tomato_2019/`。

</details>

---

## 系统架构与常用命令

### 代码分层

```text
src/ecogym/
  kernel/       规范 JSON/摘要、配置解析、SQLite 哈希链账本
  data/ · task/ 数据集规格、加载器、缓存、任务卡、任务组与物理单元隔离注册（isolation.py）
  protocol/     五段因果时间切分、隔离带与朴素基线
  evaluation/   评分、块自助法、符号秩/t 门控、反事实探针与物理诊断（probes.py）
  harness/      内容寻址 Harness 库与起点种子 seed/
  episodes/     内循环：沙箱、网关限流、MCP 工具、Mode B 模型代理、裁判与轨迹导出
  evolution/    外循环：loop · evolver · relay · beam · atlas · experience (VEEL) · verify
  domains/      5 大内置生态领域（greenhouse · microcosm · aquatics · hydrology · bioreactor）
  web/          DSH 侧栏插件与远程代理（client.js / index.js）
```

> 新增生态领域只需在 `src/ecogym/domains/<领域名>/` 添加规格与任务卡，**无需修改任何框架代码**（详见 [docs/new-domain.md](docs/new-domain.md)）。

### 高频命令速查

| 场景 | 命令 |
| --- | --- |
| 查看套件与模型路由 | `ecogym suites` · `ecogym models` |
| 确定性评估内置控制专家 | `ecogym evaluate microcosm.b1.control@1 --preset expert`（对比 `--preset past_only_expert`） |
| 运行与监控进化 | `ecogym evolve run --suite <套件> ...` · `ecogym evolve list` · `ecogym evolve show evo:<id>` |
| 中断续跑与独立验收 | `ecogym evolve run --resume evo:<id>` · `ecogym evolve verify evo:<id> --holdout` / `--sealed validation` |
| 比较版本与导出训练数据 | `ecogym harness diff <A> <B>` · `ecogym export --out <目录>`（导出脱敏 SFT / 偏好对，排除留出） |
| 远程连接 Colab / 账本验真 | `ecogym dsh remote <URL> --token <TOKEN>` · `ecogym verify` |

<details>
<summary>展开查看常用环境变量、关键 CLI 参数与已知限制</summary>

- **主要环境变量**：`ECOGYM_HOME`（默认 `~/.ecogym`）、`ECOGYM_DATA_ROOT`（默认 `~/.ecogym/data`）、`DEEPSEEK_API_KEY`、`ECOGYM_UPSTREAM_MAX_INFLIGHT`（默认 `16`）、`ECOGYM_MAX_JUDGES`（默认 CPU 核数）、`ECOGYM_THREADS`（默认 `1`）、`ECOGYM_SCRATCH`（默认 macOS `/private/tmp/ecogym` / Linux `/tmp/ecogym`）。
- **`evolve run` 常用参数**：`--harness seed|latest|<digest>`、`--generations`、`--candidates`、`--beam-width 1..4`、`--relay-stages 1..3`（每阶段至少需 `35` 分钟评审预算）、`--repeats`、`--gen0-auto-repeats`、`--bootstrap-max-steps`、`--minutes`、`--evolver-minutes`、`--concurrency`、`--episode-reasoning-effort off|low|high|max`、`--auto-fast-track`、`--reuse-incumbent`、`--method-research autonomous|internal|supplied`。
- **已知限制**：① 定位为单机/单用户研究工作台（远程访问通过带 token 的代理完成）；② 强模板平台期微小增益（`+0.005~+0.015`）推荐 8+ 任务符号秩套件以保证检验力；③ 纯快速通道采纳版本在封存验收时按隔离曝光键 `template_direct` 评测，如需完整智能体轨迹验收须经至少一代智能体运行（最后一代默认回归智能体）。

</details>

---

## 文档导航与开发验证

| 文档 | 内容 |
| --- | --- |
| [**数据集、套件与防泄漏协议明细**](docs/datasets-and-suites.md) | 全部 5 域 14 份数据集、19 个任务套件名单（含 4 个 `@2` 物理孔隔离套件）、五段样本规模与门控公式 |
| [**外部 SOTA 基线总览与 38 篇文献**](benchmarks/external_baselines/README.md) | 四轨分类法、7 大方法家族、一键 Colab 复现与 38 篇核验参考文献（明细见 [`v1`](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md) / [`v2`](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md)） |
| [**实跑法医审计与闭环加固（2026-12-17 / 12-18）**](reports/v16-4runs-live-audit-2026-12-18.md) | 跨领域控制实跑法医复盘与系统级闭环加固（历史复盘见 [`2026-12-17`](reports/v16-4runs-live-audit-2026-12-17.md) / [`2026-12-15`](reports/v9-v14-evolution-audit-2026-12-15.md) / [`2026-12-11`](reports/colab-evolution-review-and-delivery-2026-12-11.md)） |
| [**VEEL 经验闭环与自进化设计**](docs/evolution-experience-veel.md) | 可验证经验闭环与内外循环机制（另见 [docs/evolution.md](docs/evolution.md) · [docs/architecture.md](docs/architecture.md) · [docs/new-domain.md](docs/new-domain.md)） |
| [**5 大领域机理与变更记录**](CHANGELOG.md) | 版本演进日志；领域文档见 `src/ecogym/domains/{greenhouse,microcosm,aquatics,hydrology,bioreactor}/knowledge*.md` |

### V25 最新版本摘要（2026-12-22）

基于 4 路 20h 过夜实跑（`run1_cd_a` / `run2_cd_b` / `run3_mc2_a` / `run4_mc2_b`）与 V24 深度审计，V25 完成 5 大工作流全部已证实根因闭环修复（详情见 [CHANGELOG.md](CHANGELOG.md)）：

- **外循环与接力稳健性**：解耦在任新鲜度检查与历史无偏池化并统一接力 Mean/SD 池；封堵 2-退化超时在任臂绕过；优化接力精英排序并消除 Gen 3 重复在任刷新；导出规范 `relay.is_locally_degraded_smoke()`；全链路透传 Mode B 快通/回合设备遥测。
- **经验归因与交叉演化**：对非在任 `base` 实施同尺度控制变量归因防止误证伪；保护交叉子代的已采纳 `parent` 干线血统；`version_diversity` 与 `render_crossover_brief` 统一按同尺度（`template_direct` vs `episode`）比较；过滤退化超时与过时 `seed` 对比并放宽晚代超越在任的内循环突破准入。
- **进化器、内循环与 Mode B 训练**：统一 `screen_templates`/`check_candidate`/`select_local_finalists` 本地退化硬门控；去重过期跟进并纠偏过期预置 `base`；单窗自动/工作区棘轮严禁退步；按 `(task, target, horizon)` 连续 `series_slices` 执行 `h` 步因果隔离带早停（修复跨任务尾部验证偏移）；加固权重目录验真、补齐 Chronos/TimesFM HF Hub 回退并端到端透传 `model_tool_device_used` / `model_tool_devices_used`。
- **外部基准脚本审计修复与交付加固**：在 `benchmarks/external_baselines/{core,greenhouse_gpu,microcosm_gpu,microcosm_cpu,greenhouse_cpu}.py` 中补齐反事实探针历史处理透传、`R3_online` 逐时刻因果探针回放、温室 GPU 通道身份嵌入/季节锚点对齐/`uses_exog`/缓存耗时透明化及微宇宙脉冲稀释状态追踪（新增 22 项回归单测并在 ML 环境下全部实跑通过）；将 Mode B Colab VM 恢复权重校验统一至 V25 `catalog._dir_has_model_files`、补齐 `web.status()` `ECOGYM_HOME`/`OSError` 容错、统一 `loop.py`/`evolver.py` 设备遥测规范化，并加固 6 份可选跨环境测试的沙箱访问守卫（全仓 1,895 项单测零导入失败）。

### 开发与验证

```bash
make test                                              # 运行全量单元测试（1,895 项；缺可选 ML/外部数据依赖时自动跳过）
make lint                                              # ruff 代码规范检查（0 错误）
node --check src/ecogym/web/plugin/lib/client.js       # DSH 面板语法检查
uv lock --check --offline                              # 依赖锁文件一致性校验
```

### 许可

版权所有 © 2026 EcologyRSI contributors，保留所有权利。见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
