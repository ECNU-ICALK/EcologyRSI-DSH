# EcologyRSI-DSH · ecogym

**冻结大模型权重，在零泄漏因果评测下，让研究智能体自主进化生态世界模型工作框架。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux Sandbox](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![5 Domains · 19 Suites](https://img.shields.io/badge/domains-5%20Domains%20%C2%B7%2019%20Suites-0e8a16)
![Tests: 3,200 OK](https://img.shields.io/badge/tests-3%2C200%20OK-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

面对真实的农业、水文与微生态调控，仅靠观测相关性训练的时间序列基础模型（TSFM）与机器学习模型虽能拿到很高的被动预测分，但一旦人为改动控制策略，往往会给出违背物理规律的相反预测。**`EcologyRSI-DSH`** 保持大语言模型（LLM）权重完全冻结，转而将智能体的研究方法沉淀为普通文件构成的**工作框架（Harness）**，在严格隔离的因果流式评测、反事实干预探针与统计硬门控下实现双闭环递归自我改进（RSI）。

> **举个直观例子（温室气候调控）**：输入当前室内气温、水汽压差（VPD）、CO₂ 浓度，以及未来 24 小时的暖气/通风/CO₂ 设定值与天气预报，模型预测未来 `1h / 6h / 24h` 气候走势。宿主裁判同步注入**反事实干预探针（Counterfactual Probes）**——例如人为调高暖气或扰动无关通道——要求模型既预测精准，又严格满足“调高暖气必升温、调 CO₂ 不虚构升温”及湿空气热力学守恒。

- **零泄漏可控世界模型**：覆盖 **5 大生态领域、19 个任务套件**；时间隔离带 × 整域未见留出（LODO）× `@2` 物理单元零交集三重隔离，宿主无 LLM 流式打分。
- **冻结权重双闭环自进化**：不微调大模型权重，而是进化内容寻址、逐行可 `diff` 的文件型 Harness，每版采纳须通过 95% 统计置信、反事实探针与物理违约硬门控。
- **Mode A × Mode B 双引擎**：默认 **Mode A（纯 CPU）** 极速进化机理、特征、可复用代码能力模块（`modules/`）与树模板；开启 **Mode B（自主 GPU）** 完整继承 Mode A 并按需获取开源模型、训练因果序列网络。

> **导航**：[核心实验结果](#核心实验结果我们做到什么程度) · [核心范式与双闭环](#核心范式与双闭环自进化) · [双模式能力](#双模式能力全景) · [生态领域与评测协议](#生态领域与防泄漏评测协议) · [可观测性与资产](#可观测性与可复用资产) · [快速开始](#快速开始) · [架构与命令](#系统架构与高频命令) · [完整技术附录](docs/technical-appendix.md)

---

## 核心实验结果：我们做到什么程度？

> **口径与两把尺子（仅展示最新数据集划分）**：仅汇报最新协议下的主线结果——微宇宙 **`@2` 物理孔零交集**（`microcosm.control.world_model@2`）、温室 **`HEAD 423be42+`**（`greenhouse.control.climate@1`）与 **NEON 稀疏湖泊**（`aquatics.neon.daily@1`）；历史切分（`@1` / `v1` / 封存演进）已归档至[技术附录](docs/technical-appendix.md#附录-d-全量最新实验法医账本与逐代逐任务对比)。外部基准均在同一零泄漏 `model_selection` 裁判下实测（**`126/126 valid_ok`、`0` 错误**：温室 **33** 模型 [30 项既有基线 + 3 项动作掩码因果 FM 消融] + 微宇宙 `@2` **30** 模型，7 大方法家族 · 38 篇文献，核心基线已按 `ecogym` 精确探针样本量 `probe_sample_size=32` 重跑校准，全量通过形状扰动 `verify_batch_independence` 校验）：
> - **预测精度 `skill ∈ [-1, 1]`**：对称 RMSE 相对技能（`0.00` 为朴素基线，超过人工机理专家 `expert_equal_history` 才算优于专家建模）。
> - **精确 `ecogym` 门控可行（Gate-Feasible ✅）**：严格调用 `ecogym.evaluation.gates.evaluate_candidate_gates`（分 **Train / Holdout / All** 独立门控，执行无权任务均值探针 `≥ 70%`、跨数据集组自动底线 `≥ 50%`、主动控制 `AC ≥ 70%`、零塌陷否决、裁剪前物理违约 `≤ 5%` 与单种子墙钟 `≤ 1800s`），榜单明确区分 **Tier 1 (`R2_static` 静态可行)**、**Tier 2 (`R3_online` 在线 TTA 独立协议)** 与 **Tier 3 (不可行被动参考)**。

![最新数据集划分头对头对比：微宇宙 @2 物理孔零交集 OOD 留出、温室控制 v2 与 NEON 稀疏湖泊上本项目自进化 vs 外部 SOTA（严格同划分门控口径）](docs/images/fig7-latest-benchmark-comparison.png)

![精度–因果帕累托前沿：最新 v2_disjoint 126 项外部基线（7 大方法家族 + 因果动作掩码 FM 消融）与本项目自进化在微宇宙 @2 与温室控制上的同划分帕累托前沿](docs/images/fig8-latest-pareto-frontier.png)

### 最新数据集划分：本项目 vs 外部 SOTA 定位总览

| 最新基准 | 最优模式 | 同口径 `skill` · 门控 | vs 既有外部可行 SOTA（精确 `ecogym` 门控） | vs 无门控 / 动作掩码消融 & 专家 |
| --- | --- | --- | --- | --- |
| **温室控制 v2**<br>`HEAD 423be42+` · 8 训 + 2 留<br>既有 30 模型仅 **2/30** 训+留双通<br>*(+3 动作掩码 FM 消融)* | **Mode B** *(V39 GPU)*<br>**Mode A** *(V39 CPU · 10/10 完结)* | 训 **`0.3232`** *(纯模板 **`0.3285`**)* · `90.0%` / `89.1%` AC ✅<br>留出 **`0.2926`** *(全 10 **`0.3171`**)* · `87.5%` / `83.3%` AC ✅<br>训 **`0.2654`** *(G10a · 7 采纳)* · `82.5%` / `78.1%` AC ✅<br>留出 **`0.3077`** *(全 10 **`0.2738`**, 9/9 格正)* · `77.5%` / `70.8%` AC ✅ | 训+留双通可行（既有 30 基线仅 `expert_eq` 与 `DLinear_RevIN` 双通）：Mode B 训 **`+0.0886`** / 留 **`+0.0416`**、Mode A 留 **`+0.0567`** 胜 `expert_eq` (`0.2346`/`0.2510`)<br>对单侧通过的既有基线：Mode B 训 **`+0.0402`** 胜 `Online_CatBoost` (`0.2830`, 留出 `Sonoma 40%`❌)、**`+0.0037`** 胜 `Online_Control_Ridge` (`0.3195`, 留出❌)；Mode A 留出 **`0.3077`** 胜 Mode B (`0.2926`)、胜 `Online_CatBoost` (`0.3040` 留出❌) 与 `TabM_Control` (`0.2745` 留出❌) | 裸基础模型训集全灭（`Chronos3 0.4179` 训任务均值 `50.8%`❌、`Chronos2 0.3701` `53.3%`❌、`TiRex2 0.3018` `ps=32` 训均值 `69.2%`❌ / 留出 `0.3648` `77.8%`✅）<br>**因果分解消融验证**：将 V39 Mode B 自主发现的**动作掩码因果分解**迁移至无基础设施限幅的 `Chronos-3/2`，`Chronos3_Small_ActionMasked` 达训 **`0.3898`** / 留 **`0.3725`**（**`100%` Pr / `100%` AC ✅**），`Chronos2_ActionMasked` 达 **`0.3528`/`0.3369`**（`100%`✅），量化定位了 Mode B 代理层 `+0.067` 工程优化空间 |
| **微宇宙 `@2` 物理孔隔离**<br>未见 OOD 留出 · 11/30 全集可行<br>*(9/30 训+留双通 · 0/3 TTA 可行)* | **Mode A** *(V34 CPU 峰值)*<br>**Mode B** *(V39 Dual-CUDA)*<br>**Mode A** *(V39 CPU)*<br>**Mode A** *(V40 CPU · `modules/`)*<br>**Mode B** *(V42 L4 · TabM)*<br>**Mode A** *(V42 CPU · 5 `modules/`)* | 留出 **`0.3355`** *(V34 训 `0.3275`†)* · `96.4%` / `95.0%` AC ✅<br>留出 **`0.3295`** *(训 `0.3139`, `100%`; V40 `R=4` `0.3314`)* · `96.4%` / `95.0%` AC ✅<br>留出 **`0.3264`** *(训 `0.3240`)* · **`100%` / `100%` AC** ✅<br>留出 **`0.3172`** *(训 `0.3124`, `B1` **`0.3689`** `loaders/6` 新高)* · **`100%` / `100%` AC** ✅<br>留出 **`0.3118`** *(G4b 训 `0.3038`, `B2` **`0.2972`** [`+0.0944*`], `15/15` 正)* · **`100%` / `100%` AC** ✅<br>留出 **`0.2889`** *(G6b 训 `0.3056`, `14/15` 正, `570L` 模块)* · `96.9%` / `95.5%` AC ✅ | Mode A **`+0.0403`** / Mode B **`+0.0343`** vs `Huber_a10` (`0.2952`, 留出 AC `95%`✅)<br>Mode A **`+0.0484`** / Mode B **`+0.0424`** vs `Pooled_Ridge` (`0.2871`, 留出 AC `95%`✅)<br>Mode A **`+0.0498`** / Mode B **`+0.0438`** vs `TabM_Pooled` (`0.2857`, 留出 AC `94%`✅)<br>*(新晋 V42 Mode B `0.3118` 亦胜全部 11/11 可行基线；V42 Mode A `0.2889` 胜 `Pooled_Ridge`/`TabM_Pooled`)* | **前五路留出全部胜 11/11 可行基线**，前三路反超 **`27/27` 静态 CPU+GPU 基线**（含 `TabPFNv2 0.3239` 留出 AC `65%`❌、`TabICLv2_Pooled 0.3046` 训 AC `61%`❌）及 `ExtraTrees_Online` (`0.3261` AC `44%`❌)<br>`TabICLv2_Online` (`0.3582`) 为 `R3_online` TTA（孔序致 80% OOD 孔转 ID），且同时**不通过门控（留出 AC `62%`❌）并超时（`1888s > 1800s`）**<br>六路留出全部胜专家 (`0.2820`)：V34 **`+0.0535`** / V39 B **`+0.0475`** / V40 **`+0.0352`** / V42 B **`+0.0298`** / V42 A **`+0.0069`** |
| **NEON 稀疏湖泊 v2**<br>8 站 + NOAA GEFS | **Mode B** *(V28 L4 G1)*<br>**Mode A** *(V39 CPU · G4 收官\*)* | 训 **`+0.0954`** *(G3 S1 `+0.0995`)* · `89.6%` 探针 · `0%` 违约 ✅<br>训 **`+0.0812`** *(G4 池化在任, 8/8 正; G3a 采纳 `+0.0706` / 纯模板 **`+0.0789`**)* · **`100%` / `100%` AC** *(G4 `95.8%`)* ✅ | 野外稀疏逐格准入 + 真实 GEFS<br>*(Mode A 首次正式采纳；G4 池化 `8/8` 正、`0%` 违约)* | Mode B **`+0.1624`** 胜 V28 运行时专家 (`-0.0669`‡)<br>Mode A 胜 `naive` (`0.0000`)、`past_only` (`-0.0053`)、`expert` (`+0.0491`)，逼近 V30+ `expert_eq` (`+0.0928`‡) |

**核心定位结论（V39 `4/4` + V40 MC2 Mode A + V42 MC2 双模 `2/2` 全部已完成独立留出验收全线通过 ✅：`GH1 Mode A 0.3077` · `GH1 Mode B 0.2926` · `MC2 Mode A V39 0.3264 / V40 0.3172 [modules/ · B1 0.3689] / V42 0.2889 [5 modules/]` · `MC2 Mode B V39 0.3295 / V42 0.3118 [100%/100% · B2 0.2972]`）**：
- **温室控制 v2（`HEAD 423be42+` 精确 `ecogym` `GatePolicy` + `ps=32` 对齐：既有 30 基线仅 2/30 训+留双通，动作掩码因果 FM 消融定量验证 Mode B 核心机理）**：在严格 `ecogym` `GatePolicy`（含跨数据集组 `≥ 50%` 底线与 `ps=32` 对齐）下，30 项既有外部基线中 `Online_CatBoost`（TTA `0.2830`/`0.3040`）、`Online_Control_Ridge`（TTA `0.3195`/`0.3444`）、`TabM_Control`（`0.2510`/`0.2745`）与 `Control_Ridge`（`0.2530`/`0.2660`）虽通过训集却**全部在未见留出集失败**（`Sonoma` 探针 `40%–47% < 50%` 组底线）；`TiRex2_Multivar`（`0.3018`/`0.3648`）在 `ps=32` 下通过留出（`77.8%`）但**训集任务均值 `69.2% < 70%` 失败**；全部 30 项既有基线中仅 `expert_equal_history`（`0.2346`/`0.2510`）与 `DLinear_RevIN_Exog`（`0.1071`/`0.1265`）同时通过训+留双侧门控。相比之下，**V39 Mode A 纯 CPU（`evo:113afc6e2e07` G10a `722724e410`，10/10 完结 · 7 次采纳）**与 **V39 Mode B GPU（`evo:f36b0d8fabc4` `e1ac97999a`，自主发现精确控制通道分解 + 动作盲 `chronos3_cov`）**均实现**训+留双侧门控全通 ✅**：Mode A 训 **`0.2654`**（`82.5%` Pr / `78.1%` AC）、留出 **`0.3077`**（`Δ = +0.1102`，95% CI `[+0.0604, +0.1980]`，`77.5%` Pr / `70.8%` AC / `0%` viol，`9/9` 格正；`Sonoma 0.3362`、`Automatoes 0.2791`）；Mode B 训 **`0.3232`**（纯模板 **`0.3285`**，`90.0%` Pr / `89.1%` AC）、留出 **`0.2926`**（`Δ +0.1072`，`87.5%` Pr / `83.3%` AC，全 10 加权 **`0.3171`**）。此外，我们在外部基准中新增 **3 项严格因果动作掩码 `R2_static` FM 消融**（`ps=32`、`0%` 违约、`batch_independence=0.0`）：裸屏蔽未来动作列的 `Chronos3_Small_WeatherOnly` 虽保持 `0.3742` 被动分，但主动控制探针归零（`AC 0%`❌）；而按 V39 Mode B 自主发现的分解原则叠加拟合期符号约束线性动作头后，**`Chronos3_Small_ActionMasked` 跃升至训 `0.3898` / 留 `0.3725` / 全 10 `0.3864`（`100%` Pr / `100%` AC / `0%` viol ✅，单种子估算无缓存墙钟 `351s ≤ 1800s`）**、**`Chronos2_ActionMasked` 达 `0.3528` / `0.3369` / `0.3496`（`100%`/`100%` ✅，`114s`）**——诚实揭示了两点：① V39 Mode B 自进化发现的**动作掩码因果分解**本身可将 Chronos-3 从不可行（`51%`❌）彻底转化为全门控可行（`100%`✅）；② V39 Mode B `0.3232` 与外部无损 `Chronos3_Small_ActionMasked` `0.3898` 之间约 `+0.067` 的差距，源于 Mode B 代理层 6 项已知基础设施限幅（`max_covariates=8/10`、`q50` 单中位数、`[p0.5,p99.5]` 过紧裁剪、未插补未来 NaN、单调漂移列及 T4 伪 `bf16`/TiRex-2 缺口）——**提交 `faa40e3` + V43–V45 现已在 `src/` 中全面解除上述 6 项限幅并闭合 Chronos 批分组、分段 `valid_lengths`、真实能力桥接与 24h 生命周期根因**（详见[技术附录 D4.2b](docs/technical-appendix.md#d42b-温室动作掩码因果-fm-消融与-mode-b-基础设施差距剖析)）。
- **微宇宙 `@2`（`ps=32` 对齐后 9/30 训+留双通、0/3 TTA 可行，V34/V39/V40/V42 六路留出稳定领跑与 `modules/` 规模化留出通过 ✅）**：30 项外部基线中 `11/30` 通过全 6 任务门控（其中 `9/30` 同时通过训+留，`XGBoost_Pooled` 在留出 `B2_OOD_B` AC `47%<50%` 失败、`gLV_Abundance_Pulse` 在训集 AC `66.7%<70%` 失败；`TabICLv2_Pooled 0.3046` 与 `RealMLP_Pooled 0.2874` 在 `ps=32` 下仅通过留出但训集 AC `61%<70%` 失败），且全部 **`0/3` `R3_online` TTA 模型均未通过门控**（头名 `TabICLv2_Online 0.3582` 不仅留出 AC `61.9% < 70%` 失败，单种子耗时 **`1888.1s > 1800s`** 违反裁判预算，且受 `control_loader.py` 孔序影响使后续 80% OOD 孔在测试期重拟合转为 ID）。**V34 Mode A（纯 CPU `8142e490`）**留出 **`0.3355`**（`Δ +0.1045`，CI `[+0.0718, +0.1302]`，`96.4%` Pr / `95.0%` AC / `0%` viol）、**V39 Mode B（`evo:7316f8fa1685` / `c848ec86bb`，双 CUDA 制品 `tabm + realmlp` 留出通过 ✅）**训 `0.3139`（`100%/100%`） / 留出 **`0.3295`**（`96.4%` / `95.0%` AC，V40 `R=4` 复测 `0.3314`）、**V39 Mode A（`evo:f2d9f6c23cf1` / `8e22326ae1`）**训 `0.3240` / 留出 **`0.3264`**（**`100.0%` Pr / `100.0%` AC**），三路留出全部反超 **`27/27` 静态 CPU+GPU 基线**（含 `TabPFNv2_Pooled 0.3239`❌、`Huber_a10 0.2952`✅、`Pooled_Ridge 0.2871`✅、`TabM_Pooled 0.2857`✅）及 `ExtraTrees_Online 0.3261`❌、`CatBoost_Online 0.3175`❌。**V40 Mode A（`evo:6acc1bd3205b` / `1c6b0d12`，10/10 代完结 · 7 次采纳）**训集由 `0.2243 → 0.3124`，首次实跑经 `pareto_modularize` 抽取 `319L` 真实活跃模块 `modules/segment_layout/impl.py`（`predictor.py` `640L → 423L`，`-33.9%`），并在 **`R=[4,4]` 独立未见留出验收全线通过 ✅**（`seq=904`：`0.2806 →` **`0.3172`**，`Δ = +0.0366`，95% CI `[+0.0093, +0.0571]`，**`100.0%` 探针 `30/30` / `100.0%` AC `21/21` / `0.0%` 违约，`15/15` 格全正**），创最新零泄漏 `ecogym.loaders/6`（`V35–V40`）**`B1_OOD_B` 留出新纪录 `0.3689`**（`Δ = +0.0497`，CI `[+0.0266, +0.0811]`；V34 Mode A `B1 0.3820` / 总体 `0.3355` 仍居总体留出峰值）。截至 **`2027-01-01` Round-3 SQLite 逐条验真终态**，**两路 V42 微宇宙 `@2` 运行已全部完成 10/10 代并双双通过 `R=[4,4]` 独立未见留出验收 ✅**（在严格保留上述 V34/V39/V40 顶部峰值的前提下新增两项验真纪录）：① **`v42_25ff9a3_mc2_mode_b_gpu_c8`（`evo:057f3c410ae0`，L4 GPU，`#1319` HOLDOUT PASS ✅）**：终版 `319080414de5`（G4b，Mode B 池化 `TabM a76f0261`，`action_policy_enforced=True`，`w=0.20`，全程 **`100/100` 回合零错、`0` `mt_err`**）实现留出 **`0.24727 → 0.31182`**（`Δ = +0.06455`，95% CI **`[+0.04047, +0.09571]`**，**`15/15` 格全正**，**`100.0%` Pr [`30/30`] / `100.0%` AC [`21/21`] / `100.0%` 不变性 [`9/9`] / `0.0%` 违约**；`B1_OOD_B 0.32644` 且 `4/4` 复本 `kept_start=True`，**`B2_OOD_B 0.29720`** [`Δ=+0.09439`，CI `[+0.06048, +0.13411]`，超越 V40 Mode A `0.26554` 达 `+0.0317`]）；② **`v42_25ff9a3_mc2_mode_a_cpu_c12`（`evo:80aa4779a21f`，CPU `c=12`，`#1010` HOLDOUT PASS ✅）**：终版 `eab57556641b`（G6b `pareto_modularize`，**5 个真实活跃 `modules/` [`570L` 实现 + `174L` 测试]**）实现留出 **`0.25463 → 0.28894`**（`Δ = +0.03431`，95% CI **`[+0.00022, +0.07683]`**，`14/15` 格正，`96.88%` Pr / `95.46%` AC / `100.0%` 不变性；`B1_OOD_B 0.31266`、`B2_OOD_B 0.26522 [+0.03032*]`）。*(严格口径注：同期两路 V42 温室与三路跨夜 V44 运行均不计入主留出 PASS 榜——`v42_gh1_mode_b` `#886` 完结留出 `0.2230 → 0.2426` 标定 `adopted=False (interval_crosses_zero)`；`v42_gh1_mode_a` `5436ddbdee3f` 10/10 完结、纯模板训 `0.25752` 并建成 **7 个真实活跃 `modules/` [`596L` + `270L`]**，留出因共享账户 Ink-Point `429` 记 `complete=False` 可充值续验；3 路跨夜 V44 均在 `5.81h–6.47h` 遇同账户 `429 quota_exceeded` 终止并标定 `FAILED / UNVERIFIED` [可续跑]，但现场验证了 T4 G0 超时率 `42.9%→0.0%`、Chronos 全解锁、零 0B 桩、2 代 `0.32000` TabM 与 `0.29239` 双活跃模块等核心进展；全量 11 路账本与 24h 生命周期法医归因见 [Round-3 跨夜法医审计与 V45 闭环报告](reports/v44-v42-overnight-forensic-audit-2027-01-01.md) 与 [技术附录 D0-V45](docs/technical-appendix.md#d0-v45-2027-01-01-round-3-跨夜-11-路实跑法医账本v42-mc2-双模留出通过24h-生命周期与-v45-根因闭环)。)*
- **NEON 野外稀疏湖泊（Mode B 首代领跑 + Mode A 首次突破零采纳并 G4 收官）**：**V28 Mode B（L4 G1 `e3451dbe`）**以 **`+0.0954`**（`89.6%` 探针 / `0%` 违约）首代领跑；**V39 Mode A（`evo:5d94007310a1`，`16.85h` 墙钟早停于 G4，留出待补测）**实现 NEON 湖泊**首次纯 CPU Mode A 正式采纳**：`g3a`（`7c94642c48`）采纳回合均分 `+0.0706` / 纯确定性模板 **`+0.0789`**（`8/8` 站全正、**`100.0%` 探针 / `100.0%` AC / `0.00%` 违约 ✅**），G4 刷新池化在任进一步升至 **`+0.0812`**（**`8/8` 站全正**、`95.8%` 探针 / `95.8%` AC / `0.00%` 违约 ✅），稳定击败 `naive (0.0000)`、`past_only_expert (-0.0053)` 与 `expert (+0.0491)`。

> *同口径透明说明*：`*` V39 全部 4 路、V40 微宇宙 Mode A 与 V42 微宇宙双模（Mode B `0.3118` / Mode A `0.2889`）已执行留出验证均已通过 ✅；仅 V39 NEON Mode A（`evo:5d94007310a1`，G4 墙钟收官，G4 池化在任 `+0.0812` / G3a 采纳 `+0.0706` / 纯模板 `+0.0789`）留出验收待补测。历史先于 `423be42` 温室数据清洗与 `vent→temp` 探针收紧的 V32 Mode B（训 `0.3747`）与 V28 Mode A（训 `0.2495`）已归档至[技术附录 D0-Latest](docs/technical-appendix.md#d0-latest-2026-12-2627-最新-4-路-v32v34-225h-长跑与留出验收记录)。`†` 微宇宙 `@2` 未见 OOD 留出集（`B1_OOD_B + B2_OOD_B`）在 V34 与 V35+ `ecogym.loaders/6` 间 100% 同划分（`expert_equal_history = 0.2820`）；V34 Mode A 训集 `0.3275` 产自 V34（同期专家 `0.2391`），而 V39 Mode B (`0.3139`)、V39 Mode A (`0.3240`)、V40 Mode A (`0.3124`) 与 V42 Mode B/A (`0.3038`/`0.3056`) 均产自最新零泄漏 `ecogym.loaders/6`（同期专家 `0.2304`）。`‡` NEON 湖泊 V30+ 经 `log1p` 叶绿素校准后 `expert_equal_history = +0.0928`（`expert = +0.0491`、`past_only_expert = -0.0053`）；V28 Mode B（`+0.0954`）运行于 V30 校准之前（同期运行时 `expert_equal_history = -0.0669`），V39 Mode A 报告于最新 V30+ 口径。

> **跳转到完整榜单、33/30 模型细节图与历史归档**：
> - **完整 126 项最新 `v2_disjoint` 外部基线 3 梯队总榜与配对检验** → [`benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)（全量分图：[33/30 模型双域总览](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-overview.png) · [温室 33 模型 Train/Holdout/Strata](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-greenhouse.png) · [微宇宙 `@2` 30 模型 Train/Holdout/Shock](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-microcosm.png) · [双域探针详图](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-cross-domain.png) · [38 篇文献与一键复现](benchmarks/external_baselines/README.md)）
> - **逐代进化轨迹、逐任务法医账本及历史切分归档（旧 `@1` / `v1` / 封存未来期演进）** → [`docs/technical-appendix.md`](docs/technical-appendix.md#附录-d-全量最新实验法医账本与逐代逐任务对比)

---

## 核心范式与双闭环自进化

相比**单次提示词**（依赖临场发挥、难迁移、无门控）和**微调大模型权重**（黑盒、多卡高算力、易遗忘通用能力），**进化 Harness** 直接优化智能体带进任务的纯文本与代码资产包：跨未见任务/领域可迁移，全链路 SHA-256 存档、逐行可 `diff`，且仅需纯 CPU 或单卡 GPU。

一份 **Harness** 由 5 层普通文件构成（起点见 `src/ecogym/harness/seed/`）：① **配置与规范**（`harness.toml`、`instructions.md`）；② **可复用研究技能与钩子**（`skills/*/SKILL.md`、`hooks/`）；③ **Mode A 可复用代码能力模块**（V37 新增，可选 `modules/<id>/{module.toml,impl.py,contract_test.py}`，纯 CPU 确定性规则/变换/校准/约束/诊断/审计原语，经 `harness_modules` 与沙箱 MCP 挂载）；④ **因果代码模板与共享工具箱**（`template/predictor.py`、`template/ecotk/{backtest,features,models}.py`，Mode B 附 `template/model_tools.json`）；⑤ **宿主验真的经验库**（`memory/lessons.md`）。

![EcologyRSI-DSH 全局架构：(A) 版本化 Harness 资产包 → (B) 沙箱内循环与外循环元进化核心 → (C) 零 LLM 宿主裁判与封存审计及可复用产出](docs/images/fig1-system-architecture.png)

围绕**操作系统沙箱 / 宿主裁判隔离边界**，`ecogym` 持续运转两层闭环：

1. **内循环解题（无外网沙箱）**：研究智能体在隔离沙箱（macOS `sandbox-exec` / Linux `bwrap` / 容器 `setpriv`）中，**仅可见前两段校准数据**（`calibration_fit` + `calibration_uq`），编写因果预测代码并通过本地前滚校验（`walk_forward/1`）提交方案；API 密钥仅驻留宿主回环网关，永不进入沙箱。
2. **宿主确定性裁判（零 LLM）**：宿主在沙箱外以逐时刻因果流式协议（Mode A `causal_stream/2`、Mode B 反向 RPC `causal_stream/3`）在隐藏期（`model_selection`）运行提交代码，确定性计算技能分、反事实探针与**裁剪前物理违约率**，彻底杜绝未来泄漏与大模型自评。
3. **外循环元进化（Meta-Evolver）**：评审智能体读取零 LLM 数据图谱（Data Atlas）与可验证经验库（VEEL），经 Top-K 正交束搜索与分车道多阶段接力赛马提出结构互补的候选 Harness。
4. **三层门控采纳 → 独立验收**：候选版本须同时通过物理违约底线、反事实探针硬门控、95% 配对置信下界严正与单任务防退化否决方可晋级；进化结束后再于从未见过的留出任务（Holdout / LODO）与封存未来期（`validation` → `final_test`）执行一次性独立验收。

<details>
<summary>速览双闭环关键守卫（Atlas / VEEL / V37–V45 反补丁与模块化 / 统计门控 / 24h VM 感知滚动与 Mode B TSFM 闭环）</summary>

- **Data Atlas & VEEL（V37–V44 根因归因、`modules/` 所有权/防作弊与无致盲反补丁闭环）**：零 LLM 分组画像 + Thresholdout 双折残差探测；基于账本哈希给出客观裁定（含 `HARD_GATE_BLOCKED_GAIN` 区分、诚实剪刀差、V42 真实在任锚定的跨轮次无致盲经验手册反驳、V43 常量死分支机制标签裁剪与 **V44 因果不变量标签 [`CAUSAL_INVARIANT_TAGS`] 免受过拟合反驳误杀 + 非在任分支 `memory/lessons.md` 保留与清零硬拦截**），常驻渲染 `evidence/modules.md` 脚手架指南、跨任务高频失败探针、在任运行异常与正增益 VOI 复探高亮；通过 `HypothesisSpec` v2 四步根因归因、黑盒列名置换不变性探针（覆盖普通模板与 V43 Track-2 自定义 `model_def.py`/`trainer_source.py` 制品）、去噪后的全列 `schema_tokens` 补丁检测（含 V44 `ast.For` `(label, mask)` 元组收窄）、`calibration_pre` 早折塌陷门控、`scaffold_module` 与 V41–V44 `modules/` 增量激活（宿主写入归属自动同步至沙箱用户、AST 样板与僵尸死模块硬拦截、`evolver.py`/`gates.py`/`loop.py` 统一的 `pareto_modularize` 跨层真源与 `scikit-learn` 别名归一化、`variants/*/modules/` 临时脚本白名单、`modular_capability` 章程及 `>1000L` 零模块膨胀守卫），引导抽取跨任务可泛化代码能力模块而非局部补丁。
- **统计硬门控 × 正交束搜索 × 分车道接力赛马 × 硬件感知 24h 自动滚动**：`--beam-width 1..4` 分配正交章程并跨分支去重（`sibling_screens` 与 V44 `95%` 改动重合 / `err_corr ≥ 0.99` 极端克隆兄弟硬拦截）；`--relay-stages 1..3` 蛇形均衡快筛 + 分车道双层接力（V41 1-rep 经验 SE 收缩并保护零成本确定性快通决赛席位），配合 V40 **K=2 固定任务分层 `R=4` 留出**、**偏态枢轴-`t` CI + 相关 Westfall-Young max-T FWER**、事前兄弟剪枝、稀疏站点小样本 `zero_skill_cell` 降级、**24h 幂等自动接续滚动（Auto-Rollover）**与 V43 **新跑/滚动硬件感知并发（CPU/RAM/GPU 联控）+ 15 分钟收官保活宽限**；延续计数感知 AC 探针门控、确定性模板探针基线、`pareto_speedup` / V42 `pareto_probe_repair` 帕累托采纳、V43 有原则 `seed` 逃逸（`deterministic_template_beats_seed_agent` 80/20 联合 FWER 守恒）与违约复用在任 `task_cap` 豁免、O(1) 摘要绑定 `collect()` 与 Gen-0 跨运行安全复用。
- **内循环守卫、Mode B TSFM 全对齐与 AIMD 网关**：`walk_forward/1` 强制 100% 覆盖、成对标准误阶梯替换门槛（含 V43 `error_elimination_tiebreak` 稳健去错平局采纳）、3 子窗一致性、`calibration_pre` 早折底线与本地探针非退化棘轮（V43 Mode B `180s` 升级宽限与结果落账），V44 将 `_HOOK_RUNNER` 协议 `stdout` 与用户钩子输出彻底隔离并明晰 `audit(summary, selection, files) -> list[str]` 三参契约；V39–V44 消除 `exit=0` 误杀、新增外生零进展 Shell 循环熔断（`60`/`120` 轮）、落地精确控制通道分解 + `evaluate_artifact_inference_safety` 安全真源（V44 补齐严重 OOD 短面板序列坍塌安全门控、隐藏期退化驱动的短面板引导与内置序列模型在线适配自动评估）、批量 OOF TSFM `forecast_tsfm_batch()`、T4 FP16（`including_emulation=False`）+ 分块预热 + `faa40e3` 6 项 TSFM 基础设施全对齐 + V43 Chronos 异构键批分组与分段面板 `valid_lengths` 裁剪（缓存 `10/11/12`）+ 离线 TabPFN / HF 符号链接溯源 + **V44 根治幽灵 `model_context.capabilities` 误锁预装 TSFM、宿主机 HF 缓存 `sandbox_accessible` 可达性契约与 `find_acquired_model_dir` SDK、多制品模板 IPC 告警基线按槽位缩放**、`quadratic_probe` 纯 Python 拟合上限，以及 V40 `600s+600s` 解耦停顿/限速补偿与槽位释放式 429 预检重试。
- **V45 跨夜 24h 生命周期、模块故障隔离与 `NEON_TOOK` 零泄漏闭环**（`WS-1..WS-4` + 跨工作流接缝齐平，全仓 **`3,200` 项**单测全绿；确定性 V45 `EXPECTED_SRC_SHA` 详见 [`CHANGELOG.md`](CHANGELOG.md) 与 `scripts/build_colab_release.py`）：① **永久配额 `429` 分流与 VM 感知 24h 续跑**：`gateway.py`/`providers.py`/`lifecycle.py`/`agent.py`/`verify.py`/`loop.py`/`fold.py` 解析 429/402 响应体精准区分永久 `quota_exhausted` 与瞬态限流、禁绝 16-token 假活探针绕过 180m 熔断窗、留出新增跨作业配额熔断保护已锁分回合、`deadline_relay_checkpoint` 转为干净 `wall_clock_deadline` 收官、活跃轮次计时（`round_finished.wall_seconds`）剔除宕机空档并修正 `c=4` 波次下界；`service.py` + Colab Cell 1/3/4 贯通 `vm_born_ts` / `vm_hard_cap_hours=23.0`（覆盖 L4/T4）与 `min_rollover_vm_hours=4.0` 钳位及旧 VM 延后滚动、`service_down` 保活自动续跑（`/api/models/check` 显式透传 `quota_probe=True, refresh=True`）、公网隧道主动 HTTP 探活与真实降并发标签；② **模块故障隔离、导入符号校验与进化器鲁棒性**：`harness/modules.py`/`harness/__init__.py`/`evolver.py`/`loop.py`/`judge.py`/`tools.py`/`module_runner.py` 全面实现单模块故障隔离（不再吞错丢弃全部有效兄弟模块）与 `harness_modules` 导入符号 AST 校验 + 宽泛 `except` 告警；`experience.py`/`playbook.py` 豁免通过的 `pareto_modularize` 兄弟免遭误判 `INEFFECTIVE_NOOP`/`REFUTE`；补齐冷启动单任务塌陷诊断、`submit_full` 24 样本探针超时缩放与运行陡降预警，以及 `granite-tsfm>=0.3` 下载前 ABI 预检；③ **`NEON_TOOK` 零泄漏稀疏分区**：`protocol/partitions.py` 在严格锁定全局 `validation`/`final_test` 日历的前提下为晚部署稀疏站点自适应局部 `fit_end`，一次性解锁 `aquatics.neon.daily@1` 及 4 个多域套件预检阻塞。

</details>

> **深入细节 → [技术附录 · 附录 A 双闭环自进化完整工程与算法细节](docs/technical-appendix.md#附录-a-双闭环自进化完整工程与算法细节)**

---

## 双模式能力全景

- **Mode A · 纯 CPU Harness 进化（默认）**：零 GPU 依赖，聚焦进化规范、技能、可复用代码能力模块（`modules/`）、机理残差、时序特征、树模型与 `ecotk/`，配合 V39–V42 **跨轮次无致盲经验手册（VEEL unblinded playbook）**、真 Schema 不变性探针、`pareto_modularize` 增量模块化与 `pareto_probe_repair` 探针修复路径，适合高并发本地开发、边缘部署与高可解释强基线构建。
- **Mode B · 零预下载自主 GPU 建模（`--model-tools`）**：完整继承 Mode A 全部能力（含 `modules/` 与无致盲经验手册），叠加 12 种内置表格/因果序列神经网络训练器、沙箱自定义 PyTorch 架构（V39 `ecogym_train_sdk` + `dry_run_custom_trainer`）与宿主按需获取开源模型，面向单卡 GPU（推荐 L4 / A100，并自 V42 起支持 T4 `sm_75` FP16 推理与分块预热）追求精度与因果双突破。

![双模式能力架构：(a) Mode A 纯 CPU Harness 进化 vs (b) Mode B 零预下载三层安全自主 GPU 建模栈及统一闭环融合](docs/images/fig2-mode-a-vs-mode-b.png)

Mode B 由三层安全隔离栈支撑：

1. **零预下载动态获取（`acquire.py`）**：核心库默认**不预装**任何外部大模型权重（CLI / API / DSH 默认 `model_pretrained_enabled=False`，Colab Mode B GPU 模板显式预设 `True` 以开箱探索）。智能体可按需向宿主申请安装经 PEP-508 与 C/CUDA ABI 锁版本的 PyPI 包，或由宿主单侧下载 HuggingFace 权重（单仓 `≤6 GB`、总上限 `≤12 GB`）；沙箱推理全程断网并强制 `HF_HUB_OFFLINE=1`。
2. **宿主隔离模型代理与无 Pickle 工件库（`broker.py` / `artifacts.py`）**：智能体侧经 Bearer 令牌回环 HTTP 调用受 `ECOGYM_MAX_GPU_JOBS` 约束的有界多工池化 `ModelBroker`（V41–V42 支持批量 OOF TSFM `forecast_tsfm_batch()`、并发微批合并与公平调度、**T4 FP16 推理 + 分块阶段预热 [chunked warmup]** 与队列等待豁免预热熔断），裁判侧经零依赖 `ecogym_models` 垫片（支持动作掩码批量预热 `mask_future_columns`/`mask_future_roles` 与在线因果仿射重校准 `adapt_artifact_on_history()`）及 `causal_stream/3` 反向 RPC 确定性推理。落盘工件严禁 `.pkl`/`.pt`/`.pth`/`.joblib`，**仅允许 `.safetensors` / `.cbm` / `.ubj` / `.lgb` / `.onnx` / `.npz`（`allow_pickle=False`）**，支持 `ecogym harness bundle` / `import` 跨机迁移。
3. **编译因果序列/表格网络与沙箱自定义模型（`worker_main.py` / `policy_contract.py` / `sandbox_py`）**：内置 PyTorch 序列模型经 `compile_sequence_action_policy()` 将逐目标控制策略编译进网络，多目标池化 GBDT 对一致符号列真实编译 `universal_sign` 单调约束与非对称并集目标，全线由 V40 **`evaluate_artifact_inference_safety` 单一安全真源（SSoT）**与 `CompiledPolicyProof` 联合实证验真；自定义 `model_def.py` 与训练脚本依托 V39 **`ecogym_train_sdk` + `dry_run_custom_trainer`** 在 `sandbox_py` 隔离进程完成注册前契约与符号干跑，并结合 `512` 起点分块 OOF 加速。

<details>
<summary>速览 Mode B 模型目录（12 主动训练器 · 2 动态框架适配器 · 13 预训练规格）</summary>

- **12 种内置主动训练器**：表格（6）`lightgbm`、`xgboost`、`catboost`、`tabm`、`realmlp`、`builtin_ridge_mlp`；序列与科学机器学习（6）`patchtst_revin`、`dlinear_revin`、`itransformer_revin`、`timexer_revin`、`mirnn_masked`、`nsm_ude_pulse`（`chronos_lora` 暂关闭）。
- **2 种动态获取框架适配器（经 `sandbox_py`）**：`neuralforecast`（`TiDE`、`NBEATSx`）与 `granite_tsfm`（`TinyTimeMixer`）。
- **13 项预训练模型规格（按需获取或 `--pretrained-models` 开启）**：`chronos3_{cov,univar}`、`chronos2_{cov,univar}`、`chronos_bolt{,_base,_mini,_tiny}`、`timesfm25`、`tirex2`（CUDA `sm≥8.0`）、`tabicl_v2`、`tabpfn_v2`、`tabpfn_25`。

</details>

> **深入细节 → [技术附录 · 附录 B Mode B 自主 GPU 建模与因果序列编译详解](docs/technical-appendix.md#附录-b-mode-b-自主-gpu-建模与因果序列编译详解)**

---

## 生态领域与防泄漏评测协议

所有可控生态世界模型任务共享统一形式：**`历史观测 + 未来已知控制序列 / 天气预报（known_future） → 多时距未来生态状态`**。框架核心严格**零领域/列名硬编码**（由 `tests/ecogym/test_layers.py` 强制校验），且针对野外稀疏传感器原生支持**按目标与 `(target, horizon)` 计分格独立准入**（`min_history_finite`）。

![5 大生态领域图谱、三重防泄漏隔离协议（全 4 处边界隔离带 × LODO × @2 物理孔零交集）与三层采纳门控漏斗](docs/images/fig3-domains-and-protocol.png)

仓库内置 **5 大真实生态领域、14 份数据集与 19 个任务套件**（13 个 v2 可控世界模型套件 + 6 个 v1 预测套件；完整明细见 [docs/datasets-and-suites.md](docs/datasets-and-suites.md)）：

- **温室气候 `greenhouse`**（`1h` · 气温/VPD/CO₂，`1/6/24h`）：4 原子控制设定值 + 6h 3D 天气预报、常规/覆盖分层；5 项探针/任务 + 湿空气热力学诊断（`psychrometrics@1`）；手动下载 AGC 2018/2019。
- **微藻微宇宙 `microcosm`**（`1d` · Block 1 为 5 种、Block 2 为 4 种活跃微藻，`1/2/3d`）：25× 脉冲稀释 + 温/光/氮磷、100% 未知组合 OOD + **`@2` 物理孔零交集**；16(B1)/14(B2) 项探针 + 未接种零守恒（`ecology@1`）；**已内嵌仓库（~804 KB），零下载即跑**。
- **淡水水域 `aquatics`**（USGS `1h` 10 站 / NEON `1d` 10 站 · 水温/溶氧/径流或叶绿素）：上游大坝下泄 + ERA5 / 真实 NOAA GEFS 预报，NEON 支持稀疏逐格准入；4(USGS)/3(NEON) 项探针 + 亨利定律（`water_physics@1`）；一键 `fetch.py`。
- **水文水库 `hydrology`**（ResOpsUS `1d` 10 水库 · 入库径流/库容，`1/3/7d`）：人工下泄决策 + 7 天气象预报（严禁泄露未来入库），检验防洪混杂因果；3 项探针 + 水量平衡（`water_balance@1`）；一键 `fetch.py`。
- **生物反应器 `bioreactor`**（Jena WWTP `1h` · 溶氧/氨氮/硝态氮，`1/6/24h`）：原子曝气供气控制（进水流量仅历史可见），多域套件**原生 LODO 零样本留出域**；3 项硝化单调探针 + 氮素守恒（`nitrification@1`）；一键 `fetch.py`。

- **三重防泄漏隔离**：① **时间 5 段 + 全 4 处边界隔离带**（`calibration_fit` ‖ `calibration_uq` ‖ `model_selection` ‖ `validation` ‖ `final_test`，封存期由 SQLite `exposures` 原子锁先 `validation` 后 `final_test`）；② **任务留出 + 原生 LODO 未见域**；③ **`@2` 物理单元严格零交集**（`ecogym.loaders/6` + `isolation.py` 强制校验训练/留出、开发/封存、OOD 及同侧 `(fit ∪ uq) ∩ ms == ∅` 四重零孔复用）。

> **深入细节 → [技术附录 · 附录 C 5 域 14 数据集 19 套件与三重防泄漏协议细则](docs/technical-appendix.md#附录-c-5-域-14-数据集-19-套件与三重防泄漏协议细则)**

---

## 可观测性与可复用资产

一次进化运行沉淀三类长期可复用的工程与科研资产：

- **跨任务 Harness 资产**：内容寻址纯文件目录，可逐行 `ecogym harness diff`、打包迁移（`bundle` / `import`）并在新生态任务上直接复用。
- **带标注 SFT / 偏好对轨迹**：通过 `ecogym export --out <目录>` 导出脱敏多轮研究对话与偏好对，附宿主客观隐藏期得分，严格排除留出任务防污染。
- **哈希链审计账本**：追加式 SQLite WAL（`$ECOGYM_HOME/ledger.sqlite3`），SHA-256 哈希串接全链路事件，支持 `--resume` 续跑、`exposures` 封存锁与 `ecogym verify` 验真。

**DSH 可视化工作台**：`ecogym` 不改动 DeepSeek Harness 本体，以侧栏插件 `@ecogym/dsh-plugin` 嵌入 `dsh web`（后端 `ecogym serve` 提供 **39** 个 JSON/SSE 实时接口），自带数据就绪预检，并支持通过 `ecogym dsh remote` 在本地直连监控远程 Colab 或 Linux 服务器长跑。下图为 **V39 温室控制 Mode A 纯 CPU 10 代自进化实跑（`evo:113afc6e2e07`，训 `+0.176 → +0.265`、7 次采纳，未见留出 PASS ✅ `0.3077` 反超 Mode B GPU 与所有外部可行基线）** 的真实面板界面：

![DSH「生态进化」面板概览：V39 温室控制 Mode A 10 代进化曲线（+0.176 → +0.265，7 次采纳）、冷启动引导与 KPI 诊断条](docs/images/panel-overview.png)

<details>
<summary>展开查看同一运行的完整高清面板界面（逐代接力快筛 / 版本谱系与 8 隔间热图 / 新建进化配置）</summary>

**1. 每一代（代内小批分层接力快筛与单回合明细）**

![每一代：V39 温室控制 Mode A 逐代演化与代内小批接力快筛](docs/images/panel-generations.png)

**2. 版本与成绩（10 代演化谱系图与全 8 隔间逐任务热图）**

![版本与成绩：V39 温室控制 Mode A 演化谱系图与全 8 温室隔间逐任务成绩热图](docs/images/panel-versions.png)

**3. 新建进化（束搜索、接力配置与预算估算）**

![新建进化：束搜索、接力配置与预算估算](docs/images/panel-new.png)

</details>

---

## 快速开始

**运行前提**：macOS（`sandbox-exec`）或 Linux（`bwrap` / 容器 `setpriv`）、Python `3.11+`、DeepSeek Harness（`dsh`，已验证 `0.2.2-rc.5`）、`DEEPSEEK_API_KEY`（或任一 OpenAI 兼容接口）。宿主本体仅依赖 `numpy>=1.26`，科学计算与 Mode B GPU 运行时均装入独立虚拟环境。

```bash
git clone https://github.com/ECNU-ICALK/EcologyRSI-DSH.git && cd EcologyRSI-DSH
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
ecogym setup                                   # 安装智能体科学计算运行时（~/.ecogym/runtime/python）
ecogym dsh install                             # 将「生态进化」侧栏插件安装到 DSH web profile
# 可选（本地启用 Mode B 自主 GPU/混合建模）：ecogym setup --with-models --profile core
```

### 按场景选择 3 条零门槛上手路径

- **路径 A · 5 分钟零下载本地 CLI（内置微宇宙 `@2` 物理孔隔离协议）**：
  ```bash
  ecogym episode run microcosm.b1.control@2      # 零下载单回合快速体验
  ecogym evolve run --suite microcosm.control.world_model@2 --harness seed \
    --generations 6 --candidates 2 --concurrency 8 --minutes 30 --evolver-minutes 45 \
    --auto-fast-track --reuse-incumbent          # 附加 --model-tools 即切换为 Mode B
  ```
- **路径 B · DSH 网页端可视化工作台（推荐日常本地使用）**：启动 `dsh web`（或 `dsh --profile web`），在左侧栏打开「生态进化」即可图形化配置与监控进化；若需单独启动后端 JSON/SSE API，运行 `ecogym serve`（默认 `http://127.0.0.1:8850/`）。
- **路径 C · Google Colab 云端长跑（覆盖全 5 域 19 套件 + Google Drive 24h 持久化与 VM 感知自动接续滚动 `auto_rollover`）**：直接打开 [`colab/`](colab/) 中的两份全领域主线笔记本——纯 CPU Mode A（[`EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb`](colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb)）或自主 GPU Mode B（[`EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb`](colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb)，L4/A100/T4 零预下载），支持 V40–V45 24h 跨会话幂等自动接续滚动（`auto_rollover` + `POST /api/evolutions/reconcile-rollovers`、23h VM 感知死线与旧 VM 延后滚动、`service_down` 保活自动续跑与公网隧道主动 HTTP 探活）；本地可用 `ecogym dsh remote <URL> --token <TOKEN>` 实时连接远程面板（退出远程加 `--off`）。

<details>
<summary>展开查看外部公开数据一键拉取与温室 AGC 下载说明</summary>

```bash
# 纯标准库一键拉取淡水水域（USGS + NEON/GEFS）、水文水库（ResOpsUS）与生物反应器（Jena WWTP）数据
python -m ecogym.domains.aquatics.fetch --dataset all --include-gefs
python -m ecogym.domains.hydrology.fetch
python -m ecogym.domains.bioreactor.fetch
```

温室领域需手动下载 [AGC 2018](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a) 与 [AGC 2019](https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7)，解压至 `$ECOGYM_DATA_ROOT/greenhouse/agc_cucumber_2018/` 与 `agc_tomato_2019/`（默认 `~/.ecogym/data`）。

</details>

---

## 系统架构与高频命令

```text
src/ecogym/                          # 严格 12 层自底向上依赖（tests/ecogym/test_layers.py 强制校验）
  kernel/       ① 规范 JSON/摘要、配置解析、SQLite 哈希链账本与密钥隔离
  data/         ② 数据集规格、加载器与致密时间网格 Frame
  task/         ③ 任务卡、19 套件注册与物理单元隔离校验（isolation.py）
  protocol/     ④ 五段因果切分、隔离带、稀疏准入原点与朴素基线
  solvers/      ⑤ 8 类内置专家与基准求解器注册表
  evaluation/   ⑥ 对称 RMSE 技能、块自助法、统计门控、反事实探针与物理诊断
  harness/      ⑦ 内容寻址 Harness 仓库与起点种子 seed/
  episodes/     ⑧ 内循环：沙箱、网关 AIMD 限流、MCP 工具、Mode B 模型代理、裁判与导出
  evolution/    ⑨ 外循环：loop · evolver · beam · relay · atlas · experience (VEEL) · pareto · verify
  arena/        ⑩ 参数级方法搜索与基准评测竞技场
  agents/       ⑪ 托管预测实验与通用智能体适配层
  cli.py · service.py · web/  ⑫ surface 层：20 项 CLI 命令、39 项 JSON/SSE 接口与 DSH 侧栏插件
  domains/      独立领域包（greenhouse · microcosm · aquatics · hydrology · bioreactor）
```

> **零核心改动扩展新领域**：新增生态领域只需在 `src/ecogym/domains/<领域名>/` 注册数据加载器、任务卡与套件配置，**无需修改任何框架核心代码**（详见 [docs/new-domain.md](docs/new-domain.md)）。

```bash
# 探索套件、模型路由与专家基线
ecogym suites && ecogym models
ecogym evaluate microcosm.b1.control@2 --preset expert     # 对照 --preset past_only_expert

# 进化管理与中断续跑
ecogym evolve list && ecogym evolve show evo:<id>
ecogym evolve run --resume evo:<id>

# 独立留出与封存未来期验收
ecogym evolve verify evo:<id> --holdout
ecogym evolve verify evo:<id> --sealed validation

# Harness 对比/打包、轨迹导出、远程面板与账本验真
ecogym harness diff <A> <B> && ecogym harness bundle <H> -o out.tar.gz
ecogym export --out <目录> && ecogym verify
ecogym serve                                               # 远程连接：ecogym dsh remote <URL> --token <TOKEN>
```

> **深入细节 → [技术附录 · 附录 E 完整 20 项 CLI 命令环境变量与工程边界](docs/technical-appendix.md#附录-e-完整-20-项-cli-命令环境变量与工程边界)**

---

## 文档导航与开发验证

- [**最新外部 SOTA 基线总榜（126 项 `v2_disjoint` · 3 梯队 + 精确 `ecogym` 门控）**](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)：含 33 温室（含 3 项因果动作掩码 FM 消融）+ 30 微宇宙 `@2` 完整榜单、分 Train/Holdout/All 门控与配对 Wilcoxon 检验；方法论与 38 篇文献见 [`benchmarks/external_baselines/README.md`](benchmarks/external_baselines/README.md)。
- [**完整技术附录**](docs/technical-appendix.md)：双闭环算法、Mode B 因果序列编译、19 套件协议、逐代/逐任务法医账本、历史切分归档（旧 `@1` / `v1`）与 20 项 CLI 全表。
- [**数据集与 19 套件防泄漏明细**](docs/datasets-and-suites.md)：全 5 域 14 份数据集、训/留名单、五段样本规模与门控公式。
- [**V37 Mode A 代码能力模块与根因归因**](docs/v37-mode-a-modules-and-attribution.md)：`ecogym.module/1` 规范、`HypothesisSpec` v2 四步根因归因与列名置换不变性探针。
- [**系统设计与审计报告**](docs/evolution-experience-veel.md)：VEEL 经验闭环、[进化设计](docs/evolution.md)、[系统架构](docs/architecture.md)、[新领域接入](docs/new-domain.md)、[V44/V42 跨夜 11 路法医审计、24h 生命周期与 V45 闭环报告（2027-01-01）](reports/v44-v42-overnight-forensic-audit-2027-01-01.md)、[V40/V42 双账号 7 路实跑法医审计与 V43/V44 闭环报告（2026-12-31）](reports/v42-v40-7runs-forensic-audit-2026-12-31.md)、[V39/V40 跨夜实跑法医审计报告（2026-12-31）](reports/v40-overnight-forensic-audit-2026-12-31.md)（历史归档：[V16 审计报告](reports/v16-4runs-live-audit-2026-12-18.md)）与 [CHANGELOG](CHANGELOG.md)。

```bash
make test                                              # 运行全量单元测试（3,200 项；缺可选 ML/外部数据时自动跳过）
make lint                                              # ruff 代码规范检查
node --check src/ecogym/web/plugin/lib/client.js       # DSH 面板前端语法检查
uv lock --check --offline                              # 依赖锁文件一致性校验
```

版权所有 © 2026 EcologyRSI contributors，保留所有权利。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
