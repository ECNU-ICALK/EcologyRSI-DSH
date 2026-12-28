# EcologyRSI-DSH · ecogym

**冻结大模型权重，在零泄漏因果评测下，让研究智能体自主进化生态世界模型工作框架。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux Sandbox](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![5 Domains · 19 Suites](https://img.shields.io/badge/domains-5%20Domains%20%C2%B7%2019%20Suites-0e8a16)
![Tests: 2,871 OK](https://img.shields.io/badge/tests-2%2C871%20OK-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

面对真实的农业、水文与微生态调控，仅靠观测相关性训练的时间序列基础模型与机器学习模型虽能拿到很高的被动预测分，但一旦人为改动控制策略，往往会给出违背物理规律的相反预测。**`EcologyRSI-DSH`** 保持大语言模型（LLM）权重完全冻结，转而将智能体的研究方法沉淀为普通文件构成的**工作框架（Harness）**，在严格隔离的因果流式评测、反事实干预探针与统计门控下实现双闭环递归自我改进（RSI）。

> **举个直观例子（温室气候调控）**：输入当前室内气温、水汽压差（VPD）、CO₂ 浓度，以及未来 24 小时的暖气/通风/CO₂ 设定值与天气预报，模型预测未来 `1h / 6h / 24h` 气候走势。宿主裁判同步注入**反事实干预探针（Counterfactual Probes）**——例如人为调高暖气或扰动无关通道——要求模型既预测精准，又严格满足“调高暖气必升温、调 CO₂ 不虚构升温”及湿空气热力学守恒。

- **零泄漏可控世界模型**：覆盖 **5 大生态领域、19 个任务套件**；时间隔离带 × 整域未见留出（LODO）× 物理单元零交集三重隔离，宿主无 LLM 流式打分。
- **冻结权重双闭环自进化**：不微调大模型权重，而是进化内容寻址、逐行可 `diff` 的文件型 Harness，每版采纳须通过 95% 统计置信与物理硬门控。
- **Mode A × Mode B 双引擎**：默认 **Mode A（纯 CPU）** 极速进化机理、特征、可复用代码能力模块（`modules/`）与树模板；开启 **Mode B（自主 GPU）** 完整继承 Mode A 并按需获取开源模型、训练因果序列网络。

> **导航**：[核心范式与双闭环](#核心范式与双闭环自进化) · [双模式能力](#双模式能力全景) · [生态领域与评测协议](#生态领域与防泄漏评测协议) · [核心实验结果](#核心实验结果) · [可观测性与资产](#可观测性与可复用资产) · [快速开始](#快速开始) · [架构与命令](#系统架构与高频命令) · [完整技术附录](docs/technical-appendix.md)

---

## 核心范式与双闭环自进化

### 什么是 Harness？（对比提示词与权重微调）

| 范式 | 修改对象 | 跨任务迁移 | 可审计性与防幻觉 | 算力门槛 |
| --- | --- | --- | --- | --- |
| **单次提示词（Prompt）** | 对话上下文文本 | 低，依赖临场发挥 | 难复现、无客观门控 | 低 |
| **微调大模型权重** | 数十亿级模型参数 | 中，易遗忘通用能力 | 黑盒，难逐行审查 | 高（多卡集群） |
| **进化 Harness（本项目）** | **智能体带进任务的普通文件包** | **高，可直接迁移至未见任务/领域** | **SHA-256 存档、逐行可 `diff`、统计硬门控** | **低（纯 CPU 或单卡 GPU）** |

一份 **Harness** 由 5 层纯文本/代码文件构成（起点见 `src/ecogym/harness/seed/`）：① **配置与工作规范**（`harness.toml`、`instructions.md`）；② **可复用研究技能**（`skills/*/SKILL.md`）与钩子（`hooks/`）；③ **Mode A 可复用代码能力模块**（V37 新增，可选 `modules/<id>/{module.toml,impl.py,contract_test.py}`，纯 CPU 确定性规则/变换/校准/约束/诊断/审计原语，经 `harness_modules` 与沙箱 MCP 挂载）；④ **因果代码模板与共享工具箱**（`template/predictor.py`、`template/ecotk/{backtest,features,models}.py`，Mode B 附 `template/model_tools.json`）；⑤ **宿主验真的经验库**（`memory/lessons.md`）。

![EcologyRSI-DSH 全局架构：(A) 版本化 Harness 资产包 → (B) 沙箱内循环与外循环元进化核心 → (C) 零 LLM 宿主裁判与封存审计及可复用产出](docs/images/fig1-system-architecture.png)

围绕**操作系统沙箱 / 宿主裁判隔离边界**，`ecogym` 持续运转两层闭环：

1. **内循环解题（无外网沙箱）**：研究智能体在隔离沙箱（macOS `sandbox-exec` / Linux `bwrap` / 容器 `setpriv`）中，**仅可见前两段校准数据**（`calibration_fit` + `calibration_uq`），编写因果预测代码并通过本地前滚校验（`walk_forward/1`）提交方案；API 密钥仅驻留宿主回环网关，永不进入沙箱。
2. **宿主确定性裁判（零 LLM）**：宿主在沙箱外以逐时刻因果流式协议（Mode A `causal_stream/2`、Mode B 反向 RPC `causal_stream/3`）在隐藏期（`model_selection`）运行提交代码，确定性计算技能分、反事实探针与**裁剪前物理违约率**，彻底杜绝未来泄漏与大模型自评。
3. **外循环元进化（Meta-Evolver）**：评审智能体读取零 LLM 数据图谱（Data Atlas）与可验证经验库（VEEL），经 Top-K 正交束搜索与多阶段接力赛马提出结构互补的候选 Harness。
4. **三层门控采纳 → 独立验收**：候选版本须同时通过物理违约底线、反事实探针硬门控、95% 配对置信下界严正与单任务防退化否决方可晋级；进化结束后再于从未见过的留出任务（Holdout / LODO）与封存未来期（`validation` → `final_test`）执行一次性独立验收。

<details>
<summary>速览双闭环关键守卫（Atlas / VEEL / 正交束 × 接力 · walk_forward/1 与 AIMD 网关）</summary>

- **Data Atlas & VEEL（含 V37/V38 根因归因、`scaffold_module` 与真 Schema 反补丁闭环）**：零 LLM 分组画像 + Thresholdout 双折残差探测；基于账本哈希给出 6 类客观裁定（含 `HARD_GATE_BLOCKED_GAIN` 区分与诚实剪刀差），常驻渲染 `evidence/modules.md` 脚手架指南与合法枚举；通过 `HypothesisSpec` v2 四步根因归因、动态提取当前套件真实列角色的黑盒列名置换不变性探针（硬门控）、全列 `schema_tokens` 补丁异味检测、`calibration_pre` 早折塌陷硬门控、`NameError/TypeError/AttributeError` 吞错快败与 `scaffold_module` 工具，引导抽取跨任务可泛化的 Mode A 代码能力模块而非局部修补。
- **正交束搜索 × 分车道接力赛马 × 帕累托加速**：`--beam-width 1..4` 分配正交探索章程并实时跨分支去重（`sibling_screens`）；`--relay-stages 1..3` 蛇形均衡快筛保护符号秩检验力，V38 升级为按候选分车道双层接力（模板快通车道 vs 壳变更智能体车道）、全套件均衡在任池化、负 EB 保留与 S1 优胜者末阶段交叉验证、计数感知分桶 AC 探针门控与临界裕度预警、确定性模板探针基线覆盖、`pareto_speedup` 运行时加速采纳、O(1) 摘要绑定 `collect()` 验证、Gen-0 跨运行安全复用与 `p90` 自适应留出预留（含 Colab 12h L4 抢占守卫）。
- **内循环守卫与 AIMD 网关**：`walk_forward/1` 强制 100% 覆盖、成对标准误阶梯替换门槛（前 3 次免费）、3 子窗一致性、`calibration_pre` 早折底线与本地探针非退化棘轮（含全量失败时距/原因明细与单调 `wall_deadline` 硬上限）；回环网关提供缓存 `0.1×` 计量、HTTP 429 AIMD 流控、跨调用高水位慢流 HTTP-200 补偿与零隐藏分依赖的事前结果归类。

</details>

> **深入细节 → [技术附录 · 附录 A 双闭环自进化完整工程与算法细节](docs/technical-appendix.md#附录-a-双闭环自进化完整工程与算法细节)**

---

## 双模式能力全景

框架提供 **Mode A（纯 CPU Harness 进化）** 与 **Mode B（零预下载自主 GPU 建模）** 两种模式，共享同一套零泄漏评测与门控体系：

| 对比维度 | Mode A · 纯 CPU Harness 进化（默认） | Mode B · 零预下载自主 GPU 建模（`--model-tools`） |
| --- | --- | --- |
| **硬件要求** | 纯 CPU（零 GPU 依赖） | NVIDIA CUDA / Apple MPS / CPU（推荐 L4 / A100） |
| **进化与构建对象** | 规范、技能、可复用代码能力模块（`modules/`）、机理残差、时序特征、多步融合与 `ecotk/` | Mode A 全部能力（含 `modules/`）+ 表格/因果序列神经网络训练、自定义 PyTorch 架构与按需开源模型 |
| **外部模型与安全边界** | 仅使用本地科学计算环境（`numpy/scipy/sklearn/statsmodels`） | 宿主侧 ABI 校验按需获取 + 隔离 `ModelBroker` 代理 + 严禁 Pickle 工件库 |
| **典型适用场景** | 轻量本地开发、边缘/CPU 部署、高可解释强基线构建 | 追求精度与因果双突破的 GPU 长跑、前沿神经网络与基础模型自主探索 |

![双模式能力架构：(a) Mode A 纯 CPU Harness 进化 vs (b) Mode B 零预下载三层安全自主 GPU 建模栈及统一闭环融合](docs/images/fig2-mode-a-vs-mode-b.png)

Mode B 由三层安全隔离栈支撑：

1. **零预下载动态获取（`acquire.py`）**：核心库默认**不预装**任何外部大模型权重（CLI / API / DSH 默认 `model_pretrained_enabled=False`，即 `--pretrained-models` 默认关闭；Colab Mode B GPU 发行模板显式预设 `model_pretrained_enabled=True` 以支持开箱探索已配置基座）。智能体可按需向宿主申请安装通过 PEP-508 与 C/CUDA ABI 精确锁版本的 PyPI 包，或由宿主单侧下载 HuggingFace 权重（单仓 `≤6 GB`、总上限 `≤12 GB`）；沙箱推理全程断网并强制 `HF_HUB_OFFLINE=1`（密钥永不透传）。
2. **宿主隔离模型代理与无 Pickle 工件库（`broker.py` / `artifacts.py`）**：智能体侧经 Bearer 令牌回环 HTTP 调用受 `ECOGYM_MAX_GPU_JOBS` 约束的有界多工池化 `ModelBroker`，裁判侧经零依赖 `ecogym_models` 垫片（支持动作掩码批量预热 `mask_future_columns`/`mask_future_roles` 与在线因果仿射重校准 `adapt_artifact_on_history()`）及 `causal_stream/3` 反向 RPC 确定性推理。落盘工件严禁 `.pkl`/`.pt`/`.pth`/`.joblib`，**仅允许 `.safetensors` / `.cbm` / `.ubj` / `.lgb` / `.onnx` / `.npz`（`allow_pickle=False`）**，支持 `ecogym harness bundle` / `import` 跨机迁移。
3. **编译因果序列/表格网络与沙箱自定义模型（`worker_main.py` / `sandbox_py`）**：内置 PyTorch 序列模型经 `compile_sequence_action_policy()` 将逐目标控制策略编译进网络，多目标池化 GBDT 对一致符号列真实编译 `universal_sign` 单调约束与非对称并集目标并经 `CompiledPolicyProof` 如实认证；自定义 `model_def.py` 在 `sandbox_py` 隔离进程执行，自动完成注册前契约干跑与 `512` 起点分块 OOF 加速。

<details>
<summary>速览 Mode B 模型目录（12 主动训练器 · 2 动态框架适配器 · 13 预训练规格）</summary>

- **12 种内置主动训练器**：表格（6）`lightgbm`、`xgboost`、`catboost`、`tabm`、`realmlp`、`builtin_ridge_mlp`；序列与科学机器学习（6）`patchtst_revin`、`dlinear_revin`、`itransformer_revin`、`timexer_revin`、`mirnn_masked`、`nsm_ude_pulse`（`chronos_lora` 暂关闭）。
- **2 种动态获取框架适配器（经 `sandbox_py`）**：`neuralforecast`（`TiDE`、`NBEATSx`）与 `granite_tsfm`（`TinyTimeMixer`）。
- **13 项预训练模型规格（按需获取或 `--pretrained-models` 开启）**：`chronos3_{cov,univar}`、`chronos2_{cov,univar}`、`chronos_bolt{,_base,_mini,_tiny}`、`timesfm25`、`tirex2`（CUDA `sm≥8.0`）、`tabicl_v2`、`tabpfn_v2`、`tabpfn_25`。

</details>

> **深入细节 → [技术附录 · 附录 B Mode B 自主 GPU 建模与因果序列编译详解](docs/technical-appendix.md#附录-b-mode-b-自主-gpu-建模与因果序列编译详解)**

---

## 生态领域与防泄漏评测协议

所有可控生态世界模型任务共享统一形式：**`历史观测 + 未来已知控制序列 / 天气预报（known_future） → 多时距未来生态状态`**。框架核心严格**零领域/列名硬编码**（由 `tests/ecogym/test_layers.py` 强制校验），且针对野外稀疏传感器原生支持**按目标与 `(target, horizon)` 计分格独立准入**（`min_history_finite`），无需因单一缺测通道丢弃其余正常观测。

![5 大生态领域图谱、三重防泄漏隔离协议（全 4 处边界隔离带 × LODO × @2 物理孔零交集）与三层采纳门控漏斗](docs/images/fig3-domains-and-protocol.png)

仓库内置 **5 大真实生态领域、14 份数据集与 19 个任务套件**（13 个 v2 可控世界模型套件 + 6 个 v1 预测套件）：

| 生态领域 | 步长与预测目标 | 未来控制 / 强迫与核心机制 | 反事实探针与物理诊断 | 数据获取 |
| --- | --- | --- | --- | --- |
| **温室气候** `greenhouse` | `1h` · 气温、VPD/湿度、CO₂（`1/6/24h`） | 4 原子控制设定值 + 6h 3D 天气预报；区分常规/人工覆盖分层 | 5 项探针/任务；湿空气热力学（`psychrometrics@1`） | 手动下载 AGC 2018/2019 |
| **微藻微宇宙** `microcosm` | `1d` · Block 1 为 5 种、Block 2 为 4 种活跃微藻（`1/2/3d`） | 25× 脉冲稀释 + 温/光/氮磷；100% 未知组合外推（OOD）+ **`@2` 物理孔零交集** | 16(B1) / 14(B2) 项探针；未接种结构零（`ecology@1`） | **已内嵌（~804 KB），零下载即跑** |
| **淡水水域** `aquatics` | `1h`（USGS 10 站）/`1d`（NEON 10 站）· 水温、溶氧、径流/叶绿素 | 上游大坝下泄 + ERA5 / 真实 NOAA GEFS 预报；NEON 支持稀疏逐格准入 | 4(USGS) / 3(NEON) 项探针；亨利定律（`water_physics@1`） | 一键 `fetch.py` |
| **水文水库** `hydrology` | `1d` · 入库径流 + 库容（`1/3/7d`，ResOpsUS 10 座水库） | 人工下泄决策 + 7 天气象预报（严禁泄露未来入库），检验防洪混杂因果 | 3 项探针（含下泄对入库中性探针）；水量平衡（`water_balance@1`） | 一键 `fetch.py` |
| **生物反应器** `bioreactor` | `1h` · 溶氧、氨氮、硝态氮（`1/6/24h`，Jena WWTP） | 原子曝气供气控制（进水流量仅历史可见）；多域套件**原生 LODO 零样本留出域** | 3 项硝化计量单调探针；氮素守恒（`nitrification@1`） | 一键 `fetch.py` |

- **2 把尺子 + 1 条底线**：① **预测技能分 `skill ∈ [-1, 1]`** `= (RMSE_基线 - RMSE_模型) / max(RMSE_模型, RMSE_基线)`（`0.00` 为朴素基线，稳定超越手工机理专家 `expert_equal_history` 才算优于人工建模）；② **反事实干预探针与主动控制通过率（`0%–100%`）**检验人为改动未来控制时的物理方向与中性保真（三硬门控要求总探针 `≥70%` 且主动控制探针 `≥70%`）；③ **裁剪前物理违约率（`≤5%` 硬门控，`0.00%` 最佳）**在裁剪前检查热力学、亨利定律、水量平衡与未接种零守恒。
- **三重防泄漏隔离**：① **时间 5 段 + 全 4 处边界隔离带**（`calibration_fit` ‖ `calibration_uq` ‖ `model_selection` ‖ `validation` ‖ `final_test`，封存期由 SQLite `exposures` 原子锁先 `validation` 后 `final_test`）；② **任务留出 + 原生 LODO 未见域**；③ **`@2` 物理单元严格零交集**（`ecogym.loaders/6` + `isolation.py` 强制校验训练/留出、开发/封存、OOD 及同侧 `(fit ∪ uq) ∩ ms == ∅` 四重零孔复用）。

> **深入细节 → [技术附录 · 附录 C 5 域 14 数据集 19 套件与三重防泄漏协议细则](docs/technical-appendix.md#附录-c-5-域-14-数据集-19-套件与三重防泄漏协议细则)** · 完整数据卡见 [docs/datasets-and-suites.md](docs/datasets-and-suites.md)

---

## 核心实验结果

本节仅汇报**最新数据集划分与严格门控协议（`@2` 物理孔零交集与 `HEAD 423be42+` 清洗后温室控制，以及 NEON 稀疏传感器最新切分）**下的主要结果；外部基准均在同一零泄漏 `model_selection` 裁判下完成（**`120/120 valid_ok`、`0` 错误**，覆盖 7 大方法家族 · 38 篇文献，且全部基础模型通过形状扰动 `verify_batch_independence` 实测校验）。

### 核心发现

1. **微宇宙 `@2` 物理孔零交集（`microcosm.control.world_model@2`）：纯 CPU 自进化首次独立 OOD 留出全线通过并反超全部门控可行与静态外部基线**
   - 纯 CPU 自进化 **V34 Mode A**（10 代完结 `8142e490`）在训练任务达 **`0.3275`**（探针 `98.4%` / 主动控制 `97.7%`），并在物理孔与处理组合双零交集的独立 OOD 留出集（`B1_OOD_B + B2_OOD_B`）跃升至 **`0.3355`**（较 Seed `+0.1045`，95% CI `[+0.0718, +0.1302]`，**`15/15` 目标×时距格全正**，大胜等历史专家 `0.2820` `+0.0535`，留出探针 **`96.4%`** / 主动控制 **`95.0%`** / 违约 **`0.00%`**），全面反超同协议全部 `11/11` 门控可行及全部 `26/26` 静态（`R2_static`）CPU+GPU 外部基线。
   - 同协议 30 项外部基线仅 **`11/30` 门控可行**（榜首 `Pooled_Ridge 0.2833`、GPU `TabM_Pooled 0.2818`）；总榜前 7（含 `TabICLv2_Online 0.3390`、`TabPFNv2_Pooled 0.3174`、`TabICLv2_Pooled 0.2903`、`RealMLP_Pooled 0.2880`）均因主动控制探针 `<70%` 门控不可行。
2. **温室控制 v2（`greenhouse.control.climate@1`）：外部强基线暴露“精度–主动控制”断层，自进化动作掩码实现双突破**
   - 在最新 `HEAD 423be42+`（NVIDIA L4 `sm_89`）30 模型全量实测中，仅 **`5/30` 门控可行**（`Online_CatBoost 0.2872`、静态榜首 `TabM_Control 0.2557`、`Control_Ridge 0.2556`）；`Chronos3_Small_FutureCov 0.4258`、`Chronos2_FutureCov 0.3744`、`TiRex2_Multivar 0.3144`、`TimesFM25_XReg_Future 0.3110` 全部因探针 `55%–64%` 未过门控，全部 `12` 项纯历史/单变量模型主动控制探针严格为 **`0%`**。
   - **Mode B（L4 GPU，V32 G3 `4f599616`）**自主调用 `chronos3_cov` 并发现**动作掩码因果分解**，仅 3 代由 Seed `0.1603` 跃升至 **`0.3747`**（8/8 胜同期专家 `0.2321` `+0.1426`，探针 **`91.3%`** / 主动控制 **`89.1%`** / 违约 **`0.00%`**）；纯 CPU **Mode A** 亦达 **`0.2495`**（`100.0%` 探针、`0.00%` 违约）。*(注：该轮温室自进化先于 `423be42` 温室清洗，留出待基于最新代码补测。)*
3. **野外稀疏传感器 NEON 淡水湖泊（`aquatics.neon.daily@1`）：首代即大胜朴素基线与专家**
   - **Mode B（L4 GPU，`e3451dbe`）**首代即达 **`+0.0954`**（`89.6%` 物理探针、`0.00%` 亨利定律违约，7/8 站胜朴素基线 `0.0000` 与同期专家 `-0.0669`；G3 4 站子集达 `+0.0995` / `100.0%`），纯 CPU **Mode A** 在任 `+0.0651`。

### 最新 `v2_disjoint` 全量外部基线全景与因果探针主图

![最新 v2_disjoint 120 项全量 CPU+GPU 外部基线全景总览：温室 HEAD 423be42+（30 模型）× 微宇宙 @2 物理孔零交集（30 模型）](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-overview.png)

![最新 v2_disjoint 双域反事实干预探针与主动控制通过率（AC%）对照](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-cross-domain.png)

### 最新划分核心结果速览

| 最新评测套件 | 代表方法 / 范式 | Train / Holdout / All `skill` | 总探针 / 主动控制 | 裁剪前违约 | 门控状态与核心结论 |
| --- | --- | ---: | ---: | ---: | --- |
| **微宇宙 `@2` 物理孔隔离**<br>`microcosm.control.world_model@2`<br>*(4 训 + 2 净 OOD 留出)* | **自进化 Mode A（V34 CPU · 10 代）** | 训 **`0.3275`** / 留出 **`0.3355`** | 留 **`96.4%`** / **`95.0%`** | **`0.00%`** | **✅ 过门控 · OOD 留出首通**（15/15 格全正，反超全部 11 项门控可行与 26 项静态外部基线） |
| | 外部门控可行榜首 `Pooled_Ridge` / GPU `TabM_Pooled` | `0.2814 / 0.2871 / 0.2833`<br>`0.2801 / 0.2853 / 0.2818` | `94% (85/90)` / `92% (58/63)`<br>`91% (82/90)` / `87% (55/63)` | `0.00%` | **✅ 过门控**（全部 30 模型仅 `11/30` 过门控；内置 `expert_eq` `0.2304 / 0.2820 / 0.2476`） |
| | 外部无门控榜首 `TabICLv2_Online` *(TTA)* / `TabPFNv2_Pooled` | `0.3294 / 0.3582 / 0.3390`<br>`0.3141 / 0.3239 / 0.3174` | `73% (66/90)` / **`62% (39/63)`**<br>`73% (66/90)` / **`62% (39/63)`** | `0.00%` | **❌ 门控不可行**（总榜前 7 全部主动控制 `<70%`） |
| **温室控制 v2**<br>`greenhouse.control.climate@1`<br>*(8 训 + 2 留出 · 外部基线为 `423be42+` L4)* | **自进化 Mode B（V32 L4 · 3 代）** / **Mode A（CPU）** | 训 **`0.3747`** / 训 **`0.2495`**<br>*(pre-`423be42` 训 · 留出待补测)* | **`91.3%` (`89.1%`)** / **`100%` (`100%`)** | **`0.00%`** | **✅ 过门控**（动作掩码封装 `chronos3_cov`，8/8 胜同期专家 `0.2321` `+0.1426`） |
| | 外部门控可行榜首 `Online_CatBoost` *(TTA)* / 静态 `TabM_Control` | `0.2830 / 0.3040 / 0.2872`<br>`0.2510 / 0.2745 / 0.2557` | `74% (35/47)` / `81% (30/37)`<br>`76% (36/47)` / `89% (33/37)` | `0.00%` | **✅ 过门控**（全部 30 模型仅 `5/30` 过门控；内置 `expert_eq` `0.2346 / 0.2510 / 0.2379`） |
| | 外部无门控榜首 `Chronos3_Small_FutureCov` | `0.4179 / 0.4575 / 0.4258` | **`55% (26/47)`** / **`68% (25/37)`** | `0.00%` | **❌ 门控不可行**（全部 TSFM 均未过门控；12 项被动模型主动控制 **`0%`**） |
| **NEON 淡水湖泊 v2**<br>`aquatics.neon.daily@1`<br>*(8 站野外稀疏传感器)* | **自进化 Mode B（L4 G1）** / **Mode A（CPU）** | 训 **`+0.0954`** / **`+0.0651`**<br>*(vs 朴素 `0.0000` · 专家 `-0.0669`)* | **`89.6%`** / `79.2%` | **`0.00%`** | **✅ 过门控**（7/8 站胜朴素与同期专家，野外稀疏传感器逐格准入 + 真实 NOAA GEFS） |

> **深入完整榜单、分图与历史归档**：
> - **完整 120 项 `v2_disjoint` 外部基线榜单与配对检验** → [`benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)（分域 Train/Holdout/Strata 细节图：[温室 30 模型分榜](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-greenhouse.png) · [微宇宙 `@2` 30 模型分榜](benchmarks/external_baselines/results_v2_control_disjoint/plots/benchmark-control-v2-microcosm.png) · [38 篇文献与一键复现指南](benchmarks/external_baselines/README.md)）
> - **逐代进化轨迹、逐任务法医账本及历史切分归档（旧 `@1` / `v1` / 封存未来期演进）** → [`docs/technical-appendix.md`](docs/technical-appendix.md#附录-d-全量最新实验法医账本与逐代逐任务对比)

---

## 可观测性与可复用资产

一次进化运行沉淀三类长期可复用的工程与科研资产：

- **跨任务 Harness 资产**：内容寻址纯文件目录，可逐行 `ecogym harness diff`、打包迁移（`bundle` / `import`）并在新生态任务上直接复用。
- **带标注 SFT / 偏好对轨迹**：通过 `ecogym export --out <目录>` 导出脱敏多轮研究对话与偏好对，附宿主客观隐藏期得分，严格排除留出任务防污染。
- **哈希链审计账本**：追加式 SQLite WAL（`$ECOGYM_HOME/ledger.sqlite3`），SHA-256 哈希串接全链路事件，支持 `--resume` 续跑、`exposures` 封存锁与 `ecogym verify` 验真。

**DSH 可视化工作台**：`ecogym` 不改动 DeepSeek Harness 本体，以侧栏插件 `@ecogym/dsh-plugin` 嵌入 `dsh web`（后端 `ecogym serve` 提供 36+ JSON/SSE 实时接口），自带数据就绪预检，并支持通过 `ecogym dsh remote` 在本地直连监控远程 Colab 或 Linux 服务器长跑。

![DSH「生态进化」面板概览：多代进化曲线、采纳结论与 KPI 诊断条](docs/images/panel-overview.png)

<details>
<summary>展开查看面板其他界面（逐代接力快筛 / 版本谱系热图 / 新建进化配置）</summary>

| 每一代（接力快筛与单回合芯片） | 版本与成绩（演化谱系图与全任务热图） | 新建进化（束搜索、接力与预算估算） |
| --- | --- | --- |
| ![每一代](docs/images/panel-generations.png) | ![版本与成绩](docs/images/panel-versions.png) | ![新建进化](docs/images/panel-new.png) |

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
- **路径 C · Google Colab 云端长跑（覆盖全 5 域 19 套件 + Google Drive 24h 持久化）**：直接打开 [`colab/`](colab/) 中的两份全领域主线笔记本——纯 CPU Mode A（[`EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb`](colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb)）或自主 GPU Mode B（[`EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb`](colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb)，L4/A100 零预下载）；本地可用 `ecogym dsh remote <URL> --token <TOKEN>` 实时连接远程面板（退出远程加 `--off`）。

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
src/ecogym/                          # 严格 11 层自底向上依赖（tests/ecogym/test_layers.py 强制校验）
  kernel/       ① 规范 JSON/摘要、配置解析、SQLite 哈希链账本与密钥隔离
  data/         ② 数据集规格、加载器与致密时间网格 Frame
  task/         ③ 任务卡、19 套件注册与物理单元隔离校验（isolation.py）
  protocol/     ④ 五段因果切分、隔离带、稀疏准入原点与朴素基线
  solvers/      ⑤ 8 类内置专家与基准求解器注册表
  evaluation/   ⑥ 对称 RMSE 技能、块自助法、统计门控、反事实探针与物理诊断
  harness/      ⑦ 内容寻址 Harness 仓库与起点种子 seed/
  episodes/     ⑧ 内循环：沙箱、网关 AIMD 限流、MCP 工具、Mode B 模型代理、裁判与导出
  evolution/    ⑨ 外循环：loop · evolver · beam · relay · atlas · experience (VEEL) · pareto · verify
  arena/ agents/⑩ 参数级方法搜索与托管预测实验
  cli.py · service.py · web/  ⑪ 20 项 CLI 命令、JSON/SSE 服务与 DSH 侧栏插件
  domains/      独立领域包（greenhouse · microcosm · aquatics · hydrology · bioreactor）
```

> **零核心改动扩展新领域**：新增生态领域只需在 `src/ecogym/domains/<领域名>/` 注册数据加载器、任务卡与套件配置，**无需修改任何框架核心代码**（详见 [docs/new-domain.md](docs/new-domain.md)）。

| 高频场景 | 命令 |
| --- | --- |
| 探索套件、模型路由与专家基线 | `ecogym suites` · `ecogym models` · `ecogym evaluate microcosm.b1.control@2 --preset expert`（对照 `--preset past_only_expert`） |
| 启动、查看与中断续跑进化 | `ecogym evolve run --suite <套件> ...` · `ecogym evolve list` · `ecogym evolve show evo:<id>` · `ecogym evolve run --resume evo:<id>` |
| 独立留出与封存未来期验收 | `ecogym evolve verify evo:<id> --holdout` · `ecogym evolve verify evo:<id> --sealed validation` |
| 对比、打包 Harness 与导出轨迹 | `ecogym harness diff <A> <B>` · `ecogym harness bundle <H> -o out.tar.gz` · `ecogym export --out <目录>` |
| 独立后端服务、远程面板与账本验真 | `ecogym serve` · `ecogym dsh remote <URL> --token <TOKEN>` · `ecogym verify` |

> **深入细节 → [技术附录 · 附录 E 完整 20 项 CLI 命令环境变量与工程边界](docs/technical-appendix.md#附录-e-完整-20-项-cli-命令环境变量与工程边界)**

---

## 文档导航与开发验证

- [**完整技术附录**](docs/technical-appendix.md)：双闭环算法、Mode B 因果序列编译、19 套件协议、逐代/逐任务法医账本、历史版本归档与 20 项 CLI 全表。
- [**外部 SOTA 基线总览与 38 篇文献**](benchmarks/external_baselines/README.md)：四轨分类法、Colab 一键复现与完整榜单（最新 [`@2 v2_disjoint`](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md) · 历史归档 [`v2 @1`](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md) / [`v1`](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md)）。
- [**数据集与 19 套件防泄漏明细**](docs/datasets-and-suites.md)：全 5 域 14 份数据集、训/留名单、五段样本规模与门控公式。
- [**V37 Mode A 代码能力模块与根因归因**](docs/v37-mode-a-modules-and-attribution.md)：`ecogym.module/1` 规范、`HypothesisSpec` v2 四步根因归因与列名置换不变性探针。
- [**系统设计与审计报告**](docs/evolution-experience-veel.md)：VEEL 经验闭环、[进化设计](docs/evolution.md)、[系统架构](docs/architecture.md)、[新领域接入](docs/new-domain.md)、[实跑审计报告](reports/v16-4runs-live-audit-2026-12-18.md) 与 [CHANGELOG](CHANGELOG.md)。

```bash
make test                                              # 运行全量单元测试（2,871 项；缺可选 ML/外部数据时自动跳过）
make lint                                              # ruff 代码规范检查
node --check src/ecogym/web/plugin/lib/client.js       # DSH 面板前端语法检查
uv lock --check --offline                              # 依赖锁文件一致性校验
```

版权所有 © 2026 EcologyRSI contributors，保留所有权利。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
