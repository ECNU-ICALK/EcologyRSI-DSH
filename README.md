# EcologyRSI-DSH · ecogym

**冻结大模型权重，在零泄漏因果评测下，让研究智能体自主进化生态世界模型工作框架。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux Sandbox](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![5 Domains · 19 Suites](https://img.shields.io/badge/domains-5%20Domains%20%C2%B7%2019%20Suites-0e8a16)
![Tests: 2,861 OK](https://img.shields.io/badge/tests-2%2C861%20OK-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

面对真实的农业、水文与微生态调控，仅靠观测相关性训练的时间序列基础模型与机器学习模型虽能拿到很高的被动预测分，但一旦人为改动控制策略，往往会给出违背物理规律的相反预测。**`EcologyRSI-DSH`** 保持大语言模型（LLM）权重完全冻结，转而将智能体的研究方法沉淀为普通文件构成的**工作框架（Harness）**，在严格隔离的因果流式评测、反事实干预探针与统计门控下实现双闭环递归自我改进（RSI）。

> **举个直观例子（温室气候调控）**：输入当前室内气温、水汽压差（VPD）、CO₂ 浓度，以及未来 24 小时的暖气/通风/CO₂ 设定值与天气预报，模型预测未来 `1h / 6h / 24h` 气候走势。宿主裁判同步注入**反事实干预探针（Counterfactual Probes）**——例如人为调高暖气或扰动无关通道——要求模型既预测精准，又严格满足“调高暖气必升温、调 CO₂ 不虚构升温”及湿空气热力学守恒。

| 零泄漏可控世界模型 | 冻结权重双闭环自进化 | Mode A × Mode B 双引擎 |
| --- | --- | --- |
| 覆盖 **5 大生态领域、19 个任务套件**；时间隔离带 × 整域未见留出（LODO）× 物理单元零交集三重隔离，宿主无 LLM 流式打分。 | 不微调大模型权重，而是进化内容寻址、逐行可 `diff` 的文件型 Harness，每版采纳须通过 95% 统计置信与物理硬门控。 | 默认 **Mode A（纯 CPU）** 极速进化机理、特征、可复用代码能力模块（`modules/`）与树模板；开启 **Mode B（自主 GPU）** 完整继承 Mode A 并按需获取开源模型、训练因果序列网络。 |

> **导航**：[核心范式与双闭环](#核心范式与双闭环自进化) · [双模式能力](#双模式能力全景) · [生态领域与评测协议](#生态领域与防泄漏评测协议) · [最新实验与对比](#核心实验证据与最新对比) · [可观测性与资产](#可观测性与可复用资产) · [快速开始](#快速开始) · [架构与命令](#系统架构与高频命令) · [完整技术附录](docs/technical-appendix.md)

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

1. **零预下载动态获取（`acquire.py`）**：核心库默认**不预装**任何外部大模型权重（CLI / API / DSH 默认 `model_pretrained_enabled=False`，即 `--pretrained-models` 默认关闭；Colab Mode B GPU 发行模板则显式预设 `model_pretrained_enabled=True` 以支持开箱探索已配置基座）。智能体可按需向宿主申请安装通过 PEP-508 与 C/CUDA ABI 精确锁版本（`torch`/`numpy`/`onnxruntime`）的 PyPI 包，或由宿主单侧下载 HuggingFace 权重（单仓 `≤6 GB`、总上限 `≤12 GB`）；沙箱推理全程断网并强制 `HF_HUB_OFFLINE=1`（密钥永不透传）。
2. **宿主隔离模型代理与无 Pickle 工件库（`broker.py` / `artifacts.py`）**：智能体侧经 Bearer 令牌回环 HTTP 调用受 `ECOGYM_MAX_GPU_JOBS` 约束的有界多工池化 `ModelBroker`，裁判侧经零依赖 `ecogym_models` 垫片（支持动作掩码批量预热 `mask_future_columns`/`mask_future_roles` 与在线因果仿射重校准 `adapt_artifact_on_history()`）及 `causal_stream/3` 反向 RPC 确定性推理。落盘工件严禁 `.pkl`/`.pt`/`.pth`/`.joblib`，**仅允许 `.safetensors` / `.cbm` / `.ubj` / `.lgb` / `.onnx` / `.npz`（`allow_pickle=False`）**，支持 `ecogym harness bundle` / `import` 跨机迁移。
3. **编译因果序列/表格网络与沙箱自定义模型（`worker_main.py` / `sandbox_py`）**：内置 PyTorch 序列模型经 `compile_sequence_action_policy()` 将逐目标控制策略编译进网络（并内置短面板可行性预检自动钳位/快速拦截），多目标池化 GBDT 对一致符号列真实编译 `universal_sign` 单调约束与非对称并集目标并经 `CompiledPolicyProof` 如实认证；自定义 `model_def.py` 在 `sandbox_py` 隔离进程执行，自动完成注册前契约干跑与 `512` 起点分块 OOF 加速。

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

### 怎么读懂评测指标与三重隔离？

- **2 把尺子 + 1 条底线**：① **预测技能分 `skill ∈ [-1, 1]`** `= (RMSE_基线 - RMSE_模型) / max(RMSE_模型, RMSE_基线)`（缺测按 `-1` 罚分；`0.00` 为朴素基线，稳定超越手工机理专家 `expert_equal_history` 才算优于人工建模）；② **反事实干预探针（`0%–100%`）**检验人为改动未来控制时的物理方向与中性保真（纯相关基线仅 `34%–70%`，`≥90%` 代表真正学到因果结构）；③ **裁剪前物理违约率（`≤5%` 硬门控，`0.00%` 最佳）**在裁剪前检查热力学、亨利定律、水量平衡与未接种零守恒。
- **三重防泄漏隔离**：① **时间 5 段 + 全 4 处边界隔离带**（`calibration_fit` ‖ `calibration_uq` ‖ `model_selection` ‖ `validation` ‖ `final_test`，边界插入 `24h/3d/7d` 隔离带，封存期由 SQLite `exposures` 原子锁先 `validation` 后 `final_test`）；② **任务留出 + 原生 LODO 未见域**（如 `bioreactor` 零样本终验）；③ **`@2` 物理单元严格零交集**（`isolation.py` 强制校验 4 个微宇宙 `@2` 套件训练/留出、开发/封存、OOD 及同侧 `(fit ∪ uq) ∩ ms == ∅` 四重零孔复用，V35 已升级 `LOADER_VERSION="ecogym.loaders/6"` 彻底消除训练内跨任务物理孔重叠，阻断跨运行与工件走私）。

> **深入细节 → [技术附录 · 附录 C 5 域 14 数据集 19 套件与三重防泄漏协议细则](docs/technical-appendix.md#附录-c-5-域-14-数据集-19-套件与三重防泄漏协议细则)** · 完整数据卡见 [docs/datasets-and-suites.md](docs/datasets-and-suites.md)

---

## 核心实验证据与最新对比

围绕“高精度预测 × 强因果保真”这一生态世界模型核心难题，实验结果呈现四项递进突破：

1. **【2026-12-26/27 最新 V32/V34 22.5h 长跑】温室因果封装刷新纪录 × 微宇宙 OOD 留出全线首通**：
   - **温室控制 v2（`greenhouse.control.climate@1`，Mode B L4 GPU，`evo:836a1f8e0f52`）**：仅用 **3 代**经两轮大幅采纳从 Seed `0.1603` → G1 `0.2797`（`+0.1195`，8/8 胜）跃升至 **G3 `0.3747`**（纯固定模板 **`0.3735`**，相对 G1 再涨 **`+0.0952`**，95% CI `[+0.0547, +0.1387]`，**8/8 隔间全胜**；累计较 Seed **`+0.2144`**，**较手工控制专家 `0.2321` 暴涨 `+0.1426`**，`TheAutomators 0.4816`、`Digilog 0.4702`）。核心机制为智能体自主调用 `chronos3_cov`（16/16 回合实调 CUDA）并发现**动作掩码因果分解**（对未来动作列掩码输出无动作基准 `tsfm_noact`，叠加线性控制约束 + 动作盲 LightGBM + 跨目标联合状态/湿度耦合增量）：在 `model_selection` 训练集**反超 30 项外部 v2 基线中的 29 项**（力压 `Chronos-2 FutureCov 0.3678`、`Online_Control_Ridge 0.3172`、`TimesFM25 0.3123`、`TiRex2 0.3007`、`TabM 0.2498`），并将反事实探针保真度较裸 `Chronos-3`（`47%`）翻倍抬升至 **`91.25%`**（主动控制 **`89.06%`**），裁剪前热力学违约 **`0.00%`**（注：23h 触发时间墙后启动留出验收，因 Colab 24h 容器上限中止待补测）。同期纯 CPU 纪录仍由 V28 Mode A（2 代 `fb526f06`）保持 **`0.2495`**（模板 `0.2332`，胜专家 `+0.0174` 6/8 胜，**`100.0%` 探针、`0.00%` 违约**；V34 Mode A `evo:a26b711374e0` 截至 12-27 04:14 UTC 在跑 G5，在任 `0.2136` / `98.8%` 探针），V28 Mode B 无预训练纯自训 CUDA `timexer_revin` 达 `0.2297`（`100.0%` 探针）。
   - **微宇宙 `@2` 物理孔隔离（`microcosm.control.world_model@2`）**：V34 Mode A（纯 CPU，`evo:2a4ca0fa57da`，10/10 代完结 `8142e490`）经 4 轮采纳由 Seed `0.2441` 攀升至 **`0.3275`**（机理稀释锚 + 跨目标动量耦合 + NVAR 非线性延迟嵌入 + ExtraTrees 四族异构融合，训练探针 **`98.4%`** / 主动控制 **`97.7%`** / 违约 **`0.00%`**），并**首次在物理孔与处理组合双零交集的独立 OOD 留出验收（`B1_OOD_B + B2_OOD_B`）全线通过**：由 Seed `0.2310` 跃升至 **`0.3355`**（**Δ `+0.1045`**，95% CI `[+0.0718, +0.1302]`，`B1_OOD_B 0.3820 [+0.1142]`、`B2_OOD_B 0.2891 [+0.0949]`，**`15/15` 目标×时距格全正**，大胜同留出切分等历史专家 `expert_equal_history = 0.2820` **`+0.0535`** 及仅 `calibration_fit` 手工专家 `expert = 0.2179` **`+0.1176`**，留出探针 **`96.4%`** / 主动控制 **`95.0%`** / 违约 **`0.00%`**）。同期 V32 Mode B（L4 GPU，`evo:3a46b44ab521`，`d0ffdc61`）训练 9 代 3 次采纳达 `0.2929`（模板 `0.2952`，4/4 胜 V32 专家 `0.2391` `+0.0538`，动态拉取 `chronos-forecasting 3.0.0` / `amazon/chronos-2` 并集成 `TabM + RealMLP + chemostat VARX` 三 CUDA 制品，探针 `96.1%–96.9%`），但**独立留出验收未通过**（`0.3207 → 0.3152`，Δ `-0.0054`，CI `[-0.0359, +0.0476]`，主因 V32 切分残余重叠与高权重冻结训练前缀制品 OOD 漂移），该诚实反例直接驱动 V35/V36 落地 `ecogym.loaders/6` 零泄漏切分与 `adapt_artifact_on_history()` 在线因果仿射重校准。
2. **NEON 淡水湖泊 v2 & 历史多域 `@1/@2` 全线反超专家**：
   - **NEON 淡水湖泊 v2（`aquatics.neon.daily@1`，V28 10.5h 实跑，野外稀疏传感器 + 真实 NOAA GEFS）**：Mode B（L4 GPU，`e3451dbe`）首代即达 **`+0.0954`**（HL `+0.0431`，6/8 胜 Seed，`89.6%` 物理探针、`0.00%` 亨利定律违约），较 V28 运行时手工专家（`-0.0669`）暴涨 **`+0.1624`（7/8 站胜）**且 7/8 站胜朴素基线（G2 模板 `+0.0807`/`91.7%`，G3 S1 4 站达 **`+0.0995` / `100.0%` [3/3]**），并动态安装 `neuralforecast 3.4.1` 与 `pygam 0.12.0`；Mode A（CPU）在任 `+0.0651`，G2 S1 4 站领先 `+0.0826`（4/4 胜）。
   - **历史微宇宙 `@2`（V21–V23）& 跨领域 `@1`**：微宇宙 `@2` 4 路 10/10 代完结全胜 V21–V32 专家 `0.2391`（Mode A `0.2948`/`0.2895`，Mode B `0.2803`/`0.2738` 含双 CUDA 序列制品与 **`100.0%` 探针**）；跨领域 `@1` 最高达 **`0.3420`**（8/8 胜双域专家 `0.2878`，探针 `92.5%–95.0%`），V26/V27 10 代完结亦稳定达 `0.3130` / `0.2920`（`98.0%` 探针）。
3. **236 项四轨外部 SOTA 基线（v2 118 项 + v1 118 项）揭示“精度–因果”断层**：在 30 个温室模型 × 29 个微宇宙模型（7 大方法家族 · 38 篇文献）的零泄漏实测中，纯观测基础模型与树模型被动精度高，但在干预下普遍失真（`Chronos-3` 温室探针 `47%`、`TabPFNv2` 微宇宙探针 `58%`、`ExtraTrees` `34%–42%`）；关闭探针硬门控的自进化消融（V15）同样跌至 `65.2%`，印证硬门控与动作掩码因果分解的必要性。
4. **v1 四轨外部 SOTA 与封存未来期验证**：微宇宙纯 CPU 自进化以 **`0.4923`** 力压全部 29 项外部 CPU/GPU 基线登顶 #1；温室 Mode B 达 **`0.2542`** 逼近零样本榜首 `Chronos-3`（`0.2690`）；CPU 长期版在完全未见封存未来期 `validation` 实现 **`0.093 → 0.175`（+88%）** 真实泛化提升。

![核心实验证据四联图（V28 快照、118 项 v2 外部基线、历史微宇宙 @2/跨领域 @1 与 v1 封存泛化；2026-12-26/27 最新 V32/V34 22.5h 长跑与留出验收结果见下方 Table 1）](docs/images/fig4-results-story.png)

### 进化轨迹：逐代爬升、因果门控拦截与封存泛化

除最终汇总成绩外，下图直接从只读 SQLite 账本与审计报告逐代回放四类核心演化动态（V28 与历史多代轨迹快照，展示多代爬升速度、因果硬门控现场拦截与封存未来期零泄漏泛化）：

![最新多代进化轨迹四联图：(a) 温室 v2 V28 2 代反超 V26 7 代 · (b) NEON 湖泊 v2 稀疏传感器技能与物理探针爬升 · (c) 跨领域 @1 10 代全轨迹与因果硬门控拦截 · (d) 温室 3 步演进链封存未来期泛化](docs/images/fig5-evolution-trajectories.png)

- **(a) 温室 v2 · V28 2 代反超 V26 7 代**：V28 Mode A 仅用 2 代（`0.147 → 0.212★ → 0.250★`）即以 `100%` 探针击穿手工专家线（`0.232`），Mode B 同步在 G2 采纳 CUDA `timexer_revin`（`0.230★`）；最新 V32 Mode B 更在 G3 以动作掩码封装 `chronos3_cov` 推升至 **`0.375★`**（`91.3%` 探针，见 Table 1）。
- **(b) NEON 湖泊 v2 · 稀疏传感器探针爬升**：Mode B 沿 `G0 (+0.052, 62.5%) → G1★ (+0.095, 89.6%) → G2 模板 (+0.081, 91.7%) → G3 S1* (+0.100, 100%)` 持续抬升（`0%` 违约，虚线 `*` 标注 4 站子集），大胜朴素基线与 V28 专家。
- **(c) 跨领域 `@1` 10 代全轨迹 · 因果门控现场拦截投机捷径**：`evo:39768383` 在 G3–G5 出现 `0.322 / 0.316 / 0.308` 高分候选，但因探针仅 `70%–74%` 被硬门控全部拦截（红 `✕`）；直到 G7–G9 因果探针突破 `92%–94%` 方连续 3 轮采纳（`0.305★ → 0.307★ → 0.313★`）超越双域专家 `0.288`。
- **(d) 零泄漏泛化轨迹 · 封存未来期同步攀升**：在温室 3 步演进链中，训练集（`0.098 → 0.195`）、未见留出（`0.109 → 0.216`）与从未触碰的封存未来期 `validation`（`0.093 → 0.150★ → 0.166★ → 0.175★`，`+88%`）三线同向攀升，证实进化增益非开发期过拟合。

> **严格分口径与诚实声明**：① **2026-12-26/27 最新 4 路 V32/V34 22.5h 长跑口径**：微宇宙 `@2` Mode A（V34）与 Mode B（V32）均已完成独立 `holdout` 验收（一胜 `+0.1045`、一败 `-0.0054`，全部如实公开；封存 `validation` 曝光 `0` 次）；温室 Mode B（V32）于 23h 完成 3 代进化后启动 `holdout`，因 Colab 24h 容器上限在 2/4 回合中止待补测；温室 Mode A（V34）截至 `2026-12-27 04:14 UTC` 仍在跑第 5 代；② **V28 快照口径**：截自 `2026-12-25 04:24–04:26 UTC`（`model_selection` 第 2–3 代，留出与封存曝光 `0` 次），其中 NEON 湖泊 `expert_equal_history = -0.0669` 为 V28 同运行时基线（先于 V30 `87917e1` 校准）；③ **微宇宙 `@1` vs `@2` 切分与历史专家口径严格隔离**：Dec 16 外部基线归档（`results_v2_control/`）运行在旧 `@1` 微宇宙切分（`legacy_leaked_ood`，存在 100% OOD `calibration_uq` 泄漏与 320 孔训练/留出共享，其 `expert_equal_history = 0.3484 / 0.3361` 且多款无因果门控基线可达 `0.44–0.49`）；而 `@2` 物理孔零交集协议将训练/留出孔彻底隔离且按 V21–V32（训 `expert = 0.2391`）、V34（`a518598`）、V35+（`ecogym.loaders/6`，训 `expert_equal_history = 0.2304` / fit-only `expert = 0.2201`；留出 `OOD_B` 在 V34–V37 相同，**`expert_equal_history = 0.2820`** vs fit-only **`expert = 0.2179`**，二者绝不混称）严格区分；**`@1` 与 `@2` 及各切分版本分数绝不跨协议混比**（同协议 `@2` CPU 外部基线实测见 [`results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)）；④ 下表按套件、切分与探针/门控可行性严格分块。

### 1. 最新实测效果总览对比表（自进化模型 vs Seed vs 手工专家 vs 纯历史 vs 外部 SOTA）

| 套件与评测口径 | 模型 / 范式 | 技能 `skill` | 较专家 / 基线增益 | 反事实探针 | 裁剪前违约 | 核心看点 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **【最新 12-27 V32 23h + V28 实跑】**<br>**温室控制 v2**<br>`greenhouse.control.climate@1`<br>*（8 训 · `model_selection`）* | **Mode B（L4 GPU · V32 G3 `4f599616`）** | **`0.3747`** *(tpl `0.3735`)* | **`+0.1426`** 胜专家 (8/8) | **`91.3%`** *(主动 `89.1%`)* | **`0.00%`** | 较 Seed `0.1603` **`+0.2144`**（G3 `+0.0952`, 8/8）；**动作掩码封装 `chronos3_cov`（16/16 CUDA），力压 29/30 外部基线**（留出待补测） |
| | **Mode A（CPU · V28 G2 `fb526f06`）** | **`0.2495`** *(tpl `0.2332`)* | **`+0.0174`** 胜专家 (6/8) | **`100.0%`** *(主动 `100%`)* | **`0.00%`** | 纯 CPU 纪录；较 Seed `0.1469` `+0.1026`（8/8），追平 `TabM` 并全胜静态树（V34 在跑 G5 在任 `0.2136` / `98.8%`） |
| | **Mode B 纯自训（L4 GPU · V28 G2 `fe5a17db`）** | `0.2297` *(tpl `0.2268`)* | `-0.0024` vs 专家 (4/8) | **`100.0%`** *(主动 `100%`)* | **`0.00%`** | 无预训练对照；温室首次采纳自训 CUDA `timexer_revin`（15/16 实调） |
| | 手工控制专家 `expert_equal_history` | `0.2321` | `0.0000` | `100.0%` | `0.00%` | Seed `0.1469–0.1624`；纯历史 `past_only_expert` `0.1455`（`~39%`） |
| **【最新 12-27 V34/V32 含留出验收】**<br>**微宇宙 `@2` 物理孔隔离**<br>`microcosm.control.world_model@2`<br>*（4 训 / 2 净 OOD 留出 · 按切分分列）* | **Mode A（CPU · V34 10代 `8142e490`）** | 训 **`0.3275`**<br>留出 **`0.3355`** | 留出 **`+0.1045`** vs Seed<br>**`+0.0535`** vs 等历史专家 `0.2820`<br>*(fit-only 专家 `0.2179`: `+0.1176`)* | 训 **`98.4%`**<br>留出 **`96.4%`** *(主动 `95.0%`)* | **`0.00%`** | **独立 OOD 留出全线首通**（CI `[+0.072,+0.130]`，`B1 0.3820`/`B2 0.2891`，**15/15 格全正**）；全面领先同协议 `@2` 全部 Gate-Feasible 外部 CPU 基线 |
| | **Mode B（L4 GPU · V32 9代 `d0ffdc61`）** | 训 `0.2929` *(tpl `0.2952`)*<br>留出 `0.3152` | 训 `+0.0538` 胜 V32 专家<br>**留出 `-0.0054` 未过** | 训 `96.1%`<br>留出 `96.9%` *(主动 `95.5%`)* | **`0.00%`** | 训 4/4 胜（TabM+RealMLP+VARX 三 CUDA 制品）；留出 CI `[-0.036,+0.048]` 暴露冻结前缀漂移，促成 V35/V36 在线仿射重校准 |
| | **同协议 `@2` 外部 CPU 基线（V35 `loaders/6` · 17 项实测）** | **Gate-Feasible 榜首**: `Pooled_Ridge` 训 `0.2814` / 留 `0.2871`（`Huber_a10` 留 `0.2952`）<br>*Gate-Infeasible*: `Pooled_ET_Residual` `0.3074 / 0.2946` · `ExtraTrees_Online` *(TTA)* `0.3084 / 0.3259` | 留出 vs 等历史专家 `0.2820`：<br>`Pooled_Ridge +0.0051` / `Huber +0.0132` | `Pooled_Ridge` **`94%`** *(主动 `92%`)*<br>树/在线仅 `50%–58%` *(主动 **`29%–40%`**)* | **`0.00%`** | **实证 `@1 → @2` 分数回落**：`Pooled_ET_Residual` 由旧 `@1` `0.4530` 回落至 `@2` `0.3031`（且主动控制探针 `29%` 门控不可行）；见 [`results_v2_control_disjoint/`](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md) |
| | **历史 V21–V23（4 路 10/10 代 · 仅训）** | Mode A **`0.2948`**<br>Mode B **`0.2803`** *(双 CUDA `0.2738`)* | `+0.0557` / `+0.0412`<br>胜 V21–V32 专家 `0.2391` | `94.1%–99.2%`<br>`95.3%–100.0%` | **`0.00%`** | 4/4 全胜专家（纯历史 `0.1229` / `70.1%`）；V21–V32 切分与 V34/V35 训分不可直接混比 |
| **【V28 10.5h 实跑】**<br>**NEON 淡水湖泊 v2**<br>`aquatics.neon.daily@1`<br>*（8 站稀疏传感器 · `model_selection`）* | **Mode B（L4 GPU · G1 `e3451dbe`）** | **`+0.0954`** *(tpl `+0.0596`)* | **`+0.1624`** 胜 V28 专家 (7/8) | **`89.6%`** *(3/3 物理)* | **`0.00%`** | HL `+0.0431` 胜 Seed `+0.0524` (6/8)；7/8 胜朴素；G2 tpl `+0.0807`/`91.7%`；G3 S1 `+0.0995`/`100%`；动态装 `neuralforecast`/`pygam` |
| | **Mode A（CPU · 在跑 G2 S2）** | 在任 `+0.0651` *(G1 决赛 `+0.0589`)* | `+0.1320` *(决赛 `+0.1258`)* vs V28 专家 | `79.2%` *(G1)* | **`0.00%`** | Seed `+0.0407`；在跑 G2 S1 4 站领先 **`+0.0826`**（4/4 胜，`75.0%` 探针） |
| | 朴素基线 / V28 运行时手工专家 | `0.0000` / `-0.0669` | `0.0000`（V28 专家口径） | `0%` / `100%*` | `0.00%` | 纯历史 `past_only_expert` `-0.1885`（V28 运行时基线，先于 V30 `87917e1` 校准） |
| **跨领域 `@1` 双域联合**<br>`ecology.control.cross_domain@1`<br>*（8 训：4 温室 + 4 微宇宙）* | **Mode A（V16-Final / Dec 24 10代）** | **`0.3420`** / **`0.3130`** | **`+0.0542`** / `+0.0252` | **`92.5%`** / `92.4%` | 达标 / **`0.00%`** | V16-Final 8/8 胜（G7a `0.3442`/`95.0%`）；V26/V27 完整 10/10 代收官 |
| | **Mode B（V21 / V26 L4 GPU）** | **`0.3065`** / **`0.2920`** | **`+0.0187`** / `+0.0042` | **`93.0%`** / **`98.0%`** | **`0.00%`** | V21 8/8 胜双域专家；无门控消融 V15 仅 `0.2925 / 65.2%` |
| | 双域手工专家 / 纯历史对照 | `0.2878` / `0.1833` | `0.0000` / `-0.1045` | `100.0%` / `55.0%` | `0.00%` | GH `0.2273` / MC `0.3484` |
| **外部 v2 基线“精度–因果”断层**<br>*（Dec 16 `@1` 118 项 · `legacy_leaked_ood`）* | 温室 `Chronos3_Small_FutureCov` / `TabM` | `0.4239` / `0.2549` *(训 `0.2498`)* | `+0.1880` / `+0.0190` | **`47%`** / **`65%`** | `0.00%` | 外部最高探针仅 `Online Ridge 67%`；静态树 `0.216–0.234`（`45–57%`）；温室 `@1` 切分与 HEAD 一致 |
| | 微宇宙 `@1` `TabPFNv2` / `NSM_UDE` *(旧泄漏切分)* | `0.4725` / `0.3452` | `+0.1281` / `+0.0009` | **`58%`** / **`98%`** | `0.00%` | `@1 legacy_leaked_ood`（100% OOD `calibration_uq` 泄漏 + 320 孔重叠），绝不可与 `@2` 自进化混比；同协议 `@2` CPU 实测见上行及 Table 2A-bis |

### 2. 四轨 236 项外部 SOTA 基线全景对照（7 大方法家族 · 38 篇文献）

我们在完全相同的零泄漏 `model_selection` 宿主裁判协议下，在 NVIDIA L4 / Tesla T4 GPU 与多核 CPU 上系统实测了 **`236` 项有效外部基线**（`118` 项 v2 可控世界模型 + `118` 项 v1 预测基准；覆盖温室 **30** 模型 × 微宇宙 **29** 模型、**4 大评测轨道**、**7 大方法家族**与 [**38 篇同行评审文献**](benchmarks/external_baselines/README.md)），并经 `verify_batch_independence` 实测阻断跨批次泄漏（捕获 `TimesFM25_XReg` 批内岭回归耦合后自动强制 `batch_size=1`）。

![四轨外部 SOTA 基线全景排行榜：236 项零泄漏实测覆盖 7 大方法家族（v2 温室 30 模型 × 微宇宙 29 模型；v1 温室 30 模型 × 微宇宙 29 模型）](docs/images/fig6-external-baselines-leaderboard.png)

#### Table 2A · v2 可控世界模型外部强基线全景（118 项 · `2026-12-16` 归档 · 温室 `@1` 与 HEAD 一致；**微宇宙 `@1` 为 `legacy_leaked_ood` 历史切分，严禁与 `@2` 直接混比**）

> **为什么旧微宇宙外部基线普遍 `0.44–0.49`、而 `@2` 物理孔隔离后 `0.30–0.34` 已极具含金量？** Dec 16 `results_v2_control/` 中的微宇宙基线运行在旧 `@1` 切分（`100%` OOD `calibration_uq` 处理泄漏 + 320 物理孔训练/留出共享，且历史排名未剔除反事实探针不可行模型与 `R3_online` 在线适应模型）。切回与当前自进化完全一致的 `@2` 物理孔隔离协议（`--protocol v2_disjoint`，V35 `ecogym.loaders/6`）后，同批外部 CPU 基线真实表现如下（完整表见 [`results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)）：
>
> **Table 2A-bis · 微宇宙 `@2` 物理孔隔离（`microcosm.control.world_model@2` · `v2_disjoint`）同协议 CPU 外部基线实测（17 项 `valid_ok` · 门控可行性分列）**
>
> | 门控状态与轨道 | 模型（Regime） | Train (4) / Holdout (2) / All | Δ vs `past_only_eq` | 总探针 / 主动控制探针 | 裁剪前违约 | 对比旧 `@1` 泄漏分 |
> | --- | --- | ---: | ---: | ---: | ---: | ---: |
> | **Gate-Feasible #1** (Track II) | `Pooled_Ridge` (`R2_static`) | **`0.2814 / 0.2871 / 0.2833`** | `+0.1520` | `94% (85/90)` / **`92% (58/63)`** | `0.00%` | `@1`: `0.3530` |
> | **Gate-Feasible #2** (Track II) | `MDR_SMap_EN` (`R2_static`) | `0.2640 / 0.2882 / 0.2721` | `+0.1407` | `84% (76/90)` / `78% (49/63)` | `0.00%` | `@1`: `0.4082` |
> | **Gate-Feasible #3** (Track II) | `MAR1_Gompertz_Pulse` (`R2_static`) | `0.2571 / 0.2878 / 0.2673` | `+0.1359` | `84% (76/90)` / `78% (49/63)` | `0.00%` | `@1`: `0.3386` |
> | **Gate-Feasible #5** (Track II · 留出 #1) | `Huber_a10` (`R2_static`) | `0.2426 /` **`0.2952`** `/ 0.2601` | `+0.1287` | `91% (82/90)` / `87% (55/63)` | `0.00%` | `@1`: `0.3438` |
> | **Gate-Feasible #6** (Built-in) | `expert_equal_history` (`R2_static`) | `0.2304 / 0.2820 / 0.2476` | `+0.1162` | **`100%`** / **`100%`** | `0.00%` | `@1`: `0.3443` |
> | *Infeasible* (Track II · 主动探针失败) | `Pooled_ET_Residual` (`R2_static`) | `0.3074 / 0.2946 / 0.3031` | `+0.1717` | `50% (45/90)` / **`29% (18/63)`** | `0.00%` | `@1`: `0.4530` *(-0.150)* |
> | *Infeasible* (Track III · `R3_online` TTA) | `ExtraTrees_Online` (`R3_online` *TTA*) | `0.3084 / 0.3259 / 0.3142` | `+0.1829` | `57% (51/90)` / **`38% (24/63)`** | `0.00%` | `@1`: `0.4461` *(-0.132)* |
> | *Infeasible* (Track II · 不变性虚高拦截) | `GPR_Matern_White` (`R2_static`) | `0.2468 / 0.2193 / 0.2377` | `+0.1063` | `77% (69/90)` / **`67% (42/63)`** | `0.00%` | `@1`: `0.4125` *(-0.175)* |
> | **Built-in 纯历史对照** (*Infeasible*) | `past_only_expert_equal_history` | `0.1206 / 0.1529 / 0.1314` | `+0.0000` | `70% (63/90)` / `57% (36/63)` | `0.00%` | `@1`: `0.2095` |
>
> *对比参照*：本项目 V34 Mode A（纯 CPU）在完全相同的 `@2` 独立留出切分（`B1_OOD_B + B2_OOD_B`）实测 **`0.3355`**（探针 **`96.4%`** / 主动控制 **`95.0%`** / 违约 `0.00%`，**Gate-Feasible**），全面领先全部同协议 Gate-Feasible 外部 CPU 基线（`+0.0403` 至 `+0.0885`，其中较留出榜首 `Huber_a10 0.2952` 高 `+0.0403`、较等历史专家 `expert_equal_history 0.2820` 高 `+0.0535`），并同时反超 Gate-Infeasible 静态树 `Pooled_ET_Residual`（`0.2946`）与在线适应 `ExtraTrees_Online`（`0.3259`）。此外，温室 `greenhouse.control.climate@1` 的 12 项 CPU 外部基线亦在 `HEAD` 重新实测复现（全部 10 项确定性模型与 Dec 16 归档差值 **`0.000000`**，证实 `@1 → @2` 分数回落仅发生在微宇宙；且新增主动控制与门控聚合显示 `Online_Control_Ridge 0.3226` / `Control_Ridge 0.2535` 总探针仅 `67%` 为 `Infeasible`，唯一 Gate-Feasible CPU 基线为 `expert_equal_history 0.2359`）。

| 领域与方法家族 | Top 强基线代表模型（排名 · 轨道） | Train / Holdout / All | Δ vs `past_only` | 反事实探针 | 裁剪前违约 |
| --- | --- | ---: | ---: | ---: | ---: |
| **温室 v2**（30 模型）<br>时序基础模型 TSFM | `Chronos3_Small_FutureCov` (#1, Track I)<br>`Chronos2_FutureCov` (#2, Track I)<br>`TiRex2_Multivar` (#5, Track I)<br>`TimesFM25_XReg_Future` (#6, Track I) | **`0.4154 / 0.4581 / 0.4239`**<br>`0.3678 / 0.3918 / 0.3726`<br>`0.3007 / 0.3646 / 0.3135`<br>`0.3123 / 0.2509 / 0.3000` | **`+0.2724`**<br>`+0.2211`<br>`+0.1620`<br>`+0.1485` | `47% (23/49)`<br>`41% (20/49)`<br>`51% (25/49)`<br>`53% (26/49)` | `0.00%`<br>`0.00%`<br>`0.00%`<br>`0.14%` |
| **温室 v2**<br>因果在线流式 Online | `Online_Chronos2_Future_BiasCal` (#3, Track III)<br>`Online_Control_Ridge` (#4, Track III)<br>`Online_ExtraTrees_Refit` (#7, Track III)<br>`Online_CatBoost` (#8, Track III) | `0.3678 / 0.3915 / 0.3726`<br>`0.3172 / 0.3444 / 0.3226`<br>`0.2876 / 0.2904 / 0.2882`<br>`0.2814 / 0.3046 / 0.2860` | `+0.2211`<br>`+0.1711`<br>`+0.1367`<br>`+0.1345` | `41% (20/49)`<br>**`67% (33/49)`**<br>`41% (20/49)`<br>`53% (26/49)` | `0.00%`<br>`0.05%`<br>`0.00%`<br>`0.00%` |
| **温室 v2**<br>深度表格 / 线性与 TabFM | `TabM_Control` (#9, Track II 榜首)<br>`Control_Ridge` (#10, Track II)<br>`TabICLv2_Control` (#11, Track I) | `0.2498 / 0.2750 / 0.2549`<br>`0.2505 / 0.2655 / 0.2535`<br>`0.2310 / 0.2820 / 0.2412` | `+0.1034`<br>`+0.1020`<br>`+0.0897` | `65% (32/49)`<br>**`67% (33/49)`**<br>`49% (24/49)` | `0.00%`<br>`0.09%`<br>`0.00%` |
| **温室 v2**<br>静态树 / GBDT | `ExtraTrees_Control` (#14, Track II)<br>`CatBoost_Control` (#15, Track II)<br>`XGBoost_Control` (#16, Track II)<br>`LightGBM_Control` (#18, Track II) | `0.2336 / 0.2378 / 0.2344`<br>`0.2288 / 0.2483 / 0.2327`<br>`0.2214 / 0.2461 / 0.2264`<br>`0.2160 / 0.2436 / 0.2215` | `+0.0829`<br>`+0.0812`<br>`+0.0749`<br>`+0.0700` | `55% (27/49)`<br>`57% (28/49)`<br>`47% (23/49)`<br>`45% (22/49)` | `0.01%`<br>`0.00%`<br>`0.00%`<br>`0.00%` |
| **温室 v2**<br>内置控制与纯历史参照 | `expert_equal_history` (#13, Built-in)<br>`past_only_expert_equal_history` (#25, Built-in) | `0.2321 / 0.2512 / 0.2359`<br>`0.1524 / 0.1479 / 0.1515` | `+0.0844`<br>`+0.0000` (ref) | **`100% (49/49)`**<br>`39% (19/49)` | `0.00%`<br>`0.01%` |
| **微宇宙 v2**（29 模型）<br>表格基础模型 TabFM | `TabPFNv2_Pooled` (#1, Track I)<br>`TabICLv2_Pooled` (#4, Track I) | **`0.4857 / 0.4459 / 0.4725`**<br>`0.4454 / 0.4423 / 0.4443` | **`+0.2629`**<br>`+0.2348` | `58% (52/90)`<br>`63% (57/90)` | `0.00%`<br>`0.00%` |
| **微宇宙 v2**<br>残差树与因果在线流式 | `Pooled_ET_Residual` (#2, Track II 榜首)<br>`ExtraTrees_Online` (#3, Track III 榜首)<br>`Pooled_ET_Direct` (#6, Track II)<br>`CatBoost_Online` (#13, Track III) | `0.4620 / 0.4349 / 0.4530`<br>`0.4569 / 0.4247 / 0.4461`<br>`0.4496 / 0.4107 / 0.4366`<br>`0.4129 / 0.3966 / 0.4075` | `+0.2434`<br>`+0.2366`<br>`+0.2271`<br>`+0.1980` | `34% (31/90)`<br>`42% (38/90)`<br>`47% (42/90)`<br>`64% (58/90)` | `0.00%`<br>`0.00%`<br>`0.00%`<br>`0.00%` |
| **微宇宙 v2**<br>深度表格网络 | `RealMLP_Pooled` (#5, Track II)<br>`TabM_Pooled` (#7, Track II) | `0.4533 / 0.4147 / 0.4404`<br>`0.4369 / 0.4148 / 0.4295` | `+0.2309`<br>`+0.2200` | `58% (52/90)`<br>`66% (59/90)` | `0.00%`<br>`0.00%` |
| **微宇宙 v2**<br>池化 GBDT | `CatBoost_Pooled_Huber` (#12, Track II)<br>`XGBoost_Pooled` (#15, Track II)<br>`LightGBM_Pooled` (#16, Track II) | `0.4147 / 0.3946 / 0.4080`<br>`0.4114 / 0.3776 / 0.4001`<br>`0.4037 / 0.3713 / 0.3929` | `+0.1985`<br>`+0.1906`<br>`+0.1834` | `66% (59/90)`<br>`67% (60/90)`<br>`67% (60/90)` | `0.00%`<br>`0.00%`<br>`0.00%` |
| **微宇宙 v2**<br>非线性生态与核方法 | `GPR_Matern_White` (#8, Track II)<br>`EDM_SMap` (#10, Track II)<br>`MDR_SMap_EN` (#11, Track II) | `0.4224 / 0.3929 / 0.4125`<br>`0.4219 / 0.3916 / 0.4118`<br>`0.4153 / 0.3940 / 0.4082` | `+0.2030`<br>`+0.2023`<br>`+0.1987` | `62% (56/90)`<br>`68% (61/90)`<br>`61% (55/90)` | `0.00%`<br>`0.00%`<br>`0.00%` |
| **微宇宙 v2**<br>科学机器学习与机理 SciML | `PySINDy_Discrete_Pulse` (#18, Track II)<br>`NSM_UDE_Pulse` (#19, Track II)<br>`MiRNN_Masked` (#22, Track II)<br>`MAR1_Gompertz_Pulse` (#23, Track II)<br>`gLV_Abundance_Pulse` (#24, Track II) | `0.3620 / 0.3345 / 0.3528`<br>`0.3528 / 0.3300 / 0.3452`<br>`0.3423 / 0.3336 / 0.3394`<br>`0.3417 / 0.3322 / 0.3386`<br>`0.3237 / 0.3119 / 0.3198` | `+0.1433`<br>`+0.1357`<br>`+0.1298`<br>`+0.1290`<br>`+0.1102` | `63% (57/90)`<br>**`98% (88/90)`**<br>`89% (80/90)`<br>`90% (81/90)`<br>`91% (82/90)` | `0.00%`<br>`0.00%`<br>`0.00%`<br>`0.00%`<br>`0.00%` |
| **微宇宙 v2**<br>内置控制与纯历史参照 | `expert_equal_history` (#20, Built-in)<br>`past_only_expert_equal_history` (#25, Built-in) | `0.3484 / 0.3361 / 0.3443`<br>`0.2120 / 0.2046 / 0.2095` | `+0.1348`<br>`+0.0000` (ref) | **`100% (90/90)`**<br>`30% (27/90)` | `0.00%`<br>`0.00%` |

#### Table 2B · v1 四轨外部 SOTA 强基线排行榜（118 项 · 温室 30 模型 × 微宇宙 29 模型 · Train / Holdout 分列）

| 评估轨道与方法家族 | 温室 `greenhouse.wide.climate@2`（8 训 / 2 留出） | 微宇宙 `microcosm.community@1`（8 训 / 4 留出） |
| --- | --- | --- |
| **Track IV · 本项目自进化** | GPU Mode B V14 **`0.2542`**（仅训）；CPU 长期版 **`0.2180 / 0.2160`**（封存 `validation` **`0.093 → 0.175`**，+88%）；Colab V14 `0.2109` · V4 `0.2067` | **CPU Mode A V9 `0.4923`**（**总榜 #1**，仅训，力压全部 29 项外部基线）；GPU Mode B V14 **`0.4573`**（仅训，2 代突破） |
| **Track I · 预训练基础模型（榜首）** | `Chronos3_Small_Covariates` **`0.2690 / 0.2928`**（#1）<br>`Chronos3_Small_Univar` `0.2315 / 0.2437` · `Chronos2_Covariates` `0.2311 / 0.2592` | `TabPFNv2_Pooled` **`0.4859 / 0.4758`**（外部 #1 & 留出 #1）<br>`TabICLv2_Pooled` `0.4480 / 0.4273` |
| **Track I · 其他预训练基础模型** | `ChronosBolt_Base` `0.2143 / 0.2316` · `Chronos2_Univar` `0.2104 / 0.2330`<br>`TimesFM25_Univar` `0.1995 / 0.2129` · `TimesFM25_XReg` `0.1952 / 0.2111` | `Chronos2_ShortSeq_Control` `-0.1235 / -0.1531` *(极短步长 TSFM 失效对照)* |
| **Track III · 因果在线流式（GPU / 顶配）** | GPU `Online_Chronos2_BiasCal` **`0.2306 / 0.2587`**（Track III #1） | CPU `ExtraTrees_Online` **`0.4799 / 0.4692`** · GPU `TabICLv2_Online` `0.4711 / 0.4256` |
| **Track III · 因果在线流式（纯 CPU）** | `Online_EW4d_AdaptiveAR` `0.2034 / 0.2258` · `Online_ExtraTrees_Refit` `0.2031 / 0.2266` · `Online_EWMA_Anomaly_Ridge` `0.2016 / 0.2286` | `CatBoost_Online` `0.4379 /` **`0.4757`**（全榜留出 #2，几乎追平 `TabPFNv2`） |
| **Track II · 树集成与 GBDT（`R2_static`）** | `ExtraTrees_Anomaly` `0.1769 / 0.2084` · `CatBoost` `0.1744 / 0.2059` · `XGBoost` `0.1708 / 0.2034` · `LightGBM` `0.1678 / 0.2033` | `Pooled_ET_Direct` `0.4788 / 0.4528` · `Pooled_ET_Residual` `0.4661 / 0.4643`<br>`CatBoost_Pooled_Huber` `0.4305 / 0.4664` · `XGBoost` `0.4121 / 0.4275` |
| **Track II · 深度表格网络（`R2_static`）** | `TabM_Anomaly` `0.1767 / 0.1923` | `RealMLP_Pooled` `0.4329 / 0.4227` · `TabM_Pooled` `0.4092 / 0.4189` |
| **Track II · 经典统计与非线性生态** | `EWMA_Diurnal_StaticAR` `0.1856 / 0.2177`（R2 #1）· `Anomaly-Ridge` `0.1785 / 0.2042` · `MSTL_ARIMA` `0.1715 / 0.1931` | `MDR_SMap_EN` `0.4407 / 0.4128` · `EDM_SMap` `0.4361 / 0.3974` · `SVR_RBF` `0.4168 / 0.3977` · `GPR` `0.4106 / 0.3747` |
| **Track II · 从零深度序列与 SciML** | `PatchTST_RevIN` `0.1303 / 0.1723` · `DLinear_RevIN` `0.1291 / 0.1592` · `iTransformer_RevIN` `0.1192 / 0.1357` · `TimeXer_RevIN` `0.1024 / 0.1410` | `MiRNN_Masked` `0.3917 / 0.3562` · `MAR1_Gompertz` `0.3789 / 0.3900` · `NSM_UDE` `0.3621 / 0.3873` · `PySINDy` `0.3619 / 0.3809` · `gLV` `0.3610 / 0.3745` |
| **Built-in · 内置等历史专家参照** | `expert_equal_history` `0.1464 / 0.1696`（`recipe_seed_eq` `0.1045 / 0.1134`） | `expert_equal_history` `0.4055 / 0.3937`（`recipe_seed_eq` `0.1993 / 0.2234`） |

> **完整 118+118 无删减外部基线总榜（全部 30 温室 + 29 微宇宙模型含配对 Wilcoxon `p` 与 Train/Holdout 分榜）→ [技术附录 · D4 四轨 236 项外部基线完整榜单（v2 118 项 + v1 118 项）](docs/technical-appendix.md#d4-四轨-236-项外部基线完整榜单v2-118-项--v1-118-项)**

<details>
<summary>速览关键运行 ID 与历史校准锚点（含 v1 门控校准与跨领域配置）</summary>

- **2026-12-26/27 最新 4 路 V32/V34 22.5h 长跑**：`gh1_mode_b` V32（`evo:836a1f8e0f52`，G3a `4f599616` + 动作掩码 `chronos3_cov`，`0.3747` / `91.3%` 探针，留出待补测）、`gh1_mode_a` V34（`evo:a26b711374e0`，G1a `4b347d96`，在跑 G5）、`mc2_mode_a` V34（`evo:2a4ca0fa57da`，G10a `8142e490`，训 `0.3275` / 留出通过 `0.3355` Δ `+0.1045`）、`mc2_mode_b` V32（`evo:3a46b44ab521`，G8a `d0ffdc61`，训 `0.2929` / 留出未过 `0.3152` Δ `-0.0054`）。
- **V28 实时 4 路与 V26 温室对照**：`gh1_mode_a`（`evo:dc2ff283ce91`，G2 `fb526f06`）、`gh1_mode_b`（`evo:c8203f893e4d`，G2 `fe5a17db` + CUDA `timexer_revin` `ce6bf3e6`）、`lake1_mode_b`（`evo:2064fb04d669`，G1 `e3451dbe`）、`lake1_mode_a`（`evo:8fa803a97dbb`）；V26 温室 7 代 Mode B（`evo:797b0d4f9b30`）与 Mode A（`evo:e1fb55ed1b1c`）。
- **微宇宙 `@2` 与跨领域 `@1`**：V21/V23 Mode A（`evo:66985e3d65dc` / `evo:f2f8c2284af7`）、Mode B（`evo:8e104ef1a536` / `evo:018380aca2b2`）；跨领域 V16-Final（`evo:5c57fd1ed636`）、V26/V27 Mode A（`evo:397683837e37`）、V21 Mode B（`evo:c70344731012` G4a 采纳）、V26 Mode B（`evo:f36f6db6f74b`）。
- **v1 校准与门控锚点**：温室 V14 Mode B（`evo:96b307eb56ea`，`0.2542`）、V14 Mode A（`evo:94d45c01d94b`，`0.2109`）、早期 Colab V3→V4（`evo:f517a068ef03` G4a/G7a 采纳 `0.2067`）；微宇宙 V9 Mode A（`evo:34c1dafba48d`，`0.4923`）、V14 Mode B（`evo:0139a044b0f2`，`0.4573`）、V8 门控校准（`evo:0ecf11c10dd9`，`0.3581` 经 G2a 采纳升至 `0.4033`，G3a `0.4256` 因 95% 下限 `-0.00080` 被统计门控拦截）；v1 跨领域套件 `ecology.cross_domain@1` 含 `8 训练（4 温室 + 4 微宇宙）/ 6 留出`。

</details>

> **深入细节 → [技术附录 · 附录 D 全量最新实验法医账本与逐代逐任务对比](docs/technical-appendix.md#附录-d-全量最新实验法医账本与逐代逐任务对比)**（含多代进化轨迹逐代法医明细、V28 温室 8 隔间与 NEON 8 站点逐任务明细、全量外部基准对照与探针口径演进史）

---

## 可观测性与可复用资产

一次进化运行沉淀的不只是分数，更是三类长期可复用的工程与科研资产：

| 跨任务 Harness 资产 | 带标注 SFT / 偏好对轨迹 | 哈希链审计账本 |
| --- | --- | --- |
| 内容寻址纯文件目录，可逐行 `ecogym harness diff`、打包迁移（`bundle` / `import`）并在新生态任务上直接复用。 | 通过 `ecogym export --out <目录>` 导出脱敏多轮研究对话与偏好对，附宿主客观隐藏期得分，严格排除留出任务防污染。 | 追加式 SQLite WAL（`$ECOGYM_HOME/ledger.sqlite3`），SHA-256 哈希串接全链路事件，支持 `--resume` 续跑、`exposures` 封存锁与 `ecogym verify` 验真。 |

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

> **深入细节 → [技术附录 · 附录 E 完整 20 项 CLI 命令环境变量与工程边界](docs/technical-appendix.md#附录-e-完整-20-项-cli-命令环境变量与工程边界)**（含 `evolve run` 参数、全量环境变量与 Colab 笔记本清单）

---

## 文档导航与开发验证

| 文档 | 内容摘要 |
| --- | --- |
| [**完整技术附录（双闭环 / Mode B / 协议 / V28 法医账本 / CLI）**](docs/technical-appendix.md) | 一站式深度参考：算法参数、因果序列数学公式、19 套件协议、2026-12-25 最新 V28 逐站点对比与 20 项 CLI 全表 |
| [**数据集、19 套件与防泄漏协议明细**](docs/datasets-and-suites.md) | 全部 5 域 14 份数据集、19 个套件（含 4 个 `@2` 物理孔隔离套件）训/留名单、五段样本规模与门控公式 |
| [**外部 SOTA 基线总览与 38 篇文献**](benchmarks/external_baselines/README.md) | 四轨分类法、7 大方法家族、Colab 一键复现与 38 篇文献（榜单见 [`@2 v2_disjoint`](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md) / [`v2 @1 历史归档`](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md) / [`v1`](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md)） |
| [**V37 Mode A 代码能力模块与根因归因架构**](docs/v37-mode-a-modules-and-attribution.md) | `ecogym.module/1` 规范、沙箱 MCP/自包含 `harness_modules`、`HypothesisSpec` v2 四步根因归因与黑盒列名置换不变性探针 |
| [**自进化设计与系统架构文档**](docs/evolution-experience-veel.md) | VEEL 经验闭环设计；另见 [docs/evolution.md](docs/evolution.md) · [docs/architecture.md](docs/architecture.md) · [docs/new-domain.md](docs/new-domain.md) |
| [**实跑法医审计报告**](reports/v16-4runs-live-audit-2026-12-18.md) | 跨领域控制实跑审计与闭环加固（历史归档：[12-17](reports/v16-4runs-live-audit-2026-12-17.md) / [12-15](reports/v9-v14-evolution-audit-2026-12-15.md) / [12-11](reports/colab-evolution-review-and-delivery-2026-12-11.md)） |
| [**完整版本变更日志（CHANGELOG）**](CHANGELOG.md) | 全版本迭代与问题修复明细；各领域机理文档位于 `src/ecogym/domains/*/knowledge*.md` |

```bash
make test                                              # 运行全量单元测试（2,861 项；缺可选 ML/外部数据时自动跳过）
make lint                                              # ruff 代码规范检查
node --check src/ecogym/web/plugin/lib/client.js       # DSH 面板前端语法检查
uv lock --check --offline                              # 依赖锁文件一致性校验
```

版权所有 © 2026 EcologyRSI contributors，保留所有权利。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
