# EcologyRSI-DSH · ecogym

**冻结大模型权重，在零泄漏因果评测下，让研究智能体自主进化生态世界模型工作框架。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux Sandbox](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![5 Domains · 19 Suites](https://img.shields.io/badge/domains-5%20Domains%20%C2%B7%2019%20Suites-0e8a16)
![Tests: 2,242 OK](https://img.shields.io/badge/tests-2%2C242%20OK-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

面对真实的农业、水文与微生态调控，仅靠观测相关性训练的时间序列基础模型与机器学习模型虽能拿到很高的被动预测分，但一旦人为改动控制策略，往往会给出违背物理规律的相反预测。**`EcologyRSI-DSH`** 保持大语言模型（LLM）权重完全冻结，转而将智能体的研究方法沉淀为普通文件构成的**工作框架（Harness）**，在严格隔离的因果流式评测、反事实干预探针与统计门控下实现双闭环递归自我改进（RSI）。

> **举个直观例子（温室气候调控）**：输入当前室内气温、水汽压差（VPD）、CO₂ 浓度，以及未来 24 小时的暖气/通风/CO₂ 设定值与天气预报，模型预测未来 `1h / 6h / 24h` 气候走势。宿主裁判同步注入**反事实干预探针（Counterfactual Probes）**——例如人为调高暖气或扰动无关通道——要求模型既预测精准，又严格满足“调高暖气必升温、调 CO₂ 不虚构升温”及湿空气热力学守恒。

| 零泄漏可控世界模型 | 冻结权重双闭环自进化 | Mode A × Mode B 双引擎 |
| --- | --- | --- |
| 覆盖 **5 大生态领域、19 个任务套件**；时间隔离带 × 整域未见留出（LODO）× 物理单元零交集三重隔离，宿主无 LLM 流式打分。 | 不微调大模型权重，而是进化内容寻址、逐行可 `diff` 的文件型 Harness，每版采纳须通过 95% 统计置信与物理硬门控。 | 默认 **Mode A（纯 CPU）** 极速进化机理、特征与树模板；开启 **Mode B（自主 GPU）** 零预下载按需获取开源模型并安全训练因果序列网络。 |

> **导航**：[核心范式与双闭环](#核心范式与双闭环自进化) · [双模式能力](#双模式能力全景) · [生态领域与评测协议](#生态领域与防泄漏评测协议) · [最新实验与对比](#核心实验证据与最新对比) · [可观测性与资产](#可观测性与可复用资产) · [快速开始](#快速开始) · [架构与命令](#系统架构与高频命令) · [完整技术附录](docs/technical-appendix.md)

---

## 核心范式与双闭环自进化

### 什么是 Harness？（对比提示词与权重微调）

| 范式 | 修改对象 | 跨任务迁移 | 可审计性与防幻觉 | 算力门槛 |
| --- | --- | --- | --- | --- |
| **单次提示词（Prompt）** | 对话上下文文本 | 低，依赖临场发挥 | 难复现、无客观门控 | 低 |
| **微调大模型权重** | 数十亿级模型参数 | 中，易遗忘通用能力 | 黑盒，难逐行审查 | 高（多卡集群） |
| **进化 Harness（本项目）** | **智能体带进任务的普通文件包** | **高，可直接迁移至未见任务/领域** | **SHA-256 存档、逐行可 `diff`、统计硬门控** | **低（纯 CPU 或单卡 GPU）** |

一份 **Harness** 由 4 层纯文本/代码文件构成（起点见 `src/ecogym/harness/seed/`）：① **配置与工作规范**（`harness.toml`、`instructions.md`）；② **可复用研究技能**（`skills/*/SKILL.md`）；③ **因果代码模板与共享工具箱**（`template/predictor.py`、`template/ecotk/{backtest,features,models}.py`，Mode B 附 `template/model_tools.json`）；④ **宿主验真的经验库**（`memory/lessons.md`）。

![EcologyRSI-DSH 全局架构：(A) 版本化 Harness 资产包 → (B) 沙箱内循环与外循环元进化核心 → (C) 零 LLM 宿主裁判与封存审计及可复用产出](docs/images/fig1-system-architecture.png)

围绕**操作系统沙箱 / 宿主裁判隔离边界**，`ecogym` 持续运转两层闭环：

1. **内循环解题（无外网沙箱）**：研究智能体在隔离沙箱（macOS `sandbox-exec` / Linux `bwrap` / 容器 `setpriv`）中，**仅可见前两段校准数据**（`calibration_fit` + `calibration_uq`），编写因果预测代码并通过本地前滚校验（`walk_forward/1`）提交方案；API 密钥仅驻留宿主回环网关，永不进入沙箱。
2. **宿主确定性裁判（零 LLM）**：宿主在沙箱外以逐时刻因果流式协议（Mode A `causal_stream/2`、Mode B 反向 RPC `causal_stream/3`）在隐藏期（`model_selection`）运行提交代码，确定性计算技能分、反事实探针与**裁剪前物理违约率**，彻底杜绝未来泄漏与大模型自评。
3. **外循环元进化（Meta-Evolver）**：评审智能体读取零 LLM 数据图谱（Data Atlas）与可验证经验库（VEEL），经 Top-K 正交束搜索与多阶段接力赛马提出结构互补的候选 Harness。
4. **三层门控采纳 → 独立验收**：候选版本须同时通过物理违约底线、反事实探针硬门控、95% 配对置信下界严正与单任务防退化否决方可晋级；进化结束后再于从未见过的留出任务（Holdout / LODO）与封存未来期（`validation` → `final_test`）执行一次性独立验收。

<details>
<summary>速览双闭环关键守卫（Atlas / VEEL / 正交束 × 接力 · walk_forward/1 与 AIMD 网关）</summary>

- **Data Atlas & VEEL**：零 LLM 分组画像 + Thresholdout 双折残差探测；基于账本哈希给出 6 类客观裁定（`CONFIRMED_WIN` 至 `CONFIRMED_REGRESSION`），维护 `lineage_chain.md`、`trial_journal.md`、`experience_bank.md` 与 7 维机理审计。
- **正交束搜索 × 接力赛马 × 帕累托**：`--beam-width 1..4` 分配正交探索章程并实时跨分支去重（`sibling_screens`）；`--relay-stages 1..3` 蛇形均衡快筛保护符号秩检验力；3 生态位帕累托支持互补交叉与停滞淘汰，配合 `--auto-fast-track` 强模板自动快通。
- **内循环守卫与 AIMD 网关**：`walk_forward/1` 强制 100% 覆盖、成对标准误阶梯替换门槛（前 3 次免费）、3 子窗一致性、`calibration_pre` 早折底线与本地探针非退化棘轮；回环网关提供缓存 `0.1×` 计量、HTTP 429 AIMD 流控、清醒时间预算与零隐藏分依赖的事前结果归类。

</details>

> **深入细节 → [技术附录 · 附录 A 双闭环自进化完整工程与算法细节](docs/technical-appendix.md#附录-a-双闭环自进化完整工程与算法细节)**

---

## 双模式能力全景

框架提供 **Mode A（纯 CPU Harness 进化）** 与 **Mode B（零预下载自主 GPU 建模）** 两种模式，共享同一套零泄漏评测与门控体系：

| 对比维度 | Mode A · 纯 CPU Harness 进化（默认） | Mode B · 零预下载自主 GPU 建模（`--model-tools`） |
| --- | --- | --- |
| **硬件要求** | 纯 CPU（零 GPU 依赖） | NVIDIA CUDA / Apple MPS / CPU（推荐 L4 / A100） |
| **进化与构建对象** | 规范、技能、机理残差、时序特征、多步融合与 `ecotk/` | Mode A 全部能力 + 表格/因果序列神经网络训练、自定义 PyTorch 架构与按需开源模型 |
| **外部模型与安全边界** | 仅使用本地科学计算环境（`numpy/scipy/sklearn/statsmodels`） | 宿主侧 ABI 校验按需获取 + 隔离 `ModelBroker` 代理 + 严禁 Pickle 工件库 |
| **典型适用场景** | 轻量本地开发、边缘/CPU 部署、高可解释强基线构建 | 追求精度与因果双突破的 GPU 长跑、前沿神经网络与基础模型自主探索 |

![双模式能力架构：(a) Mode A 纯 CPU Harness 进化 vs (b) Mode B 零预下载三层安全自主 GPU 建模栈及统一闭环融合](docs/images/fig2-mode-a-vs-mode-b.png)

Mode B 由三层安全隔离栈支撑：

1. **零预下载动态获取（`acquire.py`）**：默认**不预装**任何外部大模型权重（`--pretrained-models` 默认关闭）。智能体可按需向宿主申请安装通过 PEP-508 与 C/CUDA ABI 精确锁版本（`torch`/`numpy`/`onnxruntime`）的 PyPI 包，或由宿主单侧下载 HuggingFace 权重（单仓 `≤6 GB`、总上限 `≤12 GB`）；沙箱推理全程断网并强制 `HF_HUB_OFFLINE=1`（密钥永不透传）。
2. **宿主隔离模型代理与无 Pickle 工件库（`broker.py` / `artifacts.py`）**：智能体侧经 Bearer 令牌回环 HTTP 调用常驻 `ModelBroker`，裁判侧经零依赖 `ecogym_models` 垫片与 `causal_stream/3` 反向 RPC 确定性推理。落盘工件严禁 `.pkl`/`.pt`/`.pth`/`.joblib`，**仅允许 `.safetensors` / `.cbm` / `.ubj` / `.lgb` / `.onnx` / `.npz`（`allow_pickle=False`）**，支持 `ecogym harness bundle` / `import` 跨机迁移。
3. **编译因果序列网络与沙箱自定义模型（`worker_main.py` / `sandbox_py`）**：内置 PyTorch 序列模型经 `compile_sequence_action_policy()` 将逐目标控制策略编译进网络——以 `softplus` 符号化权重保证单调性、用 `0.0` 精确掩码屏蔽无关通道、以正值上下文增益门控调节幅度并支持稀疏安全掩码训练。自定义 `model_def.py` 在 `sandbox_py` 隔离进程执行，自动完成注册前契约干跑与 `512` 起点分块 OOF 加速。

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
- **三重防泄漏隔离**：① **时间 5 段 + 全 4 处边界隔离带**（`calibration_fit` ‖ `calibration_uq` ‖ `model_selection` ‖ `validation` ‖ `final_test`，边界插入 `24h/3d/7d` 隔离带，封存期由 SQLite `exposures` 原子锁先 `validation` 后 `final_test`）；② **任务留出 + 原生 LODO 未见域**（如 `bioreactor` 零样本终验）；③ **`@2` 物理单元严格零交集**（`isolation.py` 强制校验 4 个微宇宙 `@2` 套件零孔复用，阻断跨运行与工件走私）。

> **深入细节 → [技术附录 · 附录 C 5 域 14 数据集 19 套件与三重防泄漏协议细则](docs/technical-appendix.md#附录-c-5-域-14-数据集-19-套件与三重防泄漏协议细则)** · 完整数据卡见 [docs/datasets-and-suites.md](docs/datasets-and-suites.md)

---

## 核心实验证据与最新对比

围绕“高精度预测 × 强因果保真”这一生态世界模型核心难题，实验结果呈现四项递进突破：

1. **【2026-12-25 最新 V28 10.5h 实跑】温室与 NEON 湖泊双线突破**：
   - **温室控制 v2（`greenhouse.control.climate@1`，仅 2 代）**：Mode A（CPU，`fb526f06`）从 Seed `0.1469` 跃升至 **`0.2495`**（累计 **`+0.1026`**，两代均 8/8 全胜），**正式反超手工控制专家 `0.2321`（`+0.0174`，6/8 胜）**，纯固定模板（`0.2332`）即超越专家，并追平最优从零神经基线 `TabM` 训练集（`0.2498`）、全胜静态树基线（`0.216–0.234`，探针仅 `45%–57%`），同时达成 **`100.0%` 反事实与主动控制探针、`0.00%` 裁剪前违约**；Mode B（L4 GPU，`fe5a17db`）达 **`0.2297`**（8/8 胜，**`100.0%` 探针、`0.00%` 违约**），**首次在温室成功采纳自主训练的池化 CUDA `timexer_revin` 序列制品**（编译 `v28_action_policy`，15/16 计分回合实调 CUDA 推理）。
   - **NEON 淡水湖泊 v2（`aquatics.neon.daily@1`，野外稀疏传感器 + 真实 NOAA GEFS）**：Mode B（L4 GPU，`e3451dbe`）首代即达 **`+0.0954`**（HL `+0.0431`，6/8 胜 Seed，`89.6%` 物理探针、`0.00%` 亨利定律违约），较 V28 运行时手工专家（`-0.0669`）暴涨 **`+0.1624`（7/8 站胜）**且 7/8 站胜朴素基线（G2 固定模板升至 `+0.0807`/`91.7%`，G3 S1 4 站领先达 **`+0.0995` / `100.0%` [3/3]**），并完成实时动态 PyPI 安装 `neuralforecast 3.4.1` 与 `pygam 0.12.0`；Mode A（CPU）在 G2 S1 4 站子集已领先至 `+0.0826`（4/4 胜）。
2. **微宇宙 `@2` 物理孔隔离 & 跨领域 `@1` 全线反超专家**：微宇宙 `@2` 4 路 10/10 代完结全胜专家 `0.2391`（Mode A `0.2948`/`0.2895`，Mode B `0.2803`/`0.2738` 含双 CUDA 序列制品与 **`100.0%` 探针**）；跨领域 `@1` 最高达 **`0.3420`**（8/8 胜专家 `0.2878`，探针 `92.5%–95.0%`），Dec 24 完结 10 代 V26/V27 亦稳定达 `0.3130` / `0.2920`（`98.0%` 探针）。
3. **118 项外部 v2 基线揭示“精度–因果”断层**：纯观测基础模型与树模型被动精度高，但在干预下普遍失真（`Chronos-3` 温室探针 `47%`、`TabPFNv2` 微宇宙探针 `58%`、`ExtraTrees` `34%–42%`）；关闭探针硬门控的自进化消融（V15）同样跌至 `65.2%`，印证硬门控的必要性。
4. **v1 四轨外部 SOTA 与封存未来期验证**：微宇宙纯 CPU 自进化以 **`0.4923`** 力压全部 29 项外部 CPU/GPU 基线登顶 #1；温室 Mode B 达 **`0.2542`** 逼近零样本榜首 `Chronos-3`；CPU 长期版在完全未见封存未来期 `validation` 实现 **`0.093 → 0.175`（+88%）** 真实泛化提升。

![核心实验证据四联图：(a) 最新 V28 温室与 NEON 湖泊实跑 · (b) 118 项 v2 外部基线精度–因果断层 · (c) 微宇宙 @2 物理孔隔离与跨领域 @1 · (d) v1 四轨 SOTA 与封存未来期验证](docs/images/fig4-results-story.png)

### 进化轨迹：逐代爬升、因果门控拦截与封存泛化

除最终汇总成绩外，下图直接从只读 SQLite 账本与审计报告逐代回放四类核心演化动态，呈现多代爬升速度、因果硬门控现场拦截与封存未来期零泄漏泛化：

![最新多代进化轨迹四联图：(a) 温室 v2 V28 2 代反超 V26 7 代 · (b) NEON 湖泊 v2 稀疏传感器技能与物理探针爬升 · (c) 跨领域 @1 10 代全轨迹与因果硬门控拦截 · (d) 温室 3 步演进链封存未来期泛化](docs/images/fig5-evolution-trajectories.png)

- **(a) 温室 v2 · V28 2 代反超 V26 7 代**：V28 Mode A 仅用 2 代（`0.147 → 0.212★ → 0.250★`）即以 `100%` 探针击穿手工专家线（`0.232`），Mode B 同步在 G2 采纳 CUDA `timexer_revin`（`0.230★`），大幅快于 V26 7 代轨迹（`0.139 → 0.217★`）。
- **(b) NEON 湖泊 v2 · 稀疏传感器探针爬升**：Mode B 沿 `G0 (+0.052, 62.5%) → G1★ (+0.095, 89.6%) → G2 模板 (+0.081, 91.7%) → G3 S1* (+0.100, 100%)` 持续抬升（`0%` 违约，虚线 `*` 标注 4 站子集），大胜朴素基线与 V28 专家。
- **(c) 跨领域 `@1` 10 代全轨迹 · 因果门控现场拦截投机捷径**：`evo:39768383` 在 G3–G5 出现 `0.322 / 0.316 / 0.308` 高分候选，但因探针仅 `70%–74%` 被硬门控全部拦截（红 `✕`）；直到 G7–G9 因果探针突破 `92%–94%` 方连续 3 轮采纳（`0.305★ → 0.307★ → 0.313★`）超越双域专家 `0.288`。
- **(d) 零泄漏泛化轨迹 · 封存未来期同步攀升**：在温室 3 步演进链中，训练集（`0.098 → 0.195`）、未见留出（`0.109 → 0.216`）与从未触碰的封存未来期 `validation`（`0.093 → 0.150★ → 0.166★ → 0.175★`，`+88%`）三线同向攀升，证实进化增益非开发期过拟合。

> **严格分口径与诚实声明**：① 四路 V28 实时数据快照截自 `2026-12-25 04:24–04:26 UTC`（已跑约 `10.5h`，尚在隐藏期 `model_selection` 运行第 2–3 代 / 共 10 代），**留出 `holdout` 与封存 `validation` 验收待完成后统一执行（当前曝光 `0` 次）**；② NEON 湖泊 `expert_equal_history = -0.0669` 为 V28 同运行时基线口径（V30 提交 `87917e1` 后续已为该领域专家补齐 `log1p_targets` 与 300 天日历守卫）；③ 下表按套件与探针口径严格分块，**绝不做跨协议混比**。

### 1. 最新实测效果总览对比表（自进化模型 vs Seed vs 手工专家 vs 纯历史 vs 外部 SOTA）

| 套件与评测口径 | 模型 / 范式 | 技能 `skill` | 较专家 / 基线增益 | 反事实探针 | 裁剪前违约 | 核心看点 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **【最新 V28 10.5h 实跑】**<br>**温室控制 v2**<br>`greenhouse.control.climate@1`<br>*（8 训 · `model_selection`）* | **Mode A（CPU · G2 `fb526f06`）** | **`0.2495`** *(tpl `0.2332`)* | **`+0.0174`** 胜专家 (6/8) | **`100.0%`** *(主动 `100%`)* | **`0.00%`** | 较 Seed `0.1469` 增 **`+0.1026`**（HL `+0.0352`, 8/8）；**追平 `TabM` 训分并全胜静态树** |
| | **Mode B（L4 GPU · G2 `fe5a17db`）** | **`0.2297`** *(tpl `0.2268`)* | `-0.0024` vs 专家 (4/8) | **`100.0%`** *(主动 `100%`)* | **`0.00%`** | HL `+0.0124` (8/8)；**温室首次采纳 CUDA `timexer_revin`（15/16 回合实调）** |
| | 手工控制专家 `expert_equal_history` | `0.2321` | `0.0000` | `100.0%` | `0.00%` | 起点 Seed `0.1469 / 0.1501`；纯历史 `past_only_expert` `0.1455`（`~39%`） |
| **【最新 V28 10.5h 实跑】**<br>**NEON 淡水湖泊 v2**<br>`aquatics.neon.daily@1`<br>*（8 站稀疏传感器 · `model_selection`）* | **Mode B（L4 GPU · G1 `e3451dbe`）** | **`+0.0954`** *(tpl `+0.0596`)* | **`+0.1624`** 胜 V28 专家 (7/8) | **`89.6%`** *(3/3 物理)* | **`0.00%`** | HL `+0.0431` 胜 Seed `+0.0524` (6/8)；7/8 胜朴素；G2 tpl `+0.0807`/`91.7%`；G3 S1 `+0.0995`/`100%`；动态装 `neuralforecast`/`pygam` |
| | **Mode A（CPU · 在跑 G2 S2）** | 在任 `+0.0651` *(G1 决赛 `+0.0589`)* | `+0.1320` *(决赛 `+0.1258`)* vs V28 专家 | `79.2%` *(G1)* | **`0.00%`** | Seed `+0.0407`；在跑 G2 S1 4 站领先 **`+0.0826`**（4/4 胜，`75.0%` 探针） |
| | 朴素基线 / V28 运行时手工专家 | `0.0000` / `-0.0669` | `0.0000`（V28 专家口径） | `0%` / `100%*` | `0.00%` | 纯历史 `past_only_expert` `-0.1885`（V28 运行时基线，先于 V30 `87917e1` 校准） |
| **微宇宙 `@2` 物理孔隔离**<br>`microcosm.control.world_model@2`<br>*（4 训 · 4 路 10/10 代完结）* | **Mode A（CPU · 峰值 / 均衡）** | **`0.2948`** / **`0.2895`** | **`+0.0557`** / `+0.0504` | `94.1%` / **`99.2%`** | **`0.00%`** | **4/4 全胜专家**；机理锚 + 三族残差 |
| | **Mode B（L4 GPU · 峰值 / 双 CUDA）** | **`0.2803`** / **`0.2738`** | **`+0.0412`** / `+0.0347` | `95.3%` / **`100.0%`** | **`0.00%`** | **4/4 全胜**；采纳 `dlinear_revin + timexer_revin` 双 CUDA 序列制品 |
| | 手工专家 / 纯历史对照 | `0.2391` / `0.1229` | `0.0000` / `-0.1162` | `100.0%` / `70.1%` | `0.00%` | 纯历史稀释项探针 `0%`；物理孔严格零交集 |
| **跨领域 `@1` 双域联合**<br>`ecology.control.cross_domain@1`<br>*（8 训：4 温室 + 4 微宇宙）* | **Mode A（V16-Final / Dec 24 10代）** | **`0.3420`** / **`0.3130`** | **`+0.0542`** / `+0.0252` | **`92.5%`** / `92.4%` | 达标 / **`0.00%`** | V16-Final 8/8 胜（G7a `0.3442`/`95.0%`）；V26/V27 完整 10/10 代收官 |
| | **Mode B（V21 / V26 L4 GPU）** | **`0.3065`** / **`0.2920`** | **`+0.0187`** / `+0.0042` | **`93.0%`** / **`98.0%`** | **`0.00%`** | V21 8/8 胜双域专家；无门控消融 V15 仅 `0.2925 / 65.2%` |
| | 双域手工专家 / 纯历史对照 | `0.2878` / `0.1833` | `0.0000` / `-0.1045` | `100.0%` / `55.0%` | `0.00%` | GH `0.2273` / MC `0.3484` |
| **外部 v2 基线“精度–因果”断层**<br>*（Dec 16 `@1` 118 项 · 旧严格探针）* | 温室 `Chronos3_Small_FutureCov` / `TabM` | `0.4239` / `0.2549` *(训 `0.2498`)* | `+0.1880` / `+0.0190` | **`47%`** / **`65%`** | `0.00%` | 外部最高探针仅 `Online Ridge 67%`；静态树 `0.216–0.234`（`45–57%`） |
| | 微宇宙 `@1` `TabPFNv2` / `NSM_UDE` | `0.4725` / `0.3452` | `+0.1281` / `+0.0009` | **`58%`** / **`98%`** | `0.00%` | 在线树 `34%–42%`；`@1` 切分，不可与 `@2` 混比 |

### 2. v1 双域自进化 vs 四轨外部 SOTA 与封存未来期验证（118 项有效零泄漏实测）

| 评估轨道 | 温室 `greenhouse.wide.climate@2`（8 训 / 2 留出） | 微宇宙 `microcosm.community@1`（8 训 / 4 留出） |
| --- | --- | --- |
| **Track IV · 本项目自进化** | GPU Mode B **`0.2542`**（仅训）；CPU 长期版 **`0.2180 / 0.2160`**（封存 `validation` **`0.093 → 0.175`**） | CPU Mode A **`0.4923`**（总榜 #1，仅训）；GPU Mode B **`0.4573`**（仅训，2 代突破） |
| **Track I · 预训练基础模型（GPU 零样本）** | `Chronos3_Small_Covariates` **`0.2690 / 0.2928`** | `TabPFNv2_Pooled` **`0.4859 / 0.4758`**（留出 #1） |
| **Track III · 严格因果在线流式** | GPU `Online_Chronos2_BiasCal` `0.2306 / 0.2587` · CPU `Online_EW4d_AdaptiveAR` `0.2034 / 0.2258` | CPU `ExtraTrees_Online` `0.4799 / 0.4692` · `CatBoost_Online` `0.4379 / 0.4757` |
| **Track II · 单任务从零静态基线** | CPU `EWMA_Diurnal_StaticAR` `0.1856 / 0.2177` | CPU `Pooled_ET_Direct` `0.4788 / 0.4528` · `CatBoost_Huber` `0.4305 / 0.4664` |
| **Built-in · 内置等历史专家** | `expert_equal_history` `0.1464 / 0.1696` | `expert_equal_history` `0.4055 / 0.3937` |

<details>
<summary>速览关键运行 ID 与历史校准锚点（含 v1 门控校准与跨领域配置）</summary>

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
| [**外部 SOTA 基线总览与 38 篇文献**](benchmarks/external_baselines/README.md) | 四轨分类法、7 大方法家族、Colab 一键复现与 38 篇文献（榜单见 [`v1`](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md) / [`v2`](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md)） |
| [**自进化设计与系统架构文档**](docs/evolution-experience-veel.md) | VEEL 经验闭环设计；另见 [docs/evolution.md](docs/evolution.md) · [docs/architecture.md](docs/architecture.md) · [docs/new-domain.md](docs/new-domain.md) |
| [**实跑法医审计报告**](reports/v16-4runs-live-audit-2026-12-18.md) | 跨领域控制实跑审计与闭环加固（历史归档：[12-17](reports/v16-4runs-live-audit-2026-12-17.md) / [12-15](reports/v9-v14-evolution-audit-2026-12-15.md) / [12-11](reports/colab-evolution-review-and-delivery-2026-12-11.md)） |
| [**完整版本变更日志（CHANGELOG）**](CHANGELOG.md) | 全版本迭代与问题修复明细；各领域机理文档位于 `src/ecogym/domains/*/knowledge*.md` |

```bash
make test                                              # 运行全量单元测试（2,242 项；缺可选 ML/外部数据时自动跳过）
make lint                                              # ruff 代码规范检查
node --check src/ecogym/web/plugin/lib/client.js       # DSH 面板前端语法检查
uv lock --check --offline                              # 依赖锁文件一致性校验
```

版权所有 © 2026 EcologyRSI contributors，保留所有权利。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
