# EcologyRSI-DSH · ecogym

**冻结大模型权重，在零泄漏因果评测下，让研究智能体自主进化生态世界模型工作框架。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux Sandbox](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![5 Domains · 19 Suites](https://img.shields.io/badge/domains-5%20Domains%20%C2%B7%2019%20Suites-0e8a16)
![Tests: 2,242 OK](https://img.shields.io/badge/tests-2%2C242%20OK-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

面对真实的农业、水文与微生态调控，仅靠观测相关性训练的时间序列基础模型与机器学习模型虽能拿到很高的被动预测分，但一旦人为改动控制策略，往往会给出违背物理规律的相反预测。**`EcologyRSI-DSH`** 保持大语言模型（LLM）权重完全冻结，转而将智能体的研究方法沉淀为普通文件构成的**工作框架（Harness）**，在严格隔离的因果流式评测、反事实干预探针与统计门控下实现双闭环递归自我改进（RSI）。

> **举个直观例子（温室气候调控）**：输入当前室内气温、水汽压差（VPD）、CO₂ 浓度，以及未来 24 小时的暖气/通风/CO₂ 设定值与天气预报，模型预测未来 `1h / 6h / 24h` 气候走势。宿主裁判会同步注入**反事实干预探针（Counterfactual Probes）**——例如人为调高暖气或扰动无关通道——要求模型既预测精准，又严格满足“调高暖气必升温、调 CO₂ 不虚构升温”及湿空气热力学守恒。

| 零泄漏可控世界模型 | 冻结权重双闭环自进化 | Mode A × Mode B 双引擎 |
| --- | --- | --- |
| 覆盖 **5 大生态领域、19 个任务套件**；时间隔离带 × 整域未见留出（LODO）× 物理单元零交集三重隔离，宿主无 LLM 流式打分。 | 不微调大模型权重，而是进化内容寻址、逐行可 `diff` 的文件型 Harness，每版采纳须通过 95% 统计置信与物理硬门控。 | 默认 **Mode A（纯 CPU）** 极速进化机理、特征与树模板；开启 **Mode B（自主 GPU）** 零预下载按需获取开源模型并安全训练因果序列网络。 |

> **导航**：[核心范式与双闭环](#核心范式与双闭环自进化) · [双模式能力](#双模式能力全景) · [生态领域与评测协议](#生态领域与防泄漏评测协议) · [核心实验证据](#核心实验证据) · [可观测性与资产](#可观测性与可复用资产) · [快速开始](#快速开始) · [架构与命令](#系统架构与高频命令) · [文档与开发](#文档导航与开发验证)

---

## 核心范式与双闭环自进化

### 什么是 Harness？（对比提示词与权重微调）

| 范式 | 修改对象 | 跨任务迁移 | 可审计性与防幻觉 | 算力门槛 |
| --- | --- | --- | --- | --- |
| **单次提示词（Prompt）** | 对话上下文文本 | 低，依赖临场发挥 | 难复现、无客观门控 | 低 |
| **微调大模型权重** | 数十亿级模型参数 | 中，易遗忘通用能力 | 黑盒，难逐行审查 | 高（多卡集群） |
| **进化 Harness（本项目）** | **智能体带进任务的普通文件包** | **高，可直接迁移至未见任务/领域** | **SHA-256 存档、逐行可 `diff`、统计硬门控** | **低（纯 CPU 或单卡 GPU）** |

一份 **Harness** 由 4 层纯文本/代码文件构成（起点见 `src/ecogym/harness/seed/`）：① **配置与工作规范**（`harness.toml`、`instructions.md`）；② **可复用研究技能**（`skills/*/SKILL.md`，含实验设计、时序特征与文献转方法）；③ **因果代码模板与工具箱**（`template/predictor.py`、`template/ecotk/{backtest,features,models}.py`，Mode B 附 `template/model_tools.json`）；④ **宿主验真的经验库**（`memory/lessons.md`）。

![EcologyRSI-DSH 全局架构：冻结权重双闭环 Harness 自进化与零泄漏隔离边界](docs/images/fig1-system-architecture.png)

围绕**操作系统沙箱 / 宿主裁判隔离边界**，`ecogym` 持续运转两层闭环：

1. **内循环解题（无外网沙箱）**：研究智能体在隔离沙箱（macOS `sandbox-exec` / Linux `bwrap` / 容器 `setpriv`）中，**仅可见前两段校准数据**（本地训练 `calibration_fit` + 本地验证 `calibration_uq`），编写因果预测代码并通过本地前滚校验（`walk_forward/1`）提交方案；API 密钥仅驻留宿主回环网关，永不进入沙箱。
2. **宿主确定性裁判（零 LLM）**：宿主在沙箱外以逐时刻因果流式协议（Mode A `causal_stream/2`、Mode B 反向 RPC `causal_stream/3`）在隐藏期（`model_selection`）运行提交代码，确定性计算预测技能分、反事实探针通过率与**裁剪前物理违约率**（裁剪到合法边界前检查是否违背物理定律），彻底杜绝未来泄漏与大模型自评。
3. **外循环元进化（Meta-Evolver）**：评审智能体读取跨任务分诊、零 LLM 数据图谱（Data Atlas）与可验证经验库（VEEL），经 Top-K 正交束搜索与多阶段接力赛马提出结构互补的候选 Harness。
4. **统计与物理门控采纳 → 独立验收**：候选版本须同时通过物理违约底线、反事实探针硬门控、95% 配对置信下界严正与单任务防退化否决，方可替换在任 Harness；进化结束后，再于从未见过的留出任务（Holdout / LODO）与封存未来期（`validation` → `final_test`）执行一次性独立验收。

<details>
<summary>展开查看双闭环核心引擎细节（外循环 Atlas / VEEL / 束搜索 × 接力 · 内循环防过拟合与 AIMD 网关）</summary>

- **零 LLM 数据图谱（`atlas.py`）**：确定性分组画像与 Thresholdout 双折残差探测（早折 `calibration_pre` 排序 + 验证折 `calibration_uq` 1-bit 符号确认），输出无幻觉数据诊断。
- **可验证经验库 VEEL（`experience.py` / `playbook.py`）**：基于账本哈希给出 6 类客观裁定（`CONFIRMED_WIN` / `CONFIRMED_MICRO_STEP` / `TRADE_OFF_SPECIALIST` / `INEFFECTIVE_NOOP` / `LOCAL_TO_HIDDEN_ILLUSION` / `CONFIRMED_REGRESSION`），自动维护谱系链 `lineage_chain.md`、试验日志 `trial_journal.md`、增量打法手册 `experience_bank.md` 与 7 维机理覆盖审计。
- **Top-K 正交束搜索 × 多阶段接力赛马（`beam.py` / `relay.py` / `pareto.py`）**：`--beam-width 1..4` 分配正交机理探索章程并实时跨分支去重（`sibling_screens`）；`--relay-stages 1..3` 按基线均衡蛇形分批快筛并保护符号秩检验力；3 生态位帕累托档案支持互补交叉与停滞淘汰。
- **冷启动引导与自动快通（`loop.py`）**：支持确定性模板冷启动（`--bootstrap-max-steps`）、强模板自动快通（`--auto-fast-track`，当 `≥85%` 回合保留模板时确定性快筛，末代自动回归完整智能体回合）及 Holm-Bonferroni FWER 控制的确定性 `pareto_improvement` 采纳。
- **内循环守卫与 AIMD 网关（`tools.py` / `gateway.py` / `outcome.py`）**：`walk_forward/1` 强制 100% 覆盖、成对标准误替换门槛（前 3 次免费 + 超次对数阶梯惩罚 Ladder）、3 子窗一致性、早折 `calibration_pre` 非退化底线、强模板收缩护栏与本地探针非退化棘轮；网关实施成本加权 Token 计量（提示缓存 `0.1×`）、清醒时长预算、FIFO AIMD 并发流控（HTTP 429 乘性降载 + 慢启动恢复）与不依赖隐藏分数的事前结果归类（`classify_episode_outcome`）。

</details>

---

## 双模式能力全景

框架提供 **Mode A（纯 CPU Harness 进化）** 与 **Mode B（零预下载自主 GPU 建模）** 两种模式，共享同一套零泄漏评测与门控体系：

| 对比维度 | Mode A · 纯 CPU Harness 进化（默认） | Mode B · 零预下载自主 GPU 建模（`--model-tools`） |
| --- | --- | --- |
| **硬件要求** | 纯 CPU（零 GPU 依赖） | NVIDIA CUDA / Apple MPS / CPU（推荐 L4 / A100） |
| **进化与构建对象** | 规范、技能、机理残差、时序特征、多步融合与 `ecotk/` | Mode A 全部能力 + 表格/因果序列神经网络训练、自定义 PyTorch 架构与按需开源模型 |
| **外部模型与安全边界** | 仅使用本地科学计算环境（`numpy/scipy/sklearn/statsmodels`） | 宿主侧 ABI 校验按需获取 + 隔离 `ModelBroker` 代理 + 严禁 Pickle 工件库 |
| **典型适用场景** | 轻量本地开发、边缘/CPU 部署、高可解释强基线构建 | 追求精度与因果双突破的 GPU 长跑、前沿神经网络与基础模型自主探索 |

![双模式能力对比：Mode A（纯 CPU）× Mode B（零预下载自主 GPU 建模与三层安全架构）](docs/images/fig2-mode-a-vs-mode-b.png)

Mode B 由三层安全隔离栈支撑：

1. **零预下载动态获取（`acquire.py`）**：默认**不预装**任何外部大模型权重（`--pretrained-models` 默认关闭）。智能体可在运行中按需向宿主申请安装通过 PEP-508 与 C/CUDA ABI 锁定校验（`torch`/`numpy`/`onnxruntime`）的 PyPI 包，或由宿主单侧下载 HuggingFace 权重（单仓上限 `6 GB`、总上限 `12 GB`）；沙箱推理全程断网并强制 `HF_HUB_OFFLINE=1`（`HF_TOKEN` 永不透传）。
2. **宿主隔离模型代理与无 Pickle 工件库（`broker.py` / `artifacts.py`）**：沙箱永不直接触碰宿主 GPU 与密钥。智能体侧经 Bearer 令牌回环 HTTP 调用常驻 `ModelBroker` 工作进程，裁判侧经零依赖 `ecogym_models` 垫片与 `causal_stream/3` 反向 RPC 确定性推理。落盘工件严禁 `.pkl`/`.pt`/`.pth`/`.joblib`，**仅允许 `.safetensors` / `.cbm` / `.ubj` / `.lgb` / `.onnx` / `.npz`（`allow_pickle=False`）**，支持 `ecogym harness bundle` / `import` 跨机迁移。
3. **编译因果序列网络与沙箱自定义模型（`worker_main.py` / `sandbox_py`）**：内置 PyTorch 序列模型通过 `compile_sequence_action_policy()` 将逐目标因果控制策略编译进网络——以 `softplus` 符号化线性权重保证单调性、用精确 `0.0` 掩码隔离无关中性通道并按列接入未来控制/环境强迫（支持稀疏安全的多变量掩码训练）。智能体亦可编写自定义 `model_def.py` 在 `sandbox_py` 独立隔离进程中运行，自动执行注册前策略干跑验真（`contract_dry_run`）与 `fit()` 期缓存批量折外推理（OOF 分块加速）。

<details>
<summary>展开查看 Mode B 完整模型目录（12 内置训练器 · 2 框架适配器 · 13 预训练规格）与因果编译机制</summary>

- **12 种内置主动训练器（`catalog.py`）**：表格家族（6）`lightgbm`、`xgboost`、`catboost`、`tabm`、`realmlp`、`builtin_ridge_mlp`；序列与科学机器学习家族（6）`patchtst_revin`、`dlinear_revin`、`itransformer_revin`、`timexer_revin`、`mirnn_masked`、`nsm_ude_pulse`（`chronos_lora` 当前标记 `supported=False`）。
- **2 种动态获取框架适配器（经 `sandbox_py` 接入）**：`neuralforecast`（`TiDE`、`NBEATSx`）与 `granite_tsfm`（`TinyTimeMixer`）。
- **13 项预训练模型规格（默认关闭，支持按需获取或 `--pretrained-models` 消融开启）**：`chronos3_cov`、`chronos3_univar`、`chronos2_cov`、`chronos2_univar`、`chronos_bolt`、`chronos_bolt_base`、`chronos_bolt_mini`、`chronos_bolt_tiny`、`timesfm25`、`tirex2`（需 CUDA `sm>=8.0`）、`tabicl_v2`、`tabpfn_v2`、`tabpfn_25`（HF 受限权重）。
- **编译因果序列约束（`_FutureConditionedSeqNet`）**：为每个 `(未来通道, 目标)` 槽位编译 `+1 / -1 / 0 / None` 策略矩阵，经 `softplus` 符号权重、`_mono_zero` 零掩码、`_fut_blind_mask` 盲视掩码与正上下文增益门控 `ctrl_ctx_gate` 实现结构级单调与中性保证（支持最多 `6` 个未来控制槽与 `8` 个未来环境槽）。

</details>

---

## 生态领域与防泄漏评测协议

所有可控生态世界模型任务共享统一形式：**`历史观测 + 未来已知控制序列 / 天气预报（known_future） → 多时距未来生态状态`**。框架核心代码严格**零领域/列名硬编码**（由 `tests/ecogym/test_layers.py` 强制校验），且针对野外稀疏传感器（如 NEON 湖泊叶绿素）原生支持**按目标与 `(target, horizon)` 计分格独立准入**（`min_history_finite`），无需因单一缺测传感器丢弃其余有效通道。

![5 大真实生态领域与三重防泄漏评测协议及三层门控](docs/images/fig3-domains-and-protocol.png)

仓库内置 **5 大真实生态领域、14 份数据集与 19 个任务套件**（13 个 v2 可控世界模型套件 + 6 个 v1 预测套件）：

| 生态领域 | 步长与预测目标 | 未来控制 / 强迫与核心机制 | 反事实探针与物理诊断 | 数据获取 |
| --- | --- | --- | --- | --- |
| **温室气候** `greenhouse` | `1h` · 气温、VPD/湿度、CO₂（`1/6/24h`） | 4 原子控制设定值 + 6h 3D 天气预报；区分常规/人工覆盖分层 | 5 项探针/任务；湿空气热力学（`psychrometrics@1`） | 手动下载 AGC 2018/2019 |
| **微藻微宇宙** `microcosm` | `1d` · Block 1 为 5 种、Block 2 为 4 种活跃微藻（`1/2/3d`） | 25× 脉冲稀释 + 温/光/氮磷；100% 未知组合外推（OOD）+ **`@2` 物理孔零交集** | 16(B1) / 14(B2) 项探针；未接种结构零（`ecology@1`） | **已内嵌（~804 KB），零下载即跑** |
| **淡水水域** `aquatics` | `1h`（USGS 10 站）/`1d`（NEON 10 站）· 水温、溶氧、径流/叶绿素 | 上游大坝下泄 + ERA5 / 真实 NOAA GEFS 预报；NEON 支持稀疏逐格准入 | 4(USGS) / 3(NEON) 项探针；亨利定律（`water_physics@1`） | 一键 `fetch.py` |
| **水文水库** `hydrology` | `1d` · 入库径流 + 库容（`1/3/7d`，ResOpsUS 10 座水库） | 人工下泄决策 + 7 天气象预报（严禁泄露未来入库），检验防洪混杂因果 | 3 项探针（含下泄对入库中性探针）；水量平衡（`water_balance@1`） | 一键 `fetch.py` |
| **生物反应器** `bioreactor` | `1h` · 溶氧、氨氮、硝态氮（`1/6/24h`，Jena WWTP） | 原子曝气供气控制（进水流量仅历史可见）；多域套件**原生 LODO 零样本留出域** | 3 项硝化计量单调探针；氮素守恒（`nitrification@1`） | 一键 `fetch.py` |

### 怎么读懂评测指标？（2 把尺子 + 1 条底线）

- **尺子 1 · 预测技能分 `skill ∈ [-1, 1]`（越高越好）**：定义为 `(RMSE_朴素基线 - RMSE_模型) / max(RMSE_模型, RMSE_朴素基线)`，缺测按 `-1` 罚分。`0.00` 等价于朴素基线，`+0.25 / +0.45` 约对应 RMSE 降低 **25% / 45%**；**人类手工机理专家 `expert_equal_history`** 是强基准线，显著稳定超过它才说明自动进化优于人工机理建模。
- **尺子 2 · 反事实干预探针通过率（v2 专属，`0%–100%`）**：在隐藏期人为改动未来控制（如调高暖气、施加 25× 稀释、加大下泄）时，模型预测方向符合自然规律且无关通道保持中性的比例。`40%–60%` 说明只靠相关性猜、一改控制就反向；**`≥90%`** 才代表真正学到可控因果结构。
- **底线 · 裁剪前物理违约率（越低越好，`0.00%` 最佳）**：在将预测值裁剪回合法边界**之前**，检验是否违背热力学、亨利定律、水量平衡或未接种结构零等物理不变量；全部 13 个 v2 套件强制要求违约率 `≤ 5%`，超标直接拒收。

### 三重防泄漏隔离与门控

- **时间 5 段 + 全边界强制隔离带**：序列依次切分为 `calibration_fit` ‖ `calibration_uq`（仅前两段对智能体可见）‖ `model_selection`（进化期间仅宿主裁判可见）‖ `validation` ‖ `final_test`，相邻 4 处边界全部强制插入隔离带（`24h` / `3d` / `7d`）；封存期由 SQLite `exposures` 原子锁管控，须先完成 `validation` 才可解锁 `final_test`。
- **任务留出与原生 LODO 跨领域留出**：进化仅在 `train` 任务上迭代，未见 `holdout` 任务与多域套件中的原生零样本未见域（如 `bioreactor`）仅用于最终一次性检验。
- **`@2` 物理单元严格零交集**：相比早期 `@1` 兼容协议，4 个微宇宙 `@2` 套件通过 `src/ecogym/task/isolation.py` 强制校验训练/留出及开发/封存物理培养孔零交集，阻断跨运行与 Mode B 工件走私。完整 14 份数据集、19 个套件名单与门控公式见 [**docs/datasets-and-suites.md**](docs/datasets-and-suites.md)。

---

## 核心实验证据

围绕“高精度预测 × 强因果保真”这一生态世界模型核心难题，实验结果呈现三条递进结论：

1. **为什么必须引入自进化（118 项 v2 外部基线实证）**：引入未来控制后，纯观测基础模型与树模型被动精度暴涨 `+0.26~+0.27`，但在反事实干预下普遍“高分假懂”（`Chronos-3` 温室探针 `47%`，`TabPFNv2` 微宇宙探针 `58%`，`ExtraTrees` 仅 `34%–42%`）；手工机理专家 `100%` 懂因果，却精度受限。
2. **v2 可控世界模型双突破（`@2` 物理孔隔离 × 跨领域 `@1`）**：开启探针与物理违约硬门控后，自主进化在微宇宙 `@2` 物理孔严格零交集套件上 **4 路 10 代全胜手工控制专家（4/4 任务）**——Mode A 纯 CPU 最高达 **`0.2948`**（探针 `94.1%–99.2%`），Mode B GPU 首次将自主训练的双 CUDA 序列制品（`dlinear_revin` + `timexer_revin`）采纳入模并实现 **`100.0%` 探针与 `0.00%` 违约**；跨领域 `@1` 同步突破超越双域专家（**`0.3420`**）与 **`92.5%–95.0%` 探针**门槛。
3. **v1 双域挑战四轨外部 SOTA 与封存未来期验证**：纯 CPU 进化在微宇宙以 **`0.4923`** 力压全部 29 项外部 CPU/GPU 基线登顶总榜 #1；Mode B 温室跃升至 **`0.2542`** 逼近零样本榜首 `Chronos-3`；纯 CPU 长期版在完全未见封存未来期 `validation` 从 `0.093 → 0.175` 实打实翻倍。

![核心实验证据：v2 自进化突破高精度与强因果断层，以及 v1 挑战外部 SOTA 与封存验证](docs/images/fig4-results-story.png)

> **严格分口径说明**：除长期封存专项外，下表均在零泄漏隐藏期 `model_selection` 测得，绝不触碰封存期。`@2`（物理孔零交集）与 `@1` 切分基准不同，且 `2026-12-16` 外部基线采用旧版全时距严格探针，故各区块分列汇报、**不做跨口径混比**。

### 1. v2 可控世界模型代表结果（按协议严格分块）

| 评测口径与套件 | 代表方法 / 模式 | 预测技能 `skill` | 较专家增益 | 反事实探针 | 裁剪前违约 | 关键看点 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **微宇宙 `@2` 物理孔隔离**<br>`microcosm.control.world_model@2`<br>*（4 训 · HEAD 口径）* | 纯历史对照 `past_only_expert` | `0.1229` | `-0.1162` | `70.1%` | `0.00%` | 缺稀释控制（稀释项全败 `0%`） |
| | 手工控制专家 `expert_equal_history` | `0.2391` | `0.0000` | **`100.0%`** | `0.00%` | 物理机理及格线（留出 `0.3142`） |
| | **自进化 Mode A（纯 CPU · 峰值 / 均衡）** | **`0.2948`** / **`0.2895`** | **`+0.0557`** / `+0.0504` | `94.1%` / **`99.2%`** | **`0.00%`** | **4/4 全胜专家**；机理锚 + 三族残差 |
| | **自进化 Mode B（自主 L4 GPU · 双路）** | **`0.2803`** / **`0.2738`** | **`+0.0412`** / `+0.0347` | `95.3%` / **`100.0%`** | **`0.00%`** | **4/4 全胜**；首纳双 CUDA 序列制品且探针全满 |
| **跨领域 `@1` 双域联合**<br>`ecology.control.cross_domain@1`<br>*（8 训：4 温室 + 4 微宇宙 · HEAD）* | 纯历史对照 `past_only_expert` | `0.1833` | `-0.1045` | `55.0%` | `0.00%` | 温室 `0.1546` / 微宇宙 `0.2120` |
| | 手工控制专家 `expert_equal_history` | `0.2878` | `0.0000` | **`100.0%`** | `0.00%` | 温室 `0.2273` / 微宇宙 `0.3484` |
| | **自进化 Mode A（纯 CPU · 采纳）** | **`0.3420`** | **`+0.0542`** | **`92.5%`** | 门控达标 | **8/8 全胜**（后续候选 `0.3442` / **`95.0%`**） |
| | **自进化 Mode B（自主 L4 GPU · 采纳）** | **`0.3065`** | **`+0.0187`** | **`93.0%`** | **`0.00%`** | **8/8 全胜**；微宇宙 `0.4221`、温室探针 **`95.0%`** |
| **外部 v2 基线“精度–因果”断层**<br>*（118 项 · `2026-12-16` `@1` 旧严格探针；全任务 / 留出）* | 温室 `Chronos3_Small_FutureCov`（基础模型 Track I） | **`0.4239`**（`0.4581`） | `+0.1880` | `47%`（23/49） | `0.00%` | 精度最高但干预方向多数失真（在线岭回归最高 `67%`） |
| | 温室 `expert_equal_history`（机理基准） | `0.2359`（`0.2512`） | `0.0000` | **`100%`**（49/49） | `0.00%` | 强因果但被动精度落后基础模型 |
| | 微宇宙 `TabPFNv2_Pooled`（基础模型 Track I） | **`0.4725`**（`0.4459`） | `+0.1281` | `58%`（52/90） | `0.00%` | 精度夺冠但因果探针仅过半（在线树 `34%–42%`） |
| | 微宇宙 `NSM_UDE_Pulse` / `expert`（机理基准） | `0.3452` / `0.3443` | `+0.0009` / `0.0000` | **`98%`** / **`100%`** | `0.00%` | 引入机理即可恢复因果（`@1` 切分，不可与 `@2` 混比） |

### 2. v1 双域自进化 vs 四轨外部 SOTA 冠军速查（118 项有效零泄漏实测）

| 评估轨道 | 温室 `greenhouse.wide.climate@2`（8 训 / 2 留出） | 微宇宙 `microcosm.community@1`（8 训 / 4 留出） |
| --- | --- | --- |
| **Track IV · 本项目自进化** | GPU Mode B **`0.2542`**（仅训）；CPU 长期版 **`0.2180 / 0.2160`**（封存 `validation` **`0.093 → 0.175`**） | CPU Mode A **`0.4923`**（总榜 #1，仅训）；GPU Mode B **`0.4573`**（仅训，2 代突破） |
| **Track I · 预训练基础模型（GPU 零样本）** | `Chronos3_Small_Covariates` **`0.2690 / 0.2928`** | `TabPFNv2_Pooled` **`0.4859 / 0.4758`**（留出 #1） |
| **Track III · 严格因果在线流式** | GPU `Online_Chronos2_BiasCal` `0.2306 / 0.2587` · CPU `Online_EW4d_AdaptiveAR` `0.2034 / 0.2258` | CPU `ExtraTrees_Online` `0.4799 / 0.4692` · `CatBoost_Online` `0.4379 / 0.4757` |
| **Track II · 单任务从零静态基线** | CPU `EWMA_Diurnal_StaticAR` `0.1856 / 0.2177` | CPU `Pooled_ET_Direct` `0.4788 / 0.4528` · `CatBoost_Pooled_Huber` `0.4305 / 0.4664` |
| **Built-in · 内置等历史专家** | `expert_equal_history` `0.1464 / 0.1696` | `expert_equal_history` `0.4055 / 0.3937` |

> **当前边界与持续演进**：
> - **v2 独立验收待执行**：现有 v2 自进化成绩均来自 `model_selection` 隐藏期，尚未运行 `ecogym evolve verify --holdout` / `--sealed validation` 检验未见任务与封存未来期泛化。
> - **跨领域温室精度与预训练融合待补强**：跨领域单模板下温室被动精度（`~0.19`）暂落后于温室专家（`0.2273`）与零样本 `Chronos-3`（`0.4192`）；Mode B 已支持自主拉取 `TimesFM-2.5`/`Granite-TTM`/`TiRex-2` 权重并在近期加固了编译因果序列约束与批量 OOF 融合，将在全 5 域长跑中进一步验证。
> - **外部基线待扩至新口径与新领域**：118 项外部 v2 基线为 `2026-12-16` `@1` 旧探针归档，尚未覆盖 `@2` 物理孔隔离套件、现行 `probes.py` 及淡水水域 / 水文水库 / 生物反应器 3 个新领域（基准脚本审计修复已合入主干供重跑）。

<details>
<summary>展开查看实验法医附录：精确运行 ID、逐代轨迹、探针口径演进与完整报告链接</summary>

- **v2 微宇宙 `@2`（4 路 10/10 代完结）**：V21 Mode A（`evo:66985e3d65dc`，`0.1797 → 0.2948`，G6b 采纳 `0.2940`，4 次采纳，探针 `94.1%`）；V23 Mode A（`evo:f2f8c2284af7`，`0.2240 → 0.2895`，G9b 采纳 `0.2887`，4 次采纳，探针 `99.2%`）；V21 Mode B（`evo:8e104ef1a536`，`0.2277 → 0.2803`，G7a 采纳，探针 `95.3%`）；V23 Mode B（`evo:018380aca2b2`，`0.1868 → 0.2738`，G9a 采纳 `0.2735`，融合 `dlinear_revin` + `timexer_revin` 双 CUDA 序列制品与 OOF 门控，探针 `100.0%`，净胜同轮无制品兄弟候选 G9b `0.2680` 达 `+0.0055`）。
- **v2 跨领域 `@1` 轨迹与审计**：V16-Final Mode A（`evo:5c57fd1ed636`，停于第 9 代，`0.2809 → 0.3420`，G3a 采纳 `+0.0695`（相对当轮复评在任 `0.2726`，8/8 胜），探针 `92.5%`，G7a 候选 `0.3442`/`95.0%`，见 [v16-4runs-live-audit-2026-12-18.md](reports/v16-4runs-live-audit-2026-12-18.md)）；V21 Mode B（`evo:c70344731012`，停于第 6 代，`0.2619 → 0.3065`，G4a 有效采纳 `+0.0416`，GH `0.1908`/`95.0%`、MC `0.4221`/`91.1%`；G5a `0.3002` 系在任超时欠复本假阳性，已由 Manski 最坏洁净任务复核回放拦截）；历史对照 V15 无硬门控（`evo:3ea29ec3b82d`，`0.2361 → 0.2925`，探针仅 `65.2%`）；V23 Mode A 运行中（`evo:35569f83f15f`）G4a 达 `0.2914`/`90.4%`（CI 跨 0 未采纳）。
- **v1 自进化代表运行与校准对照**：温室 V14 Mode B（`evo:96b307eb56ea`，`0.1372 → 0.2542`，采纳 `e580097c8d21` 融合 `chronos3_cov`，第 7 代全 8 任务恢复实测 `0.2542`）、V14 Mode A（`evo:94d45c01d94b`，`0.1419 → 0.2109`，超早期 Colab V3→V4 `evo:f517a068ef03` G4a/G7a 采纳 `0.2067`）、Local 4-Run 封存 `validation`（10 隔间 `0.093 → 0.175`）；微宇宙 V9 Mode A（`evo:34c1dafba48d`，`0.3878 → 0.4923`，纯模板 `0.4938`，G8 候选 `0.4947`）、V14 Mode B（`evo:0139a044b0f2`，`0.3321 → 0.4573`，G2 引入 `tabpfn_v2`）、V8 门控校准（`evo:0ecf11c10dd9`，`0.3581` 经 G2a 采纳升至 `0.4033`，G3a `0.4256` 因 95% 下限 `-0.00080` 被统计门控拦截）；v1 跨领域套件 `ecology.cross_domain@1` 含 `8 训练（4 温室 + 4 微宇宙）/ 6 留出`。
- **探针口径演进与完整报告**：`2026-12-16` 外部基线（`7a967e6`）为全时距严格探针（温室 `Online_Control_Ridge` `0.3226 / 67%`、`TiRex2_Multivar` `0.3135 / 51%`、`TabM_Control` `0.2549 / 65%`；微宇宙 `Pooled_ET_Residual` `0.4530 / 34%`、`ExtraTrees_Online` `0.4461 / 42%`、`Pooled_Ridge` `0.3530 / 70%`）；主干随后放宽跨时距聚合并对微宇宙恒定处理实行历史同步扰动——现行 `HEAD` 下温室断层依然稳固（`Chronos3 ≤53%`、`TabM ≤71%`），微宇宙 `@1` 探针整体上移（`past_only` `30% → 70.0%`，稀释项仍 `0%`），温室 `ventilation_to_temp` 设 `min_abs_delta = 0.0` 使 `past_only` 录得 `38%–40%`。详单见 [v1 BENCHMARK_SUMMARY.md](benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md)、[v2 BENCHMARK_SUMMARY.md](benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md)、[v9-v14 审计](reports/v9-v14-evolution-audit-2026-12-15.md) 与 [Colab 交付复盘](reports/colab-evolution-review-and-delivery-2026-12-11.md)。

</details>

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

<details>
<summary>展开查看常用环境变量、关键 CLI 参数与工程边界</summary>

- **环境变量**：`ECOGYM_HOME`（默认 `~/.ecogym`）、`ECOGYM_DATA_ROOT`（默认 `~/.ecogym/data`）、`DEEPSEEK_API_KEY`、`ECOGYM_UPSTREAM_MAX_INFLIGHT`（默认 `16`）、`ECOGYM_MAX_JUDGES`（默认 CPU 核数）、`ECOGYM_THREADS`（默认 `1`）、`ECOGYM_SCRATCH`（默认 macOS `/private/tmp/ecogym` / Linux `/tmp/ecogym`）。
- **`evolve run` 常用参数**：`--harness seed|latest|<digest>`、`--generations`、`--candidates`、`--beam-width 1..4`、`--relay-stages 1..3`（每阶段至少需 `35` 分钟评审预算）、`--repeats`、`--gen0-auto-repeats`、`--bootstrap-max-steps`、`--minutes`、`--evolver-minutes`、`--concurrency`、`--episode-reasoning-effort off|low|high|max`、`--auto-fast-track`、`--reuse-incumbent`、`--method-research autonomous|internal|supplied`；Mode B 开关 `--model-tools`、`--model-acquire`（默认开）、`--model-training`（默认开）、`--pretrained-models`（默认关）、`--model-device auto|cuda|mps|cpu`。
- **工程边界**：① 定位为单机/单用户研究工作台（远程访问经 Bearer token 代理完成）；② 强模板平台期微小增益（`+0.005~+0.015`）推荐 8+ 任务符号秩套件保证检验力；③ 纯快通采纳版本封存验收按独立曝光键 `template_direct` 计分，如需验收完整智能体轨迹须经至少一代智能体回合（末代默认回归智能体）。

</details>

---

## 文档导航与开发验证

| 文档 | 内容摘要 |
| --- | --- |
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
