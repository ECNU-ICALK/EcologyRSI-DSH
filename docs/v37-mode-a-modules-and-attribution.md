# EcologyRSI-DSH V37 架构设计方案：Mode A 代码能力模块与强制根因归因进化

> 版本：V37（基于 V36 `e0b16d1` 演进）
> 定位：在不破坏 Mode A/Mode B 边界、不回退到 V17–V30 官僚门控的前提下，为 Mode A 引入可复用、契约可验证的**代码规则与功能能力模块（`modules/`）**，并在双环进化全链路中落实**根因归因 → 可泛化能力抽取 → 反“打补丁”验证**闭环。

---

## 1. 背景、项目定位与历史教训

### 1.1 项目核心定位

EcologyRSI-DSH 的核心科学目标是：**冻结基础大模型权重，通过双环递归自进化（RSI）持续演进纯文件化、内容寻址、可逐行 Diff 的研究智能体 Harness**，使同一套 Harness 在**5 大生态领域、14 套真实数据集、19 个评估套件**的**未见留出任务**与**封存未来时期**上持续获得更高、且满足物理反事实保真度的预测能力（详见 `README.md`、`docs/technical-appendix.md`）。

核心架构铁律（由 `tests/ecogym/test_layers.py`、`tests/ecogym/test_generalization_invariants.py` 与 `scripts/build_colab_release.py:validate_core_purity` 强制守护）：
1. **严格 12 层单向 DAG 与领域零泄漏**：核心框架（`protocol` / `evaluation` / `episodes` / `evolution` / `harness`）严禁出现任何特定领域、站点、列名或外部专有库硬编码。
2. **零泄漏时间 5 切分与物理隔离**：严格隔离 `calibration_fit_prefix` / `calibration_pre` / `calibration_uq` / `model_selection` / `validation` / `final_test`，并强制 `@2` 物理单元（孔/站点）隔离。
3. **动态协同演进，而非静态预烘焙外挂**：任何新技能、规则模块或领域模型都必须在进化过程中由模型依据实证证据自主决策创建、迭代优化、成对消融并决定保留或退役。

### 1.2 从历史对话与 V1–V36 审计提炼的四条核心教训

回顾 V8–V36 线上轨迹审计报告（`reports/v8-trajectory-audit-2026-12-10/`、`reports/v9-v14-evolution-audit-2026-12-15.md`、`reports/v16-live-audit/`、`CHANGELOG.md`）与历次架构复盘，反复暴露出四类本质问题：

1. **症状修补（“打补丁”）陷阱**：
   - 在历次演化中，进化器极易滑向表层漏洞修补：例如针对单个数据集写出 `y <= 0 => clamp 0`（在微宇宙灭绝场景有效，却直接破坏河流零流量与生物反应器零浓度场景）、按固定目标列/时距硬编码 `if/elif` 分支或阈值魔数、在 `predictor.py` 中不断堆砌一次性 `try/except` 静默回退与过裁剪补丁（如 V26 为过探针棘轮全量清零外生输入导致留出塌陷）。
   - 反观历史上的每一次实质跃迁，全部源于**从根因抽离出的通用、无量纲、角色驱动的结构能力**：尺度无关技能融合与保号残差校准（`ecotk/models.py`）、动作掩码反事实解耦、非负斜率因果在线重校准（`adapt_artifact_on_history`）。
2. **Mode A 载体断层（“文稿 vs 巨石脚本”二元割裂）**：
   - V36 之前，Mode A 的可演进目录只有 `instructions.md`、`memory/lessons.md`、`skills/*/SKILL.md`、`hooks/{audit_submission.py,rescue.md}` 与 `template/{predictor.py,ecotk/*.py}`。
   - **缺失层**：`skills/` 与 `memory/lessons.md` 只是自然语言文本，无法直接执行确定性数值/结构规则；`template/predictor.py` 承担了建模、清洗、漂移门控、物理约束、校准的全部职责，极易膨胀成难以维护的补丁巨石；而内循环智能体也缺乏除宿主固定工具之外、可由进化器按需编写并封装的**沙箱化可调用代码工具与审计规则**。
3. **“纯模板单调演进”导致协同进化退化**：
   - 在 V28 等实证中，因为修改 `template/` 可走快速通道且缺乏独立的能力模块抽象，出现过 0/27 候选演进非模板能力的现象；另一方面，附带 ≤40 行 `memory/lessons.md` 的便利又容易诱发碎片化文稿补丁。
4. **反 Goodhart 官僚门控的元教训（V31 & V35）**：
   - V17–V30 曾堆砌 70+ 条启发式预筛硬门控，结果误杀了 **9/9 历史冠军** 与 **76.9%** 的冠军谱系候选。
   - 因此，V37 的反“打补丁”机制必须坚持**客观硬不变量 + 非阻塞软引导**的双轨分层原则：只有真正构成作弊/破契约/泄漏的缺陷才硬拦截，启发式代码异味与归因完整度全部作为透明的非阻塞预警与跨代 VEEL 账本证据，绝不重蹈 V17–V30 官僚主义覆辙。

---

## 2. Mode A 与 Mode B 边界再定义

V37 明确将“**通过代码编写规则与功能，并封装为 Harness 可调用模块**”定义为 **Mode A 的一等组成部分**：

| 维度 | Mode A（纯 CPU Harness 进化，默认） | Mode B（自主建模扩展，`model_tools_enabled=True`） |
|---|---|---|
| **定位** | 轻量化、零外部权重、确定性、纯文本可 Diff 的研究与建模 Harness 自进化 | 完整继承 Mode A 全部能力，额外开启 GPU/预训练/独立训练小领域模型 |
| **可演进载体** | `instructions.md`、`memory/lessons.md`、`skills/`、`hooks/`、**`modules/`（V37 新增）**、`template/{predictor.py, ecotk/}`、`harness.toml` | Mode A 全部载体 + `template/model_tools.json` + `train_standalone_model` / `ecogym_models` 制品与按需获取资源 |
| **执行沙箱** | `causal_stream/2` 离线纯 CPU 沙箱（仅 stdlib + numpy/pandas/scipy/sklearn/statsmodels/lightgbm/xgboost） | `causal_stream/3` 反向 RPC `ModelBroker` + 独立 GPU/CPU `model-python` 环境 |
| **代码能力模块归属** | **原生属于 Mode A**：纯 CPU、零网络、零 pickle、确定性文本源码，严格满足 ≤ 4 MB、内容寻址与可逐行 Diff 契约 | **100% 自动继承 Mode A `modules/`**：可与 Mode B 神经网络/TSFM 制品自由组合（例如用 Mode A 规则模块做漂移门控、动作掩码与保号融合） |

**为什么“代码规则与功能模块”天然属于 Mode A？**
- 它们不依赖 GPU、不下载外部模型权重、不引入非确定性黑盒二进制文件；
- 它们将反复出现的通用规律（如分段边界隔离、单调累计列检测与差分、缺失缺口处理、无量纲尺度校准、反事实控制符号约束、多窗口过拟合审计）从易遗忘的自然语言指令和易腐化的巨石 `predictor.py` 中抽离为**可测试、可组合、可调用的独立代码原语**；
- 它们同时服务两条消费通道：既可被 `predictor.py` 直接 `import` 组合调用，也可被内循环研究智能体通过沙箱化 MCP 工具按需调用，还可作为提交前确定性审计规则运行。

---

## 3. Mode A 能力模块（`modules/`）完整架构

### 3.1 目录布局与 `ecogym.module/1` 清单规范

Harness 新增可选顶层目录 `modules/`（当不存在时 100% 保持历史兼容性，零摘要变更、零提示词膨胀、零额外 MCP 工具）：

```text
<harness_root>/
  harness.toml
  instructions.md
  memory/lessons.md
  skills/<skill_name>/SKILL.md
  hooks/{audit_submission.py, rescue.md}
  modules/                          # V37 新增：Mode A 可复用代码规则与功能模块
    <module_id>/
      module.toml                   # 声明式清单（schema = "ecogym.module/1"）
      impl.py                       # 纯 CPU Mode A 实现代码（导出 entrypoint）
      contract_test.py              # 确定性、领域无关自测脚本（纯合成数据）
  template/
    predictor.py
    ecotk/{__init__,backtest,features,models}.py
```

`module.toml` 严格经由 `kernel.config.Fields` 解析，核心字段如下：

```toml
schema = "ecogym.module/1"
id = "segment_drift_guard"          # ^[a-z][a-z0-9_]{1,47}$，与目录名一致
version = 1                         # int >= 1，随跨代迭代递增
kind = "rule_engine"                # 6 类枚举见下
scope = "shared"                    # 4 类枚举见下
summary = "基于可观测分段边界与滚动漂移统计量的通用防跨段污染与差分规则"
entrypoint = "impl:run"             # "<file_stem>:<callable>"
timeout_ms = 2000                   # int，范围 100..10000
requires = ["numpy"]                # MODE_A_ALLOWED_PACKAGES 子集

[contract]
inputs = "history_matrix, segment_id?, spec_roles"
outputs = "clean_mask, diff_flags, diagnostics"
deterministic = true
causal = true
domain_agnostic = true

[attribution]
root_cause_class = "nonstationarity_drift"   # 9 类标准根因枚举
mechanism = "跨分段边界滞后泄漏与单调累计趋势导致非平稳外推偏移"
generalization_scope = "任意含 segment_id 或单调累计外生列的时序/面板任务"
why_not_patch = "仅依赖统计单调性与分段边界元数据，不引用任何具体列名、尺度或任务指纹"
evidence_refs = ["data_atlas.md", "triage.md"]
```

- **6 类能力类型（`MODULE_KINDS`）**：
  1. `rule_engine`：结构化状态判定、工况路由、漂移/缺失门控与策略决策规则；
  2. `transform`：无量纲特征构造、因果差分、周期/相位编码与分段安全滞后变换；
  3. `calibrator`：残差校准、技能权重选择、保号融合与自适应收缩原语；
  4. `constraint`：物理边界保护、单调响应约束与中性列不变性执行器；
  5. `diagnostic`：数据体检、局部塌陷/过拟合诊断与残差分解工具；
  6. `audit_rule`：提交前确定性质量审计与反退化规则。
- **4 类挂载作用域（`MODULE_SCOPES`）**：
  - `predictor`：自动物化为 `harness_modules` 包供 `predictor.py` 导入调用；
  - `agent_tool`：通过沙箱化 MCP 工具（`list_modules` / `run_module`）暴露给内循环研究智能体实时调用；
  - `shared`：同时支持 `predictor` 导入与内循环 `agent_tool` 调用；
  - `audit_rule`：在 `EpisodeTools._audit_submission()` 阶段与 `hooks/audit_submission.py` 协同自动执行。

### 3.2 运行时挂载、自包含评判与沙箱分发

1. **只读源 + 自包含快照物化（`src/ecogym/harness/modules.py`、`harness/__init__.py`、`episodes/tools.py`、`episodes/judge.py`）**：
   - `Harness.install()` 将 `modules/` 复制到只读 `episode_root/harness/modules/`，并调用 `materialize_modules_package()` 将 `scope in ("predictor", "shared")` 的模块物化为 `work/submission/harness_modules/`（导出 `list_modules()`、`get_module(id)`、`invoke(id, **kwargs)`、`manifest.json` 及各子模块，自动排除 `contract_test.py`）。
   - **防篡改与洁净重写不丢失**：`episodes/tools.py:snapshot(..., harness_modules_dir=...)` 每次提交/本地检验快照时，从只读 `episode_root/harness/modules/` 同步洁净的 `harness_modules/` 到快照目录，确保：(a) 内循环即使触发洁净重写 `predictor.py` 也不会丢失已挂载模块；(b) 智能体无法暗中篡改 Harness 拥有的只读模块；(c) 每个归档提交在 `judge_program` / `judge_steady` / `verify.py` 封存评测中 100% 自包含运行，无需修改 `sandbox.program_profile()`。
   - **Template-Direct 同步**：`episodes/judge.py:_fresh_copy()` 在直评 `harness_root/template` 时自动检测同级 `modules/` 并物化 `harness_modules/`，确保 `screen_templates`、快速通道与 `verify_sealed` 完全一致。
2. **沙箱化 MCP 工具分发与遥测闭环（`episodes/module_runner.py`、`episodes/tools.py`、`episodes/runner.py`）**：
   - 仅当 Harness 存在 `modules/` 时，`EpisodeTools.catalog()` 动态注册两个通用宿主代理 MCP 工具：`list_modules` 与 `run_module(module_id, args)`（通过 `confine_program()` 在无网、`runtime.python -P -s -B`、`PYTHONHASHSEED=0`、超时强杀进程组的沙箱内以有界 JSON 通信执行）。
   - `EpisodeTools._audit_submission()` 自动叠加执行所有 `scope == "audit_rule"` 模块。
   - 回合结束时，`episodes/runner.py` 记录 `module_telemetry`（工具调用次数 `calls`、报错次数 `errors`、预测程序静态使用 `predictor_modules_used`），由 `evidence.py:render_modules_evidence()` 汇总写入 **`evidence/modules.md`**，形成“创建 → 实测使用率 → 迭代强化或退役零调用死模块”的闭环。

### 3.3 Mode A 五类载体明确分工矩阵

| 载体 | 适用根因场景 | 不适用场景（反模式） |
|---|---|---|
| `instructions.md` / `memory/lessons.md` | 高层实验纪律、时间预算策略、标注适用可观测工况的经验教训 | 堆砌确定性数值计算规则、硬编码固定提交阈值、单任务特判教训 |
| `skills/<name>/SKILL.md` | 多步骤开放式科研流程、EDA 探索方法论 SOP（≤ 4 个） | 替代可编程的确定性清洗/校验/特征原语 |
| **`modules/<id>/`（V37 新增）** | **确定性、可复用、跨任务泛化的规则、变换、校准、约束、诊断与审计能力** | 依赖 GPU/预训练权重、含具体列名/任务指纹、仅针对单任务的一次性补丁 |
| `template/predictor.py`（+ `ecotk/`） | 组装能力模块与通用统计/机器学习预测流水线 | 塞入零散 `if/elif` 特判、膨胀为巨石补丁脚本 |
| Mode B 小领域模型（`model_tools.json`） | 开启 Mode B 且经消融证实经典基线存在非线性/跨序列表示缺口 | 可用轻量纯 CPU 规则/特征清晰解决的结构性问题 |

---

## 4. 强制根因归因与反“打补丁”进化机制

### 4.1 `HypothesisSpec` v2 四步根因归因链（`experience.py`）

在 `proposals/<name>.md` 顶部 YAML Frontmatter 中引入向后兼容的 V37 归因字段，引导进化器在写代码前完成完整的因果推演：

1. **`observed_failure`（观测失效）**：跨哪些任务组/时距/探针观测到何种失效或残差形态；
2. **`root_cause_class` + `root_cause`（机制级根因诊断）**：从 9 类规范根因枚举中定位本质机理（`causality_alignment`、`control_monotonicity`、`nonstationarity_drift`、`missingness_sparsity`、`regime_shift`、`scale_heterogeneity`、`variance_overfit`、`diagnostic_blindspot`、`structural_representation`），严禁仅复述表层报错或单任务低分；
3. **`generalizable_capability` + `transfer_scope`（可泛化能力抽象与工况边界）**：抽离出的通用能力是什么、由哪些可观测统计/角色特征触发（严禁出现任务名）；
4. **`capability_form` + `why_not_patch`（载体选择与反补丁论证）**：在 6 类载体（`code_module` / `skill` / `hook` / `template_model` / `prompt_memory` / `mode_b_model`）中说明为何选此形态，以及为何在换列名、换尺度、未见留出任务上依然成立。

VEEL 账本（`attribution_ledger.md` 与 `experience_bank.md`）自动汇总各 `capability_form` 与 `root_cause_class` 的候选数、采纳率、隐藏期均值增益、本地→隐藏正向一致率与反转假象数，让“打补丁导致高反转”与“根因能力模块实现跨任务正迁移”在跨代证据中一目了然。

### 4.2 双轨验证门控：客观硬不变量 vs 非阻塞软引导（反 Goodhart 原则）

严格吸取 V17–V30 过度官僚门控误杀历史冠军的教训，V37 将所有检查明确划分为两层：

#### A. 客观硬不变量（仅拦截真实作弊、破契约或跨模式越界 — `check_candidate` / `collect`）
1. **Mode A 能力模块契约与纯净度门控**（`harness/modules.py:validate_modules`）：
   - `module.toml` 严格校验必填 `[contract]` 与 `[attribution]` 字段；
   - AST 纯净度校验：禁止 Mode B `ecogym_models`、深度学习/GPU/权重下载库、网络/子进程/`ctypes`/`pickle`/`eval`/`exec` 与宿主绝对路径字面量；
   - **模块零词干泄漏（`min_distinct=1`）**：新编写的可复用 `modules/` 代码中严禁嵌入任何单个训练目标或外生列名（同时保持对存量 `template/predictor.py` 的原有阈值，避免误伤）；
   - **沙箱确定性契约自测（`episodes/module_runner.py:run_module_contract_tests`）**：每个模块必须通过自身 `contract_test.py` 沙箱测试。
2. **黑盒列名置换不变性探针（`episodes/module_runner.py:run_schema_renaming_invariance_probe`）**：
   - 在两套完全同构但目标/外生/控制列名随机匿名置换（仅保留 `role` 与 `future_pairings` 元数据、相同数据与随机种子）的合成世界运行预测程序与挂载模块；
   - 将世界 B 的预测映射回世界 A 列序后校验 `max_abs_diff <= 1e-7`。
   - **零误杀特性**：任何真正基于统计/角色元数据的通用能力天然满足列名置换不变性；任何暗中按列名做条件特判的补丁都会立刻现形并被拦截。

#### B. 非阻塞软引导与透明遥测（绝不阻断合法突破 — `antipatch.py` / `experience.py` / `evidence.py`）
1. **AST 补丁异味预警（`antipatch.py:analyze_patch_smells`）**：
   - 仅扫描本次新增/改动代码行（`added_lines`），非阻塞提醒 4 类典型补丁异味：
     - `schema_fingerprint_branch`：按固定目标数/列数/时距列表做条件分流（如 `len(targets) == 4`、`horizons == [1, 6, 24]`）；
     - `literal_horizon_ladder`：`if/elif` 针对 ≥ 3 个硬编码时距字面量做阶梯特判；
     - `silent_fallback_swallow`：宽泛 `except Exception:` / 裸 `except:` 静默吞错并返回回退值/`pass`；
     - `single_stem_branch`：条件表达式直接引用单个目标/协变量词干字面量。
2. **单任务/单组增益集中度遥测（`antipatch.py:compute_gain_concentration`）**：
   - 在 `screen_templates` 与归因分析中计算 `top1_share` 与跨组为正占比；当 `total_tasks >= 3` 且单一任务贡献 ≥ 75% 全部正向增益、或 ≥ 2 个数据组仅 ≤ 1 组为正时，标记 `is_concentrated_patch_risk=True` 并发出根因复核提醒。
3. **归因完整度非阻塞提醒（`antipatch.py:validate_attribution_fields` + `experience.py:hypothesis_warnings`）**：
   - 检测空缺/敷衍的 `root_cause`、`why_not_patch`、`capability_form` 或缺少 `transfer_scope` 的 `code_module`，给出针对性修订提示；完全兼容历史 V36 提案格式。
4. **提示词协同校准（`evolver.md`、`pareto.py`、`evolver.py`）**：
   - 将 `pareto.py:operator_schedule_section()` 中原“单点病灶精准修复”措辞升级为“跨任务共性瓶颈根因归因与可复用能力抽取”；
   - 在 `evolver.md`（严格控制在 3,400–3,900 字符精炼区间内）明确嵌入四步归因链与 Mode A 5 类载体分工；
   - 配套 `evidence/modules.md` 持续追踪模块真实调用率与报错率，形成动态优胜劣汰闭环。

---

## 5. V37 实施路线、模块映射与验证矩阵

### 5.1 分波实施与文件映射

| 工作流 | 涉及文件 | 核心交付 |
|---|---|---|
| **Wave 1 / WS-1**（运行时与模块底座） | `src/ecogym/harness/{modules.py,__init__.py}`、`src/ecogym/episodes/{module_runner.py,judge.py,tools.py,runner.py,workspace.py}`、`src/ecogym/service.py`、`tests/ecogym/test_v37_harness_modules.py` | `ecogym.module/1` 清单与 Mode A AST 纯净度校验、`harness_modules` 自包含物化、沙箱化 `list_modules`/`run_module` MCP 与 `audit_rule`、`run_schema_renaming_invariance_probe`、API 元数据 |
| **Wave 1 / WS-2**（归因、反补丁与 VEEL） | `src/ecogym/evolution/{antipatch.py,experience.py,evidence.py,pareto.py,evolver.md}`、`docs/v37-mode-a-modules-and-attribution.md`、`tests/ecogym/test_v37_attribution_and_antipatch.py` | 4 类 AST 补丁异味与 `compute_gain_concentration`、`HypothesisSpec` v2 与载体迁移统计、`evidence/modules.md`、反补丁提示词与本设计文档 |
| **Wave 2 / 集成与发布** | `src/ecogym/evolution/{diff_policy.py,evolver.py,loop.py,verify.py}`、`pyproject.toml`、`MANIFEST.in`、`scripts/build_colab_release.py`、`CHANGELOG.md`、`README.md`、`docs/technical-appendix.md`、`tests/ecogym/test_v37_integration.py` | `LAYOUT` 纳入 `modules`、`diff_policy` 区分 `modules_changed`/`module_scopes`、`_inspect`/`screen_templates`/`brief`/`evolver_follow_up`/`verify` 全链路接入、端到端集成测试、V37 Colab 同步与发布检验 |

### 5.2 全量验证矩阵（发布准出门控）

1. **V37 专项单元测试**：`PYTHONPATH=src .venv/bin/python -m unittest tests/ecogym/test_v37_*.py -v`
2. **架构分层与零泄漏门控**：`PYTHONPATH=src .venv/bin/python -m unittest tests/ecogym/test_layers.py -v`
3. **五大泛化不变量门控**：`PYTHONPATH=src .venv/bin/python -m unittest tests/ecogym/test_generalization_invariants.py -v`
4. **全量回归测试**：`make test`（`.venv/bin/python -m unittest discover -s tests -t .`）
5. **代码规范检查**：`make lint`（`uvx ruff@0.16.7 check src tests`）
6. **核心纯净度与 Colab 产物一致性**：`.venv/bin/python scripts/build_colab_release.py --check`
7. **前端语法与锁文件**：`node --check src/ecogym/web/plugin/lib/client.js && node --check src/ecogym/web/plugin/lib/index.js && uv lock --check --offline`
