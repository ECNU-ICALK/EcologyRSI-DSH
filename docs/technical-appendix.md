# EcologyRSI-DSH 技术附录（完整工程、算法与实验参考）

> **定位**：本文档为 [`README.md`](../README.md) 的永久技术深潜附录，集中收录 `ecogym 0.6.0`（含 V37–V47 Mode A 代码能力模块与故障隔离、V39 五路实跑 4/4 + V40 MC2 Mode A + V42 MC2 双模 + **V45 GH1 Mode A 与 MC2 Mode B 跨模型商 `R=4` 独立留出全线通过 ✅**、V40–V47 24h VM 感知自动滚动与配额/并发/流式网关加固、V41 批量 OOF TSFM 与分车道接力收缩、V42 T4 FP16 / 分块预热 / 无致盲经验手册、`faa40e3` + V43 Mode B TSFM 基础设施全对齐、V44 TSFM 能力真源/短面板安全/经验防清零闭环、V45 `NEON_TOOK` 零泄漏解锁与首次 NEON 全站 10/10 完结、V46 Round-4 7 路法医审计与 `RC-1..RC-18`（`WS-1..WS-7`）闭环，以及 **V47 Round-5 4 路 V46 实时法医审计与 `V47-RC-1..V47-RC-13`（`WS-A..WS-E`）全链路根因闭环**）的双闭环自进化机制、Mode B 自主 GPU 建模与因果序列编译公式、5 域 14 数据集 19 套件协议、全量 V46/V45/V44/V42/V40/V39/V34/V32/V28 实跑与五套件法医对比账本，以及全部 20 项 CLI 命令、环境变量与工程边界。  
> [← 返回主 README](../README.md)

## 目录索引

- [附录 A 双闭环自进化完整工程与算法细节](#附录-a-双闭环自进化完整工程与算法细节)
  - [A1 Harness 文件规范与内容寻址](#a1-harness-文件规范与内容寻址)
  - [A2 操作系统沙箱与流式裁判协议](#a2-操作系统沙箱与流式裁判协议)
  - [A3 内循环 walk_forward/1 守卫、AIMD 429 网关与事前归类](#a3-内循环-walk_forward1-守卫aimd-429-网关与事前归类)
  - [A4 外循环 Meta-Evolver：Atlas、VEEL、正交束搜索、接力赛马与帕累托](#a4-外循环-meta-evolveratlasveel正交束搜索接力赛马与帕累托)
- [附录 B Mode B 自主 GPU 建模与因果序列编译详解](#附录-b-mode-b-自主-gpu-建模与因果序列编译详解)
  - [B1 零预下载动态安全获取协议（acquire.py）](#b1-零预下载动态安全获取协议acquirepy)
  - [B2 ModelBroker 隔离代理与无 Pickle 工件规范](#b2-modelbroker-隔离代理与无-pickle-工件规范)
  - [B3 完整模型目录：12 主动训练器、2 框架适配器与 13 预训练规格](#b3-完整模型目录12-主动训练器2-框架适配器与-13-预训练规格)
  - [B4 编译因果序列网络与 action_policy 数学公式](#b4-编译因果序列网络与-action_policy-数学公式)
  - [B5 sandbox_py 沙箱自定义模型与 512 分块 OOF 加速](#b5-sandbox_py-沙箱自定义模型与-512-分块-oof-加速)
- [附录 C 5 域 14 数据集 19 套件与三重防泄漏协议细则](#附录-c-5-域-14-数据集-19-套件与三重防泄漏协议细则)
  - [C1 5 大生态领域、14 份数据集、8 内置求解器与 6 诊断器](#c1-5-大生态领域14-份数据集8-内置求解器与-6-诊断器)
  - [C2 全部 19 个内置任务套件总表](#c2-全部-19-个内置任务套件总表)
  - [C3 三重防泄漏隔离与野外稀疏传感器逐格准入（V29+V30）](#c3-三重防泄漏隔离与野外稀疏传感器逐格准入v29v30)
  - [C4 评分公式、反事实探针、裁剪前诊断与成对统计检验矩阵](#c4-评分公式反事实探针裁剪前诊断与成对统计检验矩阵)
- [附录 D 全量最新实验法医账本与逐代逐任务对比](#附录-d-全量最新实验法医账本与逐代逐任务对比)
  - [D0-V47 2027-01-02 Round-5 双账号 4 路 V46 实时法医账本与 V47 13 项根因闭环](#d0-v47-2027-01-02-round-5-双账号-4-路-v46-实时法医账本与-v47-13-项根因闭环)
  - [D0-V46 2027-01-02 Round-4 双账号 7 路 V45 实跑法医账本、GH1 Mode A 跨模型商留出通过、NEON 首次全站完结与 V46 18 项根因闭环](#d0-v46-2027-01-02-round-4-双账号-7-路-v45-实跑法医账本gh1-mode-a-跨模型商留出通过neon-首次全站完结与-v46-18-项根因闭环)
  - [D0-V45 2027-01-01 Round-3 跨夜 11 路实跑法医账本、V42 MC2 双模留出通过、24h 生命周期与 V45 根因闭环](#d0-v45-2027-01-01-round-3-跨夜-11-路实跑法医账本v42-mc2-双模留出通过24h-生命周期与-v45-根因闭环)
  - [D0-V42 2026-12-31 双账号 7 路 V40/V42 实跑法医账本、V40 MC2 Mode A 留出通过与 V43 根因闭环](#d0-v42-2026-12-31-双账号-7-路-v40v42-实跑法医账本v40-mc2-mode-a-留出通过与-v43-根因闭环)
  - [D0-V39 2026-12-29/31 V39 五路收官法医账本（4/4 留出通过 ✅）、V40 跨夜实跑与 V38–V42 架构演进](#d0-v39-2026-12-2931-v39-五路收官法医账本44-留出通过-v40-跨夜实跑与-v38v42-架构演进)
  - [D0-Latest 2026-12-26/27 最新 4 路 V32/V34 22.5h 长跑与留出验收记录](#d0-latest-2026-12-2627-最新-4-路-v32v34-225h-长跑与留出验收记录)
  - [D0 多代进化轨迹总览与逐代法医明细（V28 及历史归档）](#d0-多代进化轨迹总览与逐代法医明细v28-及历史归档)
  - [D1 2026-12-25 最新 4 路 V28 实时进化 10.5h 法医账本](#d1-2026-12-25-最新-4-路-v28-实时进化-105h-法医账本)
  - [D2 微宇宙 @2 物理孔隔离（4 路 10/10 代完结）](#d2-微宇宙-2-物理孔隔离4-路-1010-代完结)
  - [D3 跨领域 @1 全量进化记录与探针门控消融](#d3-跨领域-1-全量进化记录与探针门控消融)
  - [D4 四轨 244 项外部基线完整榜单（最新 v2_disjoint 126 项 + 历史 v1 118 项）](#d4-四轨-244-项外部基线完整榜单最新-v2_disjoint-126-项--历史-v1-118-项)
    - [D4.1 温室控制 v2 完整 33 模型总榜（greenhouse.control.climate@1 · HEAD 423be42+）](#d41-温室控制-v2-完整-33-模型总榜greenhousecontrolclimate1--head-423be42)
    - [D4.2 微宇宙控制 @2 物理孔零交集完整 30 模型总榜（microcosm.control.world_model@2）](#d42-微宇宙控制-2-物理孔零交集完整-30-模型总榜microcosmcontrolworld_model2)
    - [D4.2b 温室动作掩码因果 FM 消融与 Mode B 基础设施差距剖析](#d42b-温室动作掩码因果-fm-消融与-mode-b-基础设施差距剖析)
    - [D4.3 温室 v1 完整 30 模型 + 自进化总榜（greenhouse.wide.climate@2）](#d43-温室-v1-完整-30-模型--自进化总榜greenhousewideclimate2)
    - [D4.4 微宇宙 v1 完整 29 模型 + 自进化总榜（microcosm.community@1）](#d44-微宇宙-v1-完整-29-模型--自进化总榜microcosmcommunity1)
  - [D5 反事实探针口径演进史与审计报告索引](#d5-反事实探针口径演进史与审计报告索引)
- [附录 E 完整 20 项 CLI 命令环境变量与工程边界](#附录-e-完整-20-项-cli-命令环境变量与工程边界)
  - [E1 全部 20 项 CLI 顶层命令与子命令](#e1-全部-20-项-cli-顶层命令与子命令)
  - [E2 evolve run 核心参数与全部环境变量](#e2-evolve-run-核心参数与全部环境变量)
  - [E3 Colab 云端笔记本清单与 DSH 服务接口](#e3-colab-云端笔记本清单与-dsh-服务接口)
  - [E4 当前工程边界与后续演进](#e4-当前工程边界与后续演进)

---

## 附录 A 双闭环自进化完整工程与算法细节

### A1 Harness 文件规范与内容寻址

`ecogym` 将大语言模型权重保持冻结，进化对象是纯文件构成的 **Harness 资产包**（起点位于 [`src/ecogym/harness/seed/`](../src/ecogym/harness/seed/)），通过规范 JSON 与目录内容 SHA-256 哈希唯一寻址，并写入追加式 SQLite WAL 账本（`$ECOGYM_HOME/ledger.sqlite3`，权限 `0600`）。

| 层级 | 文件路径（相对 Harness 根） | 职责与演化范围 |
| --- | --- | --- |
| **① 声明配置** | `harness.toml` | 声明版本元数据、工具开关、超时与策略标识 |
| **② 行为规范** | `instructions.md` | 研究智能体工作流程、实验纪律、防过拟合准则与领域无关建模原则 |
| **③ 可复用技能** | `skills/forecast-experiments/SKILL.md`<br>`skills/time-series-features/SKILL.md`<br>`skills/research-to-method/SKILL.md` | 分别覆盖因果实验设计、时序/控制特征工程、从文献/经验提取结构化方法 |
| **④ 因果代码模板** | `template/predictor.py` | 实现统一因果接口 `fit(...)` / `predict(...)`（及可选批量预测），在沙箱内外按完全一致的协议运行 |
| **⑤ 共享工具箱** | `template/ecotk/backtest.py`<br>`template/ecotk/features.py`<br>`template/ecotk/models.py` | 跨任务共享的前滚验证、特征构造与模型融合原语；V30 新增技能对齐权重优化 `select_skill_blend_weights` 与探针符号不变残差校准 `calibrate_artifact_residuals` |
| **⑥ 验真经验库与钩子** | `memory/lessons.md`<br>`hooks/{audit_submission.py,rescue.md}` | 经宿主隐藏期结果交叉校验后沉淀的规律与反模式（受 VEEL 账本引用防幻觉审查）及内循环提交审计/超时救援钩子 |
| **⑦ Mode A 代码能力模块（V37，可选）** | `modules/<module_id>/{module.toml,impl.py,contract_test.py}` | 遵循 `ecogym.module/1` 规范的纯 CPU、领域无关、确定性规则/变换/校准/约束/诊断/审计原语（Mode B 自动继承）；`predictor`/`shared` 自动只读物化为自包含 `harness_modules` 包供 `predictor.py` 导入，`agent_tool`/`shared` 经沙箱 MCP（`list_modules`/`run_module`）暴露给内循环，`audit_rule` 接入提交审计；受 `validate_modules`、沙箱契约自测与黑盒列名置换不变性探针守护（详见 [`docs/v37-mode-a-modules-and-attribution.md`](v37-mode-a-modules-and-attribution.md)） |
| **⑧ Mode B 清单（可选）** | `template/model_tools.json` | 遵循 `ecogym.model-tools/1` 规范，声明受控外部模型工具与独立训练工件（附内容哈希与安全策略），支持 `ecogym harness bundle` / `import` 跨机迁移 |

> **关键防漂移与快通分流约束**：纯文档外壳改动（仅改动 `instructions.md` ≤ `15` 行或 `memory/lessons.md` ≤ `40` 行，由 `diff_policy.TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH` 统一定义）在快车道/去重检查中视为非实质壳变更；V37 将 `modules/` 纳入一等分层——仅改动 `template/` 与 `scope == "predictor"` 模块（及受限文档）保留 `template_direct` 快速通道（经 `snapshot(..., harness_modules_dir=...)` 与 `_fresh_copy` 自动自包含物化 `harness_modules/`），而凡增删改 `agent_tool` / `shared` / `audit_rule` 模块一律视为实质非模板壳变更并路由至配对内循环智能体评测。常规轮次不可借单行注释绕过功能克隆去重，且补丁超过 `PATCH_LIMIT = 60,000` 字符的变更会被外循环直接拦截；单次进化运行中，所有候选版本均可经 `ecogym harness diff <A> <B>` 逐行审查。

### A2 操作系统沙箱与流式裁判协议

所有智能体探索与程序评测均在操作系统级隔离沙箱内执行（[`src/ecogym/episodes/sandbox.py`](../src/ecogym/episodes/sandbox.py)、[`judge.py`](../src/ecogym/episodes/judge.py)）：

1. **三平台隔离后端**：
   - **macOS**：`sandbox-exec`（Seatbelt 配置文件），禁止外网出站、屏蔽宿主数据目录与密钥路径，仅放行任务工作目录、临时目录与宿主回环网关。
   - **Linux 桌面/服务器**：`bwrap --unshare-net`（Bubblewrap 独立网络命名空间 + 只读系统绑定挂载）。
   - **容器环境（如 Google Colab）**：当嵌套命名空间受限时，降级为无特权 `setpriv` 用户隔离后端（`UserIsolationBackend`），同样剥离敏感环境变量与宿主密钥。
2. **宿主确定性流式裁判（零 LLM）**：
   - **Mode A · `causal_stream/2`**：宿主先向沙箱子进程传入 `t < stage_start` 的全部历史与 `fit` 调用，随后按时间顺序逐个起点（origin）流式发送截至当前时刻的观测与当步 `known_future`，收集预测并当场计算对称 RMSE 技能、反事实干预响应与裁剪前物理诊断。
   - **Mode B · `causal_stream/3` 反向 RPC**：在保持裁判子进程**完全断网**的前提下，子进程内的零依赖 `ecogym_models` 垫片通过反向流式通道向宿主 `ModelBroker` 发起受控推理请求；小负载（`≤ INLINE_IPC_MAX_BYTES = 65,536` 字节）走内联快路径，大张量经沙箱共享目录 `_ecogym_ipc/*.npz` 交换（单文件上限 `64 MB`、解压上限 `128 MB`、最多 `256` 个 zip 项，强制 `allow_pickle=False`）。

### A3 内循环 `walk_forward/1` 守卫、AIMD 429 网关与事前归类

#### 1. `walk_forward/1` 本地选择守卫（[`src/ecogym/episodes/tools.py`](../src/ecogym/episodes/tools.py)）

每个智能体回合仅可见 `calibration_fit` 与 `calibration_uq`，提交新方案替换初始模板时必须同时通过以下 6 道本地防过拟合守卫：

- **100% 有效覆盖**：所有合格 `(origin, target, horizon)` 计分格预测均须有限值，缺测直接拒收。
- **自适应成对标准误替换门槛（Paired-SE Ladder）**：使用 `PAIRED_SE_RESAMPLES = 250` 次块自助法估计候选与起点模板的成对标准误 `SE`，结合基础余量 `MIN_REPLACE_MARGIN = 0.008` 与剩余提升空间缩放（`HEADROOM_MARGIN_SCALE = 0.048`）；前 `LADDER_FREE_EVALS = 3` 次检验免费，超出后叠加对数/阶梯惩罚（`LADDER_STEP_PENALTY = 0.0025`，上限 `LADDER_MAX_PENALTY = 0.015`，系数 `SE_LADDER_C0 = 0.85`、`SE_LADDER_C1 = 0.30`），防止多次试错刷爆本地验证集。
- **三子窗一致性守卫**：将 `calibration_uq` 切为 `WINDOW_COUNT = 3` 个连续时间子窗，单子窗最大允许回撤 `WALK_FORWARD_WINDOW_LOSS_CAP = 0.025`（且受 `SE_WINDOW_Z = 2.0` 约束），任一时距不得触发灾难性回撤（`WALK_FORWARD_HORIZON_CAP = 0.05`，上限 `0.06`）。
- **早折 `calibration_pre` 非退化底线**：同步在早折 `calibration_pre` 检验模型迁移稳定性，基准回撤上限 `PRE_MAX_LOSS_CAP = 0.025`（小样本块最多放宽 `2.0×`），且对强模板施加更严格软底线（`STRONG_TEMPLATE_PRE_SOFT_FLOOR = -0.005`、`STRONG_TEMPLATE_STRICT_PRE_FLOOR = 0.20`）。
- **强模板覆写与收缩护栏**：当起点模板已强（`score ≥ STRONG_TEMPLATE_SCORE_FLOOR = 0.15` 且本地探针 `≥ 0.90`）时，收紧单时距容忍度（`STRONG_TEMPLATE_HORIZON_CAP = 0.03`）并要求 `blend_opportunity` 收缩检验超过 `BLEND_SHRINKAGE_TOL = 0.001`；若无法安全超越，引导调用结构化 `keep_start(reason)` 保留原模板。
- **本地反事实探针非退化棘轮**：在最多 `LOCAL_PROBE_SAMPLE_SIZE = 24` 个本地起点上检验探针（总预算上限 `210s`，单次拟合 `≤ 150s`），分别追踪主动控制探针 `active_control_pass_rate`（非退化容忍 `LOCAL_ACTIVE_CONTROL_NONREG_TOL = 0.02`）与中性不变探针，并支持在修复缺陷探针时（增益 `≥ PROBE_REPAIR_MIN_GAIN = 0.15`）给予小幅技能容差（`PROBE_REPAIR_SKILL_TOL = 0.015`）。

#### 2. 宿主回环 LLM 网关与 AIMD 流控（[`src/ecogym/episodes/gateway.py`](../src/ecogym/episodes/gateway.py)）

- **密钥隔离与成本加权计量**：API 密钥（如 `DEEPSEEK_API_KEY`）仅驻留宿主进程内存中，由本地回环 HTTP 网关注入上游请求头，永不写入沙箱环境或日志；Token 计量对命中的提示词缓存按 `CACHE_WEIGHT = 0.1` 折算真实成本。
- **FIFO AIMD 并发流控（`_UpstreamLimiter`）**：默认并发窗口 `UPSTREAM_MAX_INFLIGHT = 16`（下限 `UPSTREAM_MIN_INFLIGHT = 4`，触发限流时最低可降至 `UPSTREAM_RATE_LIMIT_MIN_INFLIGHT = 1`）；一旦遇到 `OVERLOAD_STATUSES = (429, 500, 502, 503, 504)`，立即执行乘性降载并进入 `UPSTREAM_RATE_LIMIT_COOLDOWN_SECONDS = 20s` 冷却期，随后平滑慢启动恢复。
- **清醒时间预算与三级解耦补偿**：采用进程清醒时钟（`kernel/clock.py`）排除休眠干扰，并维护跨全运行的流式吞吐蓄水池（`THROUGHPUT_RESERVOIR_MAX = 2000`，参考范围 `10–120 tok/s`），将三类外部抖动独立补偿：
  1. 慢响应等待补偿（触发 `SLOW_CALL_THRESHOLD_SECONDS = 90s`，上限 `SLOW_WAIT_COMPENSATION_MAX_SECONDS = 240s`，占比 `≤ 20%`）；
  2. 活跃流式限速补偿（低于基准速率 `THROTTLE_TRIGGER_RATIO = 0.75` 时触发，上限 `THROTTLE_COMPENSATION_MAX_SECONDS = 900s`，占比 `≤ 50%`）；
  3. 硬停顿（Stream Pause `≥ 30s`）补偿（上限 `STALL_COMPENSATION_MAX_SECONDS = 900s`，占比 `≤ 50%`），配合每 `30s` 一次 SSE 心跳保活，防止网络代理断连。

#### 3. 事前结果归类（[`src/ecogym/episodes/outcome.py`](../src/ecogym/episodes/outcome.py)）

`classify_episode_outcome()` 与 `is_provider_starved()` **严格仅使用事前可观测运行态特征**（调用次数、活跃流式速率比 `< 0.65`、硬停顿占比 `≥ 20%`、未补偿损失预算占比 `≥ 25%`、底层基础设施状态 `interrupted/infra_failed/error/crashed`），**零依赖隐藏期分数 `Y`**，避免事后按分数剔除劣质回合引入选择偏差。

### A4 外循环 Meta-Evolver：Atlas、VEEL、正交束搜索、接力赛马与帕累托

| 核心模块 | 源码位置 | 关键机制与参数 |
| --- | --- | --- |
| **零 LLM 数据图谱（Data Atlas）** | [`evolution/atlas.py`](../src/ecogym/evolution/atlas.py) | 确定性按域/任务分组画像 + **Thresholdout 双折残差探测**（仅在早折 `calibration_pre` 排序候选信号，在 `calibration_uq` 仅消耗 1-bit 符号确认）+ 文本脱敏 `sanitize_discovery_text`，为评审智能体提供无幻觉数据先验。 |
| **可验证经验库（VEEL）** | [`evolution/experience.py`](../src/ecogym/evolution/experience.py)<br>[`evolution/playbook.py`](../src/ecogym/evolution/playbook.py) | 基于账本哈希对每次候选变更给出 **6 类客观裁定**：`CONFIRMED_WIN`、`CONFIRMED_MICRO_STEP`、`TRADE_OFF_SPECIALIST`、`INEFFECTIVE_NOOP`、`LOCAL_TO_HIDDEN_ILLUSION`、`CONFIRMED_REGRESSION`（另含 `INCONCLUSIVE_NOISE`）。自动维护谱系链 `lineage_chain.md`（最多 16 跳）、试验日志 `trial_journal.md`（最多 24 行）、宿主校验的增量打法手册 `experience_bank.md`（最多 36 条，6 类标签含 `engineering_ops` 免责项，7 种受控操作 `ADD/SUPPORT/REFINE_CONDITION/REFUTE/MERGE/MARK_ABSORBED/DEPRECATE`，强制核验账本引用杜绝编造经验）以及 **7 维机理覆盖审计**。 |
| **Top-K 正交束搜索** | [`evolution/beam.py`](../src/ecogym/evolution/beam.py) | `--beam-width 1..4`（最大 `MAX_BEAM_WIDTH = 4`）通过 `assign_beam_branch_charters()` 为并行分支分配正交机理探索章程，固定总候选预算 `sum(quotas) == C`；各分支每次调用 `screen_templates` 即实时写入 `sibling_screens` / `evidence/sibling_screens.md`，阻断不同分支重复试错。 |
| **多阶段接力赛马** | [`evolution/relay.py`](../src/ecogym/evolution/relay.py) | `--relay-stages 1..3`（每阶段最少 `MIN_STAGE_MINUTES = 20` 分钟评审预算）。`select_stage_tasks()` 按基线难度蛇形均衡抽取分层小批（2 阶段首段占比 `56%`，多阶段 `42%`），晋级领跑者进入后续复核；`effective_relay_finalists()` 根据套件任务数动态限制决赛席位，保护 Bonferroni 校正后的符号秩检验统计功效；排名与决赛席位筛选采用与外循环一致的对称可行性优先门控（无乘法打折）。 |
| **3 生态位帕累托档案** | [`evolution/pareto.py`](../src/ecogym/evolution/pareto.py) | 以仿射不变行为距离 `behavior_distance`（阈值 `BEHAVIOR_DIST_MIN = 0.015`）维护 3 生态位岛屿；支持停滞支系淘汰（连续 `CLADE_STAGNANT_CHILDREN = 2` 子代增益 `< 0.001`、满 `3` 子代触发）与跨分支互补交叉配对（`HORIZON_SIBLING_CROSSOVER_MIN_WIN = 0.002`）。 |
| **冷启动与自动快通** | [`evolution/loop.py`](../src/ecogym/evolution/loop.py) | `--bootstrap-max-steps 3` 在弱起点（`< 0.05`）上先做确定性模板冷启动；开启 `--auto-fast-track` 后，当 `≥ 85%`（接力下 `≥ 75%`）智能体回合保留起点模板时自动切换至确定性模板快筛，每 `VOI_REPROBE_INTERVAL = 4` 代或连续 `FAST_TRACK_STALL_RESET = 3` 代停滞及**最后一代**自动回归完整智能体回合（`agent_episode`）。确定性快筛支持 Holm-Bonferroni FWER 控制的 `pareto_improvement`（`PARETO_MIN_DELTA = 0.001`，容忍平手 `0.0005`）。 |

---

## 附录 B Mode B 自主 GPU 建模与因果序列编译详解

### B1 零预下载动态安全获取协议（`acquire.py`）

Mode B（`--model-tools`）默认开启按需获取（`--model-acquire`）与自主训练（`--model-training`），并默认**关闭预装基础模型**（`--no-pretrained-models`），实现“零预下载冷启动 + 宿主管控按需拉取”（[`src/ecogym/episodes/models/acquire.py`](../src/ecogym/episodes/models/acquire.py)）：

- **PyPI 安全安装守卫**：
  - 仅接受合规 PEP-508 包名（单次上限 `MAX_PACKAGES_PER_CALL = 8`），严禁任何 VCS/URL/本地路径语法（`://`, `git+`, `hg+`, `svn+`, `bzr+`, `..`, `/`, `\`, `@`）及 Shell 元字符；保护 `ecogym` 本体不可被覆盖。
  - **C/CUDA ABI 精确锁版本**：安装新包时自动生成约束文件，将 `torch`、`numpy`、`onnxruntime` 精确锁定在当前运行时版本，并为 `scipy>=1.10,<2.0`、`scikit-learn>=1.5,<2.0`、`safetensors>=0.4,<1.0` 施加范围护栏，防止第三方依赖升级破坏 CUDA ABI。
  - 安装后自动执行 `45s` 导入冒烟验证（`IMPORT_SMOKE_TIMEOUT_SECONDS = 45.0`），并登记至 `ecogym.acquired-resources/1` 清单。
- **HuggingFace 宿主单侧拉取与沙箱离线推理**：
  - 仅宿主进程允许联网下载模型快照，单仓配额 `DEFAULT_MAX_ACQUIRED_REPO_GB = 6.0 GB`、全局配额 `DEFAULT_MAX_ACQUIRED_TOTAL_GB = 12.0 GB`（可通过环境变量覆写）。
  - 宿主在启动沙箱或子进程前自动剥离所有密钥及 `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HF_TOKEN_PATH`；推理期强制注入 `HF_HUB_OFFLINE=1`，彻底断网运行。

### B2 `ModelBroker` 隔离代理与无 Pickle 工件规范

1. **双通道隔离架构（[`broker.py`](../src/ecogym/episodes/models/broker.py)、[`client_shim.py`](../src/ecogym/episodes/models/client_shim.py)）**：
   - 宿主启动常驻 `model-python` 工作进程（`~/.ecogym/runtime/model-python`），统一托管 GPU/CPU 并发调度器（`governor.py`）、因果推理缓存（`cache.py`）与工件 LRU（`_ARTIFACT_LRU_MAX = 16`）。
   - **智能体侧**：通过绑定 `127.0.0.1:0` 的回环 HTTP 服务通信，认证令牌写入权限 `0600` 的临时文件（`ECOGYM_MODEL_BROKER_AUTH_FILE`），单请求体上限 `64 MB`，默认 RPC 超时 `300s`。
   - **裁判侧**：断网沙箱导入零依赖 `ecogym_models` 垫片，通过 `causal_stream/3` 反向 RPC 经由宿主转发至 `ModelBroker`，严格禁止跨阶段或封存期（`validation`/`final_test`）污染缓存。
2. **严禁 Pickle 工件库（[`artifacts.py`](../src/ecogym/episodes/models/artifacts.py)）**：
   - 规范版本 `ecogym.model-artifact/1`（打包规范 `ecogym.harness-bundle/1`），跨任务预训练工件仅允许在 `MAX_STAGE_STANDALONE = "calibration_fit_prefix"` 前缀数据上拟合，杜绝泄漏任何验证期或隐藏期样本。
   - **绝对禁止的权重后缀**：`.pkl`、`.pickle`、`.pt`、`.pth`、`.ckpt`、`.joblib`、`.dill`、`.bin`。
   - **唯一允许的权重后缀**：`.safetensors`（头部上限 `64 MB`）、`.cbm`（CatBoost）、`.ubj`（XGBoost）、`.lgb`（LightGBM）、`.onnx`、`.npz`（加载强制 `allow_pickle=False`）。

### B3 完整模型目录：12 主动训练器、2 框架适配器与 13 预训练规格

源码定义见 [`src/ecogym/episodes/models/catalog.py`](../src/ecogym/episodes/models/catalog.py)。

#### 1. 12 种内置主动训练器（`TRAINER_CATALOG`）

| 家族 | 训练器 ID | 状态 | 核心定位与适用场景 |
| --- | --- | --- | --- |
| **表格 GBDT（3）** | `lightgbm`、`xgboost`、`catboost` | 活跃 | 非线性表格残差、交互特征与多步直接预测，分别落盘为 `.lgb` / `.ubj` / `.cbm` |
| **深度表格与 MLP（3）** | `tabm`、`realmlp`、`builtin_ridge_mlp` | 活跃 | 批量集成深度表格网络与岭回归-MLP 混合器，落盘 `.safetensors` |
| **深度序列（4）** | `patchtst_revin`、`dlinear_revin`、`itransformer_revin`、`timexer_revin` | 活跃 | RevIN 归一化序列主干 + `_FutureConditionedSeqNet` 编译因果控制头，落盘 `.safetensors` |
| **科学机器学习（2）** | `mirnn_masked`、`nsm_ude_pulse` | 活跃 | 掩码递归与脉冲神经微分/机理混合模型，适配微宇宙与间歇强迫 |
| *（占位未启用）* | `chronos_lora` | `supported=False` | 保留接口占位，当前默认关闭 |

#### 2. 2 种动态获取框架适配器（`ACQUIRED_FRAMEWORK_ADAPTERS`）

| 适配器 ID | PyPI 包 / 模块 | 支持模型 | 推理契约 |
| --- | --- | --- | --- |
| `neuralforecast` | `neuralforecast` | `TiDE`、`NBEATSx` | 经 `sandbox_py` `model_def.py` + 批量 `stage_dense` / `predict_batch` 预热 |
| `granite_tsfm` | `granite-tsfm`（`tsfm_public`） | `TinyTimeMixer` | 经 `sandbox_py` `model_def.py` + 批量 `stage_dense` / `predict_batch` 预热 |

#### 3. 13 项预训练模型规格（`MODEL_CATALOG`，默认关闭、可按需获取或 `--pretrained-models` 启用）

| 分组 | 模型 ID | 上游仓库（`repo_id`） | 说明与硬件前提 |
| --- | --- | --- | --- |
| **时序基础模型 TSFM（10）** | `chronos3_cov` / `chronos3_univar` | `amazon/chronos-3-small` | 因果 Top-K 过去/未来协变量（默认 `max_covariates=32`）或单变量 |
| | `chronos2_cov` / `chronos2_univar` | `amazon/chronos-2` | 支持原生 `NaN` 与因果协变量 |
| | `chronos_bolt` / `_base` / `_mini` / `_tiny` | `amazon/chronos-bolt-{small,base,mini,tiny}` | 轻量 T5 分位数单变量高速推理 |
| | `timesfm25` | `google/timesfm-2.5-200m-pytorch` | Google TimesFM 2.5 PyTorch 权重 |
| | `tirex2` | `NX-AI/TiRex-2` | 多变量基础模型，要求 NVIDIA CUDA `sm >= 8.0`（如 L4 / A100） |
| **表格基础模型 TabFM（3）** | `tabicl_v2` | `jingang/TabICL` | 表格上下文学习基础模型 |
| | `tabpfn_v2` | `Prior-Labs/TabPFN-v2-reg` | 表格先验拟合网络 v2（支持离线本地 `.ckpt` 优先解析与自管理权重回退） |
| | `tabpfn_25` | `Prior-Labs/tabpfn_2_5` | HuggingFace 受限权重（`gated=True`） |

### B4 编译因果序列网络与 `action_policy` 数学公式

源码位于 [`src/ecogym/episodes/models/sequence_features.py`](../src/ecogym/episodes/models/sequence_features.py)（`compile_sequence_action_policy`）与 [`src/ecogym/episodes/models/worker_main.py`](../src/ecogym/episodes/models/worker_main.py)（`_FutureConditionedSeqNet`）。

1. **逐目标因果策略编译**：
   - 将未来槽位按物理语义划分为最多 `MAX_ACTION_FUTURE_SLOTS = 6` 个控制槽与 `MAX_ENV_FUTURE_SLOTS = 8` 个环境强迫槽（`SEQUENCE_FEATURE_VERSION = 2`）。
   - `compile_sequence_action_policy()` 将每个 `(未来通道 j, 预测目标 k)` 的领域策略编译为符号矩阵 `M ∈ {-1, 0, +1, None}^{n_fut × n_targets}`（分别代表单调递减、精确中性屏蔽、单调递增、自由学习），同时返回诚实标志 `action_policy_enforced`——若为通道独立单头（`targets == ["y"]`）且不同物理目标策略冲突，或开启了 `control_blind`，则如实返回 `False`，绝不虚报已强制执行。
2. **`_FutureConditionedSeqNet` 结构级因果前向公式**：
   - 屏蔽盲视未来通道并构造步级与区间均值联合特征：
     ```text
     eff_fut = fut_w ⊙ _fut_blind_mask
     fut_in  = concat([eff_fut, mean_h(eff_fut)], dim = -1)      # 维度 2 * n_fut
     ```
   - 经 `softplus` 构造符号受控线性权重矩阵 `W_eff`（带符号条目初始化为 `-2.0`，`softplus(-2.0) ≈ 0.127`；无关中性通道由 `_mono_zero` 精确置 `0.0`）：
     ```text
     W_signed = where(_mono_constrained, _mono_sign ⊙ softplus(W_raw), W_raw)
     W_eff    = where(_mono_zero, 0.0, W_signed)
     ```
   - 正值上下文增益门控 `ctx_gain`（仅依赖历史外生特征 `ex_h` 的末步与均值，门控末层零初始化并加偏置 `0.54132485 = ln(e - 1)` 使初始增益恒为 `1.0`，再裁剪至 `[0.1, 4.0]`，严格为正从而**永不翻转单调符号**）：
     ```text
     ctx_gain = clamp(softplus(ctrl_ctx_gate([ex_h[:, -1], mean_t(ex_h)]) + 0.54132485), 0.1, 4.0)
     ```
   - 最终预测由 RevIN 序列主干与未来控制增量相加得到（受约束通道仅允许走 `W_eff` 线性跳过通路，非约束通道可额外走 `fut_head` SiLU 残差通路）：
     ```text
     Δ_fut = linear(fut_in, W_eff) ⊙ y_scale ⊙ ctx_gain
             [ + fut_head(fut_in ⊙ _fut_head_col_mask) ⊙ fut_scale ⊙ y_std ⊙ ctx_gain ]
     y_hat = base_net(y_h, ex_h) + Δ_fut
     ```
   - **V30 稀疏安全多变量掩码训练**：针对野外传感器（如 NEON 湖泊）局部缺测目标，训练损失仅对有限观测掩码位置回传，防止 `NaN` 污染梯度或迫使丢弃完整样本。

### B5 `sandbox_py` 沙箱自定义模型与 512 分块 OOF 加速

- **Track-2 自定义推理沙箱（`_SandboxedInferenceWorker`）**：智能体可编写独立 `model_def.py`（上限 `MAX_MODEL_DEF_BYTES = 1 MB`）并配 `trainer_source.py`（上限 `1 MB`），以 `inference_track="sandbox_py"` 在独立无外网受限子进程中执行，支持引入动态获取的 `neuralforecast` / `granite-tsfm` / `pygam` 或自定义 PyTorch 混合架构。
- **注册前契约干跑（`contract_dry_run`）**：任意自定义工件在登记前，宿主自动在隔离进程中实跑前向推理并核验输出形状、有限性、无外部副作用与 `action_policy_enforced` 真实性。
- **缓存分块折外推理（OOF）与因果预热**：裁判与模板 `fit()` 阶段支持通过 `predict_artifact_prefix_oof()`、`predict_artifact_batch()` 与 `_run_stage_dense` / `predict_stage_dense` 进行批量因果预热，按 `_STAGE_ARTIFACT_CHUNK_ORIGINS = 512` 个起点分块送入 GPU，显著消除逐起点 RPC 往返延迟（实测 V28 温室 `timexer_revin` CUDA 回合平均仅 `17.94s/ep`）。

---

## 附录 C 5 域 14 数据集 19 套件与三重防泄漏协议细则

### C1 5 大生态领域、14 份数据集、8 内置求解器与 6 诊断器

> 框架核心层严格**零领域/列名硬编码**（由 `tests/ecogym/test_layers.py` 强制校验 12 层单向依赖）。

| 领域 (`src/ecogym/domains/`) | 数据集（14 份） | 任务（15 项）· 目标 × 时距（格数） | `known_future` 语义与分层 | 反事实探针与裁剪前诊断 | 获取方式 |
| --- | --- | --- | --- | --- | --- |
| **温室气候** `greenhouse` | v1: `agc_cucumber_2018`, `agc_tomato_2019`<br>v2: `agc_cucumber_2018_v2`, `agc_tomato_2019_v2` | v1: `*.climate@1`（T/RH/CO₂ × `1,6,24h` = 9）<br>v2: `*.control_climate@1`（T/VPD/CO₂ × `1,6,24h` = 9；`hist=48h, embargo=24h`） | 4 原子设定值 `action`（暖气/通风/湿差/有效CO₂）+ 4 通道 3D NWP；`override_flag` 分层 | **5 项/任务**：`heating→temp(+1)`, `heating→vpd(+1)`, `vent→temp(+1, min_abs=0)`, `co2→co2(+1)`, `co2→temp_neutral(0)`；诊断 `greenhouse.psychrometrics@1`（`0≤VPD≤e_s(T)`、反推 RH `[0,100]`） | 手动下载 AGC 2018/2019 至 `$ECOGYM_DATA_ROOT/greenhouse/` |
| **微藻微宇宙** `microcosm` | v1: `microcosm_algae_b1_2026`, `b2_2026`<br>v2 `@1`: `*_v2`<br>v2 `@2`: `*_v2_disjoint` | v1: `b1.community@1`（5×3=15）、`b2.community@1`（4×3=12）<br>v2: `b1.control@{1,2}`（15）、`b2.control@{1,2}`（12）；`hist=2d, embargo=3d` | 25× 脉冲 `dilution_event` + 温/光/光色/氮磷 `environment`；`dilution_shock_flag` 分层 | **16 项(B1) / 14 项(B2)**：稀释 `-1`、未接种零不变 `0`、磷 `+1`、氮 `+1`(B2)、遮光 ND `-1`、升温 `-1`(B1)；诊断 `microcosm.ecology@1`（`[0,8]`、未接种 `abs(raw)≤1e-6`） | **已内嵌仓库（~804 KB），零下载即跑** |
| **淡水水域** `aquatics` | `usgs_river_hourly`（1h, 10 站）<br>`neon_aquatics_daily`（1d, 10 站） | `usgs.river@1`（T/DO/log1pQ × `1,6,24h` = 9）<br>`neon.lakes@1`（T/DO/chla × `1,3,7d` = 9，`min_history_finite=4`）<br>`neon.thermal_do@1`（2×3=6） | USGS: 上游大坝下泄 `action` + ERA5 3D NWP（`storm_flow_flag`）；NEON: 真实 NOAA GEFS 3D NWP（`aquatic_event_flag`） | USGS **4 项**（气温→水温 `+1`/DO `-1`、降水/下泄→径流 `+1`）；NEON **3 项**（气温→水温 `+1`/DO `-1`、太阳辐射→叶绿素 `+1`）；诊断 `aquatics.water_physics@1`（非负 + 亨利定律 `DO ≤ 1.8·DO_sat(T)`） | `python -m ecogym.domains.aquatics.fetch --dataset all --include-gefs` |
| **水文水库** `hydrology` | `resopsus_reservoir_daily`（1d, 10 水库） | `resopsus.reservoir@1`（入库流量/库容 × `1,3,7d` = 6；`hist=14d, embargo=7d`） | 人工下泄 `outflow_m3s`（严禁泄露未来入库）+ 7d 3D NWP；`high_release_flag` 分层 | **3 项**：`outflow→storage(-1)`、`outflow→inflow_neutral(0)`（防防洪混杂）、`nwp_precip→inflow(+1)`；诊断 `hydrology.water_balance@1`（非负 + 水量平衡残差） | `python -m ecogym.domains.hydrology.fetch` |
| **生物反应器** `bioreactor` | `jena_wwtp_hourly`（1h UTC, Jena WWTP） | `jena.aeration@1`（DO/氨氮/硝态氮 × `1,6,24h` = 9；`hist=48h, embargo=24h`） | 原子曝气 `aeration_airflow`（进水流量仅历史可见）；`aeration_override_flag` 分层；**原生 LODO 零样本留出域** | **3 项**：`aeration→do(+1)`、`aeration→nh4(-1)`、`aeration→no3(+1)`（硝化计量 vs PID 混杂）；诊断 `bioreactor.nitrification@1`（区间、`DO≤15`、无机氮守恒） | `python -m ecogym.domains.bioreactor.fetch` |

- **8 类内置求解器**：`greenhouse.diurnal_profile@1`、`greenhouse.control_profile@1`、`microcosm.community_growth@1`、`microcosm.control_growth@1`、`aquatics.hydro_thermal@1`、`hydrology.reservoir_balance@1`、`bioreactor.aeration_control@1`、`recipe_ridge@1`。
- **6 类物理诊断器**：上述 5 个领域专属裁剪前物理诊断 + 通用区间诊断 `bounds@1`。

### C2 全部 19 个内置任务套件总表

完整逐任务 ID 与样本规模另见 [`docs/datasets-and-suites.md`](datasets-and-suites.md)。

| 类别 | 套件 ID | 训 / 留 | 隔离与协议特性 | 检验方式与门控（95% CI） |
| --- | --- | :---: | --- | --- |
| **v2 物理孔隔离 `@2`（4）** | `microcosm.control.world_model@2` | `4 / 2` | 内嵌零下载；物理孔严格零交集 | `t` · 探针≥0.7 · 诊断≤5% · `isolation.py` |
| | `ecology.control.cross_domain@2` | `8 / 4` | 温室 + 微宇宙 `@2` 双域联合 | `signed_rank` · 探针 · 诊断≤5% · 零交集 |
| | `ecology.world_model.4domain@2` | `8 / 10` | 4 域训练 + 2 原生 LODO 未见域（`bioreactor`, `usgs`） | `signed_rank` · 探针 · 诊断≤5% · 零交集 |
| | `ecology.world_model.5domain@2` | `10 / 11` | 5 域旗舰 + 原生 LODO 未见域（`bioreactor`） | `signed_rank` · 探针 · 诊断≤5% · 零交集 |
| **v2 标准控制 `@1`（9）** | `greenhouse.control.climate@1` | `8 / 2` | AGC 2018+2019 温室可控世界模型 | `signed_rank` · 探针≥0.7 · 诊断≤5% |
| | `greenhouse.control.compact@1` | `4 / 2` | 温室 4 隔间快速迭代版 | `t` · 探针≥0.7 · 诊断≤5% |
| | `aquatics.usgs.hourly@1` | `8 / 2` | USGS 1h 河流 + 大坝下泄 + ERA5 | `signed_rank` · 探针≥0.7 · 诊断≤5% |
| | `aquatics.neon.daily@1` | `8 / 2` | NEON 1d 稀疏传感器湖泊 + 真实 NOAA GEFS | `signed_rank` · 探针≥0.7 · 诊断≤5% |
| | `hydrology.resopsus.control@1` | `8 / 2` | ResOpsUS 1d 水库下泄与水量平衡 | `signed_rank` · 探针≥0.7 · 诊断≤5% |
| | `microcosm.control.world_model@1` | `4 / 2` | 微宇宙 `@1` 历史兼容协议 | `t` · 探针≥0.7 · 诊断≤5% |
| | `ecology.control.cross_domain@1` | `8 / 4` | 温室 + 微宇宙 `@1` 双域兼容协议 | `signed_rank` · 探针≥0.7 · 诊断≤5% |
| | `ecology.world_model.4domain@1` | `8 / 10` | 4 域 + 2 LODO（`@1` 兼容） | `signed_rank` · 探针≥0.7 · 诊断≤5% |
| | `ecology.world_model.5domain@1` | `10 / 11` | 5 域 + 1 LODO（`@1` 兼容） | `signed_rank` · 探针≥0.7 · 诊断≤5% |
| **v1 纯预测（6）** | `greenhouse.wide.climate@2` / `@1` | `8 / 2` | SHA-256 金标准锁定（`@2` 符号秩 / `@1` t） | `signed_rank` / `t`（`require_probes=False`） |
| | `greenhouse.climate@1` | `4 / 6` | 温室轻量 4 训 / 6 留 | `t` |
| | `microcosm.community@1` | `8 / 4` | 内嵌零下载；微藻群落 v1 推荐 | `signed_rank` |
| | `ecology.cross_domain@1` | `8 / 6` | 8 训练（4 温室 + 4 微宇宙）/ 6 留出 | `signed_rank` |
| | `ecology.all@1` | `16 / 6` | 全 v1 任务合并 | `signed_rank` |

### C3 三重防泄漏隔离与野外稀疏传感器逐格准入（V29+V30）

1. **维度 1 · 五段因果时间切分 + 全 4 处边界隔离带**（[`protocol/partitions.py`](../src/ecogym/protocol/partitions.py)）：
   - 按统一数据日历依次划分为 `calibration_fit` ‖ `calibration_uq` ‖ `model_selection` ‖ `validation` ‖ `final_test`，全部 4 处相邻边界均插入隔离带（小时级 `24h`、微宇宙 `3d`、日尺度 `7d`）。
   - 智能体仅可见前两段；隐藏期 `model_selection` 仅宿主裁判可见；封存期 `validation` 与 `final_test` 由 SQLite `exposures` 表原子锁管控，**必须先完成 `validation` 方可解锁 `final_test`**。
2. **维度 2 · 任务留出与原生 LODO 零样本未见域**：进化全程仅使用 `train` 集合，未见站点/隔间与多域套件中的未见生态域（如 `bioreactor`）仅在进化结束后一次性执行 `ecogym evolve verify --holdout`。
3. **维度 3 · `@2` 物理单元严格零交集**（[`task/isolation.py`](../src/ecogym/task/isolation.py)）：`check_suite_physical_isolation()` 在套件加载与 `verify.py` 验收时强制四重校验——训练/留出、开发/封存、OOD 校准/选择期以及同侧跨任务 `(fit(A) ∪ uq(A)) ∩ ms(B) == ∅` 的物理培养孔 ID 严格零交集，阻断跨运行及 Mode B 跨任务制品的实体走私（V35 同步将 `LOADER_VERSION` 升级至 `"ecogym.loaders/6"`，因此 V35 起的新 `@2` 实跑不可与历史 V21–V34 `@2` 分数直接混比）。
4. **野外稀疏传感器逐目标/逐格独立准入（V29+V30）**（[`protocol/origins.py`](../src/ecogym/protocol/origins.py)、[`evaluation/scoring.py`](../src/ecogym/evaluation/scoring.py)）：
   - 当任务声明 `protocol.min_history_finite`（如 `aquatics.neon.lakes@1` 设为 `4`）时，`eligible_cells()` / `eligible_per_target()` 对每个 `(target, horizon)` 独立判定有效起点，不因单一缺测通道（例如叶绿素传感器离线）丢弃同期正常的水温与溶氧数据；`objective()` 仅在活跃计分格上重归一化权重。
   - `_guard_sparse_calibration_split()` 通过单调二分搜索（`leftmost_cut` / `rightmost_cut`）仅在 `calibration_fit | calibration_uq` 内部微调分割点，确保校准两折均具备足够有限样本，**绝不移动 `model_selection` 或封存期边界**。

### C4 评分公式、反事实探针、裁剪前诊断与成对统计检验矩阵

1. **有界对称 RMSE 技能与覆盖罚分**（[`evaluation/scoring.py`](../src/ecogym/evaluation/scoring.py)）：
   ```text
   skill_c = (RMSE_base,c - RMSE_model,c) / max(RMSE_model,c, RMSE_base,c)  ∈ [-1, 1]
   score_c = q_c * skill_c + (1 - q_c) * (-1.0)    # q_c ∈ [0, 1] 为该计分格有限预测覆盖率
   ```
   采用可加性块汇总结构 `BlockSums` 实现高效块重采样；总分为所有活跃计分格的加权均值。
2. **反事实探针与裁剪前物理诊断硬门控**（[`evaluation/probes.py`](../src/ecogym/evaluation/probes.py)、[`evaluation/gates.py`](../src/ecogym/evaluation/gates.py)）：
   - 支持有向干预（`expected_sign ∈ {+1, -1}`）与无关通道中性不变（`expected_sign = 0`）两类探针；对回合内恒定的处理变量（如微宇宙温/光/氮磷）实施历史同步扰动。
   - 单一真源 `GatePolicy` / `evaluate_candidate_gates()` 强制 fail-closed：v2 套件要求裁剪前物理违约率 `≤ 5%`、总体探针通过率达标（基准 `≥ 70%`，随在任表现自适应棘轮上移并封顶于 `CALIBRATED_PROBE_RATCHET_CAP = 0.90`），同时单独校验主动控制探针 `active_control_pass_rate` 与多域每组保底通过率（`AUTO_MIN_GROUP_PROBE_FLOOR = 0.50`），杜绝以“全静态预测刷高不变探针”或“牺牲某一领域换取均分”的投机行为。
3. **外循环成对统计采纳检验矩阵**（[`evaluation/suite.py`](../src/ecogym/evaluation/suite.py)）：

| 套件任务数 `K` / 配置 | 选用检验方法 | 置信区间与多重检验校正 | 采纳硬条件 |
| --- | --- | --- | --- |
| `K ≥ 8`（默认推荐） | `tasks_signed_rank` | 精确 Wilcoxon 符号秩 / Hodges-Lehmann Walsh 均值 95% CI | `delta > 0.005`（或确定性快通下 Holm-Bonferroni FWER `pareto_improvement` ≥ `0.001`）、Bonferroni 校正后单侧 95% 下界 `> 0`、任意单任务可信退化 `≤ task_cap (0.03)` |
| 显式声明 `t` 检验 | `tasks_t` | 成对 Student-t 95% CI | 同上 + 探针与物理诊断门控全部通过 |
| `3 ≤ K ≤ 7`（无 t 声明） | `stratified_bootstrap` | 预枢轴固定任务分层复本 + 块自助法 | 同上 |
| `K < 3` | `bootstrap` | 多层级日块自助法 | 同上 |

---

## 附录 D 全量最新实验法医账本与逐代逐任务对比

> **严格分口径声明**：以下区块严格按数据集版本、协议版本（最新 `@2 v2_disjoint` vs 历史 `@1` / `v1`）、探针口径与评测阶段（`model_selection` 隐藏期 vs `holdout` vs 封存 `validation`）隔离汇报，**不做跨口径混比**。最新 120 项 `v2_disjoint`（温室 `HEAD 423be42+` 30 模型 × 微宇宙 `@2` 物理孔隔离 30 模型）完整榜单、Train/Holdout/Strata 分榜与配对 Wilcoxon 检验详见 [`benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)。

### D0-V47 2027-01-02 Round-5 双账号 4 路 V46 实时法医账本与 V47 13 项根因闭环

> **法医口径与科学完整性声明**：以下全部指标直接提取自只读 SQLite 账本（`sqlite3 mode=ro&immutable=1`，零插值；全部 4 份 V46 `82d95bb` [`src_sha256 = a878b5d24d6a`，与 `main @ e058f2a` 保持 `src/` 0 字节差异] 账本均通过 `PRAGMA quick_check=ok`），覆盖双 Google Drive 账号（`jiezhousmile` `12:56–12:57 UTC`，`zhinsist` `13:03–13:04 UTC`）的 4 路活跃 PJLab 实跑（~9.5h / 23.0h）。全部历史 V45 / V44 / V42 目录在 `2027-01-02 02:48 UTC` 后均为 **0 新事件**；全部 4 路 V46 运行均仍在活跃演化中（**`verifications_in_ledger = 0`、`exposures = 0`**），因此**不向主 `README.md` 已验真留出表晋升任何 V46 分数**，本节仅作实时过程账本与根因归因。完整逐回合明细、源码法医与复现证据见 [`reports/v46-pjlab-live-forensic-audit-2027-01-02.md`](../reports/v46-pjlab-live-forensic-audit-2027-01-02.md)。

#### 1. 双账号 4 路 V46 (`82d95bb`) 实时实跑快照总账（全部 `RUNNING / UNVERIFIED`，`0` 宕机 / `0` SSE 误断 / `0` `infra_starved`）

| 账号 · 运行别名 / `run_id` | 套件 · 模式 · 硬件 | 快照（UTC）· 事件 · 进度 | 累计 Tokens（总 / 计费） | 仅训练集 `model_selection` 状态（**未留出**） | 现场确认 V46 生效项与新暴露 V47 根因 |
| --- | --- | --- | --- | --- | --- |
| `jie` · `v46_82d95bb_gh1_mode_b_gpu_c8_pjlab`<br>`evo:43c94c532009` | `gh@1` · Mode B L4 (`c=8`) | `12:56:37` · `457` evs · `running(r=0,ep=16,ad=0)` (`45` eps, `7` evos, `arts=0B`) | `116.54M` / `38.84M` | Seed `0.1405`；中继 Mode B `r1c 0.3795` / `r2a 0.3648` / `r2b 0.3360 (100% Pr)` 遭淘汰；纯 CPU `g1r1a` `r=0` `0.2381`（`r=1` 在跑） | 验证 `RC-2/3/4/11a/11b` 与 `auto_workspace_ratchet`；暴露 **`V47-RC-1,2,3,5,6,8,9,11`** |
| `jie` · `v46_82d95bb_lake1_mode_a_cpu_c16_pjlab`<br>`evo:610778cb9a82` | `lake@1` · Mode A 8 vCPU (`c=16`) | `12:57:28` · `544` evs · `running(r=4,ep=48,ft=72,ad=3)` (`49` eps, `8/8` evos ok) | `183.89M` / `59.37M` | Seed `0.0598` → `g1a 0.1037` (tpl `0.1219`, 快通解锁) → `g2a 0.1309 (8/8+)` → **`g3a 0.1311`** (`pareto_modularize`, `427L` 模块, `100%/100%/0%`)；G4 精英 `0.1372`；G5 局部 `#544` `0.1626` | 验证 `RC-2/3/10/11a`；暴露 **`V47-RC-4`**（`#311` 抹平 `598.8s` 限速补偿）与 **`V47-RC-7`**（49/49 饱和） |
| `zhi` · `v46_82d95bb_mc2_mode_b_gpu_c8_pjlab`<br>`evo:e6e3f3864dcd` | `mc@2` · Mode B L4 (`c=8`) | `13:03:52` · `578` evs · `running(r=3/10,ep=60,ad=0)` (`61` eps, `4` evos, `arts=0B`) | `177.45M` / `58.29M` | 仍留 `seed fc74fc10`（G0 `0.2383` / G3 池化 `0.2432`）；G1–G3 全因 `b1 (+0.04..+0.06)` vs `b2 (-0.01..-0.034)` 分裂被拒 | 验证 `RC-2/3/11a/11b/16`；暴露 **`V47-RC-9`**（0 训练工件）、**`V47-RC-10`**（`#486` JSON 截断崩溃+白烧 `#485` 裁判）与 **`V47-RC-7`** |
| `zhi` · `v46_82d95bb_gh1_mode_a_cpu_c16_pjlab`<br>`evo:be14a2d6bfbe` | `gh@1` · Mode A 8 vCPU (`c=16`) | `13:04:20` · `1,175` evs · `running(r=3,ep=110,ft=64,ad=3)` (`111` eps, `9/9` evos ok) | `325.69M` / `105.50M` | **3/3 连续采纳（100%/100%/0%）**：Seed `0.1539` → `g1a 0.1968` → `g2a 0.2381` → **`g3a 0.2397` (tpl `0.2385`, 非动作 HGBDT 残差栈)**；G4 S1 在跑 | 验证 `RC-2/3/11a/16`；独家暴露 **`V47-RC-12`**（`#1168/#1172` ZVP 丢弃锁死 G4 快通）、**`V47-RC-13`** 与 **`V47-RC-7`** |

#### 2. V47 五条文件隔离工作流全量 13 项根因闭环总览（`WS-A..WS-E`, `V47-RC-1..V47-RC-13`）

- **V47 封签基线**：基于 `main @ e058f2a` 划分 5 条零文件重叠工作流并完成跨工作流接缝集成（`38b6346`）与独立对抗验真闭环（`a5f14da`，`VERDICT=PASS`，0 P0 / 0 P1 / 0 P2；发行打标 **`5ddc5da`**，`EXPECTED_RELEASE_TAG = V47`，`EXPECTED_SRC_SHA = e68957fa5023`［`e68957fa5023e3f24d820d154025aa02082656e587167b511da63febe276d927`］），累计新增 **73** 项 V47 专项与接缝回归单测（含 `tests/test_v47_integration_seams.py` [9 项]），全仓 **`3,363` 项**单测全绿、`ruff check` 与 `validate_core_purity` 均为 `[]`，完整守恒 `INV-1/2/3/8/10`、`600/900/1200` 补偿不变式、`brief() <= 10,000` 字符与 Mode B IPC 硬上限：
  - **WS-A（`01e2414`：`broker`/`worker_main`/`judge`；15 项新单测）**：① **`V47-RC-1` [P0]** `_FairSlotQueue` 升级为需求驱动预留（`_bulk_headroom_demanded_locked` + `5.0s` 滞回窗 + `0.35s` 借用宽限），无高优流量时允许 `bulk` 满用 L4 2 槽并在分块边界立刻让位 `fast` 探针，根治 `in_use=1, capacity=2` 槽超时级联；② **`V47-RC-2` [P0]** 在所有槽位/预热锁/聚合等待 `finally:` 强制记时并阻断超时误计 `gpu_compute_seconds`，经 `_thread_gpu_timing_payload()` 向全部 `handle_judge_call` 与 `/v1/rpc` 出口（含 `WarmupCircuitBreakerOpen`/`Exception`）回传分离计时，`judge.py` 经 `_extract_rpc_warmup_wait_seconds()` 防止等待计入 `model_tool_seconds`；③ **`V47-RC-11` [P1]** `worker_main.py` 按规范因果通道掩码对目标分桶（`_group_targets_by_mask()`），Chronos-2/3 与 TiRex-2 同掩码多目标子集走 `joint_multivar`/`grouped_multivar`、异掩码单目标跨目标批打包（Chronos-Bolt 全目标单批），消除逐目标掩码 3× 串行降速并保持 `0.0` 泄漏与 `INV-1`。
  - **WS-B（`6072ab8`：`discovery`/`gateway`；12 项新单测）**：① **`V47-RC-4` [P0]** `discovery.include_discovery()` 全量合并 Discovery + Builder 限速/流式/队忙/宕机与解耦 GPU 计时字段，将 `throttle_compensated_seconds` 纳入 `had_split` 并执行与 `Gateway.compensated_seconds()` 同构的 `600/900/1200` 解耦补偿包络（根治 `lake1 #311` 抹平 `598.8s` 补偿）；② **`V47-RC-7` [P1]** `_THROUGHPUT_TRACKERS` 按活跃并发档位（`low <=2 / med 3..6 / high >=7`）分桶，经 `_UpstreamLimiter.mean_inflight_during()` 实时采样并按累计 `active_stream_seconds` 选主档位，高水位改用稳态中位数 + 尾部 `1.20*P25` 确认，彻底消除 `c=1..2` 进化器锁死 `c=8..16` 回合波次的虚假饱和（`lake1 49/49`）。
  - **WS-C（`c2c5635`：`agent`/`runner`/`tools`；11 项新单测）**：① **`V47-RC-5` [P0]** 为 Mode B 回合新增解耦 `gpu_tool_extension_cb`（上限 `min(0.40 * base_budget, 900.0s)`，优先抵扣 `warmup_wait_seconds` 再计 CUDA/MPS 耗时，Mode A / 纯 CPU / 棘轮零延寿）并写入 `episode_finished` 遥测，根治 Stage-2 GPU 回合 3/3 墙钟超时；② **`V47-RC-10` [P1]** `agent.py` 对单次 `MALFORMED_RESPONSE` JSON 截断提供严格有界（`<=2` 次、`>=60s` 剩余、按次 `stderr_offset`、非信号/非真崩溃）原地续跑恢复；`runner.py` 对全部 `_INFRA_INVALID_STATUSES` 跳过无用隐藏 `judge_steady` 与 `episode_scored`。
  - **WS-D（`2a4e532`：`loop`/`relay`；11 项新单测）**：① **`V47-RC-3` [P0]** 混合车道中和 `feasibility_dominates_incumbent` 词典序不对称并将全额 `1.0 * incumbent_voi_offset` 同步贯通 `_merge_split_lane_rankings` 与 `select_finalists`（仅作用于朴素模板在任，保留 V41 纯文档反加成与 `protected_fast_track_finalists`），根治 `gh1_b` 纯 CPU `0.220` 淘汰 `0.365/0.336` Mode B 胜者；② **`V47-RC-6` [P1]** `_select_bootstrap_frontier` 增设 `frontier_role="graduation_eligible"` 专席并由 `hard_grad_pool` 扫描全量已评硬门控记录，根治逐出唯一可毕业 `b3a`；③ **`V47-RC-12` [P1]** `_episode_attribution` 对纯 `zvp_compute_skip` 案例经真实 `paired_incumbent_episode` 归因（记 `zvp_attributed=True`，保留真实回合优先规则），现场回放即恢复 `gh1_a` `16/16 complete` 并解锁 G4 `auto_fast_track`。
  - **WS-E（`85b5ba7`：`evolver`；15 项新单测）**：① **`V47-RC-8` [P1]** `_project_hidden_runtime` 与运行时检查先剔除 `warmup_wait_seconds`，纯 Python 对照 `limits.total_seconds`，Mode B 活跃总耗时对照 `total_seconds + max_tool_extension + stage_warmup_reserve`（守恒 `12/origin & 4000 total` IPC 硬上限），消除 `634s > 315s` 误杀；② **`V47-RC-9` [P1]** 在 `0` 工件时即向 `list_model_tools()` 与 `brief()`（严守 `<=10,000` 字符）主动透传领域/库无关短面板表格训练推荐与零工件提醒；③ **`V47-RC-13` [P2]** 对齐 `check_candidate` 外循环探针目标上限 `CALIBRATED_PROBE_RATCHET_CAP (0.90)`，并令接力 stage `>=2` 将 `scalar_only` 对照真实在任而非 stage-1 基线。

### D0-V46 2027-01-02 Round-4 双账号 7 路 V45 实跑法医账本、GH1 Mode A 跨模型商留出通过、NEON 首次全站完结与 V46 18 项根因闭环

> **法医口径与来源**：以下全部指标直接提取自只读 SQLite 账本（`sqlite3 mode=ro&immutable=1`，零插值；全部 7 份新 V45 `d06a941` [`EXPECTED_SRC_SHA = a6a23b5aa9a9`] 账本均通过 `PRAGMA quick_check=ok`，另 8 个历史 `v44_*`/`v42_*` 目录自 Round-3 截止点 `2027-01-01 00:55Z` 后均为 **0 新事件**），覆盖双 Google Drive 账号（`jiezhousmile` 4 路 + `zhinsist` 3 路）截至 **`2027-01-02 02:52 UTC`** 的全量 7 路终态运行（3 路早期 Ink-Point 中止 + **2 路无条件留出 PASS ✅ [GH1 Mode A & MC2 Mode B]** + **2 路完结留出 `adopted=False` [NEON Mode A & GH1 Mode B]**，4/4 PJLab 均完整落盘 `verifications.tar.gz`）。完整逐代/逐复本拆解与 `RC-1..RC-18` 代码定位见 [`reports/v45-pjlab-live-forensic-audit-2027-01-02.md`](../reports/v45-pjlab-live-forensic-audit-2027-01-02.md)。

#### 1. 新晋 2 路 SQLite 验真独立 `R=4` 留出 PASS ✅（跨模型商双域复现，晋升主 `README.md`）

| 运行别名 / `run_id` | 终版 Harness · 接口 · 硬件 | 训练集与可靠性遥测 | `R=4` 独立未见留出（`#seq`, `16` exp） | 留出任务 1 明细 | 留出任务 2 明细 | 探针 / AC / 不变性 / 违约 |
| --- | --- | --- | --- | --- | --- | :---: |
| **`v45_d06a941_gh1_mode_a_cpu_c16`**<br>`evo:5b26627b9a97` (`zhinsist`) | `209f26ed5918` (G9a, 活跃模块 `causal_phase_features 289L + 60L` 测试) · PJLab `deepseek-v4.1-flash` · CPU (`c=16`) | **10/10 完（`15.19h` + `1.40h` HO = `16.58h`）**，`ad=6`，**`85/85` 训回合 & `21/21` 进化器 100% 洁净**，纯模板训 **`0.27173`**（刷新 Mode A 训峰值，`504.23M` tot / `153.25M` met） | **PASS ✅ (`#1389`)**：`0.17165 →` **`0.30080`**（**`Δ=+0.12914`**, CI **`[+0.09184, +0.16258]`**, **`9/9` 格全正**, 超专家 `0.2510` **`+0.050`**） | `Sonoma`：`0.13340 →` **`0.31556`**（**`Δ=+0.18215`**, CI `[+0.11196,+0.24280]`） | `Automatoes`：`0.20990 →` **`0.28604`**（**`Δ=+0.07613`**, CI `[+0.05616,+0.09471]`, 纯模板 `0.29001`） | **`100.0%` (`9/9`) / `100.0%` / `100.0%` / `0.0%`** *(vs `seed` `90%`)* |
| **`v45_d06a941_mc2_mode_b_gpu_c8_pjlab`**<br>`evo:1d5ca7a8452f` (`zhinsist`) | `8f905ed98b1e` (G5b, GAM-ARX + LightGBM `86e00910` + `adapt_artifact_on_history()`) · PJLab `deepseek-v4.1-flash` · L4 GPU (`c=8`) | **G0–G5 完（`19.75h` + `1.73h` HO = `21.48h`）**，`ad=2`，训 **`0.29557`**（`Δ=+0.01663*`, `4/4` 正, `100%/100%/0%`，3 工件 `1.17 MB`） | **PASS ✅ (`#1296`)**：`0.26179 →` **`0.29838`**（**`Δ=+0.03659`**, CI **`[+0.01223, +0.07107]`**, **`14/15` 格正**, 超全 27 项静态外部基线） | `B1_OOD_B`：`0.28935 →` **`0.31120`**（`Δ=+0.02185`, CI `[-0.01569,+0.06328]`, `Pr 93.75%`） | `B2_OOD_B`：`0.23423 →` **`0.28557`**（**`Δ=+0.05134*`**, CI **`[+0.01474,+0.11204]`**, **`Pr 100.0%`**） | **`96.88%` / `95.46%` / — / `0.0%`** |

#### 2. 严守口径的完结非 PASS 与 3 路 Ink-Point 中止账本（不计入主 PASS 榜）

| 类别与运行别名 / `run_id` | 接口 · 硬件（有效 `c`） | 进度与终态 | 实测指标与严格口径标签 | 核心工程里程碑与暴露根因 |
| --- | --- | --- | --- | --- |
| **首次全站 10/10 完结 · `adopted=False`**<br>`v45_d06a941_lake1_mode_a_cpu_c16_pjlab` (`evo:e3fdd6426d36`, `jie`) | PJLab · 8 vCPU (`c=16`, `dl=+23h`) | **10/10 完 (`15.10h`) + `R=4` HO 完 (`2.76h`, `#1145`)** | 终版 `G8a 4134dae51398`（**2 纯 AST 模块 `422L`**，`pred 707→431L`）：纯模板训 **`+0.16012`**；留出 `0.10418 →` **`0.14220`**（`Δ=+0.03801`, CI `[-0.00983,+0.08027]`, **`100%/100%/0%`**, `NEON_PRLA +0.05643*` PASS）— **`adopted=False (interval_crosses_zero)`** | 现场验证 V45 `NEON_TOOK` 零泄漏解锁；`NEON_TOOK` 纯模板 `rep2 0.1743` / `rep3 0.2089` 但 `rep1` 稀疏局部过拟合 `0.1054` 拉宽 CI（INV-8 诚实拦截）；留出 `c=16` Wave-1 16/16 `infra_starved` 耗 `82.81M` tok（`RC-15`）；暴露 `RC-10`/`RC-12`。 |
| **留出完结 · `adopted=False` (`RC-4` 铁证)**<br>`v45_d06a941_gh1_mode_b_gpu_c8_pjlab` (`evo:5bb999138c8c`, `jie`) | PJLab · L4 22.5G (`c=8`, `dl=+23h`) | **G0–G9 完 (`19.07h`, `#789`) + `R=4` HO 完 (`2.41h`, `#954`, `deferred`)** | 终版 `G5b 752291e196b0`（`chronos3_cov w=0.78` + `301L causal_series_ops`）：纯模板训 **`0.41489`**；留出 `0.18645 →` **`0.45782`**（`Δ=+0.27136`, CI `[+0.24626,+0.29785]`, `9/9` 正；`Sonoma 0.52429 [Pr 0.40]`, `Automatoes 0.39135 [Pr 0.75]`）— **`adopted=False (probe_gate_failed: Sonoma)`** | 创温室 Mode B 训练集与被动精度新高，双站均失守 `co2_to_temp_neutral` **直接现场实证为何 V46 `RC-4` 逐目标 `mask_future_columns` 不可或缺**；集中暴露 `RC-4`/`RC-5`/`RC-8`/`RC-11`/`RC-16`/`RC-17`/`RC-18`。 |
| **3 路早期 Ink-Point 中止**<br>`v45_lake1_a` (`fb87b771`) / `v45_gh1_b` (`7d388701`) / `v45_mc2_b` (`815ce731`) | Ink-Point · CPU `c=16` / L4 `c=8` | **G0 中止 (`04:42–05:11Z`)** | 0 计分 / 0 曝光 / 0 tokens；合计 `22` 次 `outage_started`、`19` 次 `131–135s` 假活恢复、`103` 次首轮 `infra_failed` — **`ABORTED / 切 PJLab`** | 100% 坐实 **P0 `RC-1`**（`QUOTA_RECOVERY_MAX_TOKENS=256` 较真实路由 `32,768` 小 `128×` 引发残余微额振荡，耗尽后三路同步静默）。 |

#### 3. V46 七工作流与跨层接缝全量 18 项根因闭环总览（`WS-1..WS-7`, `RC-1..RC-18`）

- **V46 封签基线**：代码基线 **`a302101`**（发行打标 **`b481d76`**）· `EXPECTED_SRC_SHA = a878b5d24d6a`（`a878b5d24d6a7be425b97d4e57aa6d22144c69cad759d162f4dcb609d9c8a1ec`）· 全仓 **`3,290` 项**单测全绿（零领域/外部库硬编码、`brief() <= 10,000` 字符与 `INV-1/2/3/8/10` 全面守恒）：
  - **WS-1（`fe24644`：`providers`/`lifecycle`/`gateway`/`agent`/`runner`）**：闭合 `RC-1` [P0]（`32,768` 探活预授权对齐 + `120→900s` 跨宕机振荡退避与累计 `_since` 保持）、`RC-2` [P1]（本地队忙与上游饥饿隔离 + `210→420s` 慢流队等 + 语义 SSE delta 防误断 + 高水位抗尖峰，严守 `600/900/1200` 补偿不变式）与 `RC-3` [P2]（脱敏 `1024B` `stderr_tail` 落账）；
  - **WS-2（`3c9ccb1`：`client_shim`/`broker`/`worker_main`）**：闭合 `RC-4` [P1]（一等逐目标 `mask_future_columns` 映射与单次 GPU 预热共享缓存，`INV-1` `max_diff=0.0`）与 `RC-5` [P1]（`_FairSlotQueue` 三级优先级公平调度、2s 执行底线守卫与 `warmup_wait_seconds` 分离）；
  - **WS-3（`d0472ef`：`evolver`）**：闭合 `RC-6` [P1]（非破坏性模块文件级覆写 + `module_load_errors` 透传）、`RC-7` [P0/P1]（库无关 `short_panel_advisory` + 零工件提醒）、`RC-8` [P1]（引导 `action_policy`/`auto_action_monotonicity` 优先于 `control_blind=True`）、`RC-9` [P1]（`base: seed` 反伪装与近克隆/被拒孪生拦截）与 `RC-11b` [P2]（有界宿主机 GPU 工具时长扩展 `min(gpu_s, 0.35*base, 900s)`）；
  - **WS-4（`3b2e300`：`loop`/`relay`/`suite`）**：闭合 `RC-10` [P1]（模块树感知 `_candidate_fp_keys` 跨分支判重）、`RC-11a` [P2]（全路径 `budget_seconds` 遥测与 Mode B Stage-1 前置配额 `0.60`/`0.45`）与 `RC-12` [P2]（经 2,000 次/格蒙特卡洛验真 `INV-8` 假阳率 `<= 0.0185` 的 `pareto_probe_repair` 容噪路径）；
  - **Wave-2 跨工作流接缝 A–D（`c3030a8`）**：统一 `modules_tree_digest()` 与取消/崩溃路径遥测（Seam A）、全链路分离 `warmup_wait_seconds` 与 `model_tool_seconds` 并修复 `broker._session_scope` 嵌套泄漏（Seam B）、补齐逐目标掩码文档与 `module_runner.py` Mode B 不变性桩（Seam C）、验证 `stderr_tail` 账本与崩溃进化器兼容（Seam D）；
  - **WS-5（`4a6b2f3`：`worker_main`）**：闭合 **`RC-13` [P0]**（133 键 `_ECOGYM_TABULAR_META_KEYS` / 138 键 `_PYTABKIT_STRIP_KEYS` / 144 键 `_ECOGYM_NON_PYTABKIT_STRIP_KEYS` 规范剥离 + MRO `_filter_init_kwargs` 与 `VAR_KEYWORD` 非标量守卫，彻底打通 `RC-8` 在真实 LightGBM/XGBoost 的执行路径）；
  - **WS-6（`dddbb3c`：`gates`/`evolver`）**：闭合 `RC-14` [P1]（`blend_failed_probes` 持久化展示 + 领域无关 `role="environment"` 已知未来前缀策略估计）、`RC-16` [P1]（`deterministic_full_suite` 消除非朴素全套件 `0.10` 抖动松弛提前阻断注定失败的探针退化提案）与 `RC-18` [P2]（Mode B GPU `collect()` 超时 `540–720s` 解耦 `cpu_count<=4`）；
  - **WS-7（`1c012db`：`loop`/`verify`）+ Wave-3 接缝（`18f25c3`）**：闭合 `RC-15` [P1]（`verify_holdout` 接入共享 `resolve_dispatch_concurrency` 自适应滑窗 + Wave-1 错峰防饥饿）与 `RC-17` [P1]（Mode B 快通 GPU 并发钳位 `_fast_track_worker_limit` + `speedup_ratio` 剔除 `warmup_wait_seconds` 与冷热 `model_cache_misses` 不对称，并同步齐平 `evolver._verified_runtime_speedup()` 与 `_collect_inspect_timeout_seconds()` GPU 池容量链）；
  - **对抗验真闭环（`a302101`，VERDICT=PASS，0 P0 / 0 P1 / 0 P2）**：闭合并发多门配额振荡竞态（`outage_was_quota` + 原子 `quota_recovery_state` + 锁内 `_active_outage_is_quota` + `QUOTA_FLAP_WINDOW_SECONDS`）、消除 `deterministic_full_suite` 组底线分叉实现 `screen == outer` 精确 1:1 对等、支持 OpenAI Responses `response.*.delta` 字符串增量、`evaluate_pareto_probe_repair` 失闭 `bool` 守卫及 `_MODEL_HF_FALLBACK_INFO` / `ECOGYM_ACQUIRED_MODELS_DIR` 全仓测试隔离。

### D0-V45 2027-01-01 Round-3 跨夜 11 路实跑法医账本、V42 MC2 双模留出通过、24h 生命周期与 V45 根因闭环

> **法医口径与来源**：以下全部数字直接提取自只读 SQLite 账本（`sqlite3 mode=ro&immutable=1`，零插值，快照截止 `2027-01-01 00:55 UTC`，覆盖双 Google Drive 账号 `jiezhousmile@gmail.com` [5 目录：4 路 `evo:*` + 1 路预检阻塞] 与 `zhinsist@gmail.com` [4 目录：6 路 `evo:*`] 共 **11 路运行**，全部 9 份有效 SQLite 库均通过 `PRAGMA quick_check=ok`），并对照 `main @ 2e8cfcd`（V44 `EXPECTED_SRC_SHA = cece072cdd1d`）完成 V40–V44 生命周期代码考古。完整逐条法医拆解与 `LC-1..LC-8` 代码定位见 [`reports/v44-v42-overnight-forensic-audit-2027-01-01.md`](../reports/v44-v42-overnight-forensic-audit-2027-01-01.md)。

#### 1. 两路新完结 SQLite 验真独立留出 PASS ✅（晋升主文档，保留 V34/V39/V40 顶部峰值）

| 运行别名 / `run_id` | 终版 Harness · 模式 · 硬件 | 训练集与可靠性遥测 | `R=[4,4]` 独立未见留出（`#seq`, `16` exp） | `B1_OOD_B` 明细 | `B2_OOD_B` 明细 | 探针 / AC / 不变性 / 违约 |
| --- | --- | --- | --- | --- | --- | :---: |
| **`v42_25ff9a3_mc2_mode_b_gpu_c8`**<br>`evo:057f3c410ae0` | `319080414de5` (G4b, `TabM a76f0261`, `action_policy_enforced=True`, `w=0.20`) · L4 GPU (`c=8`) | 10/10 完（`13.72h`），**`100/100` 回合 ok、`0` `mt_err`**，训 `0.30376` ep / `0.30146` FT（`557.77M` tot / `75.91M` met） | **PASS ✅ (`#1319`)**：`0.24727 →` **`0.31182`**（**`Δ=+0.06455`**, CI **`[+0.04047, +0.09571]`**, **`15/15` 格全正**） | `0.29173 →` **`0.32644`** (`+0.03471`, **`4/4` `kept_start=True`**) | `0.20281 →` **`0.29720`** (**`Δ=+0.09439`**, CI `[+0.06048,+0.13411]`, 超 V40 A `0.26554` **`+0.0317`**) | **`100.0%` (`30/30`) / `100.0%` (`21/21`) / `100.0%` (`9/9`) / `0.0%`** |
| **`v42_25ff9a3_mc2_mode_a_cpu_c12`**<br>`evo:80aa4779a21f` | `eab57556641b` (G6b `pareto_modularize`, **5 真实活跃 `modules/` `570L` + `174L` 测试**) · CPU (`c=12`) | 10/10 完（`8.79h`），`64/65` ok（SSL `#635/#636` 73s 自愈），训 FT **`0.30556`**（`500.10M` tot / `67.53M` met） | **PASS ✅ (`#1010`)**：`0.25463 →` **`0.28894`**（**`Δ=+0.03431`**, CI **`[+0.00022, +0.07683]`**, `14/15` 格正） | `0.27436 →` **`0.31266`** (`+0.03830`, `r1` 保全 5 模块夺 `0.36254`, `viol=0.0075`) | `0.23489 →` **`0.26522`** (**`Δ=+0.03032*`**, CI `[+0.00294,+0.05801]`, `100%/100%/0%`) | **`96.88%` (`29/30`) / `95.46%` (`20/21`) / `100.0%` (`9/9`) / 决策门 `0` 违约** |

#### 2. 严守口径的非 PASS / 留出未完结 / 跨夜 V44 运行与现场验证记录（仅归档，不计入主 PASS 榜）

| 类别与运行别名 / `run_id` | 部署版本 · 硬件 | 终态与耗时 | 实测指标与严格口径标签 | 关键工程里程碑 / V43–V44 现场验证成效 |
| --- | --- | --- | --- | --- |
| **完结留出 · 未采纳**<br>`v42_gh1_mode_b` (`evo:b31b92bcc704`) | V42 `29ef681eb20a` · T4 2 vCPU (`c=8`) | `wall_clock_deadline` (`15.65h`, 剩 `8.34h`) + `R=4` HO (`#886`) | `0.22296 → 0.24258`（`Δ=+0.01963`, CI `[-0.01304,+0.05069]`, `Sonoma 0.26937 [+0.03320*]`, `100%/100%/0%`）— **`adopted=False (interval_crosses_zero)`** | 留出结束 `+2s` 触发同 VM 续滚 `evo:5112b7ef0a3f`（`#888`, 12s 复用 G0），但实锤 **`LC-3`**（在 18h 旧 VM 设出 **`vm_born+42.0h`** 死线）。 |
| **10/10 完结 · 留出待恢复**<br>`v42_gh1_mode_a` (`evo:e426b4e58e8b`) | V42 `29ef681eb20a` · 8 vCPU (`c=12`) | **10/10 完结** (`#1688`, `15.53h`)；留出 `3× complete=False` | 终版 `5436ddbdee3f`（5 采纳，`27/27` 进化器 ok，`112/113` 训回合 ok）：纯模板训 **`0.0000 → 0.25752`**（`TheAutomators 0.3515`, `Croperators 0.2874`, `100%/100%/0%`）— **留出 `complete=False`（共享账户 `429` 中断，充值后可经 `verify.py:2212-2248` 无损重跑）** | 建成全仓最完整 **7 个真实活跃 `modules/`（`596L` 实现 + `270L` 测试）**（`exog_state_features 188L`, `oof_convex_stack 121L`, `drift_adaptive_recency 98L`, `unit_semantics 68L`, `phase_profile_blend 62L`, `control_path_fill 30L`, `recency_weights 29L`），`pred 988→868L`；中断前首波已有 `5436ddbd` 2 回合锁分 `0.2913/0.2990` 被 144 回合重试风暴覆盖（`LC-1`）。 |
| **V44 · `FAILED / UNVERIFIED`（可续跑）**<br>`v44_mc2_mode_b` (`evo:8cdf6ca24701`) | **V44 HEAD** `cece072cdd1d` · L4 (`c=8`) | `evolve_failed` (`#802`, `6.46h`, `meta +13.1m`, `429 quota`) | G2b `e54720ad` 仅 2 代即达 **`0.32000` 训回合 / `0.31799` FT**（`B2_OOD_A 0.3754`, `TabM e9655a4b` `w=0.20`），`exposures=0` — **`FAILED / UNVERIFIED`** | 现场验证 **V44 `PF2-1`**（零 0B Chronos 桩、`storage_scope` 准确）、**V43 `PF-1`**（`0` `mt_err` / `1,086.5s` GPU）与 **V43 WS-2**（`#439` 63 bash 熔断）；暴露 `LC-1`/`LC-2`/`LC-7`/`B5`/`B8`。 |
| **V44 · `FAILED / UNVERIFIED`（可续跑）**<br>`v44_mc2_mode_a` (`evo:66a71cc5a873`) | **V44 HEAD** `cece072cdd1d` · 8 vCPU (`c=16`) | `evolve_failed` (`#499`, `5.81h`, `meta +17.1m`, `429 quota`) | G7a `880cdf75`（6 采纳，`28/28` 回合 ok）达 **`0.29239` FT**，含 **2 真实活跃模块（`410L`：`event_path_stats 234L`, `panel_stream 176L`）**，`exposures=0` — **`FAILED / UNVERIFIED`** | 实证 G8 VOI `2/2` 模块活跃 `errors={}`；暴露 `LC-1`/`LC-2`/`LC-7`、`B4`（G4a `pareto_modularize` 误判 `REFUTE`）与 `B6`（9.1× 运行陡降致 `submit_full` 24 样本探针超时）。 |
| **V44 · `FAILED / UNVERIFIED`（可续跑）**<br>`v44_gh1_mode_b` (`evo:99560f9bca6b`) | **V44 HEAD** `cece072cdd1d` · T4 2 vCPU (**`c=4`**) | `evolve_failed` (`#203`, `6.47h`, `meta +17.9m`, `429 quota`) | G0 完 + G1 S1 3 候选 `100%/100%/0%`（`d8017f1d +0.1822`, `4/4` 正），`exposures=0` — **`FAILED / UNVERIFIED`** | 现场验证 **V43 `PF-4`**（T4 G0 超时率 **`42.9% → 0.0%`**）、**V44 `NR-1`**（`#194` Chronos 全系列解锁）与 **V43 `PF-5`**（`+17.9m` 退出）；暴露 `LC-1`/`LC-2`、Bootstrap `IUACAAS` 塌陷、`granite-tsfm` 预检与并发标签漂移。 |
| **V44 · 预检阻塞**<br>`v44_lake1_mode_a` *(无 `run_id`)* | **V44 HEAD** `cece072cdd1d` · 8 vCPU (`c=16`) | `0.00h`（`0` 事件，`runs=[]`） | `NEON_TOOK` `ProtocolError`（`fit_origins=9<60, uq_rows=7<30`）阻塞 **5 套件** | 触发 V45 WS-3 零泄漏稀疏分区根因闭环（锁定全局 `validation`/`final_test`，仅局部调整晚部署站点 `fit_end`）。 |

#### 3. `<24h` 提前终止、24h 自动续跑与 V45 四工作流闭环总览（`WS-1..WS-4`）

- **为何不到 24h 失效 & 自动续跑是否失效**：3 路活跃 V44 均死于 `2026-12-31 ~18:00–18:32Z` 共享账户 **`429 quota_exceeded`** 叠加 `LC-1`（16-token `ping` 探测误获 HTTP 200 绕过 180m `outage_started`）与 `LC-2`（Colab `--no-auto-resume` + Cell 4 保活忽视 `service_down` + 15m 退出）；`auto_rollover` 触发器本身 **2/2 有效触发**（`#860`, `#888`），但端到端 24h Colab 存在 **8 项实存缺陷（`LC-1..LC-8`）**。
- **V45 闭环映射（代码提交 `d06a941` · `EXPECTED_SRC_SHA = a6a23b5aa9a9`［`a6a23b5aa9a9cebf4cf94679601c0605575effbf2203c703aee52e151f55528e`］· 全仓 `3,204` 项单测全绿）**：
  - **WS-1（`gateway`/`providers`/`lifecycle`/`verify`/`loop`/`service`）**：闭合 `LC-1`（429 JSON 体配额分流 + 真实探活禁绝 16-token 假活 + `verify_holdout` 跨作业熔断保护已锁分回合）、`B8`（饥饿暂停轮次）、`LC-3`（`vm_born_ts`/`vm_hard_cap_hours`/`min_rollover_vm_hours` 死线钳位与旧 VM 延后滚动）、`LC-4`（`deadline_relay_checkpoint` 干净转 `wall_clock_deadline`）、`LC-5`（活跃轮次 `wall_seconds` + 合理 `c=4` 波次下界）、`LC-6a/b/c` 与 `LC-8`；
  - **WS-2（`harness/modules`/`evolver`/`experience`/`playbook`/`tools`/`acquire`）**：闭合 `#64 #3`（单模块故障隔离不吞错丢弃有效兄弟模块）、`#65 B5`（`harness_modules` 导入符号 AST 校验与宽泛 `except` 告警）、`#65 B4`（通过的 `pareto_modularize` 兄弟免判 `INEFFECTIVE_NOOP`/`REFUTE`）、`#64 #4`（冷启动单任务塌陷诊断）、`#65 B6`（`submit_full` 24 样本探针超时比例缩放与陡降预警）与 `#64 #5`（`granite-tsfm` 下载前 ABI 预检）；
  - **WS-3（`protocol/partitions` + `colab/*.ipynb` + `build_colab_release.py`）**：闭合 `NEON_TOOK`（零泄漏稀疏分区一次性解锁 5 套件）、`LC-2`（Cell 4 `service_down`/`quota_exhausted` 有界保活自动 `/resume`）、`LC-3`（23h VM 死线钳位、L4/T4 通用安全上限与延后滚动提示）、`LC-6d`（公网隧道主动 HTTP 探活 + 启动 HTTP 400 解码并 `INIT_SYNC`）与 `#64 #6`（真实硬件降并发标签）；
  - **WS-4（文档与法医报告）**：晋升两路 V42 MC2 留出 PASS、严守非 PASS/未验证口径并沉淀全量 11 路 Round-3 法医审计报告。

### D0-V42 2026-12-31 双账号 7 路 V40/V42 实跑法医账本、V40 MC2 Mode A 留出通过与 V43 根因闭环

> **法医口径与部署边界**：以下全部指标直接提取自只读 SQLite 账本（`mode=ro&immutable=1`，零插值；Round-1 快照 `2026-12-31 06:51–06:56 UTC` 覆盖 7 库，Round-2 增量快照 `2026-12-31 10:12:10–10:12:19 UTC` [`+3.34h`] 覆盖 4 路持续更新的 V42 账本，全库均通过 `PRAGMA quick_check=ok`）。截至 `10:12Z`，**两账号均尚无任何 V43（`0e8a2ad`）实跑、自动续滚（`ri>=1`）或新的 `holdout_verified` 通过**；3 路 V40（`868a1f9`, `390cfa157760`）保持 `06:51Z` 终态，4 路 V42（`25ff9a3`, `29ef681eb20a`）中 3 路仍为 `RUNNING`（`exposures=0`）、1 路（`v42_gh1_mode_b`）于 `09:41Z` 完结进化进入在线留出验证（`LIVE HOLDOUT`, `exposures=10`, `0` `holdout_verified`），均仅作过程里程碑归档，不替代已完结的独立留出冠军。完整逐代逐回合明细、Round-1/Round-2 去重矩阵与 V43/V44 闭环详见 [`reports/v42-v40-7runs-forensic-audit-2026-12-31.md`](../reports/v42-v40-7runs-forensic-audit-2026-12-31.md)。

#### 1. Round-1（`06:51–06:56Z`）Post-16:19Z 双账号 7 路实跑总账（3 路 V40 + 4 路 V42）

| # | 运行别名 / `run_id` | 队列 · 套件 · 模式 · 硬件 | 状态与耗时（UTC） | 训练集关键进展 | 独立留出状态（`exposures`） | 核心里程碑与暴露根因 |
| :-: | --- | --- | --- | --- | --- | --- |
| 1 | **`v40_mc2_mode_a`**<br>`evo:6acc1bd3205b` | V40 `868a1f9` · `mc@2` · Mode A 8 vCPU (`c=12`, `ri=0`) | **FINISHED 10/10** (`9.75h` 活跃 + `6.01h` 空转) | **7 采纳**：`0.2243 →` **`0.3124`** (FT det, `96.88%/95.46%/0%`) | **VERIFIED PASS ✅ (`#904`, `R=[4,4]`, `16` exp)**：`0.2806 →` **`0.3172`** (`+0.0366`, CI `[+0.0093,+0.0571]`, **`100%/100%/0%`**, `15/15` 正, **`B1 0.3689`**) | 首个实跑 `pareto_modularize` (`319L` `segment_layout`, `-33.9%` 原始 LOC / `-35.3%` 非空行) + `loaders/6` `B1_OOD_B` 新高；潜伏 `_design_row` 广播错在 G9 VOI 与 3/4 留出 `B2` 触发（V43 RC-G）。 |
| 2 | **`v40_mc2_mode_b`**<br>`evo:149d0663af20` (`ri=1`) | V40 `868a1f9` · `mc@2` · Mode B L4 (`c=8`) | **FINISHED 4/4** (`6.07h` + `2.53h` 空转 L4；`15:06Z` 后 `0` 新事件) | `0/4` 采纳（`0.3139` 持平，`806→983L`，`0` 模块） | **INCOMPLETE (`#1107`)**：`4× predictions_unavailable`；`R=4` 种子均值 **`0.3314`**（`B1 0.3578`, `B2 0.3049`） | 空烧 `2.53h` L4（V43 PF-5）；`#881` 记录 TSFM 预热非确定性（`0.6187` vs `0.5683`）；`#1107`/`#749`/致盲已在 V42 修复（AF-2..4）。 |
| 3 | **`v40_gh1_mode_b`**<br>`evo:380195cc630d` (`ri=1`) | V40 `868a1f9` · `gh@1` · Mode B T4 (`c=8`) | **STOPPED** G1 中途 (`10.30h`, `#926` `17:46Z`) | G0 崩塌 `0.3285 → 0.1913`（`86,595` `mt_err`, 8/8 探针 fail）；G1 局部快筛健康 `0.3101→0.3139` | 无新留出（父 `f36b0d8f` 已 PASS `0.2926`） | G1 局部健康反证崩塌源于全长 FP32 预热超时；T4 FP16 + 分块预热已在 V42 闭合（AF-1）。 |
| 4 | **`v42_mc2_mode_a`**<br>`evo:80aa4779a21f` | V42 `25ff9a3` · `mc@2` · Mode A 8 vCPU (`c=12`, `ri=0`) | **RUNNING (G6)** (`4.48h`, `0` TO) | **2 采纳**：G5b (`7e40fe23`) FT **`0.2780 → 0.2993`** (`+0.02132`, `4/4` 正, `98.44%/97.73%/0%`) | `RUNNING` (`exposures=0`) | **首个 3 活跃模块组合（`283L`：`panel_discovery`/`resid_boost`/`act_path`）** + V42 无致盲 `REFUTE` 验真 (`#626`)；实锤 `scaffold_module` root 权限缺陷（RC-B）与 `schema_token_hardcoding` 误报（RC-F）。 |
| 5 | **`v42_mc2_mode_b`**<br>`evo:057f3c410ae0` | V42 `25ff9a3` · `mc@2` · Mode B L4 (`c=8`, `ri=0`) | **RUNNING (G5)** (`8.53h`, `84` 回合, **`0` FT**) | **2 采纳**：G4b (`31908041`) **`0.2901 → 0.3038`** (`+0.01366`, tpl `0.3015`, **`100%/100%/0%`**, TabM `0.20`) | `RUNNING` (`exposures=0`) | `3.7h` `seed` 停滞（RC-E）；P0 `forecast_tsfm_batch` HTTP 500（10 回合，PF-1）+ `use_raw_history=True` 稀释探针倒挂（RC-A）+ 14L 样板模块误计分（RC-B）。 |
| 6 | **`v42_gh1_mode_a`**<br>`evo:e426b4e58e8b` | V42 `25ff9a3` · `gh@1` · Mode A 8 vCPU (`c=12`, `ri=0`) | **RUNNING (G2 S2)** (`4.51h`, `34` 完/`1` token 耗尽) | `0` 采纳：G1 `615be762` `0.2266`（tpl **`0.2084`**, `7/8` 正, `100%/100%/0%`）被单任务否决；G2 `r1c` `0.2129` (`2.7×` 加速) | `RUNNING` (`exposures=0`) | 违约复用 G0 `seed` 单任务否决强模板（`#507`, RC-E）；659 次 bash / 58.56M tokens 未熔断死循环（`#495`, RC-D）；死代码 `exp-gbdt` 标签与单位串误报（RC-F）。 |
| 7 | **`v42_gh1_mode_b`**<br>`evo:b31b92bcc704` | V42 `25ff9a3` · `gh@1` · Mode B **2 vCPU 12.7G T4** (`c=8`, `ri=0`) | **RUNNING (G2 40/40)** (`12.82h`, **`29` TO/`2` TLA**) | **1 采纳**：G1 **`0.2217`** (`+0.0984`, `100%/100%`)；G2 40/40 实时均分 **`0.2288`** (`8/8` > `0.2145`) | `RUNNING` (`exposures=0`) | **V42 T4 FP16 实证 `0` `mt_err`/`0` 熔断**；2-vCPU + `c=8` 致 `36.0%` 失败与 `89%` GPU 闲置（PF-4）；3/3 样板死模块（RC-B）、Track-2 硬编码全列名（RC-C）、TabPFN 离线报错（PF-2）与局部探针/棘轮超时（PF-3）。 |

#### 2. `v40_868a1f9_mc2_mode_a_cpu_c12`（`evo:6acc1bd3205b`）`R=[4,4]` 独立留出详表与 `pareto_modularize` 里程碑

- **模块化实跑里程碑**：G9b（`e73ef3bf`, `#675`）为本项目**首个经 SQLite 验真的 `pareto_modularize` 正式采纳**：抽取 `319L` 真实活跃模块 `modules/segment_layout/impl.py`（配套 `123L` 列名/置换不变性契约测试），将主模板 `predictor.py` 由 `640L` 压缩至 `423L`（`-33.9%` 原始行 / `-35.3%` 非空行）；G10b（`1c6b0d12`, `#692`, `510L + 319L` 模块）叠加时距堆叠直预测头 + 跨目标池化 + 样条残差，在 4 训任务上达 **`0.3124`**（`4/4` 正，`96.88%/95.46%/0%`）。
- **`R=[4,4]` 独立未见留出明细（`seq=904`, `1c6b0d12` vs `fc74fc10`, `status="verified"`, `complete=True`, `adopted=True`）**：

| 留出任务 / 指标 | `seed` (`fc74fc10`) | `final` (`1c6b0d12`) | `Δ` | 95% CI | 复本明细（`final` `R=4`） | 探针 / AC / 不变性 / 违约 |
| --- | ---: | ---: | ---: | --- | --- | :---: |
| **`B1_OOD_B`** | `0.31914` | **`0.36888`** | **`+0.04974`** | `[+0.02660, +0.08112]` | `[0.3735, 0.3830, 0.3606, 0.3585]` | `16/16` · `11/11` · `5/5` · `0.0%` |
| **`B2_OOD_B`** | `0.24208` | **`0.26554`** | **`+0.02346`** | `[-0.03134, +0.05603]` | `[0.2635, 0.2635, 0.2635, 0.2716]`† | `14/14` · `10/10` · `4/4` · `0.0%` |
| **总体均值** | **`0.28061`** | **`0.31721`** | **`+0.03660`** | **`[+0.00932, +0.05713]`** | **`15/15` 目标×时距格全正**（`h=1 +0.03279, h=2 +0.03084, h=3 +0.04617`） | **`100.0%` (`30/30`) / `100.0%` (`21/21`) / `100.0%` (`9/9`) / `0.0%`** |

> *同口径透明注*：`v40_mc2_mode_a` 以 `B1_OOD_B = 0.36888` 刷新最新零泄漏 `ecogym.loaders/6`（`V35–V40`）单项纪录（超越 V39 Mode B L4 `0.3534`、V40 Mode B `R=4` `0.3578` 与 V39 Mode A `0.3485`），而 V34 Mode A（`8142e490`, `B1 0.3820` / 总体 `0.3355`）仍保持总体留出历史峰值。`†` `B2_OOD_B` 前 3 个 `kept_start` 复本（`0.2635`）在首行 `log_total_density` 为 NaN 的流式起点触发潜伏 `_design_row` 广播异常 `(32,)(33,)`（已在 V43 RC-G 通过 `error_elimination_tiebreak` 与 `triage.md` 异常汇总根治）。

#### 3. `HEAD faa40e3` + V43 架构根因闭环总览（`WS-1..WS-5`）

- **`faa40e3`（Mode B TSFM 基础设施 6 项限幅全解除）**：协变量上限 `10→32` + 活跃同行目标优先 + 死目标剔除、9 分位均值 `0.1..0.9`、宽稳健毛刺守卫 + 独立 `fit_min` 非负零守卫、逐起点因果配对插补 + 100%-NaN 省略、分段屏障感知漂移/锯齿滤波、T4 `including_emulation=False` + TiRex-2 完整对齐。
- **V43 五大工作流闭环（闭合全部 `PF-1..PF-5` 与 `RC-A..RC-G`）**：① **WS-1**：Chronos 异构键批分组（零 HTTP 500）、分段面板 `valid_lengths` 裁剪 + 缓存 `10/11/12` + 自定义 `future` 隔离、离线 TabPFN `repo_id`/本地 `.ckpt` 优先/`sandbox_py` 环境变量与 HF 符号链接真实体积统计；② **WS-2**：外生零进展 Shell 循环熔断（`60`/`120` 轮）、`quadratic_probe` 纯 Python 拟合上限 + Mode B `180s` 棘轮升级宽限与日志、`walk_forward/1` `error_elimination_tiebreak` 稳健去错平局采纳；③ **WS-3**：宿主写入归属同步 `_sync_workspace_ownership`、AST 样板与僵尸死模块硬拒、纯 `pareto_modularize` 判重豁免、Track-2 自定义制品静态纯净度 + 黑盒列名置换不变性检验、`antipatch.py` 去噪 + 不变性通过抑制误报 + 常量死分支机制裁剪、`triage.md` 在任异常汇总与低核终检超时平滑扩展；④ **WS-4**：新跑/滚动全硬件感知并发（`cpu_count`/`ram_gb`/`gpu_tier`）、80/20 联合 FWER 守恒的 `deterministic_template_beats_seed_agent` 有原则 `seed` 逃逸、零违约候选 `task_cap` 排除违约在任回合、样板模块计分封堵；⑤ **WS-5**：Colab V43 同步、`POST_FINISH_HOLD_HOURS=0.25`（15m 宽限）与空闲 GPU 释放、Cell 3/4 CPU 感知并发与动态版本横幅，以及全套文档与法医报告升级。

#### 4. Round-2（`2026-12-31 10:12Z`, `+3.34h`）4 路 V42 实时进展与 V44 根因闭环（`WS-A..WS-D`）

| # | 运行别名 / `run_id` | 账号 · 套件 · 模式 · 硬件 | 进度演进（`06:51Z → 10:12Z`） | 训练集分数增量（`06:51Z → 10:12Z`） | 独立留出状态（`exposures`） | Round-2 关键突破与新暴露根因 |
| :-: | --- | --- | --- | --- | --- | --- |
| 1 | **`v42_mc2_mode_a`**<br>`evo:80aa4779a21f` | `jiezhousmile` · `mc@2` · Mode A 8 vCPU (`c=12`) | `G6 (#650)` → **`RUNNING G10 (#784, +134)`** (`7.82h`, `ad 2→3`, `ft 36→84`, `51.22M` 计费 tok, `0` TO/infra) | `0.2993 →` **`0.3056`**（**G6b `eab57556` 经 `pareto_modularize` 采纳，`Δ=+0.00625`，CI `[-0.00071,+0.01161]`，`4/4` 正，`98.44%/97.73%/0%`**） | `RUNNING` (`0`) | **5 个真实活跃 `modules/`（`570L`，`predictor.py 715→614L`）**经 G9 VOI `#758` 验真 `5/5` 活跃（`mean_over=-0.000135` 保持快通）；G9 VOI 暴露 3 项潜伏在任缺陷（`#732` `max_gap=0`、`#750` `detect_inoc`、`#733` CV/forecast）；`pareto_modularize` 跨层门控失配与 `scikit-learn` 拒收（`PF2-3`）。 |
| 2 | **`v42_mc2_mode_b`**<br>`evo:057f3c410ae0` | `jiezhousmile` · `mc@2` · Mode B L4 22G (`c=8`) | `G5 (#1042)` → **`RUNNING G9 (#1106, +64)`** (`12.01h`, `ad 2→2`, **`ft 0→48`**, `arts 2→7`, `62.61M` 计费 tok, `0` TO) | 持平 **`0.3015`** FT / `0.3038` 回合（G4b `31908041`；G5–G8 `0` 采纳，G8 消融证实 TabM `a76f0261` 在 `B2A` 仍有益） | `RUNNING` (`0`) | **P0** 宿主机未挂载 HF 缓存注册致离线 Chronos-2 失败（`#1088`，`PF2-1`）+ 自定义训练器错序致 `zeroshot_finite_rate=0.0`（`#1090/#1094`，`NR-7a`）；**P0** 3 个短面板序列网（`pre→uq` 掉 `+0.118..+0.125`）`safe=True` 却在 **12/12 隐藏任务退化**（`PF2-2`）；误反驳 `exp-control_monotonicity`（`NR-3`）；`2.43 IPC/origin`（`NR-4`）；`"event"` 误报（`PF2-4`）；`98%/0.9928` 克隆绕过（`PF2-5`）。 |
| 3 | **`v42_gh1_mode_a`**<br>`evo:e426b4e58e8b` | `zhinsist` · `gh@1` · Mode A 8 vCPU (`c=12`) | `G2 S2 (#529)` → **`RUNNING G3 全评 (#1072, +543)`** (`7.85h`, `ad 0→1`, `65.09M` 计费 tok, **`38/38` 新回合 & `6/6` 进化器 100% 洁净**) | `0.1679 (seed) →` **`0.22561`**（**G2 `d6647221` 采纳，`Δ=+0.05775`，CI `[+0.02102,+0.10448]`，`9/9` 格全正，纯模板 `0.2126`，`100%/100%/0%`**） | `RUNNING` (`0`) | **温室首批零硬编码真实 `modules/`**（`vpd_physical_closure 71L`、`feature_semantics 373L`，`pred 687→422L` `-38.6%`）；非在任分支 `beam_parent=g1a` 将 `memory/lessons.md` 由 `13L` 清空回 `3L` 占位符且判 `trivial_doc_edit=True`（`#1032`，`NR-2`）；`hooks/audit_submission.py` 双契约致 5 连败（`#767`，`NR-5`）；`variants/modules/*/contract_test.py` 误报临时脚本（`#765`，`NR-6`）。 |
| 4 | **`v42_gh1_mode_b`**<br>`evo:b31b92bcc704` | `zhinsist` · `gh@1` · Mode B **2 vCPU 12.7G T4** (`c=8`) | `G2 40/40 (#702)` → **`evolve_finished (#728, ad=2)` → LIVE HOLDOUT (`#768, +66`)** (`16.14h`, `39.68M` 计费 tok, **`0` TSFM 错/熔断/OOM**) | `0.21445 →` **`0.23084`**（**G2 `f2c3f70f` 采纳，`Δ=+0.01639`，CI `[+0.00558,+0.02605]`，`8/8` 任务全正，纯模板 `0.2227`，`100%/100%/0%`**） | **LIVE (`10` exp)**：`2/8` `seed` 完（`Sonoma 0.2564`, `Automatoes 0.2783`），`0/8` 决赛得分，`0` `holdout_verified` | **P0 新发现 V43 实存漏洞（`NR-1`）**：`#720` 因 `evolver.py:10552` 读取不存在的 `model_context.capabilities` 误报 `ecogym_models_missing_package` 锁死全部预装 Chronos TSFM；G3 `4/5` 进化器在 2-vCPU `c=8` 下超时、`GPU>0%` 仅 `2.1%`、`#708` 样板桩误授 `exp-code_capability_module`（均已在 V43 `0e8a2ad` 修复，`AF2-1/AF2-2`）。 |

- **Round-2 三项核心工程里程碑**：
  1. **5 活跃模块组合突破（`v42_mc2_mode_a` G6b `eab57556`）**：在 `pareto_modularize` 路径下跃升至 **`0.3056`**（`4/4` 正，`h=1 +0.0032, h=2 +0.0066, h=3 +0.0090`），将 `predictor.py` 由 `715L` 精简至 `614L` 并形成 **5 个真实活跃且经契约自测的 `scope="predictor"` 模块（`570L` 实现 + `174L` 测试）**：`well_state (207L)`、`panel_discovery (183L)`、`knn_resid (80L)`、`resid_boost (64L)`、`act_path (36L)`，G9 VOI 复测（`#758`）在 4/4 回合全部验证 `5/5` 活跃零报错。
  2. **温室 Mode A / Mode B 双路 G2 正式采纳与在线留出启动**：`v42_gh1_mode_a`（`d6647221`，`0.22561`，`+0.05775`，`9/9` 格正，后半段 `38/38` 回合全通）突破 `seed` 冷启动并在 G3 产出温室首批零硬编码真实模块（`feature_semantics 373L` 压减主模板 `-38.6%`）；`v42_gh1_mode_b`（`f2c3f70f`，`0.23084`，`+0.01639`，`8/8` 任务全正，`100%/100%/0%`，16h T4 全程零 TSFM 报错/熔断）结束进化转入 `R=4` 独立留出验证（`Sonoma` + `Automatoes`，截至 `10:12Z` `exposures=10`，尚无 `holdout_verified`）。
  3. **V43 已闭环去重（`AF2-1..AF2-5`）与 V44 四条文件隔离工作流闭环（`WS-A..WS-D`）**：经逐行比对 V43 `HEAD`（`0e8a2ad`），5 类复现问题（`scaffold_module` root 权限与 14L 样板计分、2-vCPU `c=8` 超订、死代码 `exp-gbdt` 与 `check_candidate` 不变性抑制）已证实于 V43 闭环；**V44 进一步闭合全部 3 项 P0 + 8 项 P1 + 2 项 P2 根因**：
     - **WS-A（Mode B 可达性契约、严重 OOD 安全与 SDK 助手）**：① **`PF2-1` [P0]** 在 `broker.py`/`acquire.py` 持久化并惰性补全 `sandbox_accessible` 与 `storage_scope`（区分 `acquired_models_dir` vs `host_hf_cache_only`），安全遍历 HF 符号链接并离线填充 `capability_probe`、单次自愈旧 0 字节回退桩；② **`PF2-2` [P0]** 在 `policy_contract.py:evaluate_artifact_inference_safety` 增加尺度不变（`INV-3`）、领域无关（`INV-2`）的严重 OOD 坍塌门控（`severe_ood_overfit_marginal_gain`），除非在线适配消除坍塌否则 fail-closed；③ **`NR-7a` [P2]** 在 `sandbox_py.py`/`ecogym_train_sdk` 导出 `find_acquired_model_dir(repo_id)` 规范解析 `ECOGYM_ACQUIRED_MODELS_DIR/<org>__<name>` 并拒收路径越界与空桩。
     - **WS-B（进化器能力真源、经验防清零、多制品 IPC、钩子隔离与克隆守卫）**：① **`NR-1` [P0]** 修复 `evolver.py:10552` 幽灵 `model_context.capabilities` 读取并接入 `probe_capabilities` 真实状态（`status in ("ready","uncached")` / `missing_packages == []`），透传 `caps_models` 并对仅宿主机缓存权重输出清晰调用边界提示；② **`PF2-2` [P0] + `NR-7a` [P2]** 扩展 `_detect_short_panel_sequence_steering` 纳入隐藏期退化记录、对所有触发 `ood_overfit_warning` 的序列模型（含内置训练器）强制运行 `eval_with_online_adaptation`，并对 `uq_mean < -0.25` 自定义训练器输出灾难性回退防误记 `dead_end` 告警；③ **`NR-2` [P1]** 在非在任 `beam_parent` 派生时保留/合并在任 `memory/lessons.md`，在 `diff_policy.py` 与 `_inspect` 硬拦截无正当理由的大规模清零（`inc >= 4, deleted > 50%, cand < 3`）并禁用 `trivial_doc_edit_ok`；④ **`NR-4` [P1]** 按 `template/model_tools.json` 声明的模型槽位数将多制品 IPC 告警基线缩放至 `max(1.0, slots) * 1.25`；⑤ **`NR-5` [P1]** 在 `tools.py:_HOOK_RUNNER` 将协议 JSON 独占输出至分离的 `_real_stdout`（屏蔽用户钩子 `print()` 污染）并明确三参契约 `audit(summary, selection, files) -> list[str]`；⑥ **`NR-6` [P1]** 在 `_unimported_template_scratch_files` 等检查豁免扁平变体 `modules/` 及 `contract_test.py`；⑦ **`PF2-3` & `PF2-5` [P1]** 对齐 `_verified_pareto_modularize` 跨层条件、修正 `scaffold_module` 过时 `>=30%` 文案、在 `harness/modules.py` 归一化 `scikit-learn → sklearn` 别名，并对极端近克隆兄弟（`share >= 0.95` 且 `corr >= 0.99` 且 `|Δ| < 0.005`）跨家族强制拦截。
     - **WS-C（经验手册因果不变量豁免、`gates.py` 跨层齐平、`antipatch.py` 收窄与 VOI 高亮）**：① **`NR-3` [P1]** 在 `playbook.py` 引入 `CAUSAL_INVARIANT_TAGS` 豁免机制，探针无退化的组合实验不再将核心因果不变量（如 `control_monotonicity`）误判为 `overfit_trap`/`REFUTE`；② **`PF2-3` [P1]** 在 `gates.py:evaluate_pareto_modularize(..., new_module_lines=None)` 与 `loop.py` 落地与 WS-B 比特对齐的统一 SSoT（`inc_l >= 500` 且 `cand_l < inc_l` 且 [`reduction_ratio >= 0.15` 或 `lines_reduced >= 100` 或 (`new_module_lines >= 100` 且 `lines_reduced >= 50`)]），严格仅计非样板活跃模块；③ **`PF2-4` [P1]** 在 `antipatch.py` 收窄 `ast.For` 与 `(str_literal, non_str_expr)` 标签元组匹配（消除 `"event"` 独立误报）；④ **`NR-5` & `NR-7b` [P1/P2]** 在 `evidence.py` `triage.md` 补全 `hooks/audit_submission.py` 契约并高亮 `delta_over_template > 0` 的在任 VOI 复探修错线索（零隐藏期文本泄漏）。
     - **WS-D（Wave-2 集成、Colab V44 同步与文档刷新）**：合并 WS-A..WS-C、执行全仓 6 门控发布验证、同步确定性 Colab V44 源码包与笔记本，并刷新 `README.md`、本附录、`CHANGELOG.md` 与增量法医审计报告。

### D0-V39 2026-12-29/31 V39 五路收官法医账本（4/4 留出通过 ✅）、V40 跨夜实跑与 V38–V42 架构演进

> **法医口径与来源**：以下全部数字直接从只读 SQLite 账本（`mode=ro&immutable=1`，零插值，最终收官快照 `2026-12-30 16:13–16:19 UTC`）提取，部署版本分别为 V39 基线 `048455d`（`src_sha256 = 8667fcac5cd8`）与 V40 基线 `868a1f9`/`33fd208`（`src_sha256 = 390cfa157760`），并与 [`benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md) 严格同口径对齐（温室 `HEAD 423be42+`、微宇宙 `ecogym.loaders/6 @2` 物理孔隔离、NEON 湖泊 V30+ `log1p` 叶绿素校准）。V39 五路全部收官，累计完成 **`399`** 个实跑回合，**`infra_failed = 0`、`exit0_infra = 0`**，且全部 `5/5` 优胜模板在 V40 `antipatch.py` 下零硬编码异味；详细跨夜法医归因见 [`reports/v40-overnight-forensic-audit-2026-12-31.md`](../reports/v40-overnight-forensic-audit-2026-12-31.md)。

#### 1. V39 五路收官总账（5 路全部完结：4/4 已执行独立留出验收全线通过 ✅ · NEON Mode A G4 收官）

| 别名 / Run ID | 套件 · 模式 · 硬件 | 状态与耗时 | 训练集采纳轨迹（最终训分 · 纯模板 · 探针/AC/违约） | 独立未见留出验收（`holdout_verified`） | 采纳核心机理与可靠性遥测 |
| --- | --- | --- | --- | --- | --- |
| **R2 · `v39_gh1_mode_b`**<br>`evo:f36b0d8fabc4` | `greenhouse.control.climate@1` (`HEAD 423be42+`) · Mode B A100 GPU (`c=8`) | **FINISHED** (`9.62h` 进化 + `0.98h` 留出 = `10.60h`, G2/10) | **2 采纳**：`0.1542 (G0) → 0.2010 (G1a ★ ceb3ef57) →` **`0.3232`** `(G2a ★ e1ac9799, HL +0.0948 [+0.0522,+0.1579], 8/8 胜)`；纯确定性模板 **`0.3285`**（8/8 胜专家 `0.2346` [`+0.0886`/`+0.0939`]，胜可行 #1 `Online_CatBoost 0.2830` `+0.0402`）；**`90.0%` pr / `89.1%` AC / `0.00%` viol ✅** | **PASSED ✅（`HEAD 423be42+` Mode B 留出通过）**：`0.1854 →` **`0.2926`**（`Δ +0.1072`，95% CI `[+0.0040, +0.1958]`，`R=[1,1]`，`87.5%` pr / `83.3%` AC / `0.00%` viol；`Sonoma 0.3338 [+0.1880, 100% pr]`、`Automatoes 0.2513 [+0.0264, 75% pr]`，8/9 格正，2/2 胜专家 `0.2510`；全 10 加权 **`0.3171`**） | 精确控制通道分解（`r_full = r_act + r_non`）+ 控制盲 `chronos3_cov`（`mask_future_roles=["action"]`, `max_covariates=8`, `err_corr=0.716`）OOF 凸融合 + 14 天半衰期 3 步 Huber IRLS 符号约束岭；`72/72` 完（`70` ok, `1` timeout, `1` tool_loop, `0` infra/starved） |
| **R3 · `v39_gh1_mode_a`**<br>`evo:113afc6e2e07` | `greenhouse.control.climate@1` (`HEAD 423be42+`) · Mode A CPU (`c=12`) | **FINISHED** (`20.07h` 进化 + `0.55h` 留出 = `20.61h`, **10/10 完结**) | **7 采纳**：`0.1610 (G0, 在任轨迹 0.1756) → 0.2097 (G1a ★ 6ef73cd1) → 0.2352 (G3a ★ c2715ce6) → 0.2420 (G4a ★ ft 8ca66de5) → 0.2526 (G5a ★ ft df2d8ebd) → 0.2617 (G6a ★ ft 1c7e1a97, 8/8) → 0.2631 (G8a ★ ft c8925ee8, 8/8) →` **`0.2654`** `(G10a ★ ft 722724e4, +0.0023 [+0.0006,+0.0050], 8/8 胜在任 / 7/8 胜专家 0.2346 [+0.0308], 反超静态可行 #1 Control_Ridge 0.2530 与 GPU TabM 0.2510)`；`82.5%` pr / `78.1%` AC / `0.00%` viol ✅ *(G9b `d426f027` 借 Clausius–Clapeyron 斜率达 `0.2634` / `100%` pr/AC)* | **PASSED ✅（纯 CPU 反超 Mode B GPU 留出！）**：`0.1975 →` **`0.3077`**（`Δ +0.1102`，95% CI **`[+0.0604, +0.1980]`**，`R=[2,2]`，`77.5%` pr / `70.8%` AC / `0.00%` viol，**`9/9` 格全正**；`Sonoma 0.3362 [+0.1514, 80% pr]`、`Automatoes 0.2791 [+0.0690, 75% pr]`；全 10 加权 **`0.2738`**；胜 V39 Mode B `0.2926` [`+0.0151`]、`Online_CatBoost 0.3040` [`+0.0037`]、`TabM 0.2745` [`+0.0332`] 与专家 `0.2510` [`+0.0567`]） | 双路径因果 OOF 凸堆叠 + 控制盲 kNN（`k=24`）残差 + 动作步长动量 `ad1` + 7 日同相位水平参照 + 格级同相位残差持续性门控（`corr≥0.03`）驱动的 `pprofr` 残差气候值 / 细收缩 `lam 0.1` / LightGBM 树成员 + `h=1` 平衡缺口全时距化与向量化加速；`91/91` 完（`83` 训 + `8` 留：`90` ok, `1` TO, `0` infra/starved）+ `232` 模板直评（`67.87M` 计费 tokens） |
| **R4 · `v39_mc2_mode_a`**<br>`evo:f2d9f6c23cf1` | `microcosm.control.world_model@2` (`loaders/6`) · Mode A CPU (`c=12`) | **FINISHED** (`12.68h` 进化 + `0.79h` 留出 = `13.47h`, **10/10 完结**) | **2 采纳**：`0.2605 (G0) → 0.3102 (G2b ★ 7232011b, 4/4) →` **`0.3240`** `(G8b ★ ft 8e22326ae1, +0.0173 [+0.0001,+0.0240], 3/1/0)`；`95.3%` pr / `93.2%` AC / `0.00%` viol ✅ *(G4b `+0.0080`、G6a `+0.0112`、G7b `+0.0116` 受 V39 偏态 20 孔自助法阻断，已在 V40 根治)* | **PASSED ✅**：`0.2628 →` **`0.3264`**（`Δ +0.0637`，95% CI `[+0.0185, +0.1272]`，**`100.0%` pr / `100.0%` AC / `0.00%` viol**；`B1_OOD_B 0.3485 [+0.0316]`、`B2_OOD_B 0.3044 [+0.0957]`，12/15 格正；胜全部 11/11 可行与 27/27 静态外部基线） | 机理稀释事件核 + 结构零接种不变量 + Huber 岭/HistGB 混合 + 承载力锚定 + 峰值年龄 `agemax` × 构成份额 `share`；**`72/72` (`100%` ok, `0` timeout/infra/starved)** + `84` 快筛 |
| **R5 · `v39_mc2_mode_b`**<br>`evo:7316f8fa1685` | `microcosm.control.world_model@2` (`loaders/6`) · Mode B L4 GPU (`c=8`) | **FINISHED** (`8.82h` 进化 + `0.85h` 留出 = `9.67h`, G6/10) | **3 采纳**：`0.2512 (G0) → 0.2931 (G1a ★ 17d77b36) → 0.3059 (G3b ★ ft 7eff4ac3, tabm) →` **`0.3139`** `(G4a ★ ft c848ec86bb, tabm+realmlp, +0.0080 [+0.0049,+0.0110], 4/4 全胜专家 0.2304 [+0.0835] 与可行 #1 Pooled_Ridge 0.2814 [+0.0325])`；**`100.0%` pr / `100.0%` AC / `0.00%` viol ✅** | **PASSED ✅（首次双 CUDA 制品留出通过）**：`0.2431 →` **`0.3295`**（`Δ +0.0864`，95% CI `[+0.0407, +0.1362]`，`96.4%` pr / `95.0%` AC / `0.00%` viol；`B1_OOD_B 0.3534 [+0.0911, 100% pr]`、`B2_OOD_B 0.3056 [+0.0817, 92.9% pr]`，13/15 格正，**4/4 留出回合实调 CUDA 零报错**；胜全部 11/11 可行、27/27 静态及 `ExtraTrees_Online 0.3261`❌；V40 `R=4` 复测 `0.3314`） | 机理脉冲稀释世界模型 + 双正交 CUDA 残差制品（G3b `tabm` `bb56fb46` + G4a `realmlp` `dc8eb74b`，编译 `v28_action_policy` 稀释负单调 + `adapt_artifact_on_history()` 因果在线重校准）；ABI 预检成功拦截 `uni2ts`/`moirai` 冲突；**`56/56` (`100%` ok, `0` timeout/infra/starved)** + `48` 快筛 |
| **R6 · `v39_lake1_mode_a`**<br>`evo:5d94007310a1` | `aquatics.neon.daily@1` (V30+) · Mode A CPU (`c=12`) | **FINISHED** (`16.85h`, G4 `wall_clock_deadline`, 剩余 `5.51h`) | **1 采纳（NEON 首次 Mode A 采纳）**：`+0.0597 (G0) → +0.0706 (G3a ★ 7c94642c48, feasibility_improvement, +0.0081)`；纯确定性模板 **`+0.0789`**（**8/8 站全正**，**`100.0%` pr / `100.0%` AC / `0.00%` viol** [`0/3,051`]）；**G4 刷新池化在任 `+0.0812`**（`8/8` 正、`95.8%` pr / `95.8%` AC / `0.00%` viol），胜 `naive (0.0000)`、`past_only (-0.0053)`、`expert (+0.0491)`，逼近 V30+ `expert_eq (+0.0928)` | **未执行（留出待补测）**：`0` 回合 / `0` `exposures` / `0` `verify_failed`（V39 吞错 + Cell 4 保活未重试叠加，已在 V40/V42 根治） | 拟合期内因果留出折验证热力-目标角色门控 + 尺度上限与收缩标定修复单站塌陷；`108/108` 完（`99` ok, `9` TO, `7` stv, `0` infra）+ `44` 快筛（`67.26M` 计费 tokens） |

> **同期 V38 收官对照（4 路 `7131487`）**：`v38_mc2_mode_b_chain_g7a`（`evo:47f7c011516b`）从 `g7a 0.3076` 续跑 4 次纯 CPU 采纳达训 `0.3323`（`100%` pr/AC，含 G5a `pareto_speedup`），留出均分 `0.3390` 但相对强起点 `0.3175`（`+0.0215`, CI `[-0.0039, +0.0478]`）因 V38 `K=2` 留出功效不足未过门控（已在 V40 RC-P0-1 根治）；`v38_gh1_mode_b`（`evo:d0d5d78b297d`，训 `0.2133`）与 `v38_gh1_mode_a`（`evo:dabc4e0e2437`，训 `0.2059`）均已被 V39 R2/R3 全面超越；`v38_mc2_mode_a_chain_g8b`（`evo:76cbd206cefc`）0 采纳死锁已在 V39 P0-4 + V40 RC-P0-7 根治。

#### 2. V39 逐任务实测明细（温室 `HEAD 423be42+` · 微宇宙 `@2` `loaders/6` · NEON V30+）

**A. 温室控制 v2（`greenhouse.control.climate@1`，`HEAD 423be42+`；8 训 + 2 留出）**

| 任务（`*` 为未见留出） | `past_only` | `expert_eq` | V39 Mode B `e1ac9799` 回合 / 纯模板 | Δ vs `expert_eq` (回合) | V39 Mode A `722724e4` (G10a CPU) | 探针（B / A） |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 2018 `AiCU` | `0.1403` | `0.2280` | **`0.3202`** / `0.3202` | `+0.0922` | `0.2670` | `100%` / `100%` |
| 2018 `DeepGreens` | `0.1732` | `0.2299` | **`0.3032`** / `0.2900` | `+0.0733` | `0.2953` | `100%` / `80%` |
| 2018 `Croperators` | `0.1453` | `0.2536` | **`0.3354`** / `0.3238` | `+0.0818` | `0.2854` | `100%` / `80%` |
| 2018 `iGrow` | `0.0983` | `0.1471` | **`0.2248`** / `0.2267` | `+0.0777` | `0.2117` | `90%` / `80%` |
| 2019 `AICU` | `0.1536` | `0.2085` | **`0.2976`** / `0.2983` | `+0.0891` | `0.2128` | `70%` / `80%` |
| 2019 `Digilog` | `0.1530` | `0.2434` | **`0.4033`** / `0.4140` | `+0.1599` | `0.2526` | `90%` / `80%` |
| 2019 `IUACAAS` | `0.1883` | `0.2148` | **`0.2902`** / `0.3232` | `+0.0754` | `0.1993` | `80%` / `80%` |
| 2019 `TheAutomators` | `0.1691` | `0.3515` | **`0.4110`** / `0.4321` | `+0.0595` | `0.3989` | `90%` / `80%` |
| **8 训均值** | **`0.1526`** | **`0.2346`** | **`0.3232`** / **`0.3285`** | **`+0.0886` (8/8)** | **`0.2654`** *(7/8)* | **`90.0%` / `82.5%`** |
| 2018 `Sonoma`* (留出) | `0.1446` | `0.2557` | `0.3338` *(Seed `0.1458`)* | `+0.0781` | **`0.3362`** *(Seed `0.1848`, `+0.1514`)* | `100%` / `80%` |
| 2019 `Automatoes`* (留出) | `0.1519` | `0.2464` | `0.2513` *(Seed `0.2249`)* | `+0.0049` | **`0.2791`** *(Seed `0.2102`, `+0.0690`)* | `75%` / `75%` |
| **2 留出均值 / 全 10 加权** | **`0.1483` / `0.1518`** | **`0.2510` / `0.2379`** | **`0.2926` / `0.3171`** | **`+0.0416` (2/2) / `+0.0792`** | **`0.3077` / `0.2738`** *(+0.0567 vs 专家, 2/2; 9/9 格正)* | **`87.5%` (`AC 83.3%`) / `77.5%` (`AC 70.8%`)** |

**B. 微宇宙 `@2` 物理孔隔离（`microcosm.control.world_model@2`，`ecogym.loaders/6`；4 训 + 2 留出）**

| 任务（`*` 为未见 OOD 留出） | `past_only` | `expert_eq` | V39 Mode B `c848ec86` (Dual-CUDA) | V39 Mode A `8e22326a` (CPU) | 探针（Mode B / Mode A） |
| --- | ---: | ---: | ---: | ---: | :---: |
| `B1_POOLED` | `0.1447` | `0.2213` | `0.2915` | `0.3080` | `100.0%` / `87.5%` |
| `B1_OOD_A` | `0.1544` | `0.2316` | `0.2493` | `0.2602` | `100.0%` / `93.8%` |
| `B2_POOLED` | `0.0369` | `0.1895` | `0.3257` | `0.3461` | `100.0%` / `100.0%` |
| `B2_OOD_A` | `0.1464` | `0.2790` | `0.3888` | `0.3817` | `100.0%` / `100.0%` |
| **4 训均值** | **`0.1206`** | **`0.2304`** | **`0.3139`** *(4/4 胜专家)* | **`0.3240`** *(4/4 胜专家)* | **`100.0%` / `95.3%`** |
| `B1_OOD_B`* (留出) | `0.2067` | `0.3336` | **`0.3534`** *(Seed `0.2623`, `+0.0911`)* | **`0.3485`** *(Seed `0.3168`, `+0.0316`)* | `100.0%` / `100.0%` |
| `B2_OOD_B`* (留出) | `0.0992` | `0.2305` | **`0.3056`** *(Seed `0.2239`, `+0.0817`)* | **`0.3044`** *(Seed `0.2087`, `+0.0957`)* | `92.9%` / `100.0%` |
| **2 留出均值（95% CI）** | **`0.1529`** | **`0.2820`** | **`0.3295`** `[+0.0407, +0.1362]` ✅ *(V40 `R=4` `0.3314`)* | **`0.3264`** `[+0.0185, +0.1272]` ✅ | **`96.4%` (`AC 95.0%`) / `100.0%` (`AC 100.0%`)** |

**C. NEON 稀疏湖泊 v2（`aquatics.neon.daily@1`，V30+ 口径；参考均值：`expert_eq=+0.0928`、`expert=+0.0491`、`past_only=-0.0053`、`naive=0.0000`）**

| NEON 站点 | `NEON_BARC` | `NEON_BLWA` | `NEON_CRAM` | `NEON_FLNT` | `NEON_LIRO` | `NEON_PRPO` | `NEON_SUGG` | `NEON_TOMB` | **8 站均值** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V39 Mode A G3a 纯模板 (`7c94642c`, `0%` viol) | `+0.0789` | `+0.0495` | `+0.0478` | `+0.1749` | `+0.0586` | `+0.0785` | `+0.0764` | `+0.0670` | **`+0.0789` (8/8 正)** |
| V39 Mode A G3a 回合均值 (`100%` pr/AC) | `+0.1262` | `-0.0371` | `+0.0174` | `+0.1667` | `+0.0544` | `+0.0932`† | `+0.0764` | `+0.0673` | **`+0.0706` (7/8 正)** |
| V39 Mode A G4 池化在任 (`seq=1156`, 16 回合, `95.8%` pr/AC, `0%` viol) | `+0.1169` | `+0.0450` | `+0.0405` | `+0.1559` | `+0.0719` | `+0.1122` | `+0.0691` | `+0.0377` | **`+0.0812` (8/8 正)** |

> *注*：`†` `NEON_PRPO` 在 G3a 内循环智能体改写回合中录得 `3.86%` 裁剪前违约（`<= 5%` 门控 `ok`，`diagnostic_violations={}`），其余 `7/8` 站、纯确定性模板 `7c94642c48`（`0/3,051`）及 G4 池化在任（`0.00%`）均为零违约。

#### 3. V40 跨夜实跑诊断摘要（`868a1f9`/`33fd208`，`src_sha256 = 390cfa157760`）

| Run ID · 别名 | 套件 · 模式 · 硬件 | 进度（快照 `16:17–16:19Z`） | 采纳与分数 | 关键法医结论（详见 [2026-12-31 审计报告](../reports/v40-overnight-forensic-audit-2026-12-31.md)） |
| --- | --- | --- | --- | --- |
| `evo:6acc1bd3205b`<br>`v40_mc2_mode_a` | `mc@2` · Mode A CPU (`c=12`, 新跑 `ri=0`) | G0–G6 完，G7 运行中 (`7.1h`) | **4 采纳** (`g1a, g2b, g4a, g5b`)：`0.2243 →` **`0.3026`** (`96.9%` pr / `95.5%` AC) | 实证验证 V40 `deterministic_template_superior_nondegrading` 提前 2 代解锁快通，且 `CONFIRMED_MICRO_STEP` 直接促成 G3→G4→G5 连续提升；0 误拒 CI。 |
| `evo:149d0663af20`<br>`v40_mc2_mode_b` | `mc@2` · Mode B L4 (`c=8`, 续滚 `ri=1` from V39 `g4a`) | **4/4 完结** (`5.63h` + `26.9m` 留出) | **0/4 采纳** (`0.3139 → 0.3139`)；`R=4` 种子留出均值 **`0.3314`**（但因 `seed==final` 与缺父 `.npz` 报 `complete=False`） | 暴露 3 重经验手册致盲缺陷（`0/4` `playbook_updated`，致 `oth+TOT_RECON` 毒丸留存 8/8 候选）、`seed==final` 单臂留出浪费与滚动 G1 快通锁定（`82.9m`）；V40 `empirical_perturbation_verified` 与干跑校验成功拦下全部 3 个不安全制品。 |
| `evo:380195cc630d`<br>`v40_gh1_mode_b` | `gh@1` · Mode B **Tesla T4** (`c=8`, 续滚 `ri=1` from V39 A100 `g2a`) | G0 完 (`8.18h`) + TAC (`33.7m`) + G1 运行中 | **0 采纳**；G0 崩塌 `0.3285 → 0.1913`（`86,595` 次 `model_tool_errors`） | 锁定 5 项跨代/硬件根因：T4 `sm_75` 退回 FP32（38.5× 慢于 A100 bf16）、未分块 900s `warmup_stage_tsfm` + 120s 熔断重启死循环、裁判忽略 TSFM 错误率污染 `status="ok"`、TAC 缺 `wall_deadline` 与滚动硬件档位盲视。 |

#### 4. V38 → V39 → V40 → V41 → V42 架构演进总览

- **V38（`197786d` / `7131487`）**：计数感知分桶 AC 探针门控、确定性模板探针基线、`pareto_speedup`、TSFM 零拷贝阶段缓存、真 Schema 双生不变性探针、`scaffold_module`、分车道接力与 O(1) 摘要绑定 `collect()`。
- **V39（`048455d`，部署于 R2–R6）**：`calibration_pre` 单任务否决与冷启动溯源、彻底消除 `exit=0` `infra_failed` 误杀（五路 399 回合 `0` 误杀）、快通确定性优势与 `trivial_doc_edit` 对齐、真 Schema `target_covariate_pairings` + `fit_len>=320` + Mode B 桩不变性探针、`ecogym_train_sdk` + `dry_run_custom_trainer` ABI 预检与通配符 `"*"` 编译、生命周期留出预留与懒惰在任模板探针预热。
- **V40（`ff85a72..33fd208`，实跑于三路跨夜测试）**：`K=2` 固定任务分层 + `R=4` 留出统计功效重构（共享 `resolve_holdout_target_repeats`）、偏态枢轴-`t` CI + 相关 Westfall-Young max-T FWER + 事前兄弟剪枝、24h 会话预算与幂等自动接续滚动（`Service.reconcile_rollovers` + `consecutive_no_candidates` 熔断）、`600s` 硬停顿 + `600s` SSE 限速解耦补偿与 `not has_passing` 外生饥饿守卫、槽位释放式 429 预检重试、`policy_contract.evaluate_artifact_inference_safety` 安全真源（SSoT）、`min_passing_compliance_margin` 修复与稀疏站点 `zero_skill_cell` 降级。
- **V41（`63a6082..314b5f9`）**：① 批量 OOF TSFM `ecogym_models.forecast_tsfm_batch()` + Broker 动态微批/公平调度 + 队列等待豁免 `WarmupCircuitBreakerOpen` + `quadratic_probe` 硬墙钟与 Python 耗时触发守卫；② Mode A `modules/` 增量激活（`pareto_modularize ≥15%`/`≥100L` + 近并列优先、`candidates=2` `modular_capability` 章程、修正 `force_template_only` 文案与 `>1000L` 零模块膨胀门控）；③ 分车道接力 1-rep 经验 SE 收缩 + 零成本快通决赛保护 + 弱模板期纯 `memory/lessons.md` 拦截；④ `45–60s` 比例缩放不变性探针超时、跨任务高频失败探针 `triage.md` 归因摘要与稀疏站点小样本塌陷缓冲。
- **V42（基于 2026-12-31 跨夜审计的根因级收官修复）**：① **GPU/TSFM 与裁判加固**：非 bf16 CUDA（如 T4 `sm_75`）启用 `torch.float16` + 有限值自动回退 FP32、分块可恢复 `warmup_stage_tsfm`（消除 900s/120s 死循环）与并发微批等待、裁判灾难性 TSFM 错误率熔断隔离与 `_replay_templates` 硬 `wall_deadline`、`Prior-Labs/TabPFN-v2-reg` 能力探针一致化；② **无致盲经验手册与搜索修复**：以真实在任锚定 `LOCAL_TO_HIDDEN_ILLUSION` 与跨轮次毒丸反驳（解除 0/4 `playbook_updated` 致盲）、修复 Mode B `candidates=2` 章程饥饿、封堵 `>1000L` 单文件门控 `ecotk/` 逃生舱并剔除 `ecotk/` 噪声、`p90_segment_len<=16` 短面板表格训练器引导及严守 `INV-8`（`FWER≤0.05`）的 `pareto_probe_repair` 采纳路径；③ **跨会话滚动与留出完整性**：`seed==final` 零采纳优雅结算 + `verify.py` 仅复用磁盘完整 `.npz`、滚动记录并适配 GPU 档位及继承 `stagnant_b`/父快通资格、`_suite_readiness` 留出任务 `Bench.open()` 预检、Colab Cell 4 保活循环内联留出恢复与 `meta.json` 版本/GPU 溯源字段补全。

### D0-Latest 2026-12-26/27 最新 4 路 V32/V34 22.5h 长跑与留出验收记录

- **温室控制 v2（`greenhouse.control.climate@1`，Mode B L4 GPU，`evo:836a1f8e0f52`，V32）**：3 代两轮采纳由 Seed `0.1603` → G1 `0.2797`（`+0.1195`，8/8 胜）跃升至 **G3a `0.3747`**（`4f599616`，固定模板 **`0.3735`**，相对 G1 `+0.0952`，95% CI `[+0.0547, +0.1387]`，8/8 胜，较同期专家 `0.2321` **`+0.1426`**，探针 **`91.3%`** / 主动控制 **`89.1%`** / 违约 **`0.00%`**），智能体自主调用 `chronos3_cov`（16/16 CUDA）并采用动作掩码因果分解；23h 启动留出验收时因 Colab 24h 容器上限在 2/4 回合中止待补测（且先于 `423be42` 温室数据清洗与零响应探针修复）。同期 V34 Mode A（`evo:a26b711374e0`，G1a `4b347d96`）截至 12-27 04:14 UTC 在跑 G5（在任 `0.2136` / `98.8%` 探针）。
- **微宇宙 `@2` 物理孔隔离（`microcosm.control.world_model@2`）**：
  - **V34 Mode A（纯 CPU，`evo:2a4ca0fa57da`，10/10 代完结 `8142e490`）**：4 轮采纳由 Seed `0.2441` 升至训 **`0.3275`**（探针 `98.4%` / 主动 `97.7%` / 违约 `0.00%`），并**首次在物理孔与处理组合双零交集独立 OOD 留出验收（`B1_OOD_B + B2_OOD_B`）全线通过**：由 Seed `0.2310` 跃升至 **`0.3355`**（`Δ +0.1045`，95% CI `[+0.0718, +0.1302]`，`B1_OOD_B 0.3820 [+0.1142]`、`B2_OOD_B 0.2891 [+0.0949]`，**`15/15` 格全正**，大胜等历史专家 `0.2820` `+0.0535` 及 fit-only 专家 `0.2179` `+0.1176`，留出探针 **`96.4%`** / 主动 **`95.0%`** / 违约 **`0.00%`**），反超同协议 `@2` 全部 `11/11` 门控可行与 `27/27` 静态外部 CPU+GPU 基线。
  - **V32 Mode B（L4 GPU，`evo:3a46b44ab521`，9 代 3 采纳 `d0ffdc61`）**：训 `0.2929`（模板 `0.2952`，4/4 胜 V32 专家 `0.2391` `+0.0538`，集成 `TabM + RealMLP + chemostat VARX` 三 CUDA 制品，探针 `96.1%–96.9%`），但**独立留出验收未通过**（`0.3207 → 0.3152`，`Δ -0.0054`，CI `[-0.0359, +0.0476]`），该反例直接促成 V35/V36 `ecogym.loaders/6` 零泄漏切分与 `adapt_artifact_on_history()` 在线因果仿射重校准。
- **历史 v1 校准与跨领域锚点归档**：温室 v1 `greenhouse.wide.climate@2`（`expert_equal_history = 0.1464 / 0.1696`）早期 Colab V3→V4（`evo:f517a068ef03` G4a/G7a 采纳 `0.2067`）、V14 Mode A `0.2109` / Mode B `0.2542`、CPU 长期版封存 `validation` `0.093 → 0.175`（`+88%`）；微宇宙 v1 `microcosm.community@1`（`expert_equal_history = 0.4055 / 0.3937`）V9 Mode A `0.4923`、V14 Mode B `0.4573`、V8 门控校准（`evo:0ecf11c10dd9` `0.3581` 经 G2a 采纳升至 `0.4033`，G3a `0.4256` 因 95% 下限 `-0.00080` 被拦截）；v1 跨领域套件 `ecology.cross_domain@1` 含 `8 训练（4 温室 + 4 微宇宙）/ 6 留出`。

### D0 多代进化轨迹总览与逐代法医明细（V28 及历史归档）

以下四联图与四组逐代明细表均直接提取自只读 SQLite 进化账本（`mode=ro&immutable=1`，零插值）与已审计封存验证报告（[`docs/evolution.md`](evolution.md) §§14, 19–21）：

![核心实验证据四联图（V28 快照、Dec 16 @1 外部基线与 v1 封存泛化历史归档）](images/fig4-results-story.png)

![最新多代进化轨迹四联图](images/fig5-evolution-trajectories.png)

#### 1. V28 实时温室与 NEON 湖泊逐代轨迹（G0–G2 + 显式标注 S1* 子集）

**A. 温室控制 v2（`greenhouse.control.climate@1`，8 训；参考线：`expert_eq=0.2321`、`expert=0.2116`、`past_only=0.1455`、`naive=0.0000`）**

| 运行 | 代 / 阶段 | 在任分 | 最佳候选 | 采纳阶梯 | 结论 | 固定模板 | 探针 / 主动探针 | 裁剪前违约 | 关键机制与检验明细 |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **`gh1_mode_a`**<br>`evo:dc2ff283ce91` (CPU) | Boot S1 (`b1a`) | `0.0000` | `0.2065` | — | 毕业 | `0.2065` | `100.0%` | `0.00%` | 确定性冷启动达标毕业（`e581626a`，`b1b=0.1668`） |
| | **G0 Seed** | `0.1469` | — | `0.1469` | 基线 | `0.0000` | `92.5% / 91.4%` | `0.20%` | 32 回合初始基线 |
| | **G1 (`e581626a`)** | `0.1469` | `0.2122` | **`0.2122`** | **采纳 ★** | `0.2065` | `97.5% / 96.9%` | `0.00%` | **8/8 胜**，HL `+0.0653` `[+0.0426, +0.0948]`；多 α 符号约束岭回归残差 |
| | **G2 (`fb526f06`)** | `0.2143` | **`0.2495`** | **`0.2495`** | **采纳 ★** | **`0.2332`** | **`100.0% / 100.0%`** | `0.00%` | **8/8 胜**，HL `+0.0352` `[+0.0200, +0.0523]`；物理链式 VPD 层，**胜专家 `0.2321`（6/8）且追平 TabM（`0.2498`）** |
| | *G3 S1 部分（2/4）* | *`0.2605`* | *`0.2849` (`r1c`)* | — | *在跑* | — | — | — | *仅完成 2 任务（`IUACAAS`/`TheAutomators`：`r1c 0.2849`、`r1b 0.2800`；非全套件不作曲线绘制）* |
| **`gh1_mode_b`**<br>`evo:c8203f893e4d` (L4 GPU) | Boot S1 (`b1a`) | `0.0000` | `0.2224` | — | 毕业 | `0.2224` | `100.0%` | `0.00%` | 确定性冷启动达标毕业（`c7de14f0`，`b1b=0.1470`） |
| | **G0 Seed** | `0.1501` | — | `0.1501` | 基线 | `0.0000` | `90.0% / 89.1%` | `0.00%` | 32 回合初始基线 |
| | **G1 (`c7de14f0`)** | `0.1526` | `0.2231` | **`0.2231`** | **采纳 ★** | `0.2224` | **`100.0% / 100.0%`** | `0.00%` | **8/8 胜**，HL `+0.0705` `[+0.0311, +0.1108]`；符号约束岭回归 + GBDT 混合 |
| | **G2 (`fe5a17db`)** | `0.2173` | **`0.2297`** | **`0.2297`** | **采纳 ★** | `0.2268` | **`100.0% / 100.0%`** | `0.00%` | **8/8 胜**，HL `+0.0124` `[+0.0044, +0.0212]`；**首次在温室采纳 CUDA `timexer_revin`（`ce6bf3e6`，15/16 回合实调）** |

**B. NEON 淡水湖泊 v2（`aquatics.neon.daily@1`，8 站稀疏传感器；V28 运行时参考：`naive=0.0000`、`expert_eq=-0.0669` [先于 V30 `chla` 校准]、`past_only=-0.1885`）**

| 运行 | 代 / 阶段 | 在任分 | 最佳候选 | 采纳阶梯 | 结论 | 固定模板 | 物理探针 (3/3 主动) | 裁剪前违约 | 关键机制与子集声明 |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **`lake1_mode_b`**<br>`evo:2064fb04d669` (L4 GPU) | Boot S1 (`b1a`) | `0.0000` | `+0.0596` | — | 毕业 | `+0.0596` | `91.7%` | `0.00%` | 确定性冷启动达标毕业（`e3451dbe`） |
| | **G0 Seed** | `+0.0524` | — | `+0.0524` | 基线 | `0.0000` | `62.5%` | `0.00%` | 起点即胜朴素与 V28 运行时专家 |
| | **G1 (`e3451dbe`)** | `+0.0524` | **`+0.0954`** | **`+0.0954`** | **采纳 ★** | `+0.0596` | **`89.6%`** | `0.00%` | **6/8 胜**，HL `+0.0431` `[+0.0088, +0.0825]`；亨利定律溶氧 + 对数 AR 辐射；动态装 `neuralforecast`/`pygam` |
| | **G2 (`7966f2d4`)** | `+0.0705` | `+0.0869` | `+0.0954` | 保留 | **`+0.0807`** | **`91.7%`** | `0.00%` | `interval_crosses_zero`（5/8，CI `[-0.0062, +0.0385]`）；固定模板 `+0.060 → +0.081`，7/8 站 3/3 满通 |
| | *G3 `S1*` 子集（4/8）* | `+0.0772` | **`+0.0995`** (`5db561a5`) | — | *S1 子集* | — | **`100.0%`** | `0.00%` | **4/4 全胜**（`FLNT/SUGG/CRAM/BLWA`），HL `+0.0159`；**显式 `S1*` 4 站子集（虚线标注）** |
| **`lake1_mode_a`**<br>`evo:8fa803a97dbb` (CPU) | Boot S1–S2 | `0.0000` | `+0.0173` | — | 未毕业 | `+0.0173` | `75.0%` | `0.00%` | `below_half_agent_baseline` |
| | **G0 Seed** | `+0.0407` | — | `+0.0407` | 基线 | `0.0000` | `66.7%` | `0.00%` | 32 回合初始基线 |
| | **G1 (`b8493ec5`)** | `+0.0651` | `+0.0589` | `+0.0407` | 保留 | `+0.0123` | **`79.2%`** | `0.00%` | `below_practical_delta`（2/8，相对池化 Seed `+0.0651`）；探针提升 `+12.5pp` |
| | *G2 `S1*` 子集（4/8）* | `+0.0514` | **`+0.0826`** (`22b82efc`) | — | *S1 子集* | — | `75.0%` | `0.00%` | **4/4 全胜**（`FLNT/PRPO/CRAM/LIRO`），HL `+0.0312`；**显式 `S1*` 4 站子集（虚线标注）** |

#### 2. 跨领域 `@1` 完整 10 代全轨迹（`evo:397683837e37`）与 Mode B 伴随轨迹（`evo:f36f6db6f74b`）

套件 `ecology.control.cross_domain@1`（8 训：`expert_eq=0.2878`，账本 `past_only=0.1519`）。`evo:397683837e37` 完整记录了硬因果探针门控在 G3–G5 连续拦截高分投机捷径、直至 G7–G9 因果探针突破 `92%–94%` 后连续三轮采纳的全过程：

| 代 | 在任分 | 最佳候选（摘要） | 采纳阶梯 | 结论 | 快通 | 探针（候选 / 采纳） | 裁剪前违约 | 决策与门控法医备注 |
| ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :--- |
| **G0** | `0.2546` | — | `0.2546` | 基线 | 否 | `86.8%` | `0.00%` | 32 回合 Seed 初始基线 |
| **G1** | `0.2552` | `0.2683` (`6ee5f4f0`) | `0.2546` | **拦截 ✕** | 否 | `78.0%` | `0.00%` | `probe_gate_failed`（4 温室任务未达标） |
| **G2** | `0.2552` | `0.2663` (`31475427`) | `0.2546` | 保留 | 否 | `84.6%` | `0.00%` | `interval_crosses_zero`（5/8，HL `+0.0111`） |
| **G3** | `0.2556` | **`0.3219`** (`dacf6171`) | `0.2546` | **拦截 ✕** | 否 | **`69.9%`** | `0.00%` | **`probe_gate_failed`**：虽 `+0.0664` CI>0（7/8），探针崩至 `69.9%` 被硬门控现场拦截 |
| **G4** | `0.2594` | **`0.3155`** (`634c4271`) | `0.2546` | **拦截 ✕** | 否 | **`74.0%`** | `0.00%` | **`probe_gate_failed`**：虽 `+0.0561` CI>0（7/8），探针仅 `74.0%` 再次拦截 |
| **G5** | `0.2594` | **`0.3079`** (`9f93176a`) | `0.2546` | **拦截 ✕** | 否 | **`70.5%`** | `0.00%` | **`probe_gate_failed`**：虽 `+0.0485` CI>0（7/8），探针 `70.5%` 第三次拦截 |
| **G6** | `0.2757` | `0.3049` (`a0f70064`) | `0.2546` | 保留 | 否 | **`90.5%`** | `0.00%` | `interval_crosses_zero`（5/8）— 探针首次突破 `≥90%` |
| **G7** | `0.2553` | `0.3049` (`705e0020`) | **`0.3049`** | **采纳 #1 ★** | 否 | **`92.3%`** | `0.00%` | **7/8 胜**，HL `+0.0496` `[+0.0187, +0.0806]` — **正式反超双域专家 `0.2878`** |
| **G8** | `0.3044` | `0.3097` (`a`) | **`0.3070`** (`b`) | **采纳 #2 ★** | 是 | `89.9%` / **`94.1%`** | `0.00%` | 采纳 `b`（`b39400ec`，`pareto_improvement`，5/0/3，`+0.0026`；兄弟 `a` CI 跨零） |
| **G9** | `0.3070` | **`0.3130`** (`a`) | **`0.3130`** (`a`) | **采纳 #3 ★** | 是 | **`92.4%`** | `0.00%` | 采纳 `a`（`f61644c2`，`pareto_improvement`，4/0/4，`+0.0060`；胜专家 `+0.0252`） |
| **G10** | `0.3129` | **`0.3181`** (`eaaf50c3`) | `0.3130` | 保留 | 否 | `90.4%` | `0.00%` | 末代全回合复核确认在任 `0.3129`；候选 `0.3181`（6/8，CI `[-0.0008, +0.0128]`） |

- **伴随跨领域 Mode B（`evo:f36f6db6f74b`，L4 GPU，SQLite G0–G8 + G9 S1/S2）**：

| 代 / 阶段 | 在任分 | 最佳候选（摘要） | 采纳阶梯 | 结论 | 探针 | 裁剪前违约 | 法医备注 |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| **G0** | `0.2541` | — | `0.2541` | 基线 | `87.9%` | `0.03%` | 32 回合初始基线 |
| **G1–G5** | `0.2541` | — | `0.2541` | 无合格候选 | `87.9%` | `0.00%` | `no_candidates` / G4 `relay_no_viable_candidate`；期间动态装 `neuralforecast 3.4.1`、`timesfm 3.0.2` 与 HF `timesfm-2.5` |
| **G6 (`4b795aca`)** | `0.2538` | **`0.2920`** | **`0.2920`** | **采纳 ★** | **`98.0%`** | `0.00%` | **8/8 全胜**，HL `+0.0382` `[+0.0213, +0.0573]`，固定模板 `0.2876`；胜双域专家 `0.2878` |
| **G7 (`15b84527`)** | `0.2921` | `0.2993` | `0.2920` | 保留 | `97.2%` | `0.00%` | `interval_crosses_zero`（6/1/1，HL `+0.0073` `[-0.0019, +0.0165]`） |
| **G8 (`89f944c3`)** | `0.2958` | `0.2995` | `0.2920` | 保留 | `97.2%` | `0.00%` | `below_practical_delta`（4/4/0，HL `+0.0037`，固定模板 `0.2994`） |
| *G9 `S1*` / `S2*`（4/8）* | `0.2920` / `0.2996` | **`0.3279`** / `0.3073` | — | *S1/S2 子集* | `100.0%` / `98.4%` | `0.00%` | `735e8647` 在 S1 4/4 胜（`+0.0181`）、S2 3/4 胜（`+0.0076`）；尚未进入全 8 任务决赛 |

#### 3. V26 温室 7 代 Mode B 参照轨迹（`evo:797b0d4f9b30`，G0–G7）

套件 `greenhouse.control.climate@1`（L4 GPU，4 次采纳，G3 起持续 `100.0%` 探针、`0.00%` 违约）：

| 代 | 在任分 | 最佳候选（摘要） | 采纳阶梯 | 结论 | 快通 | 固定模板 | 探针 | 裁剪前违约 | 关键机制与检验明细 |
| ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :--- |
| **G0** | `0.1392` | — | `0.1392` | 基线 | 否 | `0.0000` | `90.6%` | `0.00%` | 32 回合初始基线 |
| **G1** | `0.1392` | `0.1743` (`6f157ff5`) | **`0.1743`** | **采纳 #1 ★** | 否 | `0.1742` | `97.5%` | `0.00%` | **6/8 胜**，HL `+0.0351` `[+0.0100, +0.0593]`；符号岭残差 + VPD 裁剪；动态装 `neuralforecast` |
| **G2** | `0.1752` | `0.1917` (`cba58d8e`) | **`0.1917`** | **采纳 #2 ★** | 否 | `0.1927` | `98.8%` | `0.00%` | **7/8 胜**，HL `+0.0165` `[+0.0005, +0.0311]`；Ridge+LGBM+kNN OOF 凸融合；训练 `dlinear_revin` |
| **G3** | `0.1927` | `0.2113` (`74866ebb`) | **`0.2113`** | **采纳 #3 ★** | 是 | `0.2113` | **`100.0%`** | `0.00%` | **8/8 胜**，HL `+0.0186` `[+0.0121, +0.0272]`；同相位气候学拉回；训练 `tabm_residual_v1` |
| **G4** | `0.2113` | **`0.2170`** (`8f7ef1a3`) | **`0.2170`** | **采纳 #4 ★** | 是 | `0.2170` | **`100.0%`** | `0.00%` | **8/8 胜**，HL `+0.0057` `[+0.0008, +0.0102]`；未来控制阶跃线性通道 + 向量化缓存 |
| **G5** | `0.2170` | `0.2184` (`d71eafb7`) | `0.2170` | 保留 | 是 | `0.2184` | **`100.0%`** | `0.00%` | `below_practical_delta`（6/8，HL `+0.0014` `[-0.0013, +0.0043]`）；训练 2 个 TabM CUDA 工件 |
| **G6** | `0.2170` | `0.2195` (`ae695904`) | `0.2170` | 保留 | 是 | `0.2195` | **`100.0%`** | `0.00%` | `below_practical_delta`（5/8，HL `+0.0026` `[-0.0043, +0.0083]`） |
| **G7** | `0.2117` | `0.2208` (`47474a63`) | `0.2170` | 保留 | 否 | `0.2202` | **`100.0%`** | `0.00%` | 全回合回归复核 `interval_crosses_zero`（4/8，HL `+0.0092` `[-0.0052, +0.0295]`） |

> 同套件 V26 Mode A（`evo:e1fb55ed1b1c`）轨迹为 `G0 0.1170 (88.1%) → G1★ 0.2130 (100%, 8/8) → G2 0.2169 → G3★ 0.2343 (100%, 7/8)`；V28 两路（G2 `0.2495` / `0.2297`）仅用 2 代即全面反超 V26 7 代节奏。

#### 4. 温室 v1 封存未来期 3 步演进链（零泄漏三切分同步攀升）

来源：[`docs/evolution.md`](evolution.md) §§14, 19–21（`greenhouse.wide.climate@2`，参考线：`expert_equal_history` 训 `0.1464` / 留出 `0.1696`；封存 `validation` 覆盖全部 10 个隔间且进化期曝光 `0` 次）：

| 演进步骤 | Harness 摘要 · Run ID | 训练集 `model_selection` | 未见留出 `holdout` | 封存未来期 `validation`（10 隔间） | 封存期较上步 Δ [95% CI]（胜站数） | 核心演进机制 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **Step 0 · Seed** | `seed` · `evo:9eca5239360b` | `0.098` | `0.109` *(6 站)* | **`0.093`** | — | 初始起点基线 |
| **Step 1 · G2b ★** | `bcf9e0` · `evo:9eca5239360b` | `0.171` | `0.171` *(6 站)* | **`0.150`** | **`+0.057`** `[+0.028, +0.086]` (**9/10**) | 基线锚定逐格残差模型（封存期反超 Train 专家 `0.1464`） |
| **Step 2 · G1a ★** | `440adc` · `evo:dff1826d9d8e` | `0.183` | `0.190` *(2 站)* | **`0.166`** | **`+0.016`** `[+0.005, +0.027]` (**8/10**) | 昼夜周期剖面锚 + 3σ 残差收缩 |
| **Step 3 · G1b+G6b ★** | `317717` · `evo:0f0d4068b8b1` | **`0.195`** | **`0.216`** *(2 站)* | **`0.175`** | **`+0.0094`** `[+0.0003, +0.0175]` (**9/10**) | 档案堆叠双采纳（`0c5af3 → 317717`）；累计 **`+0.082 (+88% 相对提升)`** |

### D1 2026-12-25 最新 4 路 V28 实时进化 10.5h 法医账本

> **快照时刻**：`2026-12-25 04:24–04:26 UTC`（从 Google Drive 只读拉取，零干扰运行中 Colab 实例）。  
> **统一运行配置**：`generations=10`, `candidates=2`, `repeats=2`, `beam_width=2`, `relay_stages=2`, `minutes=30.0`, `evolver_minutes=75.0`, `concurrency=8`, `model=token-plan/Sage-S2.1-Flash-Data`, `bootstrap_max_steps=3`, `auto_fast_track=true`, `reuse_incumbent=true`（已完成轮次均为完整 `agent_episode` 尺度，`fast_evaluations=0`）。  
> **独立验收状态**：4 路均处于 `running` 状态（第 2–3 代 / 共 10 代），**`exposures = 0`（尚未运行留出 `holdout` 或封存 `validation` 验收）**。

#### 1. 四路实时总表

| 别名 | Run ID | 套件（训/留） | 模式 / 硬件 | 运行进度（已跑） | 回合完成/启动 | 采纳 | Gen 0 Seed | 最佳采纳（代 · 摘要） | 固定模板 | HL Δ [95% CI]（胜/负/平） | 探针 / 主动探针 | 裁剪前违约 | Mode B GPU / 动态获取 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| **`gh1_mode_a`** | `evo:dc2ff283ce91` | `greenhouse.control.climate@1` (`8/2`) | Mode A · CPU C8 | 2/10 完，**G3 S1** 在跑（`10.51h`） | `115/123` | **2** | `0.1469` | **`0.2495`**（G2 `fb526f06`） | **`0.2332`** | `+0.0352` `[+0.0200, +0.0523]` (**8/0/0**) | **`100.0%` / `100.0%`** | **`0.00%`** | N/A（纯 CPU） |
| **`gh1_mode_b`** | `evo:c8203f893e4d` | `greenhouse.control.climate@1` (`8/2`) | Mode B · L4 GPU C8 | 2/10 完，**G3** 训练中（`10.52h`） | `113/113` | **2** | `0.1501` | **`0.2297`**（G2 `fe5a17db`） | `0.2268` | `+0.0124` `[+0.0044, +0.0212]` (**8/0/0**) | **`100.0%` / `100.0%`** | **`0.00%`** | **训练 4 个 CUDA 工件；采纳池化 `timexer_revin` (`ce6bf3e6`)，15/16 计分回合实调 CUDA（均 `17.94s/ep`）** |
| **`lake1_mode_b`** | `evo:2064fb04d669` | `aquatics.neon.daily@1` (`8/2`) | Mode B · L4 GPU C8 | 2/10 完，**G3 S2** 在跑（`10.51h`） | `112/120` | **1** | `+0.0524` | **`+0.0954`**（G1 `e3451dbe`） | `+0.0596` *(G2 `+0.0807`)* | `+0.0431` `[+0.0088, +0.0825]` (**6/2/0**) | **`89.6%` / `89.6%`** *(G2 `91.7%`; G3 S1 `100%`)* | **`0.00%`** | **实时从 PyPI 动态安装 `neuralforecast 3.4.1` 与 `pygam 0.12.0`；训练 1 个 `dlinear_revin` (`3d0f2503`，被 OOF 门控拦截）** |
| **`lake1_mode_a`** | `evo:8fa803a97dbb` | `aquatics.neon.daily@1` (`8/2`) | Mode A · CPU C8 | 1/10 完，**G2 S2** 在跑（`10.51h`） | `79/87` | **0** | `+0.0407` *(G1 池化 `0.0651`)* | 暂未采纳 *(G1 `+0.0589`; G2 S1 `+0.0826` 4/4)* | `0.0000` *(G1 `+0.0123`)* | G1 `-0.0062` `[-0.0327, +0.0322]` (2/6/0) | G0 `66.7%` · G1 `79.2%` · G2 S1 `75.0%` | **`0.00%`** | N/A（纯 CPU） |

> **关键进展与在跑领跑候选**：
> - `gh1_mode_a` 逐代轨迹：`0.1469`（G0）→ `0.2122`（G1 `e581626a`，HL `+0.0653`，CI `[+0.0426, +0.0948]`，8/8 胜，探针 `97.5%`）→ **`0.2495`**（G2 `fb526f06`，自主发现物理链式跨目标 VPD 饱和水汽压修正层，8/8 胜，`100.0%` 探针）；G3 S1 在跑候选 `r1c` 已达 `0.2849`、`r1b` 达 `0.2800`（同 2 任务在任 `0.2605`）。
> - `gh1_mode_b` 逐代轨迹：`0.1501`（G0）→ `0.2231`（G1 `c7de14f0`，HL `+0.0705`，8/8 胜，`100.0%` 探针）→ **`0.2297`**（G2 `fe5a17db`，首次在温室采纳自主训练的 CUDA 池化 `timexer_revin` 序列工件 `ce6bf3e6`，编译 `v28_action_policy` 符号控制头，`blend_uq=0.3003`、`+0.0155`、`blend_probe=100%`）；G3 刚完成第 4 个 CUDA 工件 `pooled_hybrid_resid`（`33a01596`，`custom:train_pooled_hybrid.py`，`sandbox_py`）。
> - `lake1_mode_b` 逐代轨迹：`+0.0524`（G0）→ **`+0.0954`**（G1 `e3451dbe`，自主发现同单位强迫松弛 + 亨利定律溶氧饱和耦合 + 对数 AR 辐射响应，探针 `62.5% → 89.6%`）；G2 决赛 `7966f2d4` 得 `+0.0869`（CI 跨 0 未采纳，但固定模板跃升至 **`+0.0807`**、探针 **`91.7%`** [7/8 站 3/3 满通]）；G3 S1 领跑 `r1a`（`5db561a5`，4 站子集）达 **`+0.0995`**（**4/4 全胜**，HL `+0.0159`，**`100.0%` [3/3] 主动探针**，`0.00%` 违约）。
> - `lake1_mode_a` G2 S1 领跑 `r1a`（`22b82efc`，4 站子集）达 **`+0.0826`**（**4/4 全胜**，HL `+0.0312`，探针 `75.0%`，`0.00%` 违约）。

#### 2. 温室控制 v2（`greenhouse.control.climate@1`）8 隔间逐任务明细

| 温室隔间 | `past_only` | `expert_eq` | `gh1_mode_a` G0 | `gh1_mode_a` G2 (`fb526f06`) | Δ vs `expert_eq` | `gh1_mode_b` G0 | `gh1_mode_b` G2 (`fe5a17db`, CUDA) | Δ vs `expert_eq` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 `AiCU` | `0.1324` | `0.2092` | `0.1771` | **`0.2123`** | `+0.0031` | `0.1424` | **`0.2239`** | `+0.0147` |
| 2018 `DeepGreens` | `0.1603` | `0.2301` | `0.1790` | **`0.2380`** | `+0.0079` | `0.1613` | **`0.2781`** | `+0.0480` |
| 2018 `Croperators` | `0.1435` | `0.2541` | `0.1779` | **`0.2953`** | `+0.0412` | `0.2114` | **`0.2799`** | `+0.0258` |
| 2018 `iGrow` | `0.0981` | `0.1427` | `0.0695` | **`0.1817`** | `+0.0390` | `0.1050` | `0.1369` | `-0.0058` |
| 2019 `AICU` | `0.1472` | `0.2188` | `0.1346` | **`0.2354`** | `+0.0167` | `0.0724` | `0.2131` | `-0.0057` |
| 2019 `Digilog` | `0.1356` | `0.2510` | `0.1285` | `0.2462` | `-0.0048` | `0.1108` | `0.1916` | `-0.0593` |
| 2019 `IUACAAS` | `0.1840` | `0.1890` | `0.0958` | `0.1820` | `-0.0070` | `0.0826` | **`0.1980`** | `+0.0090` |
| 2019 `TheAutomators` | `0.1626` | `0.3619` | `0.2132` | **`0.4048`** | `+0.0429` | `0.3149` | `0.3159` | `-0.0460` |
| **8 训均值** | **`0.1455`** | **`0.2321`** | **`0.1469`** | **`0.2495`** | **`+0.0174` (6/8)** | **`0.1501`** | **`0.2297`** | **`-0.0024` (4/8)** |

> **温室同套件外部 v2 SOTA 对照（`2026-12-16` `@1` 旧严格探针归档，严格分口径参考）**：
> `Chronos3_Small_FutureCov` 训练 `0.4154` / 全 10 隔间 `0.4239`（探针仅 **`47%`**）；`Chronos2_FutureCov` `0.3678` / `0.3726`（**`41%`**）；`Online_Control_Ridge` `0.3172` / `0.3226`（**`67%`**）；`TiRex2_Multivar` `0.3007` / `0.3135`（**`51%`**）；`TimesFM25_XReg_Future` `0.3123` / `0.3000`（**`53%`**）；`Online_ExtraTrees` / `Online_CatBoost` `0.2876` / `0.2814`（**`41%` / `53%`**）；`TabM_Control` 训练 **`0.2498`** / 全 `0.2549`（**`65%`**）；`Control_Ridge` 训练 `0.2505`（**`67%`**）；静态树 `ExtraTrees` `0.2336` / `CatBoost` `0.2288` / `XGBoost` `0.2214` / `LightGBM` `0.2160`（**`45%–57%`**）；而无因果编译的外部深度序列模型 `TimeXer_RevIN_Future` 仅 `0.1078`（探针 `24%`）、`DLinear_RevIN_Exog` `-0.0023`（探针 `35%`、违约 `1.10%`）——对比之下，本项目 Mode A G2（`0.2495`）在仅 2 代内追平 `TabM` 训练分并全胜静态树，Mode B G2（`0.2297`）通过编译因果 `timexer_revin` 将深度序列从 `0.1078 / 24%` 抬升至 `0.2297 / 100.0%` 且 `0.00%` 违约！

#### 3. NEON 淡水湖泊 v2（`aquatics.neon.daily@1`）8 站点逐任务明细

> **诚实口径说明**：下表中 `expert_equal_history = -0.0669`（`expert = -0.1160`、`past_only_expert = -0.1885`、`recipe_seed = -0.2317`）系从 V28 实时运行账本提取的同运行时基线（当时为 V30 之前线性 `chla` + 180 天日历配置，致 `TOMB/BLWA/CRAM` 受拖累）；V30 提交 `87917e1` 随后已为 `aquatics` 专家补齐 `log1p_targets = ["chlorophyll_a"]` 与 300 天日历守卫。该套件全部 3 项探针均为有向物理探针（`air_temp→water_temp (+)`、`air_temp→DO (-)`、`solar→chla (+)`）。

| NEON 站点 | `past_only` (V28) | `expert_eq` (V28 运行时) | `lake1_mode_b` G0 | `lake1_mode_b` G1 (`e3451dbe`) | Δ vs `expert_eq` | G1 探针 | `lake1_mode_a` G0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NEON_BARC` | `-0.0474` | `+0.0589` | `+0.1242` | **`+0.1664`** | `+0.1075` | `83.3%` *(G2 `100%`)* | `+0.1225` |
| `NEON_SUGG` | `-0.2766` | `-0.0303` | `+0.0713` | **`+0.0587`** | `+0.0889` | `100.0%` | `+0.0818` |
| `NEON_BLWA` | `-0.1089` | `-0.2639` | `-0.0609` | **`+0.0739`** | `+0.3378` | `100.0%` | `+0.0248` |
| `NEON_FLNT` | `-0.2808` | `+0.1341` | `+0.1779` | **`+0.1904`** | `+0.0563` | `100.0%` | `+0.1166` |
| `NEON_TOMB` | `-0.5900` | `-0.4361` | `+0.0192` | **`+0.1263`** | `+0.5625` | `100.0%` | `-0.1092` |
| `NEON_CRAM` | `-0.2151` | `-0.1588` | `0.0000` | **`+0.0365`** | `+0.1953` | `100.0%` | `0.0000` |
| `NEON_LIRO` | `-0.0139` | `+0.0717` | `0.0000` | `-0.0063` *(G2 `+0.0280`)* | `-0.0780` | `33.3%` | `0.0000` |
| `NEON_PRPO` | `+0.0248` | `+0.0888` | `+0.0874` | **`+0.1176`** | `+0.0288` | `100.0%` | `+0.0889` |
| **8 站均值** | **`-0.1885`** | **`-0.0669`** | **`+0.0524`** | **`+0.0954`** | **`+0.1624` (7/8)** | **`89.6%`** | **`+0.0407`** |

### D2 微宇宙 `@2` 物理孔隔离（4 路 10/10 代完结）

| 方法 / 运行 | Run ID 与进度 | 4 训 `skill` | Δ vs `expert_eq` | 反事实探针 | 裁剪前违约 | 法医备注 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **V21 Mode A（峰值 · CPU）** | `evo:66985e3d65dc`（10/10，4 采纳） | **`0.2948`** *(G6b 采纳 `0.2940`)* | **`+0.0557`** (4/4) | `94.1%` | **`0.00%`** | G0 `0.1797 → 0.2948`；机理锚 + 三族残差 |
| **V23 Mode A（均衡 · CPU）** | `evo:f2f8c2284af7`（10/10，4 采纳） | **`0.2895`** *(G9b 采纳 `0.2887`)* | **`+0.0504`** (4/4) | **`99.2%`** | **`0.00%`** | G0 `0.2240 → 0.2895`；近满因果 + 大幅胜专家 |
| **V21 Mode B（L4 GPU）** | `evo:8e104ef1a536`（10/10） | **`0.2803`** *(G7a 采纳)* | **`+0.0412`** (4/4) | `95.3%` | **`0.00%`** | G0 `0.2277 → 0.2803`；4/4 全胜专家 |
| **V23 Mode B（双 CUDA 制品）** | `evo:018380aca2b2`（10/10） | **`0.2738`** *(G9a 采纳 `0.2735`)* | **`+0.0347`** (4/4) | **`100.0%`** | **`0.00%`** | G0 `0.1868 → 0.2738`；采纳 `dlinear_revin` + `timexer_revin` 双 CUDA 序列制品，净胜同轮无制品兄弟 G9b（`0.2680`）达 `+0.0055` |
| `expert_equal_history` | 内置控制专家 | `0.2391` *(留出 `0.3142`)* | `0.0000` | `100.0%` | `0.00%` | `@2` 物理孔零交集基准 |
| `past_only_expert` | 内置纯历史对照 | `0.1229` | `-0.1162` | `70.1%`（稀释 `0%`） | `0.00%` | 缺失 25× 脉冲稀释控制 |

> **分口径参考（Dec 16 `@1` 非隔离微宇宙外部 v2 SOTA，不可与 `@2` 混比）**：`TabPFNv2_Pooled` 全 `0.4725`（训 `0.4857`/留 `0.4459`）但探针仅 **`58%`**；`Pooled_ET_Residual` `0.4530`（**`34%`**）；`ExtraTrees_Online` `0.4461`（**`42%`**）；`TabICLv2_Pooled` `0.4443`（**`63%`**）；`Pooled_Ridge` `0.3530`（`70%`）；`NSM_UDE_Pulse` `0.3452`（**`98%`**）；`expert_equal_history` `0.3443`（`100%`）；`past_only_expert_equal_history` `0.2095`（`30%` 旧严格探针）。

### D3 跨领域 `@1` 全量进化记录与探针门控消融

套件 `ecology.control.cross_domain@1`（8 训：4 温室 + 4 微宇宙 `@1`）。

| 方法 / 运行 | Run ID 与状态 | 8 训 `skill` | Δ vs `expert_eq` | 反事实探针 | 裁剪前违约 | 法医备注 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **V16-Final Mode A（CPU）** | `evo:5c57fd1ed636`（停于 G9） | **`0.3420`** *(G7a 候选 `0.3442`)* | **`+0.0542`** (8/8) | **`92.5%`** *(G7a `95.0%`)* | ≤5% 达标 | G0 `0.2809 → 0.3420`，G3a 采纳相对当轮在任 `0.2726` 净增 `+0.0695`（8/8 胜） |
| **V26/V27 完结 Mode A（CPU）** | `evo:397683837e37`（10/10 完结，3 采纳） | **`0.3130`**（G9 采纳 `f61644c2`） | **`+0.0252`** | `92.4%` | **`0.00%`** | Dec 24 完整 10 代收官（G7 `0.3049` → G8 `0.3070` → G9 `0.3130`） |
| **V21 Mode B（L4 GPU）** | `evo:c70344731012`（停于 G6） | **`0.3065`**（G4a 采纳） | **`+0.0187`** (8/8) | **`93.0%`** | **`0.00%`** | G0 `0.2619 → 0.3065`，8/8 胜（GH `0.1908`/`95.0%`，MC `0.4221`/`91.1%`；G5a `0.3002` 欠复本假阳性已被 Manski 洁净复核回放拦截） |
| **V26 Mode B（L4 GPU）** | `evo:f36f6db6f74b`（8/10，1 采纳） | `0.2920`（G6 采纳 `4b795aca`） | `+0.0042` | **`98.0%`** | **`0.00%`** | 双域近满分因果保真 |
| *V23 Mode A（参考）* | `evo:35569f83f15f` | *`0.2914`*（G4a，CI 跨 0 未采纳） | *`+0.0036`* | *`90.4%`* | *`0.00%`* | 验证严格 95% 统计拦截 |
| *V15 无探针门控（消融对照）* | `evo:3ea29ec3b82d`（无硬门控） | *`0.2925`*（G0 `0.2361`） | *`+0.0047`* | ***`65.2%`*** | — | **关键消融**：关闭探针硬门控即出现相关性投机 |
| `expert_equal_history` | 内置控制专家 | `0.2878` *(留出 `0.2936`)* | `0.0000` | `100.0%` | `0.00%` | GH `0.2273` / MC `0.3484` |
| `past_only_expert` | 内置纯历史对照 | `0.1833` *(留出 `0.1762`)* | `-0.1045` | `55.0%` *(Dec 16 `32%`)* | `0.00%` | GH `0.1546` / MC `0.2120` |

### D4 四轨 244 项外部基线完整榜单（最新 `v2_disjoint` 126 项 + 历史 `v1` 118 项）

![最新 v2_disjoint 双域外部基线精度–因果分布（含因果动作掩码 FM 消融与 3 梯队门控区分）](images/readme-v2-accuracy-vs-causality.png)

本节以最新零泄漏、物理单元严格零交集的 **`v2_disjoint` (`@2` + 温室 `HEAD 423be42+`) 126 项实测**为核心主表（温室 **33 模型** [30 项既有基线 + 3 项因果动作掩码/仅天气 FM 消融] × 微宇宙 `@2` **30 模型** × **4 大评测轨道** × **7 大方法家族** × [**38 篇同行评审文献**](../benchmarks/external_baselines/README.md)），并保留 **118 项 `v1` 历史预测基准**（D4.3–D4.4）。所有实测均严格在 `stage == "model_selection"` 执行（封存 `validation`/`final_test` 零触碰），多随机种子模型均报告 3 种子（`0, 1, 2`）精确配对 `mean ± std`，且门控直接调用 `ecogym.evaluation.gates.evaluate_candidate_gates(GatePolicy.from_suite_gates(...), incumbent_is_naive_template=True)` **分 Train / Holdout / All 独立判定**（含 `50%` 跨数据集组底线、主动控制 `AC ≥ 70%` 与单种子墙钟 `≤ 1800s`）。原始 JSON 与 3 梯队聚合总榜见 [`v2_disjoint BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)（历史 `@1` 归档见 [`results_v2_control/BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md)；历史 `@1` 切分因同培养孔跨日切分及跨任务重复采样导致微宇宙技能虚高约 `+0.15`，现已弃用）；配套全景图见 [双域总览](images/benchmark-control-v2-overview.png) · [温室详图](images/benchmark-control-v2-greenhouse.png) · [微宇宙 `@2` 详图](images/benchmark-control-v2-microcosm.png) · [双域探针图](images/benchmark-control-v2-cross-domain.png) · [v1 双域总览](images/benchmark-dual-domain-overview.png)。

#### D4.1 温室控制 v2 完整 33 模型总榜（`greenhouse.control.climate@1` · `HEAD 423be42+`）

> 8 训练 + 2 留出（`Sonoma`、`Automatoes`）；`47` 项有效探针 / `37` 项主动控制探针；`Probe N` 标注 `32` 为按 `ecogym` 精确探针样本量 `probe_sample_size=32` 实测，`64`† 为未重跑的低排名历史静态项；单种子墙钟带 `*` 表示复用了上游同轮缓存基座后的**无缓存估算单种子墙钟**（均 `≤ 1800s`）。关键 `ps=64 → ps=32` 门控迁移：`TiRex2_Multivar` 全集探针升至 `72%`（但训集无权任务均值 `69.2% < 70%` 仍 `Tr:✗`）、`Online_Control_Ridge`（TTA）升至 `72%`（留出仍 `HO:✗`）、`Online_CatBoost`（TTA）留出探针降至 `59%`（仍 `HO:✗`）。详细分梯队表与配对 Wilcoxon 检验见 [`BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)。

| # | Method | Track | Regime | Train (8) | Holdout (2) | All | Δ vs `past_only` | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | 3-Tier · Split Gates (Tr/HO/All) | Max 1-Seed Wall | Probe N |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | :---: |
| 1 | `Chronos3_Small_FutureCov` | Track I (Foundation) | `R2_static` | 0.4179 | 0.4575 | 0.4258 | +0.2741 | 51% (24/47) | 62% (23/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 397.9s | `32` |
| 2 | `Chronos3_Small_ActionMasked` | Track I (Foundation — Causal Action-Masked) | `R2_static` | 0.3898 | 0.3725 | 0.3864 | +0.2346 | 100% (47/47) | 100% (37/37) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 351.0s* | `32` |
| 3 | `Chronos2_FutureCov` | Track I (Foundation) | `R2_static` | 0.3701 | 0.3915 | 0.3744 | +0.2226 | 53% (25/47) | 59% (22/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 135.9s | `32` |
| 4 | `Online_Chronos2_Future_BiasCal` | Track III (R3 Online) | `R3_online` | 0.3702 | 0.3913 | 0.3744 | +0.2226 | 55% (26/47) | 62% (23/37) | 0.00% | Tier 2 (TTA) · Tr:✗/HO:✗/All:✗ | 120.6s* | `64`† |
| 5 | `Chronos3_Small_WeatherOnly` | Track I (Foundation — Causal Action-Masked) | `R2_static` | 0.3794 | 0.3531 | 0.3742 | +0.2224 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 350.7s | `32` |
| 6 | `Chronos2_ActionMasked` | Track I (Foundation — Causal Action-Masked) | `R2_static` | 0.3528 | 0.3369 | 0.3496 | +0.1979 | 100% (47/47) | 100% (37/37) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 114.1s | `32` |
| 7 | `Online_Control_Ridge` | Track III (R3 Online) | `R3_online` | 0.3195 | 0.3444 | 0.3245 | +0.1727 | 72% (34/47) | 86% (32/37) | 0.03% | Tier 2 (TTA) · Tr:✓/HO:✗/All:✓ | 27.8s | `32` |
| 8 | `TiRex2_Multivar` | Track I (Foundation) | `R2_static` | 0.3018 | 0.3648 | 0.3144 | +0.1626 | 72% (34/47) | 84% (31/37) | 0.00% | Tier 1 (R2) · Tr:✗/HO:✓/All:✓ | 131.6s | `32` |
| 9 | `TimesFM25_XReg_Future` | Track I (Foundation) | `R2_static` | 0.3173 | 0.2859 | 0.3110 | +0.1593 | 57% (27/47) | 73% (27/37) | 0.14% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 516.7s | `64`† |
| 10 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | `R3_online` | 0.2886 ± 0.0003 | 0.2912 ± 0.0017 | 0.2891 ± 0.0002 | +0.1373 | 64% (30/47) | 68% (25/37) | 0.00% | Tier 2 (TTA) · Tr:✗/HO:✗/All:✗ | 136.2s | `64`† |
| 11 | `Online_CatBoost` | Track III (R3 Online) | `R3_online` | 0.2830 ± 0.0002 | 0.3040 ± 0.0012 | 0.2872 ± 0.0003 | +0.1355 | 72% (34/47) | 80% (30/37) | 0.00% | Tier 2 (TTA) · Tr:✓/HO:✗/All:✓ | 87.1s | `32` |
| 12 | `TabM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2510 ± 0.0009 | 0.2745 ± 0.0001 | 0.2557 ± 0.0007 | +0.1039 | 75% (35/47) | 88% (33/37) | 0.00% | Tier 1 (R2) · Tr:✓/HO:✗/All:✓ | 34.7s | `32` |
| 13 | `Control_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2530 | 0.2660 | 0.2556 | +0.1039 | 70% (33/47) | 84% (31/37) | 0.10% | Tier 1 (R2) · Tr:✓/HO:✗/All:✓ | 0.4s | `32` |
| 14 | `TabICLv2_Control` | Track I (Foundation) | `R2_static` | 0.2321 ± 0.0014 | 0.2828 ± 0.0014 | 0.2422 ± 0.0009 | +0.0905 | 59% (28/47) | 70% (26/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 95.3s | `64`† |
| 15 | `expert_equal_history` | Built-in | `R2_static` | 0.2346 | 0.2510 | 0.2379 | +0.0861 | 100% (47/47) | 100% (37/37) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 0.4s | `32` |
| 16 | `Chronos3_Small_Univar` | Track I (Foundation) | `R2_static` | 0.2415 | 0.2209 | 0.2374 | +0.0856 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 9.0s | `64`† |
| 17 | `ExtraTrees_Control` | Track II (R2 Scratch) | `R2_static` | 0.2336 ± 0.0005 | 0.2389 ± 0.0002 | 0.2346 ± 0.0004 | +0.0829 | 66% (31/47) | 70% (26/37) | 0.01% | Tier 3 (Infeas) · Tr:✗/HO:✓/All:✗ | 5.6s | `64`† |
| 18 | `CatBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2290 ± 0.0018 | 0.2463 ± 0.0044 | 0.2325 ± 0.0023 | +0.0807 | 62% (29/47) | 68% (25/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✓/All:✗ | 10.4s | `64`† |
| 19 | `XGBoost_Control` | Track II (R2 Scratch) | `R2_static` | 0.2225 ± 0.0016 | 0.2469 ± 0.0018 | 0.2274 ± 0.0013 | +0.0756 | 55% (26/47) | 56% (21/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 5.6s | `64`† |
| 20 | `TiRex2_Univar` | Track I (Foundation) | `R2_static` | 0.2278 | 0.2105 | 0.2243 | +0.0725 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 31.6s | `64`† |
| 21 | `LightGBM_Control` | Track II (R2 Scratch) | `R2_static` | 0.2158 ± 0.0007 | 0.2442 ± 0.0024 | 0.2215 ± 0.0008 | +0.0697 | 50% (24/47) | 49% (18/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 2.9s | `64`† |
| 22 | `Chronos2_Univar` | Track I (Foundation) | `R2_static` | 0.2215 | 0.2098 | 0.2191 | +0.0674 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 8.5s | `64`† |
| 23 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | `R3_online` | 0.2123 | 0.1934 | 0.2085 | +0.0568 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 2 (TTA) · Tr:✗/HO:✗/All:✗ | 0.3s | `64`† |
| 24 | `TimesFM25_Univar` | Track I (Foundation) | `R2_static` | 0.2085 | 0.1864 | 0.2041 | +0.0523 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 18.3s | `64`† |
| 25 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | `R2_static` | 0.1971 | 0.1824 | 0.1942 | +0.0424 | 21% (10/47) | 0% (0/37) | 0.02% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.1s | `64`† |
| 26 | `Anomaly-Ridge` | Track II (R2 Scratch) | `R2_static` | 0.1862 | 0.1851 | 0.1860 | +0.0342 | 21% (10/47) | 0% (0/37) | 0.04% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.2s | `32` |
| 27 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | `R2_static` | 0.1822 | 0.1522 | 0.1762 | +0.0245 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 32.3s | `64`† |
| 28 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1526 | 0.1483 | 0.1518 | ref | 21% (10/47) | 0% (0/37) | 0.01% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.4s | `32` |
| 29 | `DLinear_Proxy` | Track II (R2 Scratch) | `R2_static` | 0.1344 | 0.1473 | 0.1370 | -0.0148 | 21% (10/47) | 0% (0/37) | 0.02% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.2s | `64`† |
| 30 | `DLinear_RevIN_Exog` | Track II (R2 Scratch) | `R2_static` | 0.1071 ± 0.0002 | 0.1265 ± 0.0040 | 0.1110 ± 0.0007 | -0.0408 | 91% (43/47) | 95% (35/37) | 0.01% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 24.9s | `32` |
| 31 | `recipe_seed_eq` | Built-in | `R2_static` | 0.1094 | 0.1009 | 0.1077 | -0.0441 | 21% (10/47) | 0% (0/37) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.4s | `64`† |
| 32 | `TimeXer_RevIN_Future` | Track II (R2 Scratch) | `R2_static` | 0.1023 ± 0.0035 | 0.1146 ± 0.0015 | 0.1047 ± 0.0026 | -0.0470 | 52% (24/47) | 42% (16/37) | 0.02% | Tier 3 (Infeas) · Tr:✗/HO:✓/All:✗ | 36.6s | `64`† |
| 33 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1518 | 20% (9/45) | 0% (0/36) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 24.7s | `64`† |

#### D4.2 微宇宙控制 `@2` 物理孔零交集完整 30 模型总榜（`microcosm.control.world_model@2`）

> 4 训练（`B1/B2_POOLED`、`B1/B2_OOD_A`）+ 2 未见 OOD 留出（`B1_OOD_B`、`B2_OOD_B`），`ecogym.loaders/6` 严格物理孔零交集；`90` 项总探针 / `63` 项主动控制探针。**`R3_online` TTA 与 `1800s` 预算披露**：在 `control_loader.py`（`ms_pairs`）孔序下，前 `4/20`（B1）与 `8/40`（B2）测试孔即覆盖 100% 未见环境组合，使 `R3_online` 测试期重拟合将后续 **80% OOD 测试孔转为分布内样本**；且 `TabICLv2_Online` 单种子耗时 **`1888.1s > 1800s`** 违反 `judge.Limits.total_seconds`，同时主动控制 `AC=62% < 70%` 门控失败。

| # | Method | Track | Regime | Train (4) | Holdout (2) | All | Δ vs `past_only` | Probes (All) | Active Ctrl (All) | Pre-Clip Viol | 3-Tier · Split Gates (Tr/HO/All) | Max 1-Seed Wall | Probe N |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | :---: |
| 1 | `TabICLv2_Online` | Track III (R3 Online) | `R3_online` | 0.3294 ± 0.0003 | 0.3582 ± 0.0002 | 0.3390 ± 0.0002 | +0.2077 | 73% (66/90) | 62% (39/63) | 0.00% | Tier 2 (TTA) · Tr:✗/HO:✗/All:✗ | **1888.1s (>1800s)** | `64`† |
| 2 | `TabPFNv2_Pooled` | Track I (Foundation) | `R2_static` | 0.3141 ± 0.0056 | 0.3239 ± 0.0008 | 0.3174 ± 0.0037 | +0.1860 | 73% (66/90) | 62% (39/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 10.3s | `32` |
| 3 | `ExtraTrees_Online` | Track III (R3 Online) | `R3_online` | 0.3072 ± 0.0014 | 0.3261 ± 0.0004 | 0.3135 ± 0.0010 | +0.1821 | 62% (56/90) | 46% (29/63) | 0.00% | Tier 2 (TTA) · Tr:✗/HO:✗/All:✗ | 24.5s | `32` |
| 4 | `CatBoost_Online` | Track III (R3 Online) | `R3_online` | 0.3038 ± 0.0008 | 0.3175 ± 0.0032 | 0.3084 ± 0.0015 | +0.1770 | 79% (71/90) | 69% (44/63) | 0.00% | Tier 2 (TTA) · Tr:✓/HO:✗/All:✗ | 20.8s | `32` |
| 5 | `Pooled_ET_Residual` | Track II (R2 Scratch) | `R2_static` | 0.3082 ± 0.0006 | 0.2948 ± 0.0003 | 0.3037 ± 0.0004 | +0.1724 | 52% (47/90) | 32% (20/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 2.6s | `32` |
| 6 | `TabICLv2_Pooled` | Track I (Foundation) | `R2_static` | 0.2831 ± 0.0005 | 0.3046 ± 0.0011 | 0.2903 ± 0.0006 | +0.1589 | 76% (68/90) | 66% (41/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✓/All:✗ | 11.8s | `32` |
| 7 | `RealMLP_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2900 ± 0.0024 | 0.2874 ± 0.0041 | 0.2891 ± 0.0002 | +0.1578 | 76% (68/90) | 66% (41/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✓/All:✗ | 61.2s | `32` |
| 8 | `Pooled_Ridge` | Track II (R2 Scratch) | `R2_static` | 0.2814 | 0.2871 | 0.2833 | +0.1520 | 93% (84/90) | 90% (57/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 0.6s | `32` |
| 9 | `TabM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2802 ± 0.0030 | 0.2857 ± 0.0030 | 0.2820 ± 0.0018 | +0.1506 | 89% (80/90) | 85% (53/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 55.8s | `32` |
| 10 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | `R2_static` | 0.2732 ± 0.0003 | 0.2784 ± 0.0028 | 0.2750 ± 0.0008 | +0.1436 | 71% (64/90) | 59% (37/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 10.9s | `64`† |
| 11 | `LightGBM_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2736 ± 0.0011 | 0.2701 ± 0.0012 | 0.2724 ± 0.0010 | +0.1411 | 90% (81/90) | 86% (54/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 3.9s | `64`† |
| 12 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | `R2_static` | 0.2671 ± 0.0009 | 0.2823 ± 0.0011 | 0.2722 ± 0.0009 | +0.1408 | 77% (69/90) | 67% (42/63) | 0.00% | Tier 3 (Infeas) · Tr:✓/HO:✗/All:✗ | 10.7s | `64`† |
| 13 | `MDR_SMap_EN` | Track II (R2 Scratch) | `R2_static` | 0.2640 | 0.2882 | 0.2721 | +0.1407 | 84% (76/90) | 78% (49/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 16.5s | `64`† |
| 14 | `XGBoost_Pooled` | Track II (R2 Scratch) | `R2_static` | 0.2710 ± 0.0008 | 0.2743 ± 0.0004 | 0.2721 ± 0.0005 | +0.1407 | 82% (74/90) | 75% (47/63) | 0.00% | Tier 1 (R2) · Tr:✓/HO:✗/All:✓ | 2.7s | `32` |
| 15 | `Pooled_ET_Direct` | Track II (R2 Scratch) | `R2_static` | 0.2587 ± 0.0035 | 0.2899 ± 0.0018 | 0.2691 ± 0.0029 | +0.1378 | 60% (54/90) | 43% (27/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 2.6s | `32` |
| 16 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2571 | 0.2878 | 0.2673 | +0.1359 | 84% (76/90) | 78% (49/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 2.3s | `64`† |
| 17 | `EDM_SMap` | Track II (R2 Scratch) | `R2_static` | 0.2627 | 0.2680 | 0.2645 | +0.1331 | 88% (79/90) | 83% (52/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 9.4s | `64`† |
| 18 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2698 ± 0.0109 | 0.2537 ± 0.0124 | 0.2644 ± 0.0051 | +0.1331 | 88% (79/90) | 83% (52/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 69.3s | `64`† |
| 19 | `Huber_a10` | Track II (R2 Scratch) | `R2_static` | 0.2426 | 0.2952 | 0.2601 | +0.1287 | 90% (81/90) | 86% (54/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 0.9s | `32` |
| 20 | `expert_equal_history` | Built-in | `R2_static` | 0.2304 | 0.2820 | 0.2476 | +0.1162 | 100% (90/90) | 100% (63/63) | 0.00% | **Tier 1 (R2) · Tr:✓/HO:✓/All:✓** | 0.3s | `32` |
| 21 | `MiRNN_Masked` | Track II (R2 Scratch) | `R2_static` | 0.2536 ± 0.0069 | 0.2298 ± 0.0100 | 0.2457 ± 0.0029 | +0.1143 | 77% (69/90) | 67% (42/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✓/All:✗ | 23.5s | `64`† |
| 22 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2353 | 0.2470 | 0.2392 | +0.1078 | 81% (73/90) | 73% (46/63) | 0.00% | Tier 1 (R2) · Tr:✗/HO:✓/All:✓ | 3.3s | `64`† |
| 23 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | `R2_static` | 0.2289 | 0.2584 | 0.2388 | +0.1074 | 53% (48/90) | 33% (21/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 107.2s | `64`† |
| 24 | `GPR_Matern_White` | Track II (R2 Scratch) | `R2_static` | 0.2468 ± 0.0000 | 0.2183 ± 0.0009 | 0.2373 ± 0.0003 | +0.1059 | 77% (69/90) | 67% (42/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 6.7s | `64`† |
| 25 | `SVR_RBF` | Track II (R2 Scratch) | `R2_static` | 0.2233 | 0.2640 | 0.2369 | +0.1055 | 61% (55/90) | 44% (28/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 1.0s | `64`† |
| 26 | `past_only_expert_equal_history` | Built-in | `R2_static` | 0.1206 | 0.1529 | 0.1314 | ref | 70% (63/90) | 57% (36/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.2s | `32` |
| 27 | `Univar_AR1` | Track II (R2 Scratch) | `R2_static` | 0.0807 | 0.1068 | 0.0894 | -0.0420 | 30% (27/90) | 0% (0/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.2s | `64`† |
| 28 | `recipe_seed_eq` | Built-in | `R2_static` | 0.0857 | 0.0954 | 0.0889 | -0.0424 | 70% (63/90) | 57% (36/63) | 100.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.3s | `64`† |
| 29 | `naive` | Built-in | `R1_cal_fit` | 0.0000 | 0.0000 | 0.0000 | -0.1314 | 30% (27/90) | 0% (0/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 0.4s | `64`† |
| 30 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | `R2_static` | -0.0727 | -0.0828 | -0.0760 | -0.2074 | 30% (27/90) | 0% (0/63) | 0.00% | Tier 3 (Infeas) · Tr:✗/HO:✗/All:✗ | 12.3s | `64`† |

#### D4.2b 温室动作掩码因果 FM 消融与 Mode B 基础设施差距剖析

| 消融对照（`greenhouse.control.climate@1`, `ps=32`, `R2_static`） | Train (8) | Holdout (2) | All (10) | Probes / AC | Pre-Clip Viol | 门控（Tr/HO/All） | 关键因果诊断 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `Chronos3_Small_FutureCov`（裸多变量 FM） | 0.4179 | 0.4575 | 0.4258 | 51% / 62% | 0.00% | ✗ / ✗ / ✗ | 未来动作通道含强观测混杂，反事实响应倒挂 |
| `Chronos3_Small_WeatherOnly`（屏蔽未来动作列） | 0.3794 | 0.3531 | 0.3742 | 21% / 0% | 0.00% | ✗ / ✗ / ✗ | 屏蔽未来动作列降 `-0.0516` 混杂分且 AC 归零 |
| **`Chronos3_Small_ActionMasked`**（动作盲 Chronos-3 + 拟合期符号岭头） | **0.3898** | **0.3725** | **0.3864** | **100% / 100%** | **0.00%** | **✓ / ✓ / ✓** | 严格复现 V39 Mode B 因果分解，全 10 隔间 47/47 探针全通 |
| **`Chronos2_ActionMasked`**（动作盲 Chronos-2 + 拟合期符号岭头） | **0.3528** | **0.3369** | **0.3496** | **100% / 100%** | **0.00%** | **✓ / ✓ / ✓** | 轻量 114s/种子，全 10 隔间 47/47 探针全通 |
| **V39 Mode B 自进化**（`e1ac9799`, `chronos3_cov` + 符号 IRLS 岭） | **0.3232** *(模板 `0.3285`)* | **0.2926** | **0.3171** | **90% / 89%** *(留 `88%/83%`)* | **0.00%** | **✓ / ✓ / ✓** | 自主发现相同分解结构；与上行 `+0.067` 差距源于 Mode B 代理层限幅 |

- **Mode B 代理/推理层基础设施差距（`faa40e3` + V43 已在 `src/` 全量闭合，待 Colab V43 复测）**：代码逐行核验（`src/ecogym/episodes/models/{catalog,broker,worker_main}.py`）表明，V39 Mode B 虽与外部基准接收 100% 比特一致的 `fit_df`（含 46 行隔离带）与因果历史，但当时 Mode B 内部 TSFM 代理存在 6 项工程限幅：① `max_covariates=8/10` 截断其余目标通道、历史设定值及 10–15 路物理传感器（外部放开全部 19–28 路安全外生列）；② `worker_main.py` Chronos 仅取单分位数 `quantile_levels=[0.5]`（外部取 `0.1..0.9` 九分位均值）；③ `broker.py` 对非配对历史通道及被 `mask_future_roles=["action"]` 移出配对集的历史动作列施加过紧 `[p0.5, p99.5]` Winsor 裁剪（外部宽 IQR 守卫裁剪率 `0.0%`）；④ `worker_main.py` 向 Chronos 直传未插补未来/配对历史 NaN（`AICU` `stage_future` 缺测率 `36.2%`）且未过滤单调漂移列；⑤ T4 `sm_75` 在 PyTorch ≥ 2.3 下 `is_bf16_supported()` 默认含软件模拟导致隐性回退；⑥ TiRex-2 缺少分位均值与拟合期协变量标准化。**提交 `faa40e3` 现已在 `src/` 中全面解除上述 6 项限幅，并由 V43 WS-1 进一步闭合 V42 实跑暴露的 Chronos 异构键批分组（零 HTTP 500）、分段面板 `valid_lengths` 裁剪（消除 497 行假中位数平台与稀释探针倒挂，缓存升级至 `10/11/12`）与离线 TabPFN / HF 符号链接溯源**，待 Colab V43 发行部署后重新基准复测以验证该 `+0.06–0.08` 精度空间的闭环释放。
- **历史 `@1` 切分归档说明**：旧版 `2026-12-16` `@1` 榜单（`results_v2_control/BENCHMARK_SUMMARY.md` 与 `images/fig6-external-baselines-leaderboard.png`）中微宇宙 `@1` 因同物理孔跨日切分与跨任务复用使 `TabPFNv2_Pooled (0.4725)` 等分数较严格 `@2` 物理孔零交集（`0.3174`）虚高约 `+0.15`，现仅作历史方法论对照存档，不再作为主榜引用。

#### D4.3 温室 v1 完整 30 模型 + 自进化总榜（`greenhouse.wide.climate@2`）

> 8 训练 + 2 留出（`Sonoma`、`IUACAAS`）；全量 30 项外部/内置基线 + 4 项 Track IV 里程碑逐行复现自 [`results/BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md) §2.1（括号内 `#k` 为留出榜排名）。配套柱状图见 [`benchmark-greenhouse-fair.png`](images/benchmark-greenhouse-fair.png)。

| # | Method | Track | Train (8) | Holdout (2) | Δ vs `expert_eq` (tr) | Δ vs `expert_eq` (ho) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `Chronos3_Small_Covariates` | Track I (Foundation) | 0.2690 | 0.2928 | +0.1226 | +0.1232 (#1) |
| 2 | `Chronos3_Small_Univar` | Track I (Foundation) | 0.2315 | 0.2437 | +0.0851 | +0.0741 (#4) |
| 3 | `Chronos2_Covariates` | Track I (Foundation) | 0.2311 | 0.2592 | +0.0847 | +0.0896 (#2) |
| 4 | `Online_Chronos2_BiasCal` | Track III (R3 Online) | 0.2306 | 0.2587 | +0.0841 | +0.0891 (#3) |
| 5 | **Evo Local 4-Run G9** | Track IV (Evo) | 0.2180 | 0.2160 | +0.0716 | +0.0464 (#11) |
| 6 | `ChronosBolt_Base` | Track I (Foundation) | 0.2143 | 0.2316 | +0.0678 | +0.0620 (#6) |
| 7 | `Chronos2_Univar` | Track I (Foundation) | 0.2104 | 0.2330 | +0.0640 | +0.0634 (#5) |
| 8 | **Evo Colab V4 G7a (adopted)** | Track IV (Evo) | 0.2067 | N/A (train-only) | +0.0602 | — |
| 9 | `Online_EW4d_AdaptiveAR` | Track III (R3 Online) | 0.2034 | 0.2258 | +0.0570 | +0.0562 (#9) |
| 10 | `Online_ExtraTrees_Refit` | Track III (R3 Online) | 0.2031 ± 0.0001 | 0.2266 ± 0.0009 | +0.0567 | +0.0570 (#8) |
| 11 | **Evo Colab V9 G6d (adopted)** | Track IV (Evo) | 0.2023 | N/A (train-only) | +0.0559 | — |
| 12 | `Online_EWMA_Anomaly_Ridge` | Track III (R3 Online) | 0.2016 | 0.2286 | +0.0552 | +0.0590 (#7) |
| 13 | `TimesFM25_Univar` | Track I (Foundation) | 0.1995 | 0.2129 | +0.0531 | +0.0433 (#12) |
| 14 | `TimesFM25_XReg` | Track I (Foundation) | 0.1952 | 0.2111 | +0.0488 | +0.0415 (#13) |
| 15 | `EWMA_Diurnal_StaticAR` | Track II (R2 Scratch) | 0.1856 | 0.2177 | +0.0392 | +0.0481 (#10) |
| 16 | `Anomaly-Ridge` | Track II (R2 Scratch) | 0.1785 | 0.2042 | +0.0321 | +0.0346 (#17) |
| 17 | `ExtraTrees_Anomaly` | Track II (R2 Scratch) | 0.1769 ± 0.0006 | 0.2084 ± 0.0002 | +0.0304 | +0.0389 (#14) |
| 18 | `TabM_Anomaly` | Track II (R2 Scratch) | 0.1767 ± 0.0003 | 0.1923 ± 0.0018 | +0.0303 | +0.0228 (#21) |
| 19 | `CatBoost_Anomaly` | Track II (R2 Scratch) | 0.1744 ± 0.0005 | 0.2059 ± 0.0023 | +0.0279 | +0.0364 (#16) |
| 20 | `DHR_TargetOnly` | Track II (R2 Scratch) | 0.1719 | 0.2068 | +0.0255 | +0.0372 (#15) |
| 21 | `StatsForecast_MSTL_ARIMA` | Track II (R2 Scratch) | 0.1715 | 0.1931 | +0.0251 | +0.0235 (#20) |
| 22 | `XGBoost_Anomaly` | Track II (R2 Scratch) | 0.1708 ± 0.0013 | 0.2034 ± 0.0004 | +0.0244 | +0.0338 (#18) |
| 23 | `LightGBM_Anomaly` | Track II (R2 Scratch) | 0.1678 ± 0.0017 | 0.2033 ± 0.0023 | +0.0213 | +0.0337 (#19) |
| 24 | **Evo Colab V4 Gen 0 (seed)** | Track IV (Evo) | 0.1602 | N/A (train-only) | +0.0137 | — |
| 25 | `expert_equal_history` | Built-in | 0.1464 | 0.1696 | +0.0000 | +0.0000 (#23) |
| 26 | `PatchTST_RevIN` | Track II (R2 Scratch) | 0.1303 ± 0.0007 | 0.1723 ± 0.0020 | -0.0161 | +0.0027 (#22) |
| 27 | `DLinear_Proxy` | Track II (R2 Scratch) | 0.1297 | 0.1547 | -0.0167 | -0.0148 (#26) |
| 28 | `DLinear_RevIN` | Track II (R2 Scratch) | 0.1291 ± 0.0006 | 0.1592 ± 0.0007 | -0.0173 | -0.0104 (#25) |
| 29 | `TabICLv2_Anomaly` | Track I (Foundation) | 0.1219 ± 0.0004 | 0.1696 ± 0.0011 | -0.0245 | -0.0000 (#24) |
| 30 | `iTransformer_RevIN` | Track II (R2 Scratch) | 0.1192 ± 0.0024 | 0.1357 ± 0.0055 | -0.0272 | -0.0339 (#28) |
| 31 | `recipe_seed_eq` | Built-in | 0.1045 | 0.1134 | -0.0419 | -0.0562 (#29) |
| 32 | `TimeXer_RevIN` | Track II (R2 Scratch) | 0.1024 ± 0.0008 | 0.1410 ± 0.0025 | -0.0441 | -0.0286 (#27) |
| 33 | `GRU_Residual` | Track II (R2 Scratch) | 0.0509 ± 0.0041 | 0.0583 ± 0.0015 | -0.0956 | -0.1113 (#30) |
| 34 | `naive` | Built-in | 0.0000 | 0.0000 | -0.1464 | -0.1696 (#31) |

> **后续 Track IV 扩展里程碑与封存未来期验证（温室 v1）**：后续 **Mode B GPU V14 G7**（`evo:96b307eb56ea`，`chronos3_cov` 融合，仅训）由 G0 `0.1372` 跃升至 **`0.2542`**，全面超越 `Chronos3_Small_Univar`（`0.2315`）、`Chronos2_Covariates`（`0.2311`）及全部 Track II/III 基线；**Mode A CPU V14**（`evo:94d45c01d94b`，仅训）由 G0 `0.1419` 达 **`0.2109`**；**Local 4-Run G9** 演进链在完全未见封存未来期 `validation`（10 隔间）实现 **`0.093 → 0.175`（`+0.082`，+88%）** 真实泛化提升（详见 [D0 第 4 节](#d0-多代进化轨迹总览与逐代法医明细v28-及历史归档)）。

#### D4.4 微宇宙 v1 完整 29 模型 + 自进化总榜（`microcosm.community@1`）

> 8 训练 + 4 留出；全量 29 项外部/内置基线 + 4 项 Track IV 里程碑逐行复现自 [`results/BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md) §2.2（括号内 `#k` 为留出榜排名）。配套柱状图见 [`benchmark-microcosm-fair.png`](images/benchmark-microcosm-fair.png)。

| # | Method | Track | Train (8) | Holdout (4) | Δ vs `expert_eq` (tr) | Δ vs `expert_eq` (ho) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | **Evo Colab V9 G7a (adopted)** | Track IV (Evo) | 0.4923 | N/A (train-only) | +0.0868 | — |
| 2 | `TabPFNv2_Pooled` | Track I (Foundation) | 0.4859 ± 0.0013 | 0.4758 ± 0.0030 | +0.0804 | +0.0821 (#1) |
| 3 | `ExtraTrees_Online` | Track III (R3 Online) | 0.4799 ± 0.0004 | 0.4692 ± 0.0014 | +0.0744 | +0.0755 (#3) |
| 4 | `Pooled_ET_Direct` | Track II (R2 Scratch) | 0.4788 ± 0.0008 | 0.4528 ± 0.0021 | +0.0733 | +0.0591 (#6) |
| 5 | `TabICLv2_Online` | Track III (R3 Online) | 0.4711 ± 0.0021 | 0.4256 ± 0.0026 | +0.0656 | +0.0319 (#12) |
| 6 | `Pooled_ET_Residual` | Track II (R2 Scratch) | 0.4661 ± 0.0008 | 0.4643 ± 0.0008 | +0.0606 | +0.0706 (#5) |
| 7 | `TabICLv2_Pooled` | Track I (Foundation) | 0.4480 ± 0.0019 | 0.4273 ± 0.0036 | +0.0425 | +0.0336 (#11) |
| 8 | `MDR_SMap_EN` | Track II (R2 Scratch) | 0.4407 | 0.4128 | +0.0352 | +0.0191 (#16) |
| 9 | `CatBoost_Online` | Track III (R3 Online) | 0.4379 ± 0.0016 | 0.4757 ± 0.0011 | +0.0324 | +0.0820 (#2) |
| 10 | `EDM_SMap` | Track II (R2 Scratch) | 0.4361 | 0.3974 | +0.0306 | +0.0037 (#18) |
| 11 | `RealMLP_Pooled` | Track II (R2 Scratch) | 0.4329 ± 0.0060 | 0.4227 ± 0.0078 | +0.0273 | +0.0290 (#13) |
| 12 | `CatBoost_Pooled_Huber` | Track II (R2 Scratch) | 0.4305 ± 0.0009 | 0.4664 ± 0.0012 | +0.0250 | +0.0727 (#4) |
| 13 | **Evo Colab V8 G3a (unadopted)** | Track IV (Evo) | 0.4256 | N/A (train-only) | +0.0201 | — |
| 14 | `CatBoost_Pooled_RMSE` | Track II (R2 Scratch) | 0.4253 ± 0.0019 | 0.4334 ± 0.0022 | +0.0198 | +0.0397 (#7) |
| 15 | `SVR_RBF` | Track II (R2 Scratch) | 0.4168 | 0.3977 | +0.0113 | +0.0040 (#17) |
| 16 | `XGBoost_Pooled` | Track II (R2 Scratch) | 0.4121 ± 0.0015 | 0.4275 ± 0.0013 | +0.0066 | +0.0338 (#10) |
| 17 | `GPR_Matern_White` | Track II (R2 Scratch) | 0.4106 ± 0.0000 | 0.3747 ± 0.0000 | +0.0051 | -0.0190 (#23) |
| 18 | `TabM_Pooled` | Track II (R2 Scratch) | 0.4092 ± 0.0052 | 0.4189 ± 0.0066 | +0.0037 | +0.0252 (#15) |
| 19 | `Huber_a10` | Track II (R2 Scratch) | 0.4061 | 0.4329 | +0.0006 | +0.0392 (#8) |
| 20 | `expert_equal_history` | Built-in | 0.4055 | 0.3937 | +0.0000 | +0.0000 (#19) |
| 21 | `LightGBM_Pooled` | Track II (R2 Scratch) | 0.4050 ± 0.0016 | 0.4210 ± 0.0028 | -0.0005 | +0.0273 (#14) |
| 22 | **Evo Colab V8 G2a (adopted)** | Track IV (Evo) | 0.4033 | N/A (train-only) | -0.0022 | — |
| 23 | `Pooled_Ridge` | Track II (R2 Scratch) | 0.3964 | 0.4291 | -0.0091 | +0.0354 (#9) |
| 24 | `MiRNN_Masked` | Track II (R2 Scratch) | 0.3917 ± 0.0067 | 0.3562 ± 0.0023 | -0.0138 | -0.0375 (#25) |
| 25 | `MAR1_Gompertz_Pulse` | Track II (R2 Scratch) | 0.3789 | 0.3900 | -0.0267 | -0.0037 (#20) |
| 26 | `NSM_UDE_Pulse` | Track II (R2 Scratch) | 0.3621 ± 0.0008 | 0.3873 ± 0.0046 | -0.0434 | -0.0064 (#21) |
| 27 | `PySINDy_Discrete_Pulse` | Track II (R2 Scratch) | 0.3619 | 0.3809 | -0.0436 | -0.0128 (#22) |
| 28 | `gLV_Abundance_Pulse` | Track II (R2 Scratch) | 0.3610 | 0.3745 | -0.0445 | -0.0192 (#24) |
| 29 | **Evo Colab V8 Gen 0 (seed)** | Track IV (Evo) | 0.3581 | N/A (train-only) | -0.0474 | — |
| 30 | `recipe_seed_eq` | Built-in | 0.1993 | 0.2234 | -0.2062 | -0.1703 (#26) |
| 31 | `Univar_AR1` | Track II (R2 Scratch) | 0.1476 | 0.1392 | -0.2579 | -0.2545 (#27) |
| 32 | `naive` | Built-in | 0.0000 | 0.0000 | -0.4055 | -0.3937 (#28) |
| 33 | `Chronos2_ShortSeq_Control` | Track I (Foundation) | -0.1235 | -0.1531 | -0.5290 | -0.5468 (#29) |

> **后续 Track IV 扩展里程碑与门控校准（微宇宙 v1）**：**Mode A CPU V9 G7a**（`evo:34c1dafba48d`，仅训）以 **`0.4923`**（纯模板 `0.4938`，G8 候选 `0.4947`；G0 `0.3878`）力压全部 29 项外部 CPU/GPU 基线登顶 #1；后续 **Mode B GPU V14 G2**（`evo:0139a044b0f2`，`tabpfn_v2+ET`，仅训）由 G0 `0.3321` 仅 2 代即突破至 **`0.4573`**（未采纳 G6 `0.4662`）；门控校准 **V8**（`evo:0ecf11c10dd9`）由 `0.3581` 经 G2a 采纳升至 `0.4033`，而 G3a（`0.4256`）因 95% 下限 `-0.00080` 被统计门控严格拦截。

### D5 反事实探针口径演进史与审计报告索引

- **口径演进**：`2026-12-16` 外部 v2 基线（提交 `7a967e6`）采用全时距严格探针（温室 10 隔间共 `49` 项、微宇宙 `@1` 共 `90` 项）。此后主干在 `probes.py` 放宽了跨时距聚合并对微宇宙回合内恒定处理实行历史同步扰动；在现行 `HEAD` 口径下，温室精度–因果断层依然显著（`Chronos-3 ≤ 53%`、`TabM ≤ 71%` vs 本项目 **`100.0%`**），微宇宙 `@1` `past_only` 探针由 `30%` 升至 `70.0%`（但 25× 脉冲稀释项仍为 `0%`），温室 `ventilation_to_temp` 设 `min_abs_delta = 0.0` 使 `past_only` 录得 `38%–40%`。
- **完整审计报告**：
  - [**`reports/v46-pjlab-live-forensic-audit-2027-01-02.md`**](../reports/v46-pjlab-live-forensic-audit-2027-01-02.md)（Round-5 双账号 4 路 V46 `82d95bb` 实时法医审计、V46 `RC-1..RC-18` 非复发核验、历史 V45/V44/V42 0-delta 确认与 V47 `V47-RC-1..V47-RC-13` / `WS-A..WS-E` 根因闭环）
  - [**`reports/v45-pjlab-live-forensic-audit-2027-01-02.md`**](../reports/v45-pjlab-live-forensic-audit-2027-01-02.md)（Round-4 双账号 7 路 V45 `d06a941` 终态法医审计、`v45_gh1_mode_a` [`0.30080`] 与 `v45_mc2_mode_b_pjlab` [`0.29838`] 双域跨模型商 `R=4` 留出通过、首次 NEON 全站 10/10 完结、`v45_gh1_mode_b` `RC-4` 现场实证与 V46 `RC-1..RC-18` / `WS-1..WS-7` 根因闭环）
  - [**`reports/v44-v42-overnight-forensic-audit-2027-01-01.md`**](../reports/v44-v42-overnight-forensic-audit-2027-01-01.md)（Round-3 跨夜 11 路 V44/V42 全量法医审计、V42 MC2 双模留出通过、`<24h` 生命周期与 `LC-1..LC-8` / `NEON_TOOK` / V45 根因闭环）
  - [**`reports/v42-v40-7runs-forensic-audit-2026-12-31.md`**](../reports/v42-v40-7runs-forensic-audit-2026-12-31.md)（双账号 7 路 V40/V42 实跑全量法医审计、`v40_mc2_a` `R=[4,4]` 留出通过、Round-2 `10:12Z` 增量审计与 V43/V44 根因闭环）
  - [**`reports/v40-overnight-forensic-audit-2026-12-31.md`**](../reports/v40-overnight-forensic-audit-2026-12-31.md)（V39 收官 + V40 跨夜实跑全量法医审计与 V42 根因修复映射）
  - [`reports/v16-4runs-live-audit-2026-12-18.md`](../reports/v16-4runs-live-audit-2026-12-18.md)（[12-17 前序版](../reports/v16-4runs-live-audit-2026-12-17.md)）
  - [`reports/v9-v14-evolution-audit-2026-12-15.md`](../reports/v9-v14-evolution-audit-2026-12-15.md)（[12-14 版](../reports/v9-v14-evolution-audit-2026-12-14.md)）
  - [`reports/colab-evolution-review-and-delivery-2026-12-11.md`](../reports/colab-evolution-review-and-delivery-2026-12-11.md)
  - 外部基准总览：[`benchmarks/external_baselines/README.md`](../benchmarks/external_baselines/README.md) · [`v2_disjoint 最新榜单`](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md) · [`v1 榜单`](../benchmarks/external_baselines/results/BENCHMARK_SUMMARY.md) · [`v2 (@1 历史) 榜单`](../benchmarks/external_baselines/results_v2_control/BENCHMARK_SUMMARY.md)

---

## 附录 E 完整 20 项 CLI 命令环境变量与工程边界

### E1 全部 20 项 CLI 顶层命令与子命令

入口点 `ecogym = ecogym.cli:main`（[`src/ecogym/cli.py`](../src/ecogym/cli.py)）：

| 命令 | 子命令 | 核心用途 |
| --- | --- | --- |
| `list` | — | 列出可用任务与数据集状态 |
| `describe` | — | 查看单个任务卡目标、时距、未来控制列与切分细节 |
| `evaluate` | — | 在指定任务上评测内置求解器（`--preset expert` / `past_only_expert` 等） |
| `run` | — | 运行一次托管预测/参数方法搜索实验 |
| `runs` | — | 列出历史实验记录 |
| `show` | — | 查看单次实验或记录详情 |
| `replay` | — | 按账本记录确定性复现单次评测 |
| `seal` | — | 执行封存期评测与原子曝光落账 |
| `report` | — | 生成结构化实验评测报告 |
| `verify` | — | 校验 SQLite 账本全链路 SHA-256 哈希链完整性 |
| `serve` | — | 启动独立 JSON/SSE 后端服务（默认 `http://127.0.0.1:8850/`） |
| `setup` | — | 初始化隔离科学计算运行时（`--with-models --profile core` 安装 Mode B ML/GPU 运行时） |
| `dsh` | `install`, `uninstall`, `status`, `autostart`, `remote` | 安装/管理 `@ecogym/dsh-plugin` 侧栏插件及本地直连远程 Colab/Linux 面板 |
| `episode` | `run`, `list`, `show` | 运行与查看单回合内循环智能体解题 |
| `suites` | — | 列出全部 19 个内置任务套件及其训/留构成与门控规则 |
| `models` | — | 查看模型路由、Mode B 训练器/预训练规格及当前环境可用性 |
| `evolve` | `run`, `list`, `show`, `verify`, `finish`, `check-adoptions`, `register-method` | 启动/续跑双闭环自进化、独立留出与封存验收、采纳审计与方法注册 |
| `harness` | `show`, `diff`, `bundle`, `import` | 检查 Harness 内容、逐行对比、打包（含 Mode B 工件）与跨机导入 |
| `export` | — | 从客观隐藏期轨迹导出脱敏 SFT 对话线程与偏好对（自动排除留出任务） |
| `expert` | `list`, `answer`, `note` | 查看并响应智能体发起的 `ask_expert` 人类专家问答与笔记 |

### E2 `evolve run` 核心参数与全部环境变量

- **`evolve run` 常用参数**：
  - 进化规模与调度：`--suite`、`--harness seed|latest|<digest>`、`--generations`、`--candidates`、`--repeats`、`--gen0-auto-repeats`、`--concurrency`、`--resume evo:<id>`
  - 探索与提速：`--beam-width 1..4`、`--relay-stages 1..3`（每阶段最少 `20` 分钟）、`--bootstrap-max-steps`、`--auto-fast-track`、`--reuse-incumbent`、`--method-research autonomous|internal|supplied`
  - 预算与推理：`--minutes`（单回合清醒预算）、`--evolver-minutes`（评审预算）、`--episode-reasoning-effort off|low|high|max`
  - Mode B 开关：`--model-tools`、`--model-acquire`（默认开）、`--model-training`（默认开）、`--pretrained-models`（核心库默认 `model_pretrained_enabled=False`；Colab Mode B GPU 模板显式预设 `True`）、`--model-device auto|cuda|mps|cpu`
- **全部常用环境变量**：

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `ECOGYM_HOME` | `~/.ecogym` | 账本、Harness 仓库、隔离运行时与缓存根目录 |
| `ECOGYM_DATA_ROOT` | `~/.ecogym/data` | 外部下载数据集（AGC / USGS / NEON / ResOpsUS / Jena）存放目录 |
| `DEEPSEEK_API_KEY` | — | 上游 LLM API 密钥（仅宿主回环网关读取，永不入沙箱） |
| `ECOGYM_UPSTREAM_MAX_INFLIGHT` | `16` | AIMD 上游 LLM 最大并发在途请求数 |
| `ECOGYM_MAX_JUDGES` | CPU 核数 | 宿主并行流式裁判进程上限 |
| `ECOGYM_THREADS` | `1` | 单个沙箱/裁判进程 BLAS/OpenMP 线程数（防高并发超订） |
| `ECOGYM_SCRATCH` | macOS `/private/tmp/ecogym`<br>Linux `/tmp/ecogym` | 沙箱临时工作区与 `_ecogym_ipc` 路径 |
| `ECOGYM_ACQUIRED_MODELS_DIR` | `$ECOGYM_HOME/acquired_models` | Mode B 动态获取 HuggingFace 权重与清单目录 |
| `ECOGYM_MAX_ACQUIRED_REPO_GB` / `_TOTAL_GB` | `6.0` / `12.0` | Mode B 单仓与全局动态下载体积上限 |
| `ECOGYM_BASELINE_STREAM_TPS` | 自动自适应 | 可选覆写网关基准流式吐字速率（`tok/s`） |
| `ECOGYM_MAX_GPU_JOBS` | 按显存自适应 | Mode B 并发 GPU 训练/推理槽位上限（Colab L4/A100 常用） |
| `ECOGYM_VM_BORN_TS` / `ECOGYM_VM_HARD_CAP_HOURS` | 未设（Colab `23.0`） | V45 VM 启动时间戳与硬回收安全上限，钳位根/续跑/滚动死线防越过 24h |
| `ECOGYM_MIN_ROLLOVER_VM_HOURS` | `4.0` | V45 同 VM 续滚最低剩余 VM 寿命，低于此值安全延后至新 VM 接续 |
| `ECOGYM_COLAB_GPU_SAFE_CAP_HOURS` | `0`（禁用） | V45 Colab GPU 安全时长上限（覆盖 L4 与 T4，向后兼容 `ECOGYM_COLAB_L4_SAFE_CAP_HOURS`） |
| `ECOGYM_SERVICE_DOWN_WAIT_HOURS` | `6.0` | V45 Colab Cell 4 遭遇 `service_down`/`quota_exhausted` 时的有界保活自动续跑等待上限 |

### E3 Colab 云端笔记本清单与 DSH 服务接口

- **2 份全 5 域 19 套件主线笔记本（由 `scripts/build_colab_release.py` 生成确定性源码包与 6 变体模板；V43–V45 升级硬件感知并发、23h VM 感知死线与旧 VM 延后滚动、`service_down` 保活自动续跑、公网隧道主动 HTTP 探活及全量 Mode B TSFM / 能力真源 / 模块故障隔离闭环）**：
  - Mode A 纯 CPU（24h Google Drive 持久化与 VM 感知幂等自动接续滚动 + V37–V45 Mode A `modules/` 故障隔离/导入符号校验/防样板激活、`pareto_modularize` 跨层齐平与帕累托免误驳、非在任 `lessons.md` 保护与去噪反补丁闭环 + `NEON_TOOK` 零泄漏稀疏分区、K=2 固定任务 `R=4` 留出、偏态枢轴-`t`/WY FWER 与 O(1) `collect()`）：[`colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb`](../colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb)
  - Mode B 自主 GPU（自动继承 Mode A 全部改进 + L4/A100/T4 显式预设 `model_pretrained_enabled=True`、L4/T4 通用安全上限与真实降并发标签、`faa40e3` + V43–V45 全对齐 TSFM 批分组/分段 `valid_lengths`/T4 FP16 与分块预热、真实 `probe_capabilities` 桥接与 `sandbox_accessible` 宿主机缓存契约、`policy_contract` 严重 OOD 门控 + Track-2 列名不变性安全真源、离线 TabPFN / `granite-tsfm` 下载前 ABI 预检与 Cell 2 CUDA ABI 约束钉住）：[`colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb`](../colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb)
- **5 份历史归档笔记本**：`V14_Final_L4`、`V14_HarnessOnly_CPU`、`V15_ControlV2_HarnessOnly_CPU`、`V15_ControlV2_L4`、`V15_Deliverable_HarnessOnly_CPU`（均位于 [`colab/`](../colab/)）。
- **DSH 服务接口**：[`src/ecogym/service.py`](../src/ecogym/service.py) 提供 **`39` 项** JSON/SSE 路由（含 V40 `POST /api/evolutions/reconcile-rollovers` 与 V43 `POST /api/models/tools/release-idle`），覆盖 `/api/events`（SSE 实时推送）、`/api/evolutions*`、`/api/episodes*`、`/api/harnesses*`、`/api/models/*`、`/api/expert*` 与 `/api/exports*`；前端侧栏插件 [`@ecogym/dsh-plugin`](../src/ecogym/web/plugin/) 已在 DeepSeek Harness `0.2.2-rc.5` 上验证。

### E4 当前工程边界与后续演进

1. **单用户研究工作台定位**：后端服务默认仅监听 `127.0.0.1`，远程监控通过 `ecogym dsh remote <URL> --token <TOKEN>` 的 Bearer Token 代理完成，非多租户公网 SaaS。
2. **独立留出验收与封存未来期进展**：微宇宙 `@2`（V34 Mode A `0.3355`、V39 Mode B 双 CUDA `0.3295` / V40 `R=4` `0.3314`、V39 Mode A `0.3264`、**V40 Mode A `0.3172` [`loaders/6` `B1_OOD_B 0.3689` 新高]**、**V42 Mode B L4 `0.3118` [`100%/100%/0%`, `B2 0.2972`]**、**V45 Mode B 跨模型商 `R=4` `0.2984`［`#1296`, `Δ=+0.0366*`, `14/15` 格正, `96.88% Pr / 95.46% AC / 0% viol`, 超全 27 项静态外部基线］**与 **V42 Mode A CPU `0.2889` [5 真实模块 `570L`]**）及温室控制 v2 `HEAD 423be42+`（**V39 Mode A 纯 CPU `0.3077`**、**V45 Mode A 跨模型商 `R=4` `0.3008`［训 `0.2717` 刷新 Mode A 训峰值，`100%/100%/100%/0%`，`9/9` 格正］**、V39 Mode B GPU `0.2926`）均已完成并**通过**未见站点/孔位独立留出验收（V39 `4/4` + V40 MC2 Mode A + V42 MC2 双模 `2/2` + **V45 GH1 Mode A 与 MC2 Mode B `R=4` 跨模型商双域复现 `2/2`** 全线通过 ✅）；NEON 湖泊在 V45 解锁 `NEON_TOOK` 后首次完成全站 10/10 实跑与 `R=4` 留出（`v45_d06a941_lake1_mode_a_cpu_c16_pjlab`，训 `+0.1601` / 留出 `+0.1422`，`100%/100%/0%`，`NEON_PRLA +0.0564*` 单站通过，整体因稀疏 `NEON_TOOK` 方差 CI 跨零按严门控诚实归档为 `adopted=False`）；V45 温室 Mode B L4 运行（`v45_d06a941_gh1_mode_b_gpu_c8_pjlab`，`#954 @ 2027-01-02T02:41:59Z`）虽在 `R=4` 留出达 `0.4578`（`Δ=+0.2714*`, `9/9` 格正），因双站失守 `co2_to_temp_neutral` 按严门控诚实归档为 `adopted=False`（现场实证 V46 `RC-4` 必要性）；4 路在跑 V46 PJLab 运行（截至 `2027-01-02 12:56–13:04 UTC`，均 `verifications_in_ledger=0, exposures=0`）仅于 [`D0-V47`](#d0-v47-2027-01-02-round-5-双账号-4-路-v46-实时法医账本与-v47-13-项根因闭环) 作过程追踪不计入 PASS，其暴露的 13 项根因（`V47-RC-1..V47-RC-13`）已由 V47 五条文件隔离工作流（`WS-A..WS-E`）闭合；历史 V42 温室两路（`v42_gh1_mode_b` `adopted=False`、`v42_gh1_mode_a` 7 模块留出 `complete=False` 可恢复）与 3 路跨夜 V44 运行按严格口径归档，全套件封存未来期（`--sealed validation` → `final_test`）留待稳定复测后统一曝光。
3. **小幅平台期增益的统计功效**：在强模板平台期（单代净增益 `+0.005~+0.015`），建议优先使用 8+ 任务的 `tasks_signed_rank` 套件以获得充足统计功效；纯快通采纳版本在封存验收时按独立曝光键 `template_direct` 计分，如需验收完整智能体解题轨迹须经至少一代 `agent_episode`（默认末代自动回归）。
4. **外部基线与 V30 校准同步**：`@2` 物理孔隔离 + 温室 `HEAD 423be42+` 全量 **`126/126 valid_ok`** CPU+GPU 外部基线（含 Track A `probe_sample_size=32` 对齐刷新、精确 `ecogym` `GatePolicy` 训/留分拆门控、`≤1800s` 单种子墙钟审计及 3 项温室因果动作掩码/仅天气 FM 消融）已复现并归档至 [`benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)（33 温室 × 30 微宇宙 `@2`，按 `R2_static` 门控可行 / `R3_online` TTA / 门控不可行三层独立分榜，原 `2026-12-16` `@1` 118 项归档保留作历史对照）；后续将补齐淡水水域（含 V30 `87917e1` 校准后 `aquatics` 专家）、水文水库与生物反应器三个新领域的外部基线。

---

[← 返回主 README](../README.md)
