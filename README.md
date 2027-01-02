# EcologyRSI-DSH · ecogym

**冻结大模型权重，在零泄漏因果评测下，让研究智能体自主进化生态世界模型工作框架。**

![ecogym 0.6.0](https://img.shields.io/badge/ecogym-0.6.0-2ea44f)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![macOS & Linux Sandbox](https://img.shields.io/badge/sandbox-macOS%20%26%20Linux-555555)
![5 Domains · 19 Suites](https://img.shields.io/badge/domains-5%20Domains%20%C2%B7%2019%20Suites-0e8a16)
![Tests: 3,363 OK](https://img.shields.io/badge/tests-3%2C363%20OK-2ea44f)
![DeepSeek Harness 0.2.2-rc.5](https://img.shields.io/badge/DeepSeek%20Harness-0.2.2--rc.5-4d6bfe)

面对真实的农业、水文与微生态调控，仅靠观测相关性训练的时间序列基础模型（TSFM）与机器学习模型虽能拿到很高的被动预测分，但一旦人为改动控制策略，往往会给出违背物理规律的相反预测。**`EcologyRSI-DSH`** 保持大语言模型（LLM）权重完全冻结，转而将智能体的研究方法沉淀为普通文件构成的**工作框架（Harness）**，在严格隔离的因果流式评测、反事实干预探针与统计硬门控下实现双闭环递归自我改进（RSI）。

> **举个直观例子（温室气候调控）**：输入当前室内气温、水汽压差（VPD）、CO₂ 浓度，以及未来 24 小时的暖气/通风/CO₂ 设定值与天气预报，模型预测未来 `1h / 6h / 24h` 气候走势。宿主裁判同步注入**反事实干预探针（Counterfactual Probes）**——例如人为调高暖气或扰动无关通道——要求模型既预测精准，又严格满足“调高暖气必升温、调 CO₂ 不虚构升温”及湿空气热力学守恒。

- **零泄漏可控世界模型**：覆盖 **5 大生态领域、19 个任务套件**；时间隔离带 × 整域未见留出（LODO）× `@2` 物理单元零交集三重隔离，宿主无 LLM 流式打分。
- **冻结权重双闭环自进化**：不微调大模型权重，而是进化内容寻址、逐行可 `diff` 的文件型 Harness，每版采纳须通过 95% 统计置信、反事实探针与物理违约硬门控。
- **Mode A × Mode B 双引擎**：默认 **Mode A（纯 CPU）** 极速进化机理、特征、可复用代码能力模块（`modules/`）与树模板；开启 **Mode B（自主 GPU）** 完整继承 Mode A 并按需获取开源模型、训练因果序列网络。

> **导航**：[核心实验结果](#核心实验结果我们做到什么程度) · [核心范式与双闭环](#核心范式与双闭环自进化) · [双模式能力](#双模式能力全景) · [生态领域与评测协议](#生态领域与防泄漏评测协议) · [可观测性与资产](#可观测性与可复用资产) · [快速开始](#快速开始) · [架构与命令](#系统架构与高频命令) · [完整技术附录](docs/technical-appendix.md)

---

## 核心实验结果：我们做到什么程度？

我们在**微宇宙群落**、**温室气候控制**与**NEON 野外湖泊**三项零泄漏基准上评估自进化效果（前两项与 7 大方法家族的主流外部模型同裁判对比）。评测同时看两把尺子：**预测精度**（`skill`，`0` 为朴素基线，越高越好）与**因果门控**（调控制必须符合方向与物理规律，筛掉只靠相关性猜趋势的伪高分模型）。

![头对头对比：微宇宙 @2 OOD 留出、温室气候控制与 NEON 稀疏湖泊上，本项目自进化（Mode A / Mode B）vs 外部 SOTA 与人工专家](docs/images/fig7-latest-benchmark-comparison.png)

*读图说明：`★` 为本项目自进化结果（柱内白圆为第 0 代起点），虚线为人工专家参考线；实心柱配 `✓` 表示通过门控，琥珀色 `HO✕` 表示仅训练集通过、留出失败，斜线柱配 `✕` 表示未通过门控。*

![精度–因果帕累托前沿：微宇宙 @2 与温室控制上，外部基线与本项目自进化的预测精度 vs 反事实因果通过率](docs/images/fig8-latest-pareto-frontier.png)

*读图说明：越靠右上角代表“预测越准、因果越可靠”（绿色为目标区），下方红色区域为因果不达标模型；空心点表示该模型在另一侧切分（训练或留出）未通过门控。*

- **微宇宙**（未见组合与物理孔双隔离留出）：Mode A 纯 CPU（`0.336`）与 Mode B GPU（`0.330`）包揽门控可行榜前两名（主动因果探针均达 `95%`），超越全部 27 项静态外部基线（含人工专家 `0.282`）；**V45 Mode B 跨模型商复现（`v45_d06a941_mc2_mode_b_gpu_c8_pjlab`）独立 `R=4` 留出 PASS ✅**，达 **`0.298`**（`Δ=+0.037*`，`14/15` 格正，`96.9%` Pr / `95.5%` AC / `0%` 违约），超越全部 27 项静态外部基线；唯一更高分的在线模型 `TabICLv2 Online`（`0.358`）因探针不达标且超时未能通过门控。
- **温室气候控制**：30 项既有外部基线仅 **2 项**通过训练与留出双侧门控，V39 Mode B（训 `0.323` / 留 `0.293`）与 Mode A（训 `0.265` / 留 `0.308`）均双侧通过并超越人工专家（`0.235` / `0.251`）；**V45 Mode A 跨模型商复现（`v45_d06a941_gh1_mode_a_cpu_c16`）独立 `R=4` 留出 PASS ✅**，以训 **`0.272`** 刷新 Mode A 训峰值、留出达 **`0.301`**（`Δ=+0.129*`，`100%/100%/100%/0%`，`9/9` 格全正），稳定复现双侧门控超越人工专家（`0.251`）；V45 Mode B（`v45_d06a941_gh1_mode_b_gpu_c8_pjlab`）虽达训 `0.415` / 留 `0.458`（`Δ=+0.271*`，`9/9` 格全正），但因双站 `co2_to_temp_neutral` 跨目标泄漏按严门控记 `adopted=False`（已由 V46 `RC-4` 逐目标 `mask_future_columns` 根治）；将 Mode B 发现的**动作掩码因果分解**迁移至 Chronos-3 后，其因果通过率由 `51%` 升至 `100%`（训 `0.390` / 留 `0.373`）。
- **NEON 野外稀疏湖泊**：在真实天气预报与高缺失传感器下，Mode B（`+0.095`，零违约）略超最新人工专家（`+0.093`），V39 Mode A（`+0.081`，8/8 站全正、零违约）逼近该专家，均显著优于朴素基线（`0.000`）与仅看历史的模型（`-0.005`）；V45 解锁 `NEON_TOOK` 后首次全站 10/10 实跑达到训 **`+0.160`** / 留出 **`+0.142`**（`100%/100%/0%`，`NEON_PRLA +0.056*` 单站通过，整体因 `NEON_TOOK` 方差 `CI` 跨零按严门控记 `adopted=False`，诚实归档）。

> 完整 126 次分数据集外部评测与逐代记录见 [外部 SOTA 基线总榜](benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)、[完整技术附录 · 附录 D](docs/technical-appendix.md#附录-d-全量最新实验法医账本与逐代逐任务对比)、[V46 实时法医审计与 V47 13 项根因闭环报告（2027-01-02）](reports/v46-pjlab-live-forensic-audit-2027-01-02.md)、[V45 实跑法医审计与 V46 闭环报告（2027-01-02）](reports/v45-pjlab-live-forensic-audit-2027-01-02.md) 与 [V44/V42 跨夜法医审计报告（2027-01-01）](reports/v44-v42-overnight-forensic-audit-2027-01-01.md)。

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
<summary>速览双闭环关键守卫（Atlas / VEEL / V37–V47 反补丁与模块化 / 统计门控 / 24h VM 感知滚动与 Mode B TSFM 闭环）</summary>

- **Data Atlas & VEEL（V37–V44 根因归因、`modules/` 所有权/防作弊与无致盲反补丁闭环）**：零 LLM 分组画像 + Thresholdout 双折残差探测；基于账本哈希给出客观裁定（含 `HARD_GATE_BLOCKED_GAIN` 区分、诚实剪刀差、V42 真实在任锚定的跨轮次无致盲经验手册反驳、V43 常量死分支机制标签裁剪与 **V44 因果不变量标签 [`CAUSAL_INVARIANT_TAGS`] 免受过拟合反驳误杀 + 非在任分支 `memory/lessons.md` 保留与清零硬拦截**），常驻渲染 `evidence/modules.md` 脚手架指南、跨任务高频失败探针、在任运行异常与正增益 VOI 复探高亮；通过 `HypothesisSpec` v2 四步根因归因、黑盒列名置换不变性探针（覆盖普通模板与 V43 Track-2 自定义 `model_def.py`/`trainer_source.py` 制品）、去噪后的全列 `schema_tokens` 补丁检测（含 V44 `ast.For` `(label, mask)` 元组收窄）、`calibration_pre` 早折塌陷门控、`scaffold_module` 与 V41–V44 `modules/` 增量激活（宿主写入归属自动同步至沙箱用户、AST 样板与僵尸死模块硬拦截、`evolver.py`/`gates.py`/`loop.py` 统一的 `pareto_modularize` 跨层真源与 `scikit-learn` 别名归一化、`variants/*/modules/` 临时脚本白名单、`modular_capability` 章程及 `>1000L` 零模块膨胀守卫），引导抽取跨任务可泛化代码能力模块而非局部补丁。
- **统计硬门控 × 正交束搜索 × 分车道接力赛马 × 硬件感知 24h 自动滚动**：`--beam-width 1..4` 分配正交章程并跨分支去重（`sibling_screens` 与 V44 `95%` 改动重合 / `err_corr ≥ 0.99` 极端克隆兄弟硬拦截）；`--relay-stages 1..3` 蛇形均衡快筛 + 分车道双层接力（V41 1-rep 经验 SE 收缩并保护零成本确定性快通决赛席位），配合 V40 **K=2 固定任务分层 `R=4` 留出**、**偏态枢轴-`t` CI + 相关 Westfall-Young max-T FWER**、事前兄弟剪枝、稀疏站点小样本 `zero_skill_cell` 降级、**24h 幂等自动接续滚动（Auto-Rollover）**与 V43 **新跑/滚动硬件感知并发（CPU/RAM/GPU 联控）+ 15 分钟收官保活宽限**；延续计数感知 AC 探针门控、确定性模板探针基线、`pareto_speedup` / V42 `pareto_probe_repair` 帕累托采纳、V43 有原则 `seed` 逃逸（`deterministic_template_beats_seed_agent` 80/20 联合 FWER 守恒）与违约复用在任 `task_cap` 豁免、O(1) 摘要绑定 `collect()` 与 Gen-0 跨运行安全复用。
- **内循环守卫、Mode B TSFM 全对齐与 AIMD 网关**：`walk_forward/1` 强制 100% 覆盖、成对标准误阶梯替换门槛（含 V43 `error_elimination_tiebreak` 稳健去错平局采纳）、3 子窗一致性、`calibration_pre` 早折底线与本地探针非退化棘轮（V43 Mode B `180s` 升级宽限与结果落账），V44 将 `_HOOK_RUNNER` 协议 `stdout` 与用户钩子输出彻底隔离并明晰 `audit(summary, selection, files) -> list[str]` 三参契约；V39–V44 消除 `exit=0` 误杀、新增外生零进展 Shell 循环熔断（`60`/`120` 轮）、落地精确控制通道分解 + `evaluate_artifact_inference_safety` 安全真源（V44 补齐严重 OOD 短面板序列坍塌安全门控、隐藏期退化驱动的短面板引导与内置序列模型在线适配自动评估）、批量 OOF TSFM `forecast_tsfm_batch()`、T4 FP16（`including_emulation=False`）+ 分块预热 + `faa40e3` 6 项 TSFM 基础设施全对齐 + V43 Chronos 异构键批分组与分段面板 `valid_lengths` 裁剪（缓存 `10/11/12`）+ 离线 TabPFN / HF 符号链接溯源 + **V44 根治幽灵 `model_context.capabilities` 误锁预装 TSFM、宿主机 HF 缓存 `sandbox_accessible` 可达性契约与 `find_acquired_model_dir` SDK、多制品模板 IPC 告警基线按槽位缩放**、`quadratic_probe` 纯 Python 拟合上限，以及 V40 `600s+600s` 解耦停顿/限速补偿与槽位释放式 429 预检重试。
- **V45 跨夜 24h 生命周期、模块故障隔离与 `NEON_TOOK` 零泄漏闭环**（`WS-1..WS-4` + 跨工作流接缝齐平，全仓 **`3,204` 项**单测全绿；确定性 V45 `EXPECTED_SRC_SHA` 详见 [`CHANGELOG.md`](CHANGELOG.md) 与 `scripts/build_colab_release.py`）：① **永久配额 `429` 分流与 VM 感知 24h 续跑**：`gateway.py`/`providers.py`/`lifecycle.py`/`agent.py`/`verify.py`/`loop.py`/`fold.py` 解析 429/402 响应体精准区分永久 `quota_exhausted` 与瞬态限流、禁绝 16-token 假活探针绕过 180m 熔断窗、留出新增跨作业配额熔断保护已锁分回合、`deadline_relay_checkpoint` 转为干净 `wall_clock_deadline` 收官、活跃轮次计时（`round_finished.wall_seconds`）剔除宕机空档并修正 `c=4` 波次下界；`service.py` + Colab Cell 1/3/4 贯通 `vm_born_ts` / `vm_hard_cap_hours=23.0`（覆盖 L4/T4）与 `min_rollover_vm_hours=4.0` 钳位及旧 VM 延后滚动、`service_down` 保活自动续跑（`/api/models/check` 显式透传 `quota_probe=True, refresh=True`）、公网隧道主动 HTTP 探活与真实降并发标签；② **模块故障隔离、导入符号校验与进化器鲁棒性**：`harness/modules.py`/`harness/__init__.py`/`evolver.py`/`loop.py`/`judge.py`/`tools.py`/`module_runner.py` 全面实现单模块故障隔离（不再吞错丢弃全部有效兄弟模块）与 `harness_modules` 导入符号 AST 校验 + 宽泛 `except` 告警；`experience.py`/`playbook.py` 豁免通过的 `pareto_modularize` 兄弟免遭误判 `INEFFECTIVE_NOOP`/`REFUTE`；补齐冷启动单任务塌陷诊断、`submit_full` 24 样本探针超时缩放与运行陡降预警，以及 `granite-tsfm>=0.3` 下载前 ABI 预检；③ **`NEON_TOOK` 零泄漏稀疏分区**：`protocol/partitions.py` 在严格锁定全局 `validation`/`final_test` 日历的前提下为晚部署稀疏站点自适应局部 `fit_end`，一次性解锁 `aquatics.neon.daily@1` 及 4 个多域套件预检阻塞。
- **V46 双账号 V45 实跑 18 项根因闭环（`WS-1..WS-7`，`RC-1..RC-18`）**（含 Wave-2 接缝 A–D、Wave-3 跨层齐平与对抗验真闭环，全仓 **`3,290` 项**单测全绿；确定性 V46 `EXPECTED_SRC_SHA` 详见 [`CHANGELOG.md`](CHANGELOG.md) 与 `scripts/build_colab_release.py`）：① **配额振荡、慢流网关与留出并发（`WS-1`/`WS-7`）**：探活 `max_tokens` 与真实路由 `32,768` 预授权对齐并增跨宕机指数退避与原子多门并发状态根治 132s 假活振荡（`RC-1`）；隔离本地队忙与上游饥饿、语义 SSE delta（含 OpenAI Responses 字符串增量）防慢推理流误断（`RC-2`）并持久化脱敏 `stderr_tail`（`RC-3`）；统一 `verify_holdout` 与外循环自适应滑窗并发调度消除慢速接口留出首波饥饿（`RC-15`）；② **Mode B 逐目标 TSFM 掩码、GPU 调度与 GBDT 元数据隔离（`WS-2`/`WS-5`/`WS-7`）**：原生支持逐目标 `mask_future_columns` 映射单次 GPU 预热解耦跨目标控制泄漏（`RC-4`）；Broker 三级优先级公平调度与 `warmup_wait_seconds` 分离（`RC-5`）；规范剥离 133+ 项 EcoGym 表格元数据键阻断 `VAR_KEYWORD` (`**kwargs`) 击穿 LightGBM/XGBoost（`RC-13`）；钳位 Mode B 快通 GPU 并发并在 `speedup_ratio` 剔除预热等待与冷热缓存不对称（`RC-17`）；③ **进化器、全套件门控与模块判重（`WS-3`/`WS-4`/`WS-6`）**：`_stage_variant_modules` 改非破坏性文件覆写并透传 `module_load_errors`（`RC-6`）；库无关重写 `short_panel_advisory` 引导优先调用内置表格训练器并转向 `action_policy`/`auto_action_monotonicity`（含已知未来 `role="environment"`）与 `blend_failed_probes` 落盘（`RC-7`/`RC-8`/`RC-14`）；新增 `base: seed` 反伪装与近克隆拦截（`RC-9`）、模块树感知跨分支判重（`RC-10`）、有界 Mode B GPU 工具计时补偿/遥测与 `collect()` 540–720s GPU 缩放（`RC-11`/`RC-18`）、与外循环 1:1 对齐的确定性全套件探针硬预检（`RC-16`）以及经 2,000 次/格蒙特卡洛验真守恒 `INV-8`（假阳率 `≤ 0.0185`）的 `pareto_probe_repair` 容噪路径（`RC-12`）。
- **V47 双账号 V46 实时实跑 13 项根因闭环（`WS-A..WS-E` + 跨工作流接缝集成与独立对抗验真，`V47-RC-1..V47-RC-13`）**（累计新增 `73` 项专项与接缝回归单测，全仓 **`3,363` 项**单测全绿；确定性 V47 `EXPECTED_SRC_SHA` 详见 [`CHANGELOG.md`](CHANGELOG.md) 与 `scripts/build_colab_release.py`，完整审计与逐项定位见 [Round-5 法医审计报告](reports/v46-pjlab-live-forensic-audit-2027-01-02.md) 与 [技术附录 `D0-V47`](docs/technical-appendix.md#d0-v47-2027-01-02-round-5-双账号-4-路-v46-实时法医账本与-v47-13-项根因闭环)）：① **Mode B GPU 调度、异常计时与掩码批推理（`WS-A`）**：`_FairSlotQueue` 升级为需求驱动预留（无高优流量释放满槽、分块边界即时让位，`V47-RC-1`）；所有异常/熔断退出路径必回传分离 `warmup_wait_seconds` 防等待误计活跃工具耗时（`V47-RC-2`）；Chronos-2/3 与 TiRex-2 按规范因果掩码分桶走多变量/打包批推理，消除逐目标掩码 3× 串行降速（`V47-RC-11`）；② **网关并发分桶与 Discovery 合并（`WS-B`）**：`include_discovery()` 全量合并限速/流式/GPU 补偿并守恒 `600/900/1200` 解耦包络（`V47-RC-4`）；`_THROUGHPUT_TRACKERS` 按活跃并发档位分桶并采用稳态中位数确认，隔离低并发进化器与高并发回合波次（`V47-RC-7`）；③ **回合 GPU 延寿与畸形 JSON 恢复（`WS-C`）**：为 Mode B 回合新增有界解耦 GPU 死线延寿（`min(0.40*base, 900s)`，`V47-RC-5`）；对瞬态 `MALFORMED_RESPONSE` 截断 JSON 提供 `≤2` 次原地续跑恢复，并对全部 `_INFRA_INVALID_STATUSES` 跳过无效隐藏裁判（`V47-RC-10`）；④ **分车道接力齐平、冷启动专席与 ZVP 归因（`WS-D`）**：中和混合车道 `feas_dom` 词典序不对称并贯通全额 `1.0 * incumbent_voi_offset`（保留纯文档反加成与快通保护席位，`V47-RC-3`）；冷启动前沿增设 `graduation_eligible` 专席防逐出唯一无塌陷候选（`V47-RC-6`）；纯 `zvp_compute_skip` 案例由真实配对在任回合归因避免误锁 `auto_fast_track`（`V47-RC-12`）；⑤ **进化器投影、零工件引导与告警对齐（`WS-E`）**：隐藏期投影剔除 `warmup_wait_seconds` 并对齐 Mode B 裁判有效预算（守恒 `12/origin & 4000 total` IPC 硬上限，`V47-RC-8`）；0 工件时直接向 `list_model_tools()` 与 `brief()`（`≤10,000` 字符）透传库无关短面板表格训练引导（`V47-RC-9`）；对齐外循环 `0.90` 探针棘轮上限与接力 `scalar_only` 真实在任基线（`V47-RC-13`）。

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

所有可控生态任务采用统一范式：**历史观测 + 未来已知控制动作与天气预报 → 预测多时距未来状态**。仓库内置 **5 大真实生态领域、14 份数据集与 19 个任务套件**，框架核心零领域硬编码，原生支持野外稀疏传感器。

![5 大生态领域图谱、三重防泄漏隔离协议与三层采纳门控漏斗](docs/images/fig3-domains-and-protocol.png)

- **图 (a) · 5 大生态领域**：覆盖**温室气候**（AGC 2018/2019，需手动下载）、**微藻微宇宙**（Block 1 为 5 种、Block 2 为 4 种活跃微藻，**已内嵌仓库，零下载即跑**）、**淡水水域**（USGS 与 NEON 河流/湖泊）、**水文水库**（ResOpsUS）和**生物反应器**（Jena 污水处理厂，用于跨领域零样本留出）；后三类公开数据均支持一键脚本拉取。
- **图 (b) · 三重防泄漏隔离**：时间 5 段切分 + 4 处边界隔离带、未见站点与跨领域（LODO）留出、以及微宇宙 `@2` 物理孔零交集，彻底阻断未来泄漏与样本复用。
- **图 (c) · 三层硬门控采纳**：所有候选版本须依次通过物理违约底线、反事实因果探针与配对统计检验，方可晋级。

> 完整数据集规格、样本切分与 19 套件明细见 [数据集与 19 套件明细](docs/datasets-and-suites.md) 与 [完整技术附录 · 附录 C](docs/technical-appendix.md#附录-c-5-域-14-数据集-19-套件与三重防泄漏协议细则)。

---

## 可观测性与可复用资产

一次进化运行沉淀三类长期可复用的工程与科研资产：

- **跨任务 Harness 资产**：内容寻址纯文件目录，可逐行 `ecogym harness diff`、打包迁移（`bundle` / `import`）并在新生态任务上直接复用。
- **带标注 SFT / 偏好对轨迹**：通过 `ecogym export --out <目录>` 导出脱敏多轮研究对话与偏好对，附宿主客观隐藏期得分，严格排除留出任务防污染。
- **哈希链审计账本**：追加式 SQLite WAL（`$ECOGYM_HOME/ledger.sqlite3`），SHA-256 哈希串接全链路事件，支持 `--resume` 续跑、`exposures` 封存锁与 `ecogym verify` 验真。

**DSH 可视化工作台**：`ecogym` 不改动 DeepSeek Harness 本体，以侧栏插件 `@ecogym/dsh-plugin` 嵌入 `dsh web`（后端 `ecogym serve` 提供 **39** 个 JSON/SSE 实时接口），自带数据就绪预检，并支持通过 `ecogym dsh remote` 在本地直连监控远程 Colab 或 Linux 服务器长跑。下图为**温室控制 Mode A（纯 CPU）10 代自进化实跑**的真实面板界面（训练集 `+0.176 → +0.265`、7 次采纳，未见留出 `0.308` 通过验收并超越人工专家与全部既有双侧可行基线）：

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
- [**系统设计与审计报告**](docs/evolution-experience-veel.md)：VEEL 经验闭环、[进化设计](docs/evolution.md)、[系统架构](docs/architecture.md)、[新领域接入](docs/new-domain.md)、[V46 双账号 4 路实时法医审计与 V47 13 项根因闭环报告（2027-01-02）](reports/v46-pjlab-live-forensic-audit-2027-01-02.md)、[V45 双账号 7 路实跑法医审计与 V46 18 项根因闭环报告（2027-01-02）](reports/v45-pjlab-live-forensic-audit-2027-01-02.md)、[V44/V42 跨夜 11 路法医审计、24h 生命周期与 V45 闭环报告（2027-01-01）](reports/v44-v42-overnight-forensic-audit-2027-01-01.md)、[V40/V42 双账号 7 路实跑法医审计与 V43/V44 闭环报告（2026-12-31）](reports/v42-v40-7runs-forensic-audit-2026-12-31.md)、[V39/V40 跨夜实跑法医审计报告（2026-12-31）](reports/v40-overnight-forensic-audit-2026-12-31.md)（历史归档：[V16 审计报告](reports/v16-4runs-live-audit-2026-12-18.md)）与 [CHANGELOG](CHANGELOG.md)。

```bash
make test                                              # 运行全量单元测试（3,363 项；缺可选 ML/外部数据时自动跳过）
make lint                                              # ruff 代码规范检查
node --check src/ecogym/web/plugin/lib/client.js       # DSH 面板前端语法检查
uv lock --check --offline                              # 依赖锁文件一致性校验
```

版权所有 © 2026 EcologyRSI contributors，保留所有权利。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
