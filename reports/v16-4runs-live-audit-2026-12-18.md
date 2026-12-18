# EcologyRSI-DSH V16 四路实跑进化逐条法医审计与系统优化报告（2026-12-18）

## 1. 审计范围与四路实跑总览

继 `2026-12-17` 首次四路审计（见 `reports/v16-4runs-live-audit-2026-12-17.md`）及后续 P0–P2 全仓泛化重构与 P0–P3 审查修复（基线提交 `80a0950`）后，本次于 **`2026-12-18 11:34 (+08:00)`** 对当前正在运行的全部 **4 路跨领域可控世界模型进化实跑**（套件均为 `ecology.control.cross_domain@1`：4 温室 v2 + 4 微宇宙 v2 训练任务，4 留出任务，10 代，2 接力阶段 × Top-2 束搜索，2 重复）执行只读逐代、逐阶段、逐回合、逐制品与逐调研轨迹法医审计（经 Google Drive 备份与实时 Colab 隧道 API 只读拉取，零干扰线上运行）：

| 编号 | 进化 ID | 代码基线 | 模式与并发 | 已完成进度 | 回合统计（总 / 完成 / 超时 / `infra_failed` / 运行中） | 采纳次数与最佳在任成绩 | 独立模型制品 | 动态获取资源 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Run 1** | `evo:5c57fd1ed636` | V16-Final（`500c97c`） | Mode A 纯 Harness · CPU C32 | G0–G7 完成，G8 进行中 | `192`（`159` / `13` / `4` / `16`） | **1**（G3a `cd782ddd`，**`0.3420`**，`+0.0695`，8/8 胜，探针 **`92.5%`**） | 0 | 0 |
| **Run 2** | `evo:cb0ea813e194` | V16-Final（`500c97c`） | Mode B 自主 GPU · L4 C16 | G0–G4 完成，G5 S2 进行中 | `260`（`235` / `5` / `16` / `4`） | **1**（G3a `114b834f`，**`0.2846`**，`+0.0294`，7/8 胜，探针 **`84.5%`**） | 4（均未入模） | 0 |
| **Run 3** | `evo:bdb0efc4e43f` | V16-`65a1dcd`（P0–P2 泛化） | Mode A 纯 Harness · CPU C32 | G0–G2 完成，G3 S1 完成 | `98`（`96` / `2` / `0` / `0`） | **0**（G0 基线 `0.2794`，探针 `77.25%`） | 0 | 0 |
| **Run 4** | `evo:bddc6182d85f` | V16-`65a1dcd`（P0–P2 泛化） | Mode B 自主 GPU · L4 C16 | G0–G1 完成，G2 S2 进行中 | `83`（`55` / `16` / `0` / `12`） | **0**（G0 基线 `0.2249`，G1a `0.2509` 探针 `89.3%` 但违例拒收） | 1（未入模） | 0 |

### 前序修复实跑验证结论（`65a1dcd` 对比 `500c97c`）

- **P0-3 `episodes_finished` 探针持久化已完全生效**：Run 3（G0 `16/16`、G1 `32/32`）与 Run 4（G0 `16/16`、G1 `32/32`）全代账本均已持久化 `probes.probe_pass_rate`（`500c97c` 两路 G0 仍为 `0/16`）。
- **P1-4 单次 `fit()` 内联探针效果显著**：Run 3 共 `317` 次评估出现 **`0` 次**内联探针报错，彻底消除旧版重复拟合导致的探针超时污染。
- **Run 1 实证突破**：`evo:5c57fd1ed636` G3a `cd782ddd` 以 **`0.3420`（`+0.0695`，8/8 全胜，探针 `92.5%`）**大幅超越人类手工专家线（`0.2878`）并首次进入“高精度 × ≥90% 物理因果”右上象限；G7a `1b20ef22` 探针进一步达到 **`95.0%`**。

---

## 2. 四路数据逐条分析

### 2.1 Run 1：`evo:5c57fd1ed636`（V16-Final `500c97c` · Mode A CPU C32）

- **逐代与终审轨迹**（启动于 `2026-12-17T06:25:13Z`）：
  - **G0 (`baseline`)**：16 回合，基线均分 `0.2809`（`probes` 持久化 `0/16`）。
  - **G1 (`no_candidates`)**：6/6 候选在 `check_candidate` 因探针不足被拒（已在 `2026-12-17` 修复 `scope="fast"` 探针致盲）。
  - **G2 (`kept`)**：S2 中 **`g2r2b` 4/4 全胜（`+0.0601`）**，但 `select_finalists` 按 `calibrated_delta` 选中了 3/4 胜出、单任务尾部崩溃（`robust_norm_delta = -0.027243`）的 `g2r2a`（`a18f481c`）；终审 `a` 虽赢 7/8（`+0.0445`，CI `[+0.0031, +0.0813]`，探针 `86.72%`），仍因 `task_regression:microcosm.b2.control@1:B2_OOD_A` 错失采纳。
  - **G3 (`adopted`)**：S1 `g3r1c`/`g3r1b` 4/4，S2 `g3r2b` 4/4（`+0.0741`）；终审 `a`（`cd782ddd`）以 **`0.3420` vs `0.2726`（`+0.0695`，8/8 全胜，CI `[+0.0487, +0.0889]`，探针 `92.5%` vs `66.98%`）**采纳替换。
  - **G4–G6 (`kept`, fast-track 72 次直评)**：在强在任 `0.3406` 上进入增量平台期，最高 G5a `0.3443`（`+0.0037` < `0.005`，`below_practical_delta`）；`template/predictor.py` 膨胀至 **1,494 行**，单任务耗时达 **`86.8s`**（逼近 90s 硬上限）。
  - **G7 (`kept`)**：S2 `g7r2b` 3/4（`+0.0091`），终审 `1b20ef22` 得 `0.3442`（`+0.0023`，5/8 胜，探针 **`95.0%`**），因 `below_practical_delta` 未采纳；G8 运行中。
  - **效率统计**：159 个完成回合中 `78/159`（49.1%）为强模板 0 提交回合，13 次超时。
- **定位的核心未修复问题**：
  1. **Relay `select_finalists` 按位置均值忽略单任务尾部崩溃**：G2 S2 未败的 `g2r2b`（4/4, `+0.0601`）输给了带单任务深坑的 `g2r2a`（`robust_norm_delta = -0.0272`），导致 G2 终审撞上 `task_regression` 白耗 32 回合。

### 2.2 Run 2：`evo:cb0ea813e194`（V16-Final `500c97c` · Mode B GPU L4 C16）

- **逐代与终审轨迹**（启动于 `2026-12-17T06:37:57Z`）：
  - **G0 (`baseline`)**：16 回合，基线均分 `0.2629`。
  - **G1 (`kept`)**：终审 `a`（`g1r1a` `c72ef71b`）`0.2732`（`+0.0103`，6/8 胜，探针 `98.83%`），因 `mcB2` 拖累 CI `[-0.0423, +0.0520]` 未采纳（见 12-17 审计）。
  - **G2 (`kept`)**：终审 `a`（`g2r1a` `f9f5bfbb`）`0.2796`（`+0.0167`，5/8 胜，探针 `96.27%`），CI `[-0.0347, +0.0615]` 未采纳。
  - **G3 (`adopted`)**：终审 `a`（`g3r1a` `114b834f`）以 **`0.2846` vs `0.2552`（`+0.0294`，7/8 胜，CI `[+0.0122, +0.0461]`，探针 `84.49%` vs `67.58%`）**采纳替换。
  - **G4 (`kept`)**：终审 `a`（`g4r2a` `4b54050f`）`0.2797` vs `0.2750`（`+0.0047`，5/8 胜），探针 `86.14% < 87.38%` 被 `probe_gate_failed` 拦截；G5 S2 进行中。
- **4 个独立模型制品逐条审计（全部未入模）**：
  1. **`785dc3d6`（G1 `sandbox_py`, cuda）**：OOF `-0.0746`，探针 `46.9%`（缺 `time` 坐标，已在 12-17 修复）。
  2. **`2262d8f1`（G3 `lightgbm`, cpu）**：OOF **`+0.1513`**、纯样本外融合 **`blend_uq = +0.1189`**，但反事实探针仅 **`23.3%`**！根因：表格独立训练器 `_role_future_vector` 与 `_role_future_tail` 仍将全部 `action` 控制列平均池化为 1 个标量，升温与通风等反向控制相互抵消。
  3. **`afb44b21`（G4 `patchtst_revin`, cuda）**：OOF **`+0.1098`**，探针 **`69.6%`**，检查制品 `manifest/config` 发现 **`n_fut = 0, future_columns = [], action_future_indices = []`**！根因：`evolver.py:_prepare_standalone_train_data` 序列分支把 `_role_future_series` 塞进 2D `histories` 当过去外生列，从未构造 `futures` / `known_future_columns` / `known_future_specs`，导致 `worker_main.py` 中已实现的 `_FutureConditionedSeqNet`（`fut_head` + `fut_linear`）完全休眠。
  4. **`cd7ed25c`（G5 `tabm`, cuda）**：OOF `+0.0434`，探针 **`1.56%`**（与 `2262d8f1` 同源，表格多控制通道池化抵消）。
  - 全运行 `acquired_resources = {}`（**0 次动态获取**）。

### 2.3 Run 3：`evo:bdb0efc4e43f`（V16-`65a1dcd` · Mode A CPU C32）

- **逐代与终审轨迹**（启动于 `2026-12-17T18:03:04Z`）：
  - **G0 (`baseline`)**：16 回合全完成，基线均分 **`0.2794`**，持久化探针 **`77.25%`**（`16/16` 完整写入）。
  - **G1 (`kept`)**：S1 `g1r1b`（3/4, `+0.0101`）、`g1r1c`（3/4, `+0.0088`，单任务深坑 `-0.0829`）；S2 全员崩溃（`g1r1b` 1/4 `-0.0269`，`g1r1c` 的直接子代 `g1r2b` **0/4 `-0.0682`**，`g1r2a` 1/4 `-0.0505`）；终审却以 `limit=1` 晋级了未在 S2 验证且直接子代 0/4 崩溃的 **`g1r1c`（`60ec2a5f`）**，最终暴跌至 **`0.2327` vs `0.2794`（`-0.0466`，2/8 胜）**！
  - **G2 (`relay_no_viable_candidate`)**：S1 全员 1/4（`-0.0314` 至 `-0.0772`），S2 `g2r2a` 3/4 但均增 `-0.0024`，无晋级候选；G3 S1 三候选均 0/4（`-0.015` 至 `-0.054`）。
- **暴露的 4 项 P0 级实跑缺陷（均存在于 `80a0950`）**：
  1. **`check_candidate` 漏检非 smoke 任务覆盖率，引发 33 次 `recover_invalid_start` 旁路**：`g1r1c`（`60ec2a5f`）在全部 4 个微宇宙任务上覆盖率仅 **81%–85%**，因 `check_candidate` 只校验 `reports[self.smoke.task.id]`（温室 smoke 任务 100%）直接放行！进入内循环后触发 **33 次 `recover_invalid_start`**，其中 `ep:2d3fa4398b95` 借此绕过探针门控，以探针 `31.2%`、`max|Δy|=0` 的退化模型覆盖起始模板，隐藏期崩至 `0.0435`。
  2. **未验证 S1 候选在直接子代崩溃且自身带深坑时仍于 `limit=1` 强行晋级**：`relay.py` 中 `unverified_earlier` 过滤位于 `if limit <= 1 or len(viable) <= 1:` **之后**，导致 `g1r1c` 绕过拦截浪费 32 回合。
  3. **朴素在任模板下 `check_candidate` 探针门控下限塌陷至 `50.0%`**：P0–P2 移除 `_naive_incumbent_probe_floor` 后，当 G0 原始模板 `ref_probes = 0%`（即使 G0 实跑回合探针达 **`77.25%`**），`evaluate_probe_gate` 直接拿 `ref_probes` 计算，把 `required_pass_rate` 压低至 `50.0%`，与外循环采纳门控（`75.25%`）严重脱节。
  4. **`pre_fold_unavailable` 无限死锁**：G2 S2 `ep:cae93d01bcc0`（`microcosm.b2`, 起始模板 `g2r2b`）开发出本地 **`+0.1449`、探针 `100%`** 的优异模型，但因起始模板 `g2r2b` 存在 O(T²) 复杂度在 `PRE_LOCAL_STAGE` 反复超时，`_selection` 连续 **7 次**返回 `pre_fold_unavailable` 锁死全部提交，最终 `0` 提交结束。

### 2.4 Run 4：`evo:bddc6182d85f`（V16-`65a1dcd` · Mode B GPU L4 C16）

- **逐代与终审轨迹**（启动于 `2026-12-17T18:08:08Z`）：
  - **G0 (`baseline`)**：16 回合中 **`11/17` 尝试超时**（系统 `Load average = 44`），基线均分 `0.2249`，探针 `66.72%`。
  - **G1 (`kept`)**：终审 `a`（`g1r2b` `a1323d7f`）`0.2509` vs `0.2367`（`+0.0142`，6/8 胜，探针 `89.34%` vs `75.42%`），但因 `diagnostic_violation_above_cap:microcosm.b1.control@1:B1_OOD_A`（违例率 **`48.41% > 5%`**）被拒收！
  - **G2 (`running`)**：S1 产出独立制品 `ab29241650ab`（`dlinear_revin`, cuda, `n_fut=0`, OOF `+0.0465`, `blend_uq=+0.0510`, 探针 `48.7%`）；S1 三候选均达正增益（`g2r1a` 3/4 `+0.0261`、`g2r1b` 2/4 `+0.0616`、`g2r1c` 3/4 `+0.0156`），S2 运行中。
- **暴露的 4 项高优先级问题（含 1 项已在 `9083caa` 修复）**：
  1. **`check_candidate` 仅对诊断违例发警告而非硬拦截**：`g1r2b`（`a1323d7f`）在 `check_candidate` 时 `max_violation_rate` 已高达 **`99.48%`（> 5% 上限，`passed=False`）**，却只记了一条 `warning` 放行，白耗 32 回合（约 4.5 小时）终审后必遭拒收。
  2. **Mode B 独立调研脱节导致 `0` 次动态获取**：`921ff90` 将 HF/PyPI 从 `web_search` 解耦为结构化工具 `search_hf_hub` / `search_pypi`，但 `AUTONOMOUS_MODE_B_DISCOVERY_PROMPT` 未引导调用它们，且 `discovery_handoff` 只从 `web_search` 日志提取 `sources`/`queries`——导致 Run 4 G1 调研通过 `web_search` 反复检索 `"darts ... PyPI"`、`"pytorch-forecasting ... PyPI"`、`"granite-timeseries-ttm-r2 Hugging Face"`、`"granite-tsfm PyPI"` 却 **0 次调用** `search_hf_hub`/`search_pypi`，即便调用其返回 URL 也会在 `record_discovery` 时被判为 `unmatched_records`。
  3. **Mode B 序列独立制品 `n_fut=0`**：G2 `ab29241650ab`（`dlinear_revin`）与 Run 2 `afb44b21` 同源，未来控制通道未走 3D `futures` 接入 `_FutureConditionedSeqNet`。
  4. **早期 `tool_loop_aborted` 未重试与高超时率（`16/71 = 22.5%`）**：
     - G2 S1 `ep:2858ac98f0d9` 在 **763.4s（仅耗 28% 预算）**触发 `tool_loop_aborted=True`、`submissions=0`，仅因已有 `local_evaluations=1` 被 `no_local_evals` 拦截未获重试。
     - G0 `11/17` 超时由三重原因叠加：① `65a1dcd` 仍在 `SCORED_STAGE`/`calibration_pre` 运行黑盒探针（**已在 `9083caa` 修复**）；② `65a1dcd` 精简 `seed/instructions.md` 时删除了时间纪律与尽早提交规则，智能体频繁跑 `timeout 1200 python notes/sweep.py` 拖到 45 分钟截止仍未 `submit`；③ C16 高并发下 CPU 竞争（`Load average = 44`）。

---

## 3. 已实施的 8 项系统级修复方案

| 编号 | 优先级 | 对应实跑证据与根因 | 核心修改文件与实现 |
| :---: | :---: | :--- | :--- |
| **Fix 1** | **P0** | Run 3 `g1r1c` 非 smoke 任务覆盖率 81%–85% 逃逸引发 33 次 `recover_invalid_start`；Run 4 `g1r2b` 裁剪前诊断违例率 **99.48% (> 5%)** 仅发警告白耗 32 回合 | `src/ecogym/evolution/evolver.py`：`check_candidate` 以有限值安全记录全任务 `smoke["min_coverage"]`（杜绝 `NaN` 泄漏），对所有非 smoke 任务 `status != "ok"` 或 `coverage < 0.999` 实施硬拦截（在任已缺损且候选未退化覆盖率或状态时不死锁仅告警，并独立保留既有告警）；当 `max_violation_rate > suite_gates.max_diagnostic_violation_rate` 且在任合规或候选恶化时实施硬拦截；`screen_templates` 同步输出 `diagnostic_warning` 与 `note` 前置提醒。 |
| **Fix 2** | **P0** | Run 3/4 朴素 G0 模板 `ref_probes=0%` 导致 `check_candidate` / `screen_templates` 探针门控塌陷至 `50.0%`，与 G0 实跑探针（`77.25%` / `75.42%`）脱节 | `src/ecogym/evolution/evolver.py`：新增模块级辅助 `_resolve_probe_gate_incumbent`（不违反 `not hasattr(EvolverTools, "_naive_incumbent_probe_floor")` 契约）；仅当在任模板为朴素基线（均分 `<= 0.05` 且模板探针低于 `min_probe_pass_rate`）且观测回合探针更高时，将筛查基准提升至 `min(incumbent_episode_probe_rate, min_probe_pass_rate)`（在套件 `min_probe_pass_rate=0.70`、`tol=0.02` 下，Run 3 与 Run 4 G1 门控下限升至 `70.0%`，Run 4 G0 `66.72%` 升至 `64.72%`，消除跌回 `50.0%` 的脱节），同时完整保留强在任模板与非朴素模板原逻辑。 |
| **Fix 3** | **P0** | Run 1 G2 未败 4/4 `g2r2b` 输给尾部崩溃 `g2r2a`（`robust=-0.0272`）；Run 3 G1 未验证 S1 候选 `g1r1c` 在直接子代 `g1r2b` 0/4 崩溃后仍于 `limit=1` 晋级并暴跌 `-0.0466` | `src/ecogym/evolution/relay.py`：保留 `relay_origin["calibrated_delta"]` 为纯位置校准值以维持向后兼容，新增尾部崩溃惩罚 `own_tail_penalty = max(0.0, merged_loc_norm - robust_norm_delta)` 与 `calibrated_robust = calibrated_delta - own_tail_penalty` 并在 `score_key` 中将 `(positive_robust, calibrated_robust)` 置于 `calibrated_delta` 之前；在 `if limit <= 1 or len(viable) <= 1:` **之前**过滤直接终段子代失败且不具备正稳健增益的 `unverified_earlier` 候选。 |
| **Fix 4** | **P0** | Run 3 `ep:cae93d01bcc0`（`+0.1449`、探针 `100%`）因 O(T²) 起始模板 `g2r2b` 反复在 `PRE_LOCAL_STAGE` 超时，连续 7 次死锁于 `pre_fold_unavailable` | `src/ecogym/episodes/tools.py`：跟踪 `_start_pre_failures` 与 `_start_pre_unhealthy`；第 1 次瞬态超时仍返回可重试 `pre_fold_unavailable(pre_retryable=True)`（若随后恢复健康则清零计数并写入 `StartCache`）；遇确定性非超时错误或同一回合连续 `>= 2` 次起始前折超时即标记 `pre_unhealthy=True` 打破死锁，随后严格校验候选自身在 `PRE_LOCAL_STAGE` 的完整性（`pre_fold_invalid`）与底线（`pre_fold_regression`，含 `pre_floor` 与 `submit()` 中文驳回说明），健康时经 `walk_forward_selection(..., pre_available=False)` 放行并记录 `start_pre_unhealthy=True, pre_score=...`；`Cancelled` 绝不误标不健康。 |
| **Fix 5** | **P1** | Run 4 G1 Mode B 调研反复 `web_search` PyPI/HF 却 **0 次**调用 `search_hf_hub` / `search_pypi`，且 `discovery_handoff` 仅认 `web_search` 日志 URL | `src/ecogym/evolution/discovery.py`、`src/ecogym/evolution/evolver.py`：在 `AUTONOMOUS_MODE_B_DISCOVERY_PROMPT` 与 `acquire_guidance` 中明确引导直接调用 `search_hf_hub` 与 `search_pypi`（并在 `model_acquire_enabled=False` 时切换至 `AUTONOMOUS_MODE_B_NO_ACQUIRE_DISCOVERY_PROMPT`，绝不诱导调用未注册工具）；`discover_methods` 新增 `extra_sources`/`extra_queries` 合并进入 `sources`、`queries` 与 `search_leads`；`_discover_methods` 包装注册表检索工具自动采集返回 URL/标题与查询词，确保 `record_discovery` 精准匹配零丢失。 |
| **Fix 6** | **P1** | Run 2 `afb44b21`（`patchtst_revin`）与 Run 4 `ab292416`（`dlinear_revin`）训练时 `n_fut=0` 致 `_FutureConditionedSeqNet` 休眠；Run 2 `2262d8f1`（`lightgbm`, 探针 `23.3%`）与 `cd7ed25c`（`tabm`, 探针 `1.56%`）表格多控制池化抵消 | `src/ecogym/evolution/evolver.py`：通道独立序列训练保留 2D 历史向后兼容的同时，新增 `_role_future_tensor_3d` / `_role_future_tensor_specs` 传入 `(T, H_fut, (action_slots + 3) * 2)` 的 3D `futures`、`known_future_columns`、`known_future_specs`（`role="action"`）及 `trained_max_horizon`（保证 `H_fut >= max(horizons_sorted)` 消除 `h_fut == len(horizons)` 导致的跨时距错位），探针模板经 `_step_fut_matrix` 传递逐位一致的 `payload["future"]`（旧制品自动保持原路径）；多变量序列分支（`channel_independent=False`）同步支持共享已知未来协变量训练与推理；表格独立训练与探针模板升级支持非抵消多控制槽位 `action_future_slots`（上限 `6`，旧制品默认 `1` 保持 12 维向后兼容）。 |
| **Fix 7** | **P1** | Run 4 `ep:2858ac98f0d9` 在 763s（28% 预算）触发 `tool_loop_aborted`、`submissions=0`，仅因 `local_evaluations=1` 未获重试 | `src/ecogym/evolution/loop.py`：`zero_progress_abort` 扩展 `early_tool_loop_no_sub = tool_loop_aborted and no_submissions and no_ratchet and not kept_start and elapsed_s < 0.50 * budget_s`，允许前 50% 预算内无提交中断自动获得 1 次降档重试，同时保护超半程、已提交或主动 `keep_start` 的回合不浪费预算。 |
| **Fix 8** | **P1** | Run 4 G0 11/17 超时（长耗时扫参耗尽预算且拖到截止未 `submit`） | `src/ecogym/harness/seed/instructions.md`：以严格域无关精炼措辞恢复时间预算纪律（`minutes_left < 20%` 不开大改/长扫参，离线脚本保持单线程轻量快跑，达标立即 `submit` 锁定里程碑）。 |

> 注：Run 4 G0 在 `65a1dcd` 上叠加的 `SCORED_STAGE` / `calibration_pre` 黑盒诊断耗时问题已于前置提交 `9083caa` 修复，本次不再重复改动。

---

## 4. 验证记录与交付版本

- **新增专项回归测试**：`tests/ecogym/test_v16_four_runs_audit_20261218_fixes.py`（**20 项**测试，完整覆盖 Fix 1–Fix 8 实跑故障回放、混步长时距对齐、跨领域分区纯 NumPy 数据集检验、多变量已知未来序列训练-推理闭环、边界条件、旧制品向后兼容及训练-推理 3D 未来张量逐位一致性）。
- **全量验证结果**：
  - `make test`：**1,246 项单元测试全部通过（0 失败 / 0 错误**，50 项因本地 `.venv` 未装 `torch`/外域数据按预期跳过）。
  - `make lint`（`uvx ruff@0.16.7 check src tests`）：**0 错误**。
  - `tests/ecogym/test_layers.py`（4/4）与 `tests/ecogym/test_generalization_invariants.py`（12/12, 1 skipped）：**全部通过**，零领域词表泄漏、零层边界越界。
  - `node --check src/ecogym/web/plugin/lib/{client,index}.js`：**0 错误**。
  - `uv lock --check --offline`：**通过**。
  - `PYTHONPATH=""` 独立加载 `worker_main.py`：**通过**。
- **最终交付产物**：
  - 精简源码归档：`dist/ecogym-src-v16-final.tar.gz`（排除 `docs/images` 与 `benchmarks/external_baselines/results*`）。
  - 双 V16 Colab Notebook 已同步最新基线提交号与 `EXPECTED_SRC_SHA`：`colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb` 与 `colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb`（通过 `test_v16_mode_b_defaults_and_notebooks.py` 校验）。
