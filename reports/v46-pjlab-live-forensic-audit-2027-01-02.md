# EcologyRSI-DSH Round-5 双账号 4 路 V46 实时实跑法医审计与 V47 13 项根因闭环报告（2027-01-02）

> **审计口径与数据来源**：全部指标直接提取自只读 SQLite 进化账本（`sqlite3 mode=ro&immutable=1`，零插值；全部 4 份新 V46 `82d95bb` 账本及历史对照账本均通过 `PRAGMA quick_check = [('ok',)]`），覆盖双 Google Drive 账号（`jiezhousmile@gmail.com` 持久化根 `12wDUZq_hbRD1q6ddyPDzK8C2OuVrMAEo` [56 目录：2 路新 `v46_82d95bb_*`]；`zhinsist@gmail.com` 持久化根 `1FraeJKAsdKitw3g3ml6rZFnlvXpzDpC2` [51 目录：2 路新 `v46_82d95bb_*`]）自 **`2027-01-02 03:20 UTC` 至 `2027-01-02 12:56–13:04 UTC`**（运行 ~9.5h / 23.0h VM 硬上限）的**全量 4 路 V46 `82d95bb` PJLab 实时实跑**，并逐项核查 `meta.json`、`.mount_check`、`harnesses.tar.gz`、`acquired_registry.json` 与全部历史 V45/V44/V42 目录。版本对齐核验确认 `git diff 82d95bb..e058f2a --stat` 对 `src/` 为 **0 字节差异**（全部 4 路实跑执行精确 `main @ e058f2a` 源码，`src_sha256 = a878b5d24d6a`）；经三路并行法医审计与代码考古隔离全部 **13 项实存根因（`V47-RC-1 .. V47-RC-13`：5 P0 / 7 P1 / 1 P2）**，并由 **5 条严格文件隔离的 V47 工程工作流（`WS-A..WS-E`）**完成根因闭环。  
> **配套文档**：[主 README](../README.md) · [技术附录 D0-V47](../docs/technical-appendix.md#d0-v47-2027-01-02-round-5-双账号-4-路-v46-实时法医账本与-v47-13-项根因闭环) · [前序 Round-4 V45 终态与 V46 闭环报告（2027-01-02）](v45-pjlab-live-forensic-audit-2027-01-02.md) · [Round-3 跨夜 11 路审计（2027-01-01）](v44-v42-overnight-forensic-audit-2027-01-01.md) · [外部基线 `v2_disjoint` 总榜](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)

---

## 1. 核心结论速览、部署一致性核验与历史目录 0-Delta 确认

### 1.1 科学完整性与核心结论（严禁向 `README.md` 灌水未验真分数）

1. **严格口径裁决：`README.md` 可晋升的新留出 PASS 成果 = `0`**：
   - 截至新鲜快照截止点（`jiezhousmile` `12:56–12:57 UTC`，`zhinsist` `13:03–13:04 UTC`），**全部 4 路 V46 运行均仍在活跃运行中（~9.5h / 23.0h），`verifications_in_ledger = 0`、`exposures = 0`、`verifications_bytes = 0`**；同时全部历史 V45 / V44 / V42 目录在 `2027-01-02 02:48 UTC` 后均为 **0 新增账本事件**。
   - 因此，主 [`README.md`](../README.md) 已验真留出表严格维持既有独立留出 PASS 纪录（含 V45 `gh1_mode_a 0.30080` 与 `mc2_mode_b 0.29838` 及更早 PASS 纪录），**绝不将任何在跑 V46 训练集 `model_selection` 或局部快筛分充作留出 PASS**。
2. **四路总账与基础设施零宕机验证**：
   - 4 路累计记录 **`2,754`** 条 SQLite 事件（`457 + 544 + 578 + 1,175`）、**`266`** 个已启动内循环回合（`258` 完结 + `8` 在跑）、**`136`** 次快通评测（`72 + 64`）、**`28`** 次进化器会话（`26` 正常完结、`2` 超时），累计耗资 **`803,567,921` 总 / `262,004,630` 计费 tokens**（缓存命中率 `~75–76%`）。
   - **全线零基础设施崩溃**：**`0`** 次 `service_outage`、**`0`** 次 `sse_degenerate_aborts`、**`0`** 次 `local_queue_timeouts`、**`0`** 次 `infra_starved`；全部 **13 次**瞬态上游 180s 空闲/写入/SSL 握手超时均自动补偿恢复并正常完结。
3. **Mode A 两路健康推进，Mode B 两路暴露高优实存瓶颈**：
   - **Mode A 健康领跑（均为仅训练集 `model_selection`，待留出终验）**：`v46_gh1_mode_a`（`evo:be14a2d6bfbe`）达成 **3/3 代连续采纳（100% 采纳率）**、`9/9` 进化器零超时，纯模板训分 `0.0000 → 0.1801 → 0.2333 → 0.2385`（回合 `0.1539 → 0.2397`，全部 **`100%` Pr / `100%` AC / `0%` viol**），G3 自主引入非动作 `HistGradientBoostingRegressor` 残差栈；`v46_lake1_mode_a`（`evo:610778cb9a82`）达成 **3/4 代采纳**（`g1a` 解锁 `fast_track=True`、`g2a 0.130933` `8/8` 正、`g3a 0.131132` 经 `pareto_modularize` 将 `predictor.py` 由 `685L` 压至 `284L` [-58.5%] 并抽出 `427L` 零硬编码模块 `causal_state_features`）、`8/8` 进化器零超时、G4 精英 `0.1372`、G5 全 8 站局部快筛 `#544` 已见 `0.1626`。
   - **Mode B 两路集中暴露 P0/P1 阻断（`ad=0`）**：`v46_gh1_mode_b`（`evo:43c94c532009`）在中继阶段 `chronos3_cov` 已实测 **`0.3795`**（`TheAutomators 0.5672`, `IUACAAS 0.3375`）与 **`0.3360`（`100%` Pr/AC）** / **`0.3648`**，但被 **`V47-RC-1`**（`_FairSlotQueue` 无条件 `max_bulk=1` 令 L4 吞吐减半致 8/10 隐藏计分槽超时）、**`V47-RC-2`**（异常路径丢弃 `warmup_wait_seconds` 将 954–1,818s 等待计为 `model_tool_seconds`）、**`V47-RC-11`**（逐目标掩码静默关闭 Chronos-3 `joint_multivar` 变 3× 串行）、**`V47-RC-8`**（`634s > 315s` 误杀屏蔽 TSFM）、**`V47-RC-5`**（回合缺 GPU 死线延长致 3/3 Stage-2 超时）、**`V47-RC-6`**（冷启动前沿逐出唯一可毕业 `b3a`）与 **`V47-RC-3`**（分车道接力 `feas_dom` 不对称用纯 CPU `0.220` 淘汰 `0.365/0.336` Mode B 胜者）七重叠加拖累；`v46_mc2_mode_b`（`evo:e6e3f3864dcd`）运行 9.5h 仍 **`0` 独立训练工件（`artifacts_bytes=0`，`V47-RC-9`）**，且因单个 `MALFORMED_RESPONSE` 截断 JSON 损失 40.3 分钟回合 `#486` 并白烧隐藏裁判 `#485`（**`V47-RC-10`**），叠加进化模板自身 `unit == "log10_count"` 遗漏 B2 `log10_cells_ml` 导致 `b1 (+0.04..+0.06)` vs `b2 (-0.01..-0.034)` 分裂。
4. **独家高价值新缺陷捕获**：
   - `audit-v46-zhi` 在 `gh1_mode_a` G3 `#1168/#1172` 发现并现场复现了 P1 新漏洞 **`V47-RC-12`（`V46-ZHI-1`）**：`_episode_attribution` 无条件跳过 `zvp_compute_skip`，抹除 `tomato@1` 真实 `over=-0.010242`，把 `arm=a` `over_mean` 由 `+0.001235` 拉偏至 `+0.002874`，直接锁死 G4 `auto_fast_track` 白烧 ~2.7h / ~95M tokens！
   - `audit-v46-jie` 在 `worker_main.py:3912-3921` 定位 P1 **`V47-RC-11`（`RC-L6`）**：逐目标 `mask_future_columns` 因 `all_masks_identical=False` 静默禁用 Chronos-3 多变量批推理致 3× 降速。
5. **V47 五条文件隔离工作流、跨工作流接缝集成、独立对抗验真与确定性发行封签全面闭合全部 13 项根因（`V47-RC-1 .. V47-RC-13`）**：`WS-A`（`01e2414`）、`WS-B`（`6072ab8`）、`WS-C`（`c2c5635`）、`WS-D`（`2a4e532`）、`WS-E`（`85b5ba7`）、跨工作流接缝集成（`38b6346`）、独立对抗验真闭环（`a5f14da`，`VERDICT=PASS`，0 P0 / 0 P1 / 0 P2）与 V47 发行打标（`5ddc5da`，`EXPECTED_RELEASE_TAG = V47`，`EXPECTED_SRC_SHA = e68957fa5023`［`e68957fa5023e3f24d820d154025aa02082656e587167b511da63febe276d927`］）已全部落地 `main`（累计新增 **`73`** 项 V47 专项与接缝回归单测，全仓 **`3,363` 项**单测全绿，`ruff check` 与 `validate_core_purity` 均为 `[]`）。

### 1.2 部署一致性（`82d95bb` ↔ `main @ e058f2a`）与双账号历史目录 0-Delta 核验

- **部署源码零差异**：`git diff 82d95bb..e058f2a --stat` 仅涉及 6 份文档与 Colab SHA 戳文件（`CHANGELOG.md`、`README.md`、`docs/technical-appendix.md`、`reports/v45-pjlab-live-forensic-audit-2027-01-02.md`、2 份 `colab/*.ipynb`），**`src/ecogym/` 为 0 字节变更**。全部 4 路 V46 运行的 `meta.json` 均精准匹配 `git_commit = 82d95bb`、`ecogym = 0.6.0`、`dsh = 0.2.2-rc.5`、`src_sha256 = a878b5d24d6a7be425b97d4e57aa6d22144c69cad759d162f4dcb609d9c8a1ec`。
- **历史目录 0-Delta 核验（自 Round-4 截止点 `2027-01-02T02:48:00Z`）**：

| 账号 · 持久化根 Drive ID | 目录总数 | 新建 V46 目录 | 历史目录 `02:48Z` 后增量核验结果 | 结论 |
| --- | :---: | :---: | --- | :---: |
| `jiezhousmile@gmail.com`<br>`12wDUZq_hbRD1q6ddyPDzK8C2OuVrMAEo` | `56` (`54+2`) | `2`（0 其余新目录） | `v45_gh1_b_pjlab` (`1kuQrAnI4uPKdzpBeSeAZ4AnD3gGu3R0r`) 静默 Cell-4 同步 `03:21:13Z`，下载只读核验精确 **`954`** 事件（末 `#954 @ 02:41:59Z`）；`v45_lake1_a_pjlab` (`15-AfA2tICGl-9eSn8cme1ZlU1td0Rvnu`) 同步 `03:22:40Z`，精确 **`1,145`** 事件（末 `#1145 @ 23:04:55Z`）；3 路 `v44_*` 与 2 路 Ink-Point `v45_*` 无任何 `02:48Z` 后修改 | **0 新事件 ✅** |
| `zhinsist@gmail.com`<br>`1FraeJKAsdKitw3g3ml6rZFnlvXpzDpC2` | `51` (`49+2`) | `2`（0 续滚子目录） | `v42_gh1_a` / `v42_gh1_b` / `v44_gh1_b` / Ink-Point `v45_mc2_b` 均 `0` 文件晚于 `02:48Z`；`v45_gh1_a` (`1YoFKd6iSTMtJTZMYGyOPouWg9OXWhlEd`, `03:21:50Z`, `ledger=8,290,304B`, `trajectories_synced_delta=0`) 与 `v45_mc2_b_pjlab` (`1p9qkRHCnLGulqQ_GMqMvW0XvjVlCO0Ye`, `03:20:47Z`, `ledger=7,192,576B`, `trajectories_synced_delta=0`) 均为 `vm_born+23h` 静态退出同步 | **0 新事件 ✅** |

---

## 2. 现场确认 V46 (`RC-1..RC-18`) 生效/未触发核验清单与已排除非 Bug 线索

### 2.1 V46 已修复项现场非复发核验（严禁误归因或回归）

| V46 修复项 | 本轮 4 路实跑现场核验结论 | 实测账本证据 |
| --- | :---: | --- |
| **`RC-2`（本地队忙与慢流 SSE 韧性）** | **CONFIRMED WORKING ✅** *(仅 `_high_water_tps` 跨并发混合残留 → `V47-RC-7`)* | 4 路合计 `266` 回合 + `28` 进化器达成 **`0`** `local_queue_timeouts`、**`0`** `sse_degenerate_aborts`、**`0`** `provider_starved`（`max queued_seconds`: MC2 `7.3s` / GH1-A `51.7s`，对比 V45 `2,142s` 与 `18+` 队忙超时）；全部 **13 次**瞬态上游 180s 空闲/写入/SSL 超时均自动补偿并完结。 |
| **`RC-3`（崩溃脱敏 `stderr_tail` 捕获）** | **CONFIRMED WORKING ✅** | 精准暴露全部非零退出真实根因（`mc2_b #486` `dsh: MALFORMED_RESPONSE` 截断 JSON、`mc2_b #154` & `gh1_a #338` `QUOTA 429` 死线、`gh1_b #343/#345/#347` 与 `lake1_a #287` `wall_timeout`），洁净退出保持空串。 |
| **`RC-4`（逐目标 `mask_future_columns` 通道）** | **CONFIRMED WORKING ✅** *(多目标批量降速问题另立 `V47-RC-11`)* | `broker`/`worker_main`/`client_shim` 逐目标掩码实证生效：`gh1_b` `v_cross_tmask` 达 **`+0.4167 / 100%` 探针**（`#280`），`ep:b2939d4bb3de` 达 `0.4354 / 100%` 探针（`#342`）；`v_tsfm_mask`/`v_mask_w65` CO₂ 泄漏已源码证实源于候选模板自身 `_relevance()` 未做单位门控，非 `RC-4` 缺陷。 |
| **`RC-10`（模块树感知跨分支判重）** | **CONFIRMED WORKING ✅** | `lake1_a` G3（`#509..#517`）双分支均产出差异化模块化 `causal_state_features` 候选，`0` 次虚假 `duplicate` 误杀，`g3a` 经 `pareto_modularize` 干净采纳（`-58.5%` LOC）。 |
| **`RC-11a`（数值 `budget_seconds` 与 Mode B S1 前置）** | **CONFIRMED WORKING ✅** | `28/28`（100%）`evolver_finished` 均落盘精确数值 `budget_seconds`（`0` 个 `null`）；`gh1_b` Mode B 接力 S1/S2 精确前置 `2700s / 1800s`。 |
| **`RC-11b`（进化器宿主机 GPU 预算扩展）** | **CONFIRMED WORKING ✅** *(内循环回合侧缺口另立 `V47-RC-5`)* | 现场验证 4 次进化器 GPU 延寿并全部正常完结：`gh1_b #208`（`+900.0s`）、`#283/#284`（各 `+630.0s`）、`mc2_b #387`（`+360.0s`）。 |
| **`RC-16`（`deterministic_full_suite` 全套件探针对齐）** | **CONFIRMED WORKING ✅** | `mc2_b`（`#164/#237/#238/#385/#386`）与 `gh1_a`（`#355/#549/#884`）全部 8 次提案均执行 `deterministic_full_suite=True` 且 `required_pass_rate=0.90` 对齐外循环。 |
| **V46 `auto_workspace_ratchet` & V45 基线守卫** | **CONFIRMED WORKING ✅** | `auto_workspace_ratchet` 成功挽救 `gh1_b` Stage-2 全部 **3/3** GPU 超时回合（`#333/#346 0.3056 [100% Pr]`、`#334/#342 0.4354 [100% Pr]`、`#337/#344 0.4850`）；4/4 精确钳位 `vm_born + 23.00h`、`.mount_check ↔ meta.json` 一致、`acquired_registry.json` 零 0B 桩（5/5 Chronos 权重均 `invocable_now=True`）。 |

- **本轮尚未在现场触发的 V46 修复项（诚实标注，不作过度宣称）**：`RC-1`（0 次配额宕机）、`RC-6`（未出现部分模块覆写变体）、`RC-8`/`RC-13`/`RC-14`（因 `V47-RC-9` 致两路 Mode B 均 0 次调用 `train_standalone_model`）、`RC-12`（未触发 `pareto_probe_repair`）、`RC-15`（4 路均 `verifications_in_ledger=0` 尚未进入留出）、`RC-17`（未进入 Mode B 快通轮）、`RC-18`（未触发 `collect()` 360s 边际超时）。

### 2.2 已明确排除的非 Bug 线索（严禁过度修补）

1. **进化器 `llm_calls > answered_calls`（如 `gh1_a #352/#531..#881` 差 2–8 次）**：非丢包 Bug；`gateway.py:4629-4637` 将 `web_search` 计入 `llm_calls`，仅对主模型响应递增 `answered_calls`。
2. **`mc2_b #387` `probe_pretrained_model('chronos3_cov', fast)` 耗时 `360.0s`**：命中 `PROBE_FAST_BUDGET_CAP_SECONDS = 360.0`（`evolver.py:2494`）并被 `RC-11b` 全额补偿 `+360.0s`，正常返回 `-0.0107`。
3. **`gh1_a` G1–G2 维持智能体回合而非早切快通**：`#515`（`arm=a over=+0.01669`）与 `#856`（`inc over=+0.0176, arm=a over=+0.00482`）确实存在正向智能体 VOI（符合预期）；仅 G3 `#1172` 因 `V47-RC-12` 丢弃 `zvp_compute_skip` 才误阻 G4 快通。
4. **`mc2_b` `unit == "log10_count"` 与 `gh1_b` `_relevance()`/`_gate_relevance()`**：均为进化生成的候选 `template/predictor.py` 自身逻辑缺陷（见第 4 节源码法医），非框架核心代码 Bug。

---

## 3. 双账号全量 4 路 V46 (`82d95bb`) 实时实跑总账（截至 `12:56–13:04 UTC`）

> 全部 4 路均运行精确 V46 `82d95bb`（`src_sha256 = a878b5d24d6a...`，`pjlab/deepseek-v4.1-flash` + `episode_reasoning_effort=low`，进化器 `deepseek-v4-pro / high`，`auto_rollover=True, rollover_index=0`，`vm_born + 23.00h`），4/4 SQLite `PRAGMA quick_check = [('ok',)]`。

| # | 账号 · 目录 / `run_id` / `pdir_id` | 套件 · 模式 · 硬件（有效 `c`） | 时间窗（UTC）· 事件数 | 活跃进展（代/采纳/回合/FT/进化器） | 总 / 计费 Tokens（缓存率） | 仅训练集 `model_selection` 进展（**非留出！**） | 留出曝光 | 核心暴露根因 |
| :-: | --- | --- | --- | --- | --- | --- | :---: | --- |
| **1** | `jie` · `v46_82d95bb_gh1_mode_b_gpu_c8_pjlab`<br>`evo:43c94c532009`<br>`1t8izALd7X8jFXsx5P_qILSR__9GrN0ZQ` | `gh@1` · Mode B · L4 22.5G 12 vCPU (`c=8`, `gpu_jobs=2`) | `#1 03:28:40` → `#457 12:53:14` (`upd 12:56:37`, `~9.47h`) · **`457` evs** | **`RUNNING`** `r=0,ep=16,ad=0` · `45` eps (`34` ok, `3` TO, `8` 在跑) · `0` FT · `7` evos (`6` ok, `1` TO) · `arts=0B` (`3` HF Chronos) | **`116.54M`** / **`38.84M`** (`74.1%` cacheRead) | Seed `0.1405`；中继 Mode B `r1c 0.3795` / `r2a 0.3648` / `r2b 0.3360 (100% Pr)` 遭淘汰；纯 CPU `g1r1a` G1 `r=0` 均值 `0.2381`（`r=1` 在跑） | **`0`** (`0` ver) | **`V47-RC-1,2,3,5,6,8,9,11`** |
| **2** | `jie` · `v46_82d95bb_lake1_mode_a_cpu_c16_pjlab`<br>`evo:610778cb9a82`<br>`1BiWu7ZY4fBJXmltj_pFh7Zw1ht8_PyuK` | `lake@1` · Mode A · 8 vCPU 51G (`c=16`) | `#1 03:25:58` → `#544 12:55:45` (`upd 12:57:28`, `~9.53h`) · **`544` evs** | **`RUNNING`** `r=4,ep=48,ft=72,ad=3` · `49` eps (`48` ok, `1` TO 替换) · `72` FT · **`8/8` evos ok** | **`183.89M`** / **`59.37M`** (`75.3%` cacheRead) | Seed `0.0598` → `g1a 0.1037` (tpl `0.1219`, 解锁快通) → `g2a 0.1309 (8/8+)` → **`g3a 0.1311`** (`pareto_modularize`, `427L` 模块, `100%/100%/0%`)；G4 精英 `0.1372`；G5 局部 `#544` `0.1626` | **`0`** (`0` ver) | **`V47-RC-4,7`** (+ 候选 `y0=0.0` / `broad_except`) |
| **3** | `zhi` · `v46_82d95bb_mc2_mode_b_gpu_c8_pjlab`<br>`evo:e6e3f3864dcd`<br>`1uQ8SAPi7hhwccSe1aRKHUeW6Ezvh3oHP` | `mc@2` · Mode B · L4 22.5G 12 vCPU (`c=8`) | `#1 03:28:05` → `#578 13:01:17` (`upd 13:03:52`, `~9.62h`) · **`578` evs** | **`RUNNING (G4)`** `r=3/10,ep=60,ad=0` · `61` eps (`60` ok, `1` `crashed` 重试) · `0` FT · `4` evos (`3` ok, `1` TO) · `arts=0B` (`2` HF Chronos) | **`177.45M`** / **`58.29M`** (`75.67%` cache) | 仍留 `seed fc74fc10`（G0 `0.2383` / G3 池化 `0.2432`）；G1–G3 全遭 `b1 (+0.04..+0.06)` vs `b2 (-0.01..-0.034)` 分裂驳回 | **`0`** (`0` ver) | **`V47-RC-7,9,10`** (+ 候选 `log10_count` / `broad_except`) |
| **4** | `zhi` · `v46_82d95bb_gh1_mode_a_cpu_c16_pjlab`<br>`evo:be14a2d6bfbe`<br>`1ClrwfsPQfw_Js6wKqk-_EwjbhI1OJUmM` | `gh@1` · Mode A · 8 vCPU 51G (`c=16`) | `#1 03:27:15` → `#1175 12:58:44` (`upd 13:04:20`, `~9.66h`) · **`1,175` evs** | **`RUNNING (G4 S1)`** `r=3,ep=110,ft=64,ad=3` · `111` eps (`110` ok, `1` G0 TO 重试) · `64` FT · **`9/9` evos ok** | **`325.69M`** / **`105.50M`** (`76.19%` cache) | **3/3 连续采纳（100% Pr/AC, 0% viol）**：Seed `0.1539` → `g1a 0.1968` (tpl `0.1801`) → `g2a 0.2381` (tpl `0.2333`) → **`g3a 0.2397` (tpl `0.2385`, 非动作 HGBDT 残差栈)**；G4 S1 在跑 | **`0`** (`0` ver) | **`V47-RC-7,12,13`** (+ 10 `broad_except`, 0 模块) |

---

## 4. 全量 4 路 V46 实跑逐条（Item-by-Item）法医拆解与 `harnesses.tar.gz` 源码分析

### 4.1 Run 1：`v46_82d95bb_gh1_mode_b_gpu_c8_pjlab`（`evo:43c94c532009`，`jiezhousmile`，`#1..#457`）

- **阶段推进全景（`03:28:40Z..12:53:14Z`，`116.54M` 总 / `38.84M` 计费 tokens，全 37 完结回合 `pre_clip_thermodynamics = 0.0%` 违约）**：
  - **G0 种子基线（`#1..#169`, `5,404s`）**：16 回合（`incumbent_repeats=2`）均分 **`0.140544`**，`100%` 探针（`76/76`），`TheAutomators 0.3661`，但 `IUACAAS r=1` 漂移塌陷（`#165: -0.4038` → 任务均值 `-0.1193`）；归因 `#169` 模板 `0.0` vs 智能体 `0.1405`。
  - **G1 冷启动 S1–S3（`#170..#192`, `8,324s`）**：
    - S1 进化器 `#173` **`wall_timeout`（`3,370.9s`）**（含 Discovery `783.2s`，`disc_thr=152.8s + bld_thr=475.0s = ext 627.8s != thr 475.0s` — 暴露 `V47-RC-4`），`a/b` 因硬编码 3 列与不变性 `KeyError` 均判 `invalid`。
    - S2 `#180/#181`：`b2a (b86c6070) = 0.195591 (IUACAAS -0.0693)`、`b2b (5f496ebc) = 0.185323 (IUACAAS -0.0929)`，未毕业。
    - S3 `#189/#190`：**`b3a (832684fe) = 0.182604` 成功修复塌陷（`IUACAAS = -0.0200 >= -0.05`，满足全部毕业条件！）**，`b3b (42c3709f) = 0.185804 (IUACAAS -0.0628)`；但 **`V47-RC-6`** 令 `_select_bootstrap_frontier` 仅按 `det_score` 保留 `[b2a, b3b]` 并逐出 `b3a`，导致冷启动误报 `graduated=False (max_steps_task_collapse)` 并隔离 `draft:b2a` (`#191/#192`)，被迫进入 >4h 接力。
  - **G1 接力 S1（`#193..#278`, `8,140s`）与 S2（`#279..#349`, `7,274s`）**：
    - 进化器 `#208`（`4,078.8s`，`gpu_s=1097.4s / gpu_ext=900.0s`，`RC-11b` 生效）用 `chronos3_cov` 探出 `+0.4718` 并产出 `r1c (64c22d0a, blind w=0.5)`；S2 两分支 `#283/#284`（`gpu_ext=630.0s`）验证逐目标掩码 `v_cross_tmask (+0.4167, 100% 探针)` 与 `v_mask_w65 (+0.4599)`，却接连撞上 **`V47-RC-11`**（逐目标掩码关闭 `joint_multivar` 退化为 3× 串行）+ **`V47-RC-1`**（`max_bulk=1`）+ `300s` 快筛超时（`#280`, `#281` 全 3 变体超时空耗 **`900.5s`**）+ **`V47-RC-8`**（`check_candidate` `634s > 315s` `#282` 与 `745s` `#284` 硬拦截），被迫双双放弃掩码 TSFM（br1 退回纯 CPU `r2a 8ee8364b`，br2 退回 `blind w=0.65` `r2b ce38922f`）。
    - **8/10 Mode B 隐藏计分撞 `_ComputeSlotWaitTimeoutError`（`V47-RC-1` + `V47-RC-2`）** & **3/3 Stage-2 GPU 回合撞 `wall_timeout`（`V47-RC-5`）**：`#274 (in_use=1,cap=2,bulk, mt=968.2s/ww=162.7s)`、`#276 (mt=968.0s/ww=None)`、`#335 (436.35s wait, in_use=1,cap=2,bulk, mt=972.0s/ww=420.7s)`、`#338 (mt=1004.8s/ww=397.8s)`、`#340 (2× 槽超时 320.2s & 38.7s, mt=1818.1s/ww=59.0s)`、`#342/#343 (TO, mt=1683.6s/ww=629.8s)`、`#344/#345 (TO, mt=1522.9s/ww=570.3s)`、`#346/#347 (TO, mt=1332.5s/ww=849.1s)`，并饿死在线提交 `#331 (343.7s, 0 TSFM)` 与 `#332 (386.9s, 0 TSFM)`；幸得 `auto_workspace_ratchet`（`#333/#334/#337`）救回全部 3 个超时回合。
    - **分车道接力 `feas_dom` 劫持现场（`#278, #348, #349, #350` — `V47-RC-3`）**：

| 阶段 (`#seq`) | 排名 | 候选 (`label`, `digest`) | 车道 | 对照在任 (`feas`, `Pr`) | 候选均分 | `mean_delta` | `feas_dom` | `Pr / AC / min_grp` | 终局去向 |
| --- | :-: | --- | --- | --- | ---: | ---: | :-: | :---: | --- |
| **S1 (`#278`)** | **1** | `r1a` (`2259990e`, 纯 CPU) | `fast_track` | `0.0000` (`False`, `0.233`) | `0.2008` | `+0.2008` | **`True`** | `0.85 / 0.938 / 0.80` | 误升 Leader |
| **S1 (`#278`)** | 2 | **`r1c` (`64c22d0a`, Mode B)** | `agent` | `0.1397` (`True`, `1.000`) | **`0.3795`** | **`+0.2398`** | `False` | `0.80 / 0.813 / 0.70` | `Automators 0.5672, IUACAAS 0.3375` |
| **S2 (`#348`)** | **1** | `r2_lead` (`g1r1a`, 纯 CPU) | `fast_track` | `0.0000` (`False`, `0.200`) | `0.2385` | `+0.2385` | **`True`** | `0.85 / 0.875 / 0.70` | **唯一晋级 `#349/#350`** |
| **S2 (`#348`)** | 2 | **`r2b` (`ce38922f`, Mode B)** | `agent` | `0.1414` (`True`, `1.000`) | **`0.3360`** | `+0.1947` | `False` | **`1.00 / 1.00 / 1.00`** | **遭淘汰 ❌** |
| **S2 (`#348`)** | 3 | **`r2a` (`8ee8364b`, agent→Mode B)** | `agent` | `0.1414` (`True`, `1.000`) | **`0.3648`** | `+0.2234` | `False` | `0.90 / 0.875 / 0.80` | **遭淘汰 ❌** (`Digilog 0.4850, DeepGreens 0.4354`) |

  - **G1 全量评测（`#350..#457`, `fast_track=False`）**：完成 `r=0` 全部 8 任务（均值 **`0.238125`**）+ 1 次在任 `IUACAAS` 刷新（`#437: -0.3730`，用 CUDA `379.4s`）；`r=1` 全部 8 回合（`#450..#457`）自 `12:53:05Z` 起仍在运行。
- **`acquired_registry.json` & `harnesses.tar.gz` 源码法医**：
  - `artifacts_bytes = 0`（7/7 进化器 `train_standalone_model = 0`）；3 个 HF 权重（`chronos-3-small 296.91MB`、`chronos-2 455.79MB`、`chronos-bolt-small 182.05MB`）全部健康可用。
  - `g1r1c` (`64c22d0a`) 与 `g1r2b` (`ce38922f`) 的 `_relevance()`（`L224–312`）未做单位门控仅判断 `|corr| >= 0.05`，白天光照混杂令 `air_temperature` 留在了 `relevant_actions["co2_setpoint_effective"]` 中，导致 `_tsfm_forecast()` 未将 `co2_setpoint_effective` 加入 `mask["air_temperature"]`（坐实 `v_tsfm_mask` 泄漏源于候选代码而非 `RC-4`）；`g1r1a` (`2259990e`) 的 `_gate_relevance()`（`L325–356`）用原始相关 `|r| >= 0.5` 同时引发 `heating_to_vpd` 假阴性与 `co2_to_temp_neutral` 假阳性；多个模板在 `L113–145` 对 `numpy.ndarray` 调用 `.to_numpy(dtype=float)` 触发持续 `AttributeError`，被 `15–17` 个宽泛 `except Exception:` 静默吞掉。

### 4.2 Run 2：`v46_82d95bb_lake1_mode_a_cpu_c16_pjlab`（`evo:610778cb9a82`，`jiezhousmile`，`#1..#544`）

- **逐代演进轨迹（`03:25:58Z..12:55:45Z`，`183.89M` 总 / `59.37M` 计费 tokens，`48/49` 智能体回合 ok + `72` 快通 + `8/8` 进化器 ok，`0/77` 拒收提交）**：

| 代 / 阶段 | Seq 区间 | 墙钟 (`s`) | 评测方式 | 在任 → 候选 (`digest`) | `model_selection` 分与 CI | 探针 (`Pr/AC/Viol`) | 裁决与关键事件 |
| --- | --- | ---: | --- | --- | --- | :---: | --- |
| **G0** | `#1..#308` | `8,810.3` | 智能体 (`32` 回合, `rep=4`) | Seed `fc74fc10` | **`0.059755`** | `97.9%` | 1 超时 `#287` (`NEON_LIRO`) 被 `#305` (`0.0521`) 干净替换。 |
| **Boot S1** | `#309..#312` | `3,044` | Det (`8` 站) | `b1a` 无效；`b1b (84f008cf)` | `0.104776` (`TOMB -0.0553`) | `100% / 100%` | 未毕业。**`V47-RC-4` 实锤 `#311`**：`sec=3007.4/2100s, thr_c=598.8s, slow=1.2s → ext=1.2s`（抹平 `598.8s` 限速补偿）！ |
| **Boot S2** | `#313..#320` | `2,624` | Det (`8` 站) | `b2a 0.121607`；**`b2b (13fa7f3a)`** | **`0.121861`** (`min TOMB +0.0385`) | `100% / 100%` | **毕业**（`reached_agent_baseline`），平滑有理饱和 `cap=2.0*sigma*sqrt(h)`。 |
| **G1** | `#321..#466` | `5,795.2` | 智能体 (`16` 新 + 复用 G0) | `fc74fc10` → **`g1a (13fa7f3a)`** | `0.059755 →` **`0.103724`** (`Δ=+0.043969`, CI `[+0.01366,+0.07457]`) | **`100% / 100% / 0.005%`** | **采纳 (`#463`)**；`#465` 模板 `0.121861 >` 智能体 `0.103724`（`over=-0.0779`）→ **解锁 G2+ `fast_track=True`**！ |
| **G2** | `#467..#493` | `3,867.2` | **快通** (`24` 评 `66s`) | `g1a` → **`g2a (f62b7c7b)`** / `g2b (49626b7c)` | **`0.121861 → 0.130933`** (`Δ=+0.009072`, CI `[+0.00174,+0.02032]`) | **`100% / 100% / 0%`** | **采纳 `g2a` (`#491`)**，**`8/8` 站全正**；外生 lag1/2 差分 + alpha 网格至 `2400`。 |
| **G3** | `#494..#519` | `3,983.8` | **快通** (`24` 评 `70s`) | `g2a` → **`g3a (f2f9ea03)`** / `g3b (ad1e46d3)` | `0.130933 →` **`0.131132`** (`Δ=+0.000199`)；`g3b` 精英 `0.133027` | **`100% / 100% / 0%`** | **经 `pareto_modularize` 采纳 `g3a` (`#517`)**！`predictor.py 685L→284L (-58.5%)`，抽出 **`modules/causal_state_features/impl.py (427L)`**（验证 `RC-10` 零误杀）。 |
| **G4** | `#520..#539` | `4,168.4` | **快通** (`24` 评 `72s`) | `g3a` → `g4a (6b12e1d2)` / `g4b (500945e6)` | `g4a` 精英 **`0.137177`** (`Δ=+0.006044`, CI `[-0.00153,+0.01504]`, `6/8`+) | **`100% / 100% / 0%`** | 保留（`interval_crosses_zero`，`g4a` 晋升前沿精英）。 |
| **G5** | `#540..#544` | **在跑** | 局部快筛 | 活跃（`g3a` 局部 `0.1488`） | 全 8 站筛 `#544`：**`oof_folds 0.1626 (+0.0138, 7/8)`**, **`stack_exog 0.1604 (+0.0116, 7/8)`** | — | 活跃推进中（快照 `12:57:28Z`）。 |

- **系统性异常与 `harnesses.tar.gz` 源码法医**：
  - **100% 虚假限速饱和（`V47-RC-7`）**：**49/49（100%）** 智能体回合与 `6/8` 进化器的 `baseline_stream_tps` 被永久锁死在 `38.49 tok/s`（正常 `c=16` 回合中位速率仅 `17.9 tok/s`），令每个 35 分钟回合均虚假注入 `900–1,200s` 补偿并拉长至 `2,431–3,270s`；全部 3 次瞬态 180s 空闲/写超时（回合 `#166`/`#407` 与进化器 `#534`）均干净恢复。
  - **候选源码诊断**：`g3a (f2f9ea03)` 零领域硬编码且模块化优秀，但 `predictor.py:253–275` 在 `NEON_CRAM`/`NEON_LIRO` 局部起点 `y0 = NaN` 时回退 `y0 = 0.0` 再经 `_clip("dissolved_oxygen", lo=0.0)` 截断，将负向 `air_temp_to_do` 响应双双压成 `0.0 - 0.0 = 0.0`（导致局部 `36.2–38.3%` vs 外循环有界起点 `100%`，已由内循环 EP47 `#432` 改用拟合中位数即升至 `100%` 实证）；另在 `impl.py:235` 发现潜伏子串 `"温" in tl`（当前被 `L233` 遮蔽）及 `10` 个告警级 `except Exception:`。

### 4.3 Run 3：`v46_82d95bb_mc2_mode_b_gpu_c8_pjlab`（`evo:e6e3f3864dcd`，`zhinsist`，`#1..#578`）

- **逐代演进轨迹（`03:28:05Z..13:01:17Z`，`177.45M` 总 / `58.29M` 计费 tokens，缓存率 `75.67%`，`max queued_seconds = 7.3s`，`ad=0/3`）**：

| 代 / 阶段 | Seq 区间 | 墙钟 (`s`) | 进化器 / 回合概况 | 外循环比较 (`candidate_compared`) 与分群/时距分裂 | 裁决与关键异常 |
| --- | --- | ---: | --- | --- | --- |
| **G0** | `#2..#150` | `5,665.3` | 16/16 完（`35.25M` tok） | `seed fc74fc10` 均分 **`0.238274`**（`b1 0.1847, B1A 0.2075, b2 0.2605, B2A 0.3005`） | 基线建立。 |
| **Boot S1–S2** | `#151..#162` | `4,687.6` | `#154` **`timeout` (`2,835.8s`, `QUOTA 429` 死线)**；`#161` ok (`1,759.7s`) | S1 `b1a 0.224678` / `b1b duplicate`；S2 毕业 **`b2b (92fc0897)` `0.226984`** (`plateau_hard_gates_passed`) | `0` 次 `train_standalone_model`。 |
| **G1** | `#163..#230` | `2,744.4` | 8 新 + 8 复用（`18.14M` tok） | `#226`: `a` `+0.01931` (`[-0.00913,+0.05966]`)；**`b1 +0.04925` vs `b2 -0.01062`**；`h1 -0.0052` vs `h3 +0.0395` | 保留（`interval_crosses_zero`），隔离 `draft:g1a` (`#227`)。 |
| **G2** | `#231..#378` | `8,304.0` | `#239` ok (`2,576.5s`)；16 新 + 8 复用（`48.16M` tok）；**4/16 `sat`** | `#373/#374`: `g2a +0.00485`, `g2b +0.01966` (`[-0.01010,+0.07161]`)；**`b1 +0.06143` vs `b2 -0.02210`** | 保留；仅 `ep:863fb993e4e5` 试用 `chronos3_cov` (`99.1s`) 弃用；`btps` 爬升 `24.61→33.06` (`V47-RC-7`)。 |
| **G3** | `#379..#577` | `12,957.9` | `#387` ok (`2,877.3s`, **`gpu_ext=+360.0s` 验真 `RC-11b`**)；20 完 + **1 `crashed`** (`#486`) 重试 (`#503`)（`61.03M` tok） | `#572/#573`: `g3a +0.00894`, `g3b +0.00387`（CIs 跨零）；**`b1 +0.04574/+0.04218` vs `b2 -0.02785/-0.03445`**；`log_scesp` 15/15 格全负、`h1` 5/5 比较全负 | **G3 保留，进 G4 (`#578`)**；`#486` 撞 **`V47-RC-10`** 损失 40.3m + 白烧 `#485` 隐藏裁判 + 42.6m/3.77M 重试！ |

- **核心框架根因与 `harnesses.tar.gz` 源码法医**：
  - **`V47-RC-9`（0 独立模型工件）**：4/4 进化器（`#154/#161/#239/#387`）均调用了 `list_model_tools=1`，但 **`train_standalone_model = 0`、`inspect_train_prefix_schema = 0`**，`artifacts_bytes = 0`（2 个 HF Chronos 权重 `6,420B` 健康缓存），原因系 V46 `RC-7` 提醒藏于未读的 `evidence/model_artifacts.md` 与未调用的 `inspect_train_prefix_schema`。
  - **`V47-RC-10`（单 JSON 截断致命崩溃）**：`#428→#485→#486`（`ep:e642c98a0562`，`2,417.7s, 59/59 calls, 3.87M tok, 局部 0.2975, 余 5.7m`）在调用 `mcp__ecogym__note` 时发生单次 JSON 字符串未闭合，`RC-3` `stderr_tail` 捕获 `dsh: MALFORMED_RESPONSE: Tool call "mcp__ecogym__note": Unterminated string in JSON at position 421`，`agent.py` 因 `exit_code=1` 无法原地恢复直接 `crashed`，而 `runner.py` 仍对即将被丢弃的崩溃回合执行隐藏 `judge_steady`（`#485`, `0.227483`）。
  - **候选模板谱系缺陷**：全部 7 个进化模板（`b1a..g3b`, `564–606L`, 0 模块）在 `L72/L236/L389` 硬编码 `unit == "log10_count"`，而 B2 任务单位为 `log10_cells_ml`，导致 B2 稀释与总密度特征连续 3 代恒为 `0`（尽管 G2 内循环笔记 `#324/#343` 已发现改为 `'log10' in unit` 可获 `+0.027` 局部增益，G3 进化器仍未吸收）；另含 `all_zero` 误判（`#322`）及 `11` 个宽泛 `except Exception:` 吞掉 `L98/L282` `ndarray.to_numpy` `AttributeError`。

### 4.4 Run 4：`v46_82d95bb_gh1_mode_a_cpu_c16_pjlab`（`evo:be14a2d6bfbe`，`zhinsist`，`#1..#1175`）

- **逐代演进轨迹（`03:27:15Z..12:58:44Z`，`325.69M` 总 / `105.50M` 计费 tokens，缓存率 `76.19%`，`max queued_seconds = 51.7s`，`9/9` 进化器零超时，`110/111` 完结 + 1 G0 超时 `#174/#338` 干净重试 `#339/#345`，**3/3 采纳**）**：

| 代 / 阶段 | Seq 区间 | 墙钟 (`s`) | 接力 / 回合概况 | `model_selection` 分与 CI（全 3 采纳 **`100% Pr / 100% AC / 0% viol`**） | 模板归因与关键机制 |
| --- | --- | ---: | --- | --- | --- |
| **G0** | `#2..#348` | `7,789.4` | 32 完 + 1 TO 重试（`85.20M` tok） | `seed fc74fc10` 均分 **`0.153906`**（tpl `0.0`） | 基线建立。 |
| **Boot S1** | `#349..#353` | `2,533.6` | `#352` ok (`2,422.8s`) | **一步毕业 `3b1293c7` (`416L`)**：`boot_det = 0.180067` (`100%/100%`) | 元数据驱动同相位符号投影岭。 |
| **G1** | `#354..#516` | `3,036.8` | 16 新 + 16 复用（`44.54M` tok，2 `sat`） | **采纳 `g1a 3b1293c7` (`#512`)**：`Δ=+0.04285` (`[+0.02252,+0.05983]`), **8/8 正** | `tpl 0.180067 → ep 0.196757` (`over=+0.016690`，合理保持智能体回合)。 |
| **G2** | `#517..#857` | `10,243.2` | 2 阶段快通接力 (`#531..#548`) + 32 新回合（`97.50M` tok，**11/32 `sat`**） | **采纳 `g2a 0ca11b0e` (`#853`)**：`Δ=+0.04039` (`[+0.01743,+0.06628]`), **7/8 正**（`vpd@6 +0.1110`） | `tpl 0.233250 → ep 0.238074` (`over=+0.004824`)；`#549` 触发 `V47-RC-13a` 虚假 98% 探针告警。 |
| **G3** | `#858..#1173` | `9,789.8` | 2 阶段快通接力 (`#869..#883`) + 30 新回合 + **2 `zvp_compute_skip`** (`#1168 tomato@1`)（`74.88M` tok） | **采纳 `g3a 05d491db` (`#1169`, `deterministic_template_superior_nondegrading`)**：ep `Δ=+0.00545`；**det tpl `Δ=+0.005201` (`[+0.002905,+0.007742]`)**，`tpl 0.238451 / ep 0.239685` | **非动作 `HistGradientBoostingRegressor` 残差栈**（经 20% 时间留出 MSE>0.5% 门控，维持 `100%` 因果探针）；`#884` 触发 `V47-RC-13a/b`；**`#1172` 触发 `V47-RC-12` 锁死 G4 快通！** |
| **G4** | `#1174..#1175` | **在跑** | `#1175` 误入 `relay_stage=1` 全智能体轮 | 活跃快筛中（`SCR inc=0.3445`） | 受 **`V47-RC-12`** 拖累未能进入 `auto_fast_track`。 |

- **独家发现 `V47-RC-12`（`V46-ZHI-1`）实证复现与源码法医**：
  - 因 `g3a (05d491db1086)` 在 `tomato@1` 上未通过 0.5% 时序留出 MSE 门控，其输出与 `g2a` 比特一致（`predictions_digest = 91e12ccd8bca223f`），合法触发 `#1168` 2 条 `zvp_compute_skip`（配对在任 `ep:70141614ec2e [0.21417]` 与 `ep:7dc7a6435ca1 [0.23354]`，真实 `over = 0.223853 - 0.234095 = -0.010242`）。
  - `loop.py:12719-12721` 无条件 `if is_zvp_compute_skip(entry): continue`，致使 `#1172` 输出 `status="partial", matched_arm_tasks=15/16` 并抹除 `tomato@1`，把 `arm=a` `over_mean` 由真实 **`+0.001235`** 拉偏至 **`+0.002874`**（`> 0.0025`），现场实测对账本还原该站后 `_auto_fast_track_status` 立即由 `(False, '')` 翻转为 **`(True, '... 内循环已饱和')`**。
  - 另观察到 `14/111` 虚假 `throttle_cap_saturated`（`btps 24.82 → 36.08`，`V47-RC-7`）、4 次瞬态上游/SSL 超时全自愈，以及 `template/predictor.py` 膨胀至 `614L`（`10` 个宽 `except Exception:`、`0` 模块）。

---

## 5. V47 全量 13 项根因闭环矩阵（`V47-RC-1 .. V47-RC-13`）与 5 条文件隔离工作流（`WS-A..WS-E`）

> 全部 13 项（5 P0 / 7 P1 / 1 P2）均在 `main @ e058f2a` 源码逐行坐实并经 git 历史精确溯源，由 5 条严格文件隔离的并行工作流（`WS-A..WS-E`）在独立 `share` 工作树完成架构闭环，严格守恒 `INV-1/2/3/8/10`、`600/900/1200` 补偿不变式、`brief() <= 10,000` 字符上限、Mode B IPC 硬上限（`12/origin & 4000 total`）及零领域/外部库硬编码纯度（`validate_core_purity == []`）。

### 5.1 完整 13 项根因矩阵（`V47-RC-1 .. V47-RC-13`）

| 编号 | 级别 | 归类与 Git 溯源 | 源码定位（`main @ e058f2a`） | 实跑命中证据（Run / `#seq`） | V47 工作流 / 提交 | 第一性原理架构修复与守恒不变量 |
| :---: | :-: | --- | --- | --- | --- | --- |
| **`V47-RC-1`** | **P0** | V46 `RC-5` 回归 (`3c9ccb1`) | `episodes/models/broker.py:345-352` | `gh1_b #274,#276,#331,#332,#335,#338,#340[2×],#342,#344,#346`, `SCR #281 (900.5s)` | **WS-A** (`01e2414`) | `_FairSlotQueue` 由无条件 `max_bulk=cap-1` 改为**需求驱动预留**（`_bulk_headroom_demanded_locked`）：仅当存在排队/在途 `fast`/`normal` 或处于 `fast_headroom_hold_seconds (5.0s)` 滞回窗内保留快通槽；无高优流量时允许 `bulk` 经 `bulk_headroom_grace_seconds (0.35s)` 借用满槽 `capacity` 并在分块边界立刻让位，完整守恒 `RC-5` 抢占与防饥饿老化。 |
| **`V47-RC-2`** | **P0** | V46 `RC-5` / Seam B 未闭环 (`c3030a8`, 原 `cf9df0c`) | `episodes/models/broker.py:14215-14226`; `episodes/judge.py:2131-2145` | `gh1_b #274 (mt=968s,ww=163s)`, `#276 (mt=968s,ww=None)`, `#340 (mt=1818s,ww=59s)` | **WS-A** (`01e2414`) | 在 `_fair_gpu_slot`/`_worker_call_with_arrays`/`_warmup_key_lock`/聚合跟随等待全线 `finally:` 必记等待时长并阻断超时误计 `gpu_compute_seconds`；经 `_thread_gpu_timing_payload()` 向所有 `handle_judge_call` 与 `/v1/rpc` 出口（含 `except WarmupCircuitBreakerOpen`/`except Exception`）附加分离计时；`judge.py` 新增 `_extract_rpc_warmup_wait_seconds()`（含 `wall_deadline` 取消回捞），杜绝等待计入 `model_tool_seconds`。 |
| **`V47-RC-3`** | **P0** | 历史 V38/V41 遗留 (`9e47049`, `60b34eb`) | `evolution/loop.py:2788-2905, 17284-17395`; `evolution/relay.py:3618-3629, 3718-3855` | `gh1_b #278,#348,#349,#350`：纯 CPU `r1a (0.220)` 淘汰 `r1c (0.380)`、`r2a (0.365, Pr 90%)`、`r2b (0.336, Pr 100%)` | **WS-D** (`2a4e532`) | 在 `has_mixed_lanes=True` 下中和跨车道 `feasibility_dominates_incumbent` 词典序不对称（`eff_feas_dom=False`，保留单车道与遥测）；将跨车道 VOI 基准齐平升至全额 `1.0 * incumbent_voi_offset` 并经 `_split_lane_incumbent_voi_offset()` 同步接入 `loop._merge_split_lane_rankings` 与 `relay.select_finalists`（仅作用于朴素模板在任，避免非朴素双计），完整守恒 V41 纯文档反加成与 `protected_fast_track_finalists`。 |
| **`V47-RC-4`** | **P0** | 历史 V27 遗留 (`feeb5f1`) | `evolution/discovery.py:1484-1522` | `lake1_a #311 (thr=598.8s, sw=1.2s → ext=1.2s)`; `gh1_b #173 (152.8+475.0 != 475.0)` | **WS-B** (`6072ab8`) | `include_discovery()` 全量合并 Discovery + Builder 限速/流式/队忙/宕机/解耦 GPU 计时字段，将 `throttle_compensated_seconds` 纳入 `had_split`，并严格执行与 `Gateway.compensated_seconds()` 同构的 `600/900/1200` 解耦补偿包络（支持显式 `max_extended_seconds` 覆写），绝不抹除限速或 GPU 补偿。 |
| **`V47-RC-5`** | **P0** | V46 `RC-11b` 回合侧缺口 (`d0472ef`) | `episodes/runner.py:2045-2105`; `episodes/tools.py` | `gh1_b #343 (mt=1684s,ww=630s)`, `#345 (1523s/570s)`, `#347 (1332s/849s)` — 3/3 超时 | **WS-C** (`c2c5635`) | 对齐 `RC-11b` 为 Mode B 回合新增有界解耦 `gpu_tool_extension_cb`（上限 `min(0.40 * base_budget, 900.0s)`，优先抵扣 `warmup_wait_seconds` 再计 CUDA/MPS 活跃 GPU 耗时；Mode A / 纯 CPU / 闭环棘轮零延寿），绝不污染网关 `600/900/1200` 补偿或 `provider_starved`，并在 `episode_finished` 落盘 `gpu_tool_extended_seconds` 等 4 项遥测。 |
| **`V47-RC-6`** | **P1** | 历史 V21 遗留 (`8b74d28`) | `evolution/loop.py:2377-2460, 10775-10865` | `gh1_b #181,#190`：唯一可毕业 `b3a (0.1826, min_t=-0.020)` 被塌陷 `b2a (-0.069)`/`b3b (-0.063)` 逐出 | **WS-D** (`2a4e532`) | `_select_bootstrap_frontier` 新增 `graduation_eligible_fn`，当 `ranked[0]` 未过毕业门控时紧随 `overall` 保留 `frontier_role="graduation_eligible"` 专席；`_run_bootstrap` 合并 `hard_frontier + evaluated_records` 构成去重 `hard_grad_pool` 供 `_pick_graduatable` 与 `ss_cand` 扫描，杜绝逐出唯一可毕业候选。 |
| **`V47-RC-7`** | **P1** | V30–V46 `RC-2` 跨并发混合 (`9940901..fe24644`) | `episodes/gateway.py:1092-1215, 4766-4805` | `lake1_a` **49/49 (100%)** 锁 `38.49` 饱和；`gh1_a` `24.8→36.1` (`14/111` 饱和)；`mc2_b` `24.6→33.1` | **WS-B** (`6072ab8`) | `_THROUGHPUT_TRACKERS` 按活跃并发档位 `(pool_key, canonical_model, tier)` 分桶（`low <=2 / med 3..6 / high >=7`），新增 `_UpstreamLimiter.mean_inflight_during()` 在流式窗精确采样并按累计 `active_stream_seconds` 选定会话主档位；高水位基线升级为稳态中位数 + 尾部 `1.20*P25` 确认，彻底隔离 `c=1..2` 进化器与 `c=8..16` 回合波次同时守恒真实全局降速补偿。 |
| **`V47-RC-8`** | **P1** | 历史 V26/V30 遗留 (`e9d604d`, `fc16b79`) | `evolution/evolver.py:10011-10150` | `gh1_b NOTE #282 (634s>315s)` & `EVO #284 (745s)` 硬阻断 `+0.460` 掩码 `chronos3_cov` | **WS-E** (`85b5ba7`) | 新增 `_mode_b_judge_active_budget(limits)` 对齐 `judge.py:1788-1805`；`_project_hidden_runtime`、`_validate_template_runtime_and_quadratic_blockers` 与 `_judge_template_stage` 均先扣除 `warmup_wait_seconds`，纯 Python 投影对照 `limits.total_seconds`，Mode B 活跃总耗时对照 `total_seconds + max_tool_extension + stage_warmup_reserve`，完整守恒 Mode B IPC 硬上限（`12/origin & 4000 total`）。 |
| **`V47-RC-9`** | **P1** | V46 `RC-7` 不完整 (`d0472ef`) | `evolution/evolver.py:1218, 2834, 5437-5470, 5629-5651, 29850-29925, 36910-36950` | `mc2_b` 0/4、`gh1_b` 0/7 进化器调用 `train_standalone_model`，`artifacts_bytes=0` | **WS-E** (`85b5ba7`) | 抽离共享领域/库无关助手，使 `_detect_short_panel_sequence_steering` 在 `0` 工件时即输出主动短面板结构引导（`structural_active=True`, `recommended_trainer_interfaces=["tabular"]`，保留 `>=2` 证伪序列家族为硬阻断），并将 `short_panel_recommended` / `short_panel_advisory` / `zero_artifact_advisory` 直接透传至 `list_model_tools()` 与 `brief()`（严守 `brief() <= 10,000` 字符）。 |
| **`V47-RC-10`** | **P1** | 历史 V14–V18 遗留 (`e52e00d`, `66dec4a`), 由 `RC-3` 暴露 | `episodes/agent.py:1036-1055, 1131-1174`; `episodes/runner.py:2495-2535` | `mc2_b #428/#485/#486` (`2417.7s, 59 calls, 0.2975` 局部) 因单次 `note` JSON 截断崩溃且白烧隐藏裁判 `#485` | **WS-C** (`c2c5635`) | `agent.py` 新增严格有界（`<=2` 次、剩余 `>=60s`、`0<rc<128`、`answered>0`、按次 `stderr_offset` 匹配当次 `MALFORMED_RESPONSE`）原地续跑恢复，绝不吞真崩溃/信号；`runner.py` 接入 `outcome._INFRA_INVALID_STATUSES` 单一真源，对 `crashed`/`infra_failed`/`error`/`interrupted` 一律跳过 `judge_steady` 与 `episode_scored`（保留 `stderr_tail` 与全部有效超时棘轮）。 |
| **`V47-RC-11`** | **P1** | 新源码发现 (`audit-v46-jie` `RC-L6`) | `episodes/models/worker_main.py:3912-3921` | `gh1_b #280,#281 (900.5s 3 变体全超时), #282` — 逐目标掩码禁用 `joint_multivar` 变 3× 串行 | **WS-A** (`01e2414`) | 新增 `_group_targets_by_mask()` 与规范单变量批打包：Chronos-2/3 与 TiRex-2 按规范因果通道掩码对目标分桶，同掩码多目标子集（`G>=2`）走 `joint_multivar`/`grouped_multivar` 批推理（含严格多变量输出轴校验与无 FP32 重载回退），其余异掩码单目标跨目标打包进最少 `predict_quantiles` 批调用（Chronos-Bolt 全目标单批），最高削减 3× 推理次数并守恒 `0.0` 掩码泄漏与 `INV-1`。 |
| **`V47-RC-12`** | **P1** | 独家新发现 (`audit-v46-zhi` `V46-ZHI-1`) | `evolution/loop.py:12719-12721` (`_episode_attribution`) | `gh1_a #1168/#1172/#1175`：跳过 `tomato@1` ZVP 致 `partial 15/16`、拉偏 `over_mean +0.0012→+0.0029` 误锁 G4 快通 | **WS-D** (`2a4e532`) | 对纯 ZVP 跳过计算（0 真实候选回合）的 `(arm, task)` 改由真实 `paired_incumbent_episode`（回退 `source_incumbent_episode_id`，去重并拒收无真实账本回合的快通 ZVP，保持 `starts=[]`，记 `zvp_attributed=True`）归因，完整保留 V35 真实回合优先规则。回放 `gh1_a` 账本立即恢复 `16/16 complete` 并解锁 `auto_fast_track=True`。 |
| **`V47-RC-13`** | **P2** | 新发现 (`audit-v46-zhi` `V46-ZHI-5`) | `evolution/evolver.py:17364-17369, 18130-18144` | `gh1_a #549/#884` (`97.5%` 误报 `98.0%` 外循环目标；`#884` 新增 HGBDT 误报 `"纯标量常数微调"`) | **WS-E** (`85b5ba7`) | (a) `_effective_outer_episode_probe_target()` 接入 `CALIBRATED_PROBE_RATCHET_CAP (0.90)` 与外循环 `GatePolicy` 1:1 对齐；(b) `_is_relay_stage_refinement()` 令接力 stage `>=2` 将 `is_scalar_only_template_diff` 对照真实在任 `incumbent` 而非 stage-1 `base`（保留非接力垫脚石检查）。 |

### 5.2 V47 五条文件隔离工作流与集成验收汇总

| 阶段 / 工作流 | 提交 SHA | 闭合根因 | 独占源码与回归测试文件 | 单测验证结果 |
| --- | :---: | --- | --- | --- |
| **WS-A · GPU 代理公平、异常计时与多目标掩码批推理** | `01e2414` | `V47-RC-1`, `V47-RC-2`, `V47-RC-11` | `episodes/models/{broker,worker_main}.py`, `episodes/judge.py`, `tests/test_v47_wsa_broker_gpu_fairness_timing.py` | **15** 新增通过（含 FP16 多变量回退与 guard 状态恢复；`ruff` & purity `[]`） |
| **WS-B · 网关并发分桶 TPS 与 Discovery 合并** | `6072ab8` | `V47-RC-4`, `V47-RC-7` | `episodes/gateway.py`, `evolution/discovery.py`, `tests/test_v47_wsb_gateway_tps_discovery_merge.py` | **12** 新增通过（V46+核心回归 **322+ passed**；`ruff` & purity `[]`） |
| **WS-C · 回合 GPU 死线延寿与畸形 JSON 恢复** | `c2c5635` | `V47-RC-5`, `V47-RC-10` | `episodes/{agent,runner,tools}.py`, `tests/test_v47_wsc_episode_gpu_budget_malformed_recovery.py`, `tests/test_v26_episodes_runtime.py` | **11** 新增通过（含 `_follow_up` 显式 `deadline` 守恒；`ruff` & purity `[]`） |
| **WS-D · 冷启动毕业席位、分车道接力齐平与 ZVP 归因** | `2a4e532` | `V47-RC-3`, `V47-RC-6`, `V47-RC-12` | `evolution/{loop,relay}.py`, `tests/test_v47_wsd_bootstrap_frontier_relay_parity.py` | **11** 新增通过（含 `gh1_b`/`gh1_a` 账本回放与 `fast:`/`zvp:` 前缀守卫；`ruff` & purity `[]`） |
| **WS-E · Mode B 隐藏投影、零工件引导与告警对齐** | `85b5ba7` | `V47-RC-8`, `V47-RC-9`, `V47-RC-13` | `evolution/evolver.py`, `tests/test_v47_wse_evolver_modeb_projection_steering.py` | **15** 新增通过（38 文件 **528 passed, 1 skipped**；`ruff` & purity `[]`） |
| **Wave-2 集成接缝（Seam A–D）& 独立对抗验真闭环** | `38b6346` / `a5f14da` | Seam `WS-A↔C`, `B↔E`, `A↔E`, `C↔D` + `verifier-v47` P1/P2（0 P0/P1/P2 PASS）+ `test_v44` 顺序隔离 | `tests/test_v47_integration_seams.py` + `runner.py`/`loop.py`/`worker_main.py` + 4 份文档 | **9** 新增接缝单测（V47 累计 **73** 项新单测，全仓 **`3,363` 项**单测全绿；`ruff` & purity `[]`） |
| **V47 确定性发行封签与 Colab 同步** | `5ddc5da` + 同步提交 | `DEFAULT_RELEASE="v47"` + 6 份 V47 Colab 模板/源码包同步 | `scripts/build_colab_release.py`, `colab/*.ipynb`, 6 份 Colab 契约单测, `README.md`, `CHANGELOG.md`, `docs/technical-appendix.md`, 本报告 | `build_colab_release.py --check` (`status=ok`, `dist_checked=true`), `EXPECTED_SRC_SHA = e68957fa5023` (`e68957fa5023e3f24d820d154025aa02082656e587167b511da63febe276d927`) |

- **P2 观测与文档清理注记（不计入框架核心 P0/P1）**：① `V46-ZHI-6` / `RC-L10`：多路进化模板持续携带 `10–17` 个告警级 `except Exception:` 掩盖 `ndarray.to_numpy()` 实错且零模块抽取，后续迭代可评估将 `check_candidate` 中捕获的确定性运行时 `AttributeError`/`TypeError` 升格为可修复硬门控；② `docs/technical-appendix.md` 原第 932 行滞留 `~01:46Z` 留出进行中措辞，已随本轮文档更新同步修正为 `02:42Z` V45 终裁与 V46 实况。

---

## 6. `README.md` 晋升口径与下一步追踪清单

| 运行 | 严格口径裁决（截至 `12:56–13:04 UTC`） | 主 `README.md` 处理方式 | 后续操作 |
| --- | :---: | --- | --- |
| **`v46_82d95bb_gh1_mode_b_gpu_c8_pjlab`** (`evo:43c94c532009`) | **RUNNING / UNVERIFIED**（`ad=0`, `verifications=0`, `exposures=0`） | **严禁写入留出表**（仅于本报告与 `D0-V47` 归档）。 | 待 V47（闭合 `V47-RC-1/2/3/5/6/8/11`）上线后重开复验，释放 `chronos3_cov` 逐目标掩码 `0.40+` 满探针潜力。 |
| **`v46_82d95bb_lake1_mode_a_cpu_c16_pjlab`** (`evo:610778cb9a82`) | **RUNNING / UNVERIFIED**（`ad=3` 训 `0.1311`, `verifications=0`, `exposures=0`） | **严禁写入留出表**（仅于本报告与 `D0-V47` 归档）。 | 跟踪其完成 10 代与 `R=4` 独立留出；仅在 `complete=True & adopted=True` 后方晋升主文档。 |
| **`v46_82d95bb_mc2_mode_b_gpu_c8_pjlab`** (`evo:e6e3f3864dcd`) | **RUNNING / UNVERIFIED**（`ad=0`, `arts=0B`, `verifications=0`, `exposures=0`） | **严禁写入留出表**（仅于本报告与 `D0-V47` 归档）。 | 待 V47（闭合 `V47-RC-9/10/7`）上线后验证内置表格独立训练与畸形 JSON 原地恢复。 |
| **`v46_82d95bb_gh1_mode_a_cpu_c16_pjlab`** (`evo:be14a2d6bfbe`) | **RUNNING / UNVERIFIED**（`ad=3` 训 `0.2385`, `verifications=0`, `exposures=0`） | **严禁写入留出表**（仅于本报告与 `D0-V47` 归档）。 | 跟踪其完成 10 代与 `R=4` 独立留出；V47 `V47-RC-12` 已修复其 G4 `auto_fast_track` 阻塞。 |
