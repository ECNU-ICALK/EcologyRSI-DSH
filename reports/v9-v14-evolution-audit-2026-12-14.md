# EcologyRSI-DSH 最近 6 轮进化（V9–V14）逐日数据分析、瓶颈复盘与代码清理报告（2026-12-14）

## 1. 审计范围与数据来源

本次整体 Review 基于两个 Google Drive 持久化账户（`zhinsist@gmail.com` 与 `jiezhousmile@gmail.com`）中最近 **6 个版本（V9–V14）共 10 个 SQLite 账本与全部已采纳 Harness 归档**，按日期（2026-12-10 → 2026-12-14）与代次逐回合核验：

| 版本 / 目录 | 日期（UTC） | 运行 ID 与领域 | 配置摘要 | 完成代数 / 采纳 | 回合数（快通） | 关键成绩曲线（隐藏期均分） |
| --- | --- | --- | --- | --- | ---: | --- |
| **V9** (`v9_auditfixes`, 18.3 MB) | `12-10 ~ 12-11` | `evo:b01313f21b48`（温室 Mode A）<br>`evo:34c1dafba48d`（微宇宙 Mode A） | `conc=16, 45m/90m, high`<br>`conc=16, 45m/60m, high` | 10 代 / 3 采纳<br>9 代 / 3 采纳 | 264 (168)<br>272 (0) | 温室：`0.1569 → 0.1893` (G2) → `0.1985` (G3, ft) → **`0.2023`** (G6, ft; G9 `0.2037`)<br>微宇宙：`0.3878 → 0.4285` (G5) → `0.4446` (G6) → **`0.4923`** (G7; G8 `0.4947`, Mode A 峰值！) |
| **V10** (`v10_latest`, 15.4 MB) | `12-11 ~ 12-12` | `evo:f4a858223bb0`（温室 Mode A）<br>`evo:c0ec820a2c6f`（微宇宙 Mode A） | `conc=16, 45m/90m, high`<br>`conc=16, 45m/60m, high` | 3 代 / 1 采纳<br>5 代 / 2 采纳 | 168 (0)<br>176 (0) | 温室：`0.1412 → 0.1828` (G1, 8/8)<br>微宇宙：`0.3799 → 0.4155` (G1) → **`0.4644`** (G4, 7/8；G5 候选 `0.4665`) |
| **V11** (`v11_latest`, 29.4 MB) | `12-12 ~ 12-14` | `evo:d6a3345ab283`（温室 Mode A，完结）<br>`evo:2cb9df2f34b5`（微宇宙 Mode A，完结） | `conc=16, 45m/90m, high`<br>`conc=16, 45m/60m, high` | **10 代** / 3 采纳<br>**10 代** / 1 采纳 | 536 (48)<br>256 (0) | 温室：`0.1469 → 0.1672` (G1) → `0.1882` (G3) → **`0.1949`** (G7, 7/8；G10 `0.1961`)<br>微宇宙：`0.3317 → 0.4479` (G3, `inc=0.4565`；G7 `0.4652`, G10 `0.4622`) |
| **V12** (`v12_model_tools`, 8.2 MB) | `12-13 ~ 12-14` | `evo:8ce8a128f481`（温室 Mode B）<br>`evo:ba3ea6f5ab0c`（微宇宙 Mode B） | `conc=6, 75m/120m, high, mt+tr` | 1 代 / 0 采纳<br>1 代 / 1 采纳 | 84 (0)<br>88 (0) | 温室：`0.1683 → 0.1844` (G1 `g1r2a` 被错排丢弃，已在 V14 P0-1 修复)<br>微宇宙：`0.3784 → 0.4578` (G1 采纳 8/8，a 达 `0.4601`) |
| **V13** (`v13_final_l4`, 1.7 MB) | `12-14 AM` | `evo:109a3966c1c9`（温室 Mode B）<br>`evo:fc7062996cca`（微宇宙 Mode B） | `conc=6, 75m/120m, high, mt+tr` | 0 代 / 0 采纳<br>0 代 / 0 采纳 | 16 (0)<br>16 (0) | 温室 Gen 0 `0.1599`（G1 评审超时）<br>微宇宙 Gen 0 `0.3908`（暴露 TSFM 自杀熔断 `5d47f624` 与无开源 TabPFN） |
| **V14 Mode B** (`v14_greenhouse_l4_c16` & `v14_microcosm_l4_c16`) | `12-14 PM` | `evo:96b307eb56ea`（温室 L4 Mode B）<br>`evo:0139a044b0f2`（微宇宙 L4 Mode B） | `conc=16, 45m/90m, low, mt+tr`<br>`conc=16, 35m/60m, low, mt+tr` | 1 代（进 G2） / **1 采纳**<br>2 代（进 G3） / **2 采纳** | 72 (0)<br>48 (16) | 温室：`0.1372` → **`0.2464`**（G1 `chronos3_cov`, **+0.1092, 8/8 全胜**, 远超历史 Mode A 峰值 `0.2067`！；G2 评审单流卡死 **1,200s** 导致 0 候选超时重试）<br>微宇宙：`0.3321` → `0.4288` (G1, 8/8) → **`0.4573`**（G2 **`tabpfn_v2`**, **+0.0286, 8/8 全胜**, 峰值 `0.5806`！；G2 首次评审遭遇复用套接字 `write timed out` 丢时 `2,303s`） |
| **V14 Mode A** (`v14_harness_cpu`, 1.1 MB) | `12-14 PM` | `evo:94d45c01d94b`（温室 CPU Mode A）<br>`evo:e224560e1a56`（微宇宙 CPU Mode A） | `conc=8, 40m/80m, low, hybrid`<br>`conc=8, 30m/50m, low, hybrid` | 0 代（G1 Stage 1 已发 3 候选）<br>0 代（进 G1） | 16 (0)<br>16 (0) | 温室 Gen 0 `0.1419`；G1 混合检索 **8/8 HTTP 200（90 篇真实文献）** 并提出 `a/b/c` 三候选<br>微宇宙 Gen 0 `0.2668`（7/16 超时，3 个 0 分拉低基线；其中 2 份 `auto_workspace_check` 因 `pre_fold_regression` 被前滚门控正确拦截） |

---

## 2. 逐日核心指标演进（2026-12-10 → 2026-12-14）

对全部 2,052 个已完成回合做上游延迟、超时率、模板保留率与模型工具遥测横向对比：

| 批次（日期） | 推理档位与时限 | 有效调用中位净耗时 (`net_sec/call`) | 中位调用轮数 (`med_calls`) | 中位输出 Token/call | 回合超时率 (`timeout%`) | 0 分超时数 (`to_zero`) | 关键现象 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **V9** (12-10~11) | `high`, 45m | `49.1s` | `53` | `1,061` | **`1.4%`** (6/426) | `0` | 极高稳定性（仅 1 次 `infra_failed`）；微宇宙 3 采纳冲至 **`0.4947`**，温室快通稳至 `0.2037` |
| **V10** (12-11~12) | `high`, 45m | `37.6s` | `54` | `1,011` | `6%` (26/433) | `0` | 稳定；偶发上游 56 次 `infra_failed` |
| **V11** (12-12~14) | `high`, 45m | `42.1s` | `54` | `958` | `9%` (72/808) | `0` | 温室 G4–G6 饱和却连耗 4 代未切快通 |
| **V12** (12-13~14) | `high`, 75m | `48.8s` | `76` | `1,070` | `5%` (8/177) | `0` | 75m 预算充足但 1 代需 ~15 小时 |
| **V13** (12-14 AM) | `high`, 75m | `67.3s` | `60` | `994` | `3%` (1/32) | `1` | 上游单轮耗时较 12-11 慢 ~1.8× |
| **V14 温室 L4** (12-14 PM) | `low`, 45m | `63.3s` (`85.5s`含卡顿) | `37` | `670` | **`39%`** (33/84) | `0` | `chronos3_cov` 缓存命中率 **99.96%** (27,299 hits / 12 misses)，G1 登顶 **`0.2464`**；多机共抢同一通道触发 `429`/180s 流空闲 |
| **V14 微宇宙 L4** (12-14 PM) | `low`, 35m | **`88.2s`** (`101.7s`含卡顿) | **`23`** | `987` | **`56%`** (29/52) | **`8`** | `tabpfn_v2` 8/8 全胜至 **`0.4573`**，但单行循环推理导致 G2 快通单任务耗时 **`1,873s`（31 分钟）**！ |
| **V14 CPU Mode A** (12-14 PM) | `low`, 30m/40m | **`88.6s`** | **`22`** | `951` | **`45%`** (18/40) | **`12`** | 零排队（`med_q=0s`），纯粹因 30m/89s 仅够 ~20 轮导致 `seed` 来不及评估即超时 |

---

## 3. 实跑暴露的 7 项新瓶颈与闭环修复

### 3.1 【P0】`tabpfn_v2` 快通单任务耗时 1,873 秒（31 分钟）— KV-Cache + 双向零磁盘内联 IPC + 批量推理 AST 护栏
- **现象**：V14 微宇宙 Gen 2 采纳的 `3a58b63f50` 在 8/8 任务上平均净增 `+0.0286`（`0.4286 → 0.4573`），但单任务快通耗时从 `65s` 暴涨至 **`1,825–1,873s`（30×）**，连 `screen_templates(scope="fast")` 2 任务也要 `354.8s`（导致评审超时、`b` 留空）。若不修复，Gen 3 每个智能体回合仅跑 1 次 `evaluate_local` 就会超时。
- **三重根因**：
  1. `worker_main.py` 对 `tabicl_v2` 启用了 `kv_cache=True`，但对 `tabpfn_v2`/`tabpfn_25` **遗漏了 `fit_mode="fit_with_cache"`**，每次 `predict()` 都重算 1,000 行训练上下文的完整注意力；
  2. `client_shim.py` 的 `_call_judge_rpc` 仅在响应侧内联小数组，**请求侧每调用 1 次 `predict_tabular` 仍向磁盘写/读/删 `req_*.npz`**；
  3. `3a58b63f50/template/predictor.py` 在 `forecast()` 的 `for t in self.targets: for h in self.horizons:` 双重循环内逐行传 `(1, F)` 调用 `predict_tabular`（每起点 12 次单行 GPU 前向，单任务 ~1,200 次）。
- **已落地修复**：
  - `src/ecogym/episodes/models/worker_main.py`：统一 `tabpfn_v2`/`tabpfn_25` 拟合路径，训练行 `<= 3000` 且未显式覆盖 `fit_mode` 时默认启用 `fit_mode="fit_with_cache"`（优雅回退链：`fit_with_cache → 默认 fit_mode → CPU`，并严格仅在全部目标列均启用 KV-cache 时上报 `kv_cache=True`）；
  - `src/ecogym/episodes/models/client_shim.py` & `broker.py`：新增请求侧小数组内联传输 `arrays_inline`（`< 1 KB`、JSON `<= 1,600 B` 且整包 `wire_payload <= 1,900 B`，NaN 安全映射为 `null`，严格维持控制管道 `< 2 KB` 契约，零 `.npz` 磁盘 I/O；`±inf` 或大载荷自动回退 `.npz`；`broker.py` 将 `arrays_inline`/`ipc_file` 解码纳入 `try` 错误信封并拒绝复数/非法 `dtype`）；
  - `src/ecogym/episodes/tools.py`、`evolution/evolver.py`、`episodes/workspace.py`：新增静态 AST 护栏 `find_unbatched_tabular_predict_in_files`（支持嵌套推导式与任意多跳包装链，按 `wrapper_attrs` 与单行表达式精确区分无关 sklearn `.predict()` / `scaler.reshape(1, -1)` 避免假阳性，在真实 V14 9 份归档 harness 上 1/1 精准命中 `3a58b63f50`、0 误报），并在 Mode B 简报与 `TASK.md` 强制要求同句柄 `(n_targets, F)` 批量拼接 + `predict_tabular_batch`。

### 3.2 【P0】`_ToolLoopBreaker` 误杀正常多行 Python 实验脚本与分页 `read`（`ep:405668b72d09` 在 353s/2700s 惨遭熔断）
- **现象**：V14 温室 Gen 1 Stage 1 正常回合 `ep:405668b72d09` 仅运行 `352.9s / 2700s`、刚完成 `0.134` 本地验证正准备调 `evaluate_local`，却被 `tool_loop_aborted: true` 强行中止；进一步审计还发现非 shell 工具（如连续分页 `read(offset=1, 101, ..., 901)`）也会因数字抹除在第 10 页触发假阳性熔断。
- **根因**：`gateway.py` `_ToolLoopBreaker._normalize_call` 将所有命令/参数截断至前 160 字符并抹除全部数字；智能体连续执行 10 个不同的 `python3 - <<'PY'\nimport numpy as np, pandas as pd\n...` 探索脚本或分页读取同一大文件时，骨架完全碰撞触发 Rule 1。
- **已落地修复**：`src/ecogym/episodes/gateway.py` 仅对短单行 shell 命令做数字抹除骨架归一化，对非 shell 工具（`read`/`grep`/`glob` 等）及非 no-op 多行/长 shell 命令（`> 160` 字符）均改用完整规范化内容的 SHA-256 指纹（彻底消除多行实验脚本与分页 `read` 误杀，同时继续精准拦截 10× 重复同一脚本/同参数 `read` 及 6× `echo m1..m6` 空转循环）。

### 3.3 【P0】V14 实时暴露：SSE 保活心跳掩盖上游僵死流（单流卡死 **1,200 秒**）与半开复用连接写超时（丢时 **2,303 秒**）
- **现象**：
  1. V14 温室 Gen 2（`evo:96b307eb56ea`, `seq=523`, 16:50 UTC）单次流式 LLM 调用竟整整卡死 **1,200 秒（20 分钟）** 才触发 `_StreamAbortedError: single streaming LLM call exceeded 1200s`（`lost_seconds=1205.1s`），导致整个 Gen 2 评审耗尽 62 分钟以 **0 候选超时重试**；
  2. V14 微宇宙 Gen 2 首次评审（`evo:0139a044b0f2`, `seq=312`）遭遇 `TimeoutError: The write operation timed out`，累计丢时 **`2,303.1s`** 以 `infra_failed` 产 0 候选，被迫重跑 75 分钟。
- **根因**：
  1. `gateway.py` 对上游 SSE 响应的每个原始字节块（含代理发出的 `: keepalive\n\n` 注释与空 `delta: {}` 心跳帧）无条件刷新 `last_chunk_at` 并累加 `stream_bytes`，导致 `STREAM_TIMEOUT`（180s）永不触发，且 `MIN_STREAM_BYTES_PER_SEC` 仅按全流累计均速计算，早期突发几 KB 即可掩护后续 15 分钟卡死直达 `1200s`；
  2. 复用连接池中的 keep-alive SSL 套接字半开失效时，`connection.request()` 沿用 `upstream_timeout`（180s）写阻塞且 `TimeoutError` 不在 `_STALE_CONN_ERRORS` 重试列表中，白耗 180s 并直接判失败。
- **已落地修复**（`src/ecogym/episodes/gateway.py`）：
  - 新增 `_SseProgressTracker` 区分实质性 SSE 载荷与纯注释/空 delta/ping 心跳，仅实质性 token/事件推进 `last_chunk_at` 与有效吞吐计数，并新增 60s 滚动窗口低速龟流检测（`call_timeout` 后近期 60s 有效吞吐 `< 16 B/s` 立即熔断）；
  - 对复用 keep-alive 套接字的 `connection.request()` 写阶段启用 `min(connect_timeout, upstream_timeout)`（30s）快失败超时，并在尚未完成写入时捕获 `TimeoutError` 透明切换新连接重试一次（绝不重试已发出后的 `getresponse()` 读超时）。

### 3.4 【P0】强模板自动快通饱和下限 `0.25` 过高，导致温室 V11 空耗 4 代 / 336 回合 / ~24 小时
- **现象**：V11 温室完结运行 `evo:d6a3345ab283` 在 G3 采纳后，G4–G6 连续 3 代在任固定模板均分为 `0.1872`、保留率 `69%–81%`（均 `>= 65%`）、智能体相对固定模板净增仅 **`+0.0001 ~ +0.0003`**（已完全饱和），却因 `AUTO_FAST_TRACK_SATURATED_TEMPLATE_MIN = 0.25` 高于温室 Mode A 全周期上限（`0.18–0.21`）而从未触发，导致 G4–G6 三个 `+0.0074 ~ +0.0082` 的纯模板净增候选全部被智能体噪声淹没、白耗 24 小时。
- **已落地修复**：`src/ecogym/evolution/loop.py` 将 `AUTO_FAST_TRACK_SATURATED_TEMPLATE_MIN` 由 `0.25` 校准为 **`0.15`**（仍严格拦截 `0.08–0.12` 弱模板，同时完整覆盖温室与微宇宙双域强模板饱和区）。

### 3.5 【P1】Colab V14 Notebook 回合/评审时限与上游 12-14 实测延迟重新对齐
- **现象**：12-14 `token-plan/Sage-S2.1-Flash` 单轮净耗时升至 `63–89s/call`，原 Notebook 中微宇宙 `30m/50m`（Mode A）与 `35m/60m`（Mode B）仅够 ~20 轮调用，导致 45%–56% 超时与 8–12 个 0 分超时，且微宇宙评审因超时多次留空 `b`。
- **已落地修复**：同步更新两份 V14 Notebook 的 `DOMAIN_EVOLVE_CFGS`：Mode B 微宇宙调至 `45m / 75m`（温室保持 `45m / 90m`），Mode A 温室/微宇宙调至 `45m / 85m` 与 `45m / 70m`，保持 `concurrency=8` 与 `ECOGYM_MAX_CONCURRENT_EPISODES=10` 防上游通道 429 拥塞。

### 3.6 【验证】混合多源检索（`ECOGYM_SEARCH_MODE=hybrid`）已在 V14 Mode A 实跑闭环生效
- `v14_harness_cpu`（`evo:94d45c01d94b` Gen 1, `seq=248`）实测：**8/8 检索请求全部 HTTP 200**，召回 **90 条真实学术来源**（OpenAlex 等 2024–2025 温室多步预报文献），并顺利向 Stage 1 提交 `a/b/c` 三份候选。

### 3.7 【观察】全 Mode B 运行 `artifacts=0` 的说明
- V12/V13/V14 中温室与微宇宙在 Gen 1–2 仅凭开源预训练基座（`chronos3_cov` 登顶 `0.2464`、`tabpfn_v2` 登顶 `0.4573`）即取得大幅 8/8 突破，自主决策未强行调用 `train_standalone_model` 符合“不强行炼丹”设计；随着上述 `tabpfn_v2` 提速与微宇宙评审延长至 `75m`，Gen 2+ 评审在停滞期将拥有充裕预算执行 `dlinear_revin`/`tabm` 轻量独立制品消融。

---

## 4. 冗余与无用代码清理清单

经全仓 AST 可达性图、方法调用点审计与跨文件重复块扫描，彻底删除并合并以下死代码与重复实现（不删改任何已文档化/受测公共接口）：

1. **删除零引用死函数/死方法（8 处）**：
   - `src/ecogym/episodes/models/broker.py`：`ModelBroker.ensure_http_server`、`ModelBroker._clear_all_session_handles`、`ModelBroker.start_worker`
   - `src/ecogym/episodes/models/worker_main.py`：`_causal_impute_2d`
   - `src/ecogym/episodes/models/cache.py`：`ModelCache.reset_stats`
   - `src/ecogym/episodes/models/catalog.py`：`_parse_version_major`
   - `src/ecogym/episodes/models/config.py` & `models/__init__.py`：`build_model_tools_context`
   - `src/ecogym/episodes/governor.py`：`configure_cpu_model_limit`
   - `src/ecogym/evolution/loop.py`：`Evolution._incumbent_local_evals`（零生产引用的 1 行包装死方法，测试直调 `_incumbent_fold_evals`）
2. **消除大段跨文件/同文件重复实现（11 处）**：
   - `src/ecogym/evolution/evolver.py`：删除 `screen_templates` 内与 `_compute_causal_blend` 完全重复的 70 行 `BLEND_WEIGHT_GRID` OOF 融合代码；合并 `_judge_template_stage` 重复的 `budget_capped` 报告构造；
   - `src/ecogym/evolution/pareto.py` & `experience.py`：抽取共享 `resolve_live_ecogym_model_calls`，消除 65 行重复的 `ecogym_models` 可达 AST 常量参数解析逻辑；
   - `src/ecogym/episodes/models/worker_main.py`：合并 `tabpfn_v2`/`tabpfn_25` 拟合循环、合并 `tabm`/`realmlp` PyTabKit 拟合循环、抽取 `timesfm25`/`tirex2` 共享 `_impute_target_windows`；
   - `src/ecogym/episodes/models/broker.py`：将 3 处重复的 `list_available` 响应组装合并为 `_list_available_payload`；抽取 `handle_judge_call`/`handle_http_call` 共享的 `_extract_tabular_batch_requests`；
   - `src/ecogym/episodes/gateway.py`：将 `_handler._forward` 中混合检索与常规转发重复的准入/配额拒绝合并为 `_enter_admitted`；
   - `src/ecogym/episodes/tools.py`：抽取 `_tsfm_unpack_counter_compare` 与共享 `_tsfm_kill_switch_warning`。
