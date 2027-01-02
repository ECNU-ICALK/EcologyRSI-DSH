# Changelog

## ecogym 0.6.0（2027-01-02 V47 Round-5 双账号 4 路 V46 实时实跑法医审计与 13 项根因全闭环）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；继 V46（代码基线 `a302101` / 发行打标 `b481d76` / 同步 `82d95bb` & `e058f2a`，`EXPECTED_SRC_SHA = a878b5d24d6a`，`3,290` 项单测）之后，对双 Google Drive 账号（`jiezhousmile` 2 路 + `zhinsist` 2 路）截至 `2027-01-02 12:56–13:04 UTC` 的**全量 4 路在跑 V46 `82d95bb` PJLab 实跑**（`2,754` 事件、`266` 回合、`136` 快通、`28` 进化器、`803.57M` 总 / `262.00M` 计费 tokens，全线 `0` `service_outage` / `0` `sse_degenerate_aborts` / `0` `local_queue_timeouts` / `0` `infra_starved`）及全部历史 V45/V44/V42 目录（确认 `02:48Z` 后 **0 新事件**）完成只读 SQLite 逐条法医审计与源码考古。全部 4 路 V46 均仍在活跃演化中（`verifications_in_ledger = 0, exposures = 0`），严守科学完整性口径不向 `README.md` 留出表晋升任何未验真 V46 分数；在现场确认 V46 `RC-2/3/4/10/11a/11b/16` 非复发的基础上，通过 **5 条严格文件隔离的工程工作流（`WS-A..WS-E`）、跨工作流接缝集成（`38b6346`）与独立对抗验真闭环（`a5f14da`，`VERDICT=PASS`，0 P0 / 0 P1 / 0 P2）**彻底闭合现场暴露的全部 **13 项实存根因（`V47-RC-1..V47-RC-13`：5 P0 / 7 P1 / 1 P2）**（代码基线 **`a5f14da`** / Colab 发行打标 **`5ddc5da`**，累计新增 **`73`** 项 V47 专项与接缝回归单测，全仓单测 **`3,363` 项**全绿，`EXPECTED_SRC_SHA = e68957fa5023`［`e68957fa5023e3f24d820d154025aa02082656e587167b511da63febe276d927`］）：

- **WS-A（`01e2414`）· Mode B GPU 需求驱动预留、异常路径分离计时与多目标分组掩码批推理**（`episodes/models/{broker,worker_main}.py`、`episodes/judge.py`、`tests/test_v47_wsa_broker_gpu_fairness_timing.py` [15 项]）：
  - **`V47-RC-1` [P0]**：将 `_FairSlotQueue` 由无条件 `max_bulk = cap - 1` 升级为需求驱动预留（`_bulk_headroom_demanded_locked` + `fast_headroom_hold_seconds=5.0s` 滞回窗 + `bulk_headroom_grace_seconds=0.35s` 借用宽限），无 `fast`/`normal` 流量时释放 L4 满槽 `capacity=2` 并于分块边界立刻让位高优探针，根治 `gh1_mode_b` 8/10 隐藏计分 `in_use=1, capacity=2` 槽超时级联，完整守恒 `RC-5` 抢占与防饥饿老化；
  - **`V47-RC-2` [P0]**：在 `_fair_gpu_slot`/`_worker_call_with_arrays`/`_warmup_key_lock`/聚合跟随等待全线 `finally:` 必记等待并阻断超时误计 `gpu_compute_seconds`，经 `_thread_gpu_timing_payload()` 向全部 `handle_judge_call` 与 `/v1/rpc` 出口（含 `WarmupCircuitBreakerOpen`/`Exception` 路径）附带分离计时；`judge.py` 新增 `_extract_rpc_warmup_wait_seconds()`（含 `wall_deadline` 取消回捞），杜绝 954–1,818s 槽等待被计入活跃 `model_tool_seconds`；
  - **`V47-RC-11` [P1]**：在 `worker_main.py` 新增 `_group_targets_by_mask()` 与规范单变量批打包，Chronos-2/3 与 TiRex-2 对同掩码多目标子集走 `joint_multivar`/`grouped_multivar`、对异掩码单目标跨目标打包进最少 `predict_quantiles` 批调用（Chronos-Bolt 全目标单批），消除逐目标 `mask_future_columns` 引发的 3× 串行降速并严守 `0.0` 未来泄漏与 `INV-1`。
- **WS-B（`6072ab8`）· Discovery 限速/GPU 补偿合并与网关并发分桶吞吐基线**（`evolution/discovery.py`、`episodes/gateway.py`、`tests/test_v47_wsb_gateway_tps_discovery_merge.py` [12 项]）：
  - **`V47-RC-4` [P0]**：`discovery.include_discovery()` 全量合并 Discovery 与 Builder 的限速、流式、队忙、宕机及解耦 GPU 计时字段，将 `throttle_compensated_seconds` 纳入 `had_split` 并强制执行与 `Gateway.compensated_seconds()` 同构的 `600/900/1200` 解耦补偿包络，根治 `lake1_mode_a #311` 将 `598.8s` 限速补偿抹平为 `ext=1.2s`；
  - **`V47-RC-7` [P1]**：`_THROUGHPUT_TRACKERS` 按活跃并发档位 `(pool_key, canonical_model, tier)` 分桶（`low <=2 / med 3..6 / high >=7`），新增 `_UpstreamLimiter.mean_inflight_during()` 在流式窗精确采样并按累计 `active_stream_seconds` 选定会话主档位，高水位基线改用稳态中位数 + 尾部 `1.20*P25` 确认，彻底消除 `c=1..2` 进化器锁死 `c=8..16` 回合波次的虚假饱和（`lake1 49/49`、`gh1_a 14/111`、`mc2_b 4/16`）。
- **WS-C（`c2c5635`）· Mode B 回合 GPU 死线延寿、畸形 JSON 原地恢复与无效状态跳过隐藏裁判**（`episodes/{agent,runner,tools}.py`、`tests/test_v47_wsc_episode_gpu_budget_malformed_recovery.py` [11 项]、`tests/test_v26_episodes_runtime.py`）：
  - **`V47-RC-5` [P0]**：对齐 V46 `RC-11b` 为 Mode B 内循环回合新增有界解耦 `gpu_tool_extension_cb`（`EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE=0.40`, 上限 `900.0s`，优先抵扣 `warmup_wait_seconds` 再计 CUDA/MPS 活跃 GPU 耗时；Mode A / 纯 CPU / 棘轮零延寿）并持久化 `gpu_tool_extended_seconds` 等 4 项遥测，根治 `gh1_mode_b` Stage-2 3/3 GPU 回合 `wall_timeout`；
  - **`V47-RC-10` [P1]**：`agent.py` 对 `0 < exit_code < 128`、`answered > 0`、剩余 `>= 60s` 且当次 `stderr_offset` 增量含 `MALFORMED_RESPONSE` 的瞬态 JSON 截断提供有界（`<= 2` 次）原地续跑恢复（真崩溃/OS 信号/低预算绝不误恢复）；`runner.py` 改用 `outcome._INFRA_INVALID_STATUSES` 单一真源，对 `crashed`/`infra_failed`/`error`/`interrupted` 一律跳过无用隐藏 `judge_steady` 与 `episode_scored`。
- **WS-D（`2a4e532`）· 分车道接力双基准齐平、冷启动可毕业专席与 ZVP 跳过计算归因**（`evolution/{loop,relay}.py`、`tests/test_v47_wsd_bootstrap_frontier_relay_parity.py` [11 项]）：
  - **`V47-RC-3` [P0]**：在 `has_mixed_lanes=True` 下中和 `feasibility_dominates_incumbent` 跨车道词典序不对称并将全额 `1.0 * incumbent_voi_offset` 经 `_split_lane_incumbent_voi_offset()` 同步贯通 `_merge_split_lane_rankings` 与 `select_finalists`（仅对朴素模板在任生效，完整保留 V41 纯文档反加成与 `protected_fast_track_finalists`），根治 `gh1_mode_b #278/#348/#349` 纯 CPU `0.220` 淘汰 Mode B `0.365/0.336` 胜者；
  - **`V47-RC-6` [P1]**：`_select_bootstrap_frontier` 新增 `graduation_eligible_fn` 保留 `frontier_role="graduation_eligible"` 专席并由去重 `hard_grad_pool` 扫描全量已评硬门控记录，根治 `gh1_mode_b #190` 逐出唯一无塌陷可毕业 `b3a`；
  - **`V47-RC-12` [P1]**：`_episode_attribution` 对纯 `zvp_compute_skip` 案例经真实 `paired_incumbent_episode` 归因（记 `zvp_attributed=True`，保持 `starts=[]` 并守恒 V35 真实回合优先），消除 `gh1_mode_a #1168/#1172` 丢弃 `tomato@1` 偏置并恢复 G4 `auto_fast_track=True`。
- **WS-E（`85b5ba7`）· Mode B 隐藏投影等待分离、零工件主动短面板引导与进化器告警对齐**（`evolution/evolver.py`、`tests/test_v47_wse_evolver_modeb_projection_steering.py` [15 项]）：
  - **`V47-RC-8` [P1]**：新增 `_mode_b_judge_active_budget(limits)`，`_project_hidden_runtime` 与运行时检查先扣除 `warmup_wait_seconds`，纯 Python 对照 `limits.total_seconds`，Mode B 活跃总耗时对照 `total_seconds + max_tool_extension + stage_warmup_reserve`（守恒 `12/origin & 4000 total` IPC 硬上限），消除 `gh1_mode_b #282 (634s>315s)` 对掩码 `chronos3_cov` 的误杀；
  - **`V47-RC-9` [P1]**：在 `0` 工件时即向 `list_model_tools()` 与 `brief()`（严守 `<= 10,000` 字符）直接透传领域/库无关短面板表格训练推荐（`short_panel_recommended=True`）与零工件提醒，根治 `mc2_mode_b` / `gh1_mode_b` 零调用 `train_standalone_model`；
  - **`V47-RC-13` [P2]**：`_effective_outer_episode_probe_target()` 接入 `CALIBRATED_PROBE_RATCHET_CAP (0.90)` 对齐外循环门控，`_is_relay_stage_refinement()` 令接力 stage `>= 2` 将 `scalar_only` 对照真实在任而非 stage-1 基线，消除 `gh1_mode_a #549/#884` 两类误报。
- **跨工作流接缝集成（`38b6346`）与独立对抗验真闭环（`a5f14da`，`tests/test_v47_integration_seams.py` [9 项]）**：补齐 Seam A（独立反事实探针 GPU 设备透传与 `loop._extract_episode_model_tool_seconds` GPU 遥测）、Seam B（`run_evolver` 在 `include_discovery` 前挂载构建器 GPU 遥测防覆写、`throughput_concurrency_tier` 贯通 `runner`/`loop`、`_QuietServer`/`_BrokerHTTPServer` 提高 `request_queue_size=128` 消除并发波次 `BrokenPipeError`）、Seam D（`loop._episode` 同步重试 `crashed`/`error` 与 `source_incumbent_episode_id` 前缀守卫）、`runner._follow_up` 守恒显式 `deadline` 参数、Chronos FP16 多变量回退不强切 FP32 与 `guard_updated` 状态恢复，以及 `test_v44_wsb` 的 `_GLOBAL_BROKER` 跨用例顺序隔离。
- **Round-5 法医审计报告与 Colab V47 确定性同步交付**：新增 [`reports/v46-pjlab-live-forensic-audit-2027-01-02.md`](reports/v46-pjlab-live-forensic-audit-2027-01-02.md)，更新技术附录 `D0-V47`/`D5`/`E4`（并修正 `E4` 原第 932 行滞留 `~01:46Z` 措辞）、本 `CHANGELOG.md` 与 `README.md` 手术式更新（严守零未验真 V46 分数写入留出表且不在 `README.md` 内硬编码 `src_sha256`），并同步 6 份 V47 Colab 笔记本与确定性源码包（代码基线 **`a5f14da`** / 发行打标 **`5ddc5da`**，`EXPECTED_RELEASE_TAG = V47`，`EXPECTED_SRC_SHA = e68957fa5023`［`e68957fa5023e3f24d820d154025aa02082656e587167b511da63febe276d927`］，**`3,363` 项**全仓单测 + 全部发布门控全绿）。

## ecogym 0.6.0（2027-01-02 V46 Round-4 双账号 7 路 V45 实跑法医审计、GH1 Mode A 跨模型商留出通过与 18 项根因全闭环）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；继 V45（`d06a941` / `7f81fc2`，`EXPECTED_SRC_SHA = a6a23b5aa9a9`，`3,204` 项单测；`88aa456` 精简 `README.md` 并同步 `bf1de0878ec5`）之后，对双 Google Drive 账号（`jiezhousmile` 4 路 + `zhinsist` 3 路）截至 `2027-01-02 02:52 UTC` 的**全量 7 路 V45 `d06a941` 终态实跑**（及 8 个历史 `v44_*`/`v42_*` 目录的 0-delta 复核）完成只读 SQLite 逐条法医审计：晋升 **2 路跨模型商无条件 `R=4` 独立留出 PASS ✅**（`v45_d06a941_gh1_mode_a_cpu_c16`，训 **`0.27173`** 刷新 Mode A 训峰值 / 留出 **`0.30080`**，`Δ=+0.12914*`，`9/9` 格全正，`100%/100%/100%/0%`；`v45_d06a941_mc2_mode_b_gpu_c8_pjlab`，`#1296` 留出 **`0.29838`**，`Δ=+0.03659*`，`14/15` 格正，`96.88% Pr / 95.46% AC / 0% viol`，超越全部 27 项微宇宙静态外部基线），诚实归档 2 路完结留出 `adopted=False` 运行（`v45_lake1_mode_a_pjlab` 首次全站 10/10 训 `+0.16012` / 留出 `+0.14220`，`NEON_PRLA +0.05643*` 通过，整体因 `NEON_TOOK` 方差 CI 跨零；`v45_gh1_mode_b_pjlab` `#954` 训 `0.41489` / 留出 `0.45782` `Δ=+0.27136*` `9/9` 格正，因双站 `co2_to_temp_neutral` 泄漏被探针门控拒收，100% 实证 `RC-4` 必要性），并通过 **7 条文件隔离工作流（`WS-1..WS-7`）、两轮跨工作流接缝齐平（`c3030a8`、`18f25c3`）与独立对抗验真闭环（`a302101`，0 P0 / 0 P1 / 0 P2）**彻底闭合实跑暴露的全部 **18 项根因（`RC-1..RC-18`）**（代码基线 **`a302101`** / Colab 发行打标 **`b481d76`**，全仓单测 **`3,290` 项**全绿，`EXPECTED_SRC_SHA = a878b5d24d6a`［`a878b5d24d6a7be425b97d4e57aa6d22144c69cad759d162f4dcb609d9c8a1ec`］）：

- **WS-1（`fe24644`）· 配额探针预授权对齐、振荡退避、慢流网关韧性与崩溃 `stderr_tail`**（`episodes/{providers,gateway,agent,runner}.py`、`evolution/lifecycle.py`、`tests/test_v46_ws1_quota_gateway_crash.py`）：
  - **`RC-1` [P0]**：新增 `Route.effective_max_tokens` 与 `providers.quota_probe_max_tokens`，将 `QUOTA_RECOVERY_MAX_TOKENS` 提升至 `DEFAULT_ROUTE_MAX_TOKENS (32_768)`、`QUOTA_RECOVERY_CONTEXT_CHARS` 提升至 `16_000`（维持 `"Reply with OK."` 首包即断零额外输出费），使探活与真实回合预授权 1:1 对齐；在 `ModelHealth`/`ServiceGate` 新增跨宕机振荡记忆与有界指数退避（`120s→240s→480s→900s`），保留累计 `_since`（不双计 `total_outage_seconds`）直至真实非探针调用通过 `Gateway._report_outage_success()` 成功后方复位，根治 3 路 Ink-Point 131–135s 假活风暴；
  - **`RC-2` [P1]**：将本地 `queue_timeout`（`local_queue_timeouts` / `local_queue_timeout_seconds()`）与上游 `failed_calls`/`provider_starved` 彻底隔离（保留 `queued_seconds` 补偿）并按活跃慢调用 P75 有界扩展本地队等（`210s→420s`）；升级 `_SseProgressTracker` 区分语义 SSE delta（`content`/`reasoning_content`/`tool_calls`）与保活/空帧并加停顿后补充宽限，根治健康慢推理流 `258B/60s` 误断；加固 `_ThroughputTracker._high_water_tps` 抗冷启动尖峰，同时严守 V30/V40 `600/900/1200` 补偿不变式；
  - **`RC-3` [P2]**：新增 `STDERR_TAIL_LIMIT=1024` 与脱敏 `_scrub_stderr`/`_read_stderr_tail`，在 `mid_session_crashed`/`AgentCrashed`/非零异常退出时填充 `Session.stderr_tail` 并持久化至 `episode_finished`（正常退出保持空串）。
- **WS-2（`3c9ccb1`）· Mode B 逐目标 TSFM 未来掩码与 GPU 公平调度/等待分离**（`episodes/models/{client_shim,broker,worker_main}.py`、`tests/test_v46_ws2_modeb_tsfm_fairness.py`）：
  - **`RC-4` [P1]**：在 `forecast_tsfm`、`forecast_tsfm_batch`、`warmup_stage_tsfm`、`warmup_probe_tsfm`、`handle_judge_call` 与全部协变量 TSFM（`chronos2_cov`/`chronos3_cov`/`timesfm25`/`tirex2` 自动 `per_target_cov` 回退）原生支持逐目标 `mask_future_columns: Mapping[str, Sequence[str]]`（支持 `"*"` 通配符与 `mask_future_roles` 并集、自动提取跨目标交集共享缓存键、规范化计入 `stage_key`/`probe_key`/`batch_key`/`_TSFM_STAGE_DENSE_CACHE`），单次缓存 GPU 预热即可隔离非因果跨目标动作泄漏，严守 `INV-1` 零跨起点耦合（`cross_batch_max_diff == 0.0`）；
  - **`RC-5` [P1]**：升级 `_FairSlotQueue` 为 `fast`/`normal`/`bulk` 三级优先级 + 独立 SFQ 虚拟时钟 + `capacity>=2` 快通保留槽 + `capacity==1` 防饥饿老化，新增 `_MIN_GPU_EXEC_BUDGET_AFTER_WAIT_SECONDS=2.0s` 执行底线守卫保护常驻 GPU worker 不被强杀，分离 `warmup_wait_seconds` 与活跃 `gpu_compute_seconds`（同时修复嵌套 `_session_scope` 清零 `gpu_slot_wait_seconds` 的隐蔽缺陷）。
- **WS-3（`d0472ef`）· 进化器非破坏性模块覆写、Mode B 引导、反 `control_blind`、反克隆与 GPU 预算补偿**（`evolution/evolver.py`、`tests/test_v46_ws3_evolver_modules_modeb_clones.py`）：
  - **`RC-6` [P1]**：将 `_stage_variant_modules` 从破坏性 `shutil.rmtree(target_child)` 改为递归文件级增量覆写，部分模块变体不再擦除继承的 `module.toml`/`contract_test.py`，并在 `screen_templates` 等路径显式输出 `module_load_errors`；
  - **`RC-7` [P0/P1] & `RC-8` [P1]**：严格领域/库无关重写 `short_panel_advisory` 区分长回看序列与内置低上下文表格训练器（优先于手写自定义脚本），并在 `evidence/model_artifacts.md` 为 `generation>=2 & artifacts==0` 增加提醒（`brief() <= 10,000` 字符守恒）；重排 `train_standalone_model` 引导优先采用 `action_policy` / `config={'auto_action_monotonicity': True}` 并明示 `control_blind=True` 清零全部未来动作列（仍保留用于解耦混合架构），新增仿射不变严格因果 `_estimate_prefix_action_policy`；
  - **`RC-9` [P1] & `RC-11b` [P2]**：新增 `_stale_base_seed_problem` 反伪装、`_incumbent_near_clone_problem`（`err_corr>=0.999, pred_rms_dist<=0.015`）与收紧 `_rejected_prediction_twin_problem`（`err_corr>=0.995, pred_rms_dist<=0.03`），完整保留帕累托/非模板/探针修复豁免；在 `EvolverTools` 独立新增有界宿主机 GPU 工具耗时扩展 `min(gpu_tool_seconds, 0.35*base_budget, 900.0)`（与 `600s` LLM 停顿补偿严格解耦）。
- **WS-4（`3b2e300`）· 模块树感知跨分支判重、进化器预算遥测与 `INV-8` 验真帕累托探针修复**（`evolution/{loop,relay}.py`、`evaluation/suite.py`、`tests/test_v46_ws4_loop_dedup_budget_pareto.py`）：
  - **`RC-10` [P1]**：`_candidate_fp_keys` 接入 `modules_digest` 区分不同 `pareto_modularize` 模块架构（`("tpl_mod", modules_digest, tpl_sig)`）并跨接力与冷启动持久化，消除 `lake1 #782` 跨分支误杀；
  - **`RC-11a` [P2]**：全退出路径（正常/重试/取消/崩溃/异常）向 `evolver_finished` 写入数值 `budget_seconds` 与 GPU 工具遥测；`effective_stage_minutes` 对 Mode B Stage-1 实行前置配额（`0.60`/`0.45`，严格守恒总预算与 `MIN_STAGE_MINUTES`）；
  - **`RC-12` [P2]**：为 `evaluate_pareto_probe_repair` 增加严格有界、尺度不变（`INV-3`）的 Path (b) 容噪路径（仅当 `reaches_full=True` `100%/100%`、抬升 `>=+5pp`、`mean_delta>=min_delta`、`ci_lo>=-eff_noninf_eps`、零违约、严格多数任务为正且最差单任务微跌 `>=-min(0.65*min_delta, 0.50*mean_delta, 0.25*task_cap)`），经 2,000 次/格对抗蒙特卡洛验真 `INV-8` 假阳率 `<= 0.0185 << 0.05`。
- **Wave-2 跨工作流集成接缝 A–D（`c3030a8`）**（11 文件、`tests/test_v46_integration_seams.py`）：
  - **Seam A–D**：统一 `harness/modules.py:modules_tree_digest()` 并透传 `check_candidate` `module_load_errors` 与取消/崩溃路径 `budget_seconds`/工具遥测（Seam A）；在 `judge`/`tools`/`runner`/`loop` 全链路分离 `warmup_wait_seconds` 与 `model_tool_seconds` 并修复 `broker._session_scope()` 线程本地 `session_scope_depth` 嵌套泄漏（Seam B）；补齐逐目标 `mask_future_columns` 文档并修复 `module_runner.py` Mode B 不变性探针桩对 dict 掩码的语义支持（Seam C）；验真 `stderr_tail` 全账本兼容性并透传至崩溃 `evolver_finished`（Seam D）。
- **WS-5（`4a6b2f3`）· 第三方表格/GBDT 估计器 EcoGym 元数据全隔离（`RC-13` [P0]）**（`episodes/models/worker_main.py`、`tests/test_v46_ws5_gbdt_kwargs.py`）：
  - 定义全仓规范剥离集合 `_ECOGYM_TABULAR_META_KEYS`（133 键）、`_PYTABKIT_STRIP_KEYS`（138 键）与 `_ECOGYM_NON_PYTABKIT_STRIP_KEYS`（144 键），经 `_strip_ecogym_estimator_kwargs` 与 MRO 感知 `_filter_init_kwargs` / `_ALLOWED_VAR_KW_NON_SCALAR_KEYS` 彻底封堵 `VAR_KEYWORD` (`**kwargs`) 透传 `action_policy`/`control_mask`/`auto_action_monotonicity`/`per_target_monotone_signs` 等非标量元数据至 `LGBMRegressor`/`XGBRegressor`/`CatBoostRegressor`/`TabICL`/`TabPFN`/`PyTabKit`（同时保留原始 `config` 供单调约束编译与清单落盘），根治 `mc2_b #971` `TypeError: Unknown type of parameter:action_policy, got:dict` 并附 AST 防漂移守卫。
- **WS-6（`dddbb3c`）· 失败探针持久化与环境列前缀策略、确定性全套件探针硬预检及 Mode B 终检超时缩放**（`evaluation/gates.py`、`evolution/evolver.py`、`tests/test_v46_ws6_evolver_probes_collect.py`）：
  - **`RC-14` [P1]**：提取并持久化 `failed_probe_rates` / `blend_failed_probes` / `blend_probe_repair_hint` 至 `manifest["metrics"]`、`evolver_model_trained`、`train_standalone_model` 返回与 `evidence/model_artifacts.md`；领域无关地将 `_estimate_prefix_action_policy` 扩展至已知未来 `role="environment"`（含 `forecast`）列，保留严格前缀因果性；
  - **`RC-16` [P1]**：在 `gates.evaluate_candidate_gates` 与 `EvolverTools._evaluate_screen_probe_gate` 新增 `deterministic_full_suite=True` 路径，对非朴素在任的全套件确定性 `check_candidate`/`collect`/`screen_templates(scope="full")` 消除虚假 `0.10` 抖动松弛，提前硬阻断 `probe_outer_target_regression` / `probe_group_floor_failed`（保留 `scope="fast"`、朴素逃逸与 `pareto_probe_repair` 容差）；
  - **`RC-18` [P2]**：将 `resolve_collect_inspect_timeout_seconds` 的 Mode B GPU 冷预热缩放（`540–720s`）与 `cpu_count <= 4` 解耦，根治 12-vCPU L4 VM 在 `collect()` `360s` 误杀长时候选。
- **WS-7（`1c012db`）& Wave-3 集成接缝（`18f25c3`）· 留出统一并发调度、Mode B 快通 GPU 钳位与加速比齐平**（`evolution/{loop,verify,evolver}.py`、`tests/test_v46_ws7_holdout_concurrency_gpu_ft.py`、`tests/test_v46_integration_seams.py`）：
  - **`RC-15` [P1]**：在 `loop.py` 建立统一并发真源 `resolve_dispatch_concurrency()`（综合硬件上限、账本近期慢等待与实时网关 AIMD）并接入 `verify_holdout`，改用有界自适应滑窗提交 + Wave-1 错峰（`HOLDOUT_STAGGER_SECONDS`），消除慢速接口留出首波 `infra_starved` 风暴并完整守恒 V45 配额熔断与 `FutureCancelledError`；
  - **`RC-17` [P1] & Wave-3 接缝**：`_fast_track_worker_limit` 将 Mode B 快通并发钳位至宿主机 GPU 槽位容量（不碰 Mode A CPU）；`_effective_runtime_seconds` 剔除 `warmup_wait_seconds` 并经 `_entries_have_cache_miss_asymmetry` 禁止冷热缓存不对称计算 `speedup_ratio`；`18f25c3` 同步齐平 `evolver._verified_runtime_speedup()`/`_build_runtime_speedup_meta()`（消除双扣）与 `_collect_inspect_timeout_seconds()` GPU 池容量链，并核验 `WS-5 ↔ WS-6` 全量配置键 0 遗漏；
- **独立对抗验真闭环（`a302101`）与 V46 确定性发行同步（`b481d76`）**（`lifecycle.py`/`gates.py`/`gateway.py`/`suite.py`、10 份测试、文档与 Colab 模板）：
  - **P1/P2 根因闭环（`a302101`）**：修复 `ServiceGate`/`ModelHealth` 并发等待者与多门配额振荡竞态（`outage_was_quota()`、原子 `quota_recovery_state()`、锁内 `_active_outage_is_quota`、移除死字段 `_last_quota_end_at` 并在 `record_success()` 激活 `QUOTA_FLAP_WINDOW_SECONDS`）；移除 `gates.py` 分叉 `if eff_det_full:` 组底线分支使 `mode="screen", deterministic_full_suite=True` 与 `mode="outer"` 保持精确 1:1 对等（筛查绝不严于外循环）；为 `_SseProgressTracker._semantic_delta_of` 增补 OpenAI Responses `response.*.delta` 字符串增量识别；为 `evaluate_pareto_probe_repair` 增加 `min_task_delta`/`task_cap` 的 `isinstance(..., bool)` 失闭守卫；全仓清理 5 处 `_MODEL_HF_FALLBACK_INFO` 测试残留并隔离 `test_v16`/`test_v20` 中立性测试的 `ECOGYM_ACQUIRED_MODELS_DIR` 免受宿主机 `~/.ecogym` 状态污染；
  - **文档与 Colab V46 同步交付**：新增 [`reports/v45-pjlab-live-forensic-audit-2027-01-02.md`](reports/v45-pjlab-live-forensic-audit-2027-01-02.md)，在保留 `88aa456` 精炼版式的前提下更新 `README.md`、技术附录 `D0-V46`/`D5`/`E4` 与本 `CHANGELOG.md`，并同步 6 份 V46 Colab 笔记本与确定性源码包（代码基线 **`a302101`** / 发行打标 **`b481d76`**，`EXPECTED_SRC_SHA = a878b5d24d6a`［`a878b5d24d6a7be425b97d4e57aa6d22144c69cad759d162f4dcb609d9c8a1ec`］，**`3,290` 项**全量单测 + 6 项发布门控全绿）。

## ecogym 0.6.0（2027-01-01 V45 Round-3 跨夜 11 路法医审计、配额 429 与 24h VM 感知续跑闭环、模块故障隔离与 `NEON_TOOK` 零泄漏解锁）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；继 V44（`2e8cfcd`，`EXPECTED_SRC_SHA = cece072cdd1d`，`3,142` 项单测基线）之后，对双 Google Drive 账号（`jiezhousmile` 5 目录 + `zhinsist` 4 目录）全量 **11 路跨夜 V44/V42/V40/V39 实跑**完成只读 SQLite 逐条法医审计与 V40→V44 生命周期代码考古，精准拆解“为何不到 24h 失效”与 `auto_rollover` 端到端瓶颈，并通过 4 条文件隔离工作流（`WS-1..WS-4`）与跨工作流集成接缝齐平彻底闭合全部 **`LC-1..LC-8`**、**`#64 #3–#6`**、**`#65 B4–B8`** 及阻塞 5 套件的 **`NEON_TOOK`** 稀疏分区根因，同时将两路新完结 SQLite 验真 V42 MC2 独立留出 PASS 成果晋升至主线文档（代码提交 **`d06a941`**，全仓单测 **`3,204` 项**全绿，`EXPECTED_SRC_SHA = a6a23b5aa9a9`［`a6a23b5aa9a9cebf4cf94679601c0605575effbf2203c703aee52e151f55528e`］）：

- **WS-1 · 永久配额 `429` 分流、留出跨作业熔断、24h VM 感知续跑/滚动、接力干净收官与服务竞态修复**（`episodes/{gateway,providers}.py`、`evolution/{lifecycle,verify,loop}.py`、`service.py`、`tests/test_v45_ws1_quota_lifecycle_rollover.py`）：
  - **`LC-1` [P0] & `B8` [P2]**：`gateway.py` 在重试 HTTP `429` 前解析响应体精准识别永久账单/配额耗尽（`quota_exceeded`/`insufficient_quota`/`Not enough Ink-Point balance` 等），不再盲目重试或毒化 AIMD 并发窗并透传结构化 `quota_exhausted`；`providers.py` 与 `lifecycle.py` 禁绝 16-token `ping` 探测在残余余额下误清永久配额故障，确保 `ServiceGate` 真正进入 `outage_minutes`（180m）休眠恢复窗；`verify.py` 在 `verify_holdout` 新增跨作业配额熔断保护已锁分回合、杜绝 144 回合重试风暴；`loop.py` 在大规模 `provider_starved`/`quota_exhausted` 冲击下暂停轮次而非产出残缺 `missing_tasks` 对比；
  - **`LC-3` [P0]**：`service.py` 接入 `vm_born_ts`/`vm_hard_cap_hours`/`min_rollover_vm_hours`（请求体优先，回退 `ECOGYM_VM_BORN_TS`/`ECOGYM_VM_HARD_CAP_HOURS`/`ECOGYM_MIN_ROLLOVER_VM_HOURS`），将根/续跑/滚动死线钳位至 `vm_safe_deadline` 根除旧 VM 设出 `vm_born+42h` 死线，并在剩余 VM 寿命不足时安全延后滚动（`rollover_deferred=True` / `reason="insufficient_vm_lifetime"`）交由新 Colab VM 自动接续；
  - **`LC-4` [P0] & `LC-5` [P1]**：`loop.py` 将接力中途 `deadline_relay_checkpoint` 转为干净 `wall_clock_deadline` 收官（允许正常触发 `verify_holdout` 与 `auto_rollover`）；`round_finished` 持久化剔除宕机/断网空档的活跃 `wall_seconds` 防止毒化 `trailing_med`，并修正低并发（`c=4`）解析波次下界避免提前 8–14h 过早收官；
  - **`LC-6a/b/c` & `LC-8` [P1/P2]**：加速跨 VM 主机名失配孤儿 `running` 租约过期检测（打破 6h 滚动阻塞）；在 `evolutions()` 摘要透传 `rollover_error`/`rollover_deferred`/`resumable`/`quota_exhausted`；修复 `Service._launch` 在 `_maybe_trigger_rollover` 前提前移除 `_threads[run_id]` 引发的 `release-idle` 竞态。
- **WS-2 · 单模块故障隔离、导入符号 AST 校验、帕累托免误驳、冷启动诊断、探针运行陡降防护与 `granite-tsfm` ABI 预检**（`harness/modules.py`、`evolution/{evolver,experience,playbook}.py`、`episodes/tools.py`、`episodes/models/acquire.py`、`tests/test_v45_ws2_modules_evolver_playbook.py`）：
  - **`#64 #3` [P1] & `#65 B5` [P1]**：`harness/modules.py` 与 `evolver.py` 实现单模块故障隔离加载（单个损坏子目录不再借 `contextlib.suppress` 静默清空全部有效兄弟模块，显式上报坏模块诊断）；新增 `from harness_modules.<id> import <sym>` / 属性访问符号的 AST 导出校验与宽泛 `except Exception:` 吞 `ImportError` 检测，提前报出 `missing_module_symbol` 杜绝误记“沙箱不挂载”虚假 `dead_end`；
  - **`#65 B4` [P1]**：`experience.py` 与 `playbook.py` 将通过门控但平局惜败的 `pareto_modularize` / `pareto_speedup` / `pareto_probe_repair` 候选识别为合法帕累托重构，禁止误判 `INEFFECTIVE_NOOP` 与自动反驳 `exp-structural_representation`；
  - **`#64 #4` [P1] & `#65 B6` [P1] & `#64 #5` [P2]**：`evolver.py` 为冷启动多数任务胜出仅 1–2 单任务塌陷的 `plateau_task_collapse` 提供结构化逐任务塌陷诊断（保持毕业门控零放松）；`tools.py` 按 `24/10` 样本比与实测拟合/预测耗时合理缩放 `submit_full` 探针超时并在 `evaluate_local` 提前预警 24 样本探针陡降，`evolver.py` 在 `screen_templates`/`triage.md` 标红严重降速（`spd < 0.25`）；`acquire.py` 在下载 HuggingFace 权重前校验 `granite-tsfm` 等伴生包版本/ABI 兼容性。
- **WS-3 · `NEON_TOOK` 零泄漏稀疏分区解锁与 Colab Cell 1–4 生命周期加固**（`protocol/partitions.py`、`colab/EcologyRSI_Colab_V16_AllDomains_{ModeA_CPU_C32,ModeB_GPU_C16}.ipynb`、`scripts/build_colab_release.py`、`tests/test_v45_ws3_neon_colab_lifecycle.py`）：
  - **`NEON_TOOK` (`#66 Bonus`/`#65 B7`) [P1]**：`protocol/partitions.py` 在 **100% 锁定全局 `validation` 与 `final_test` 日历（零跨站时间泄漏）**的前提下，为晚部署/北极稀疏站点在 `[0, train_end)` 内自适应计算局部 `fit_end`（完整守恒全部隔离带与非空 `model_selection`，真正数据不足仍严抛 `ProtocolError`），一次性打通 `aquatics.neon.daily@1` 与 `ecology.world_model.{4,5}domain@{1,2}` 共 **5 个套件**；
  - **`LC-2` / `LC-3` / `LC-6d` / `#64 #6` [P0–P2]**：两份 Colab 主线笔记本 Cell 4 保活循环新增 `service_down`/`quota_exhausted` 有界探测与自动 `/resume`（`ECOGYM_SERVICE_DOWN_WAIT_HOURS=6.0`）；导出 `ECOGYM_VM_BORN_TS`、`ECOGYM_VM_HARD_CAP_HOURS=23.0`、`ECOGYM_MIN_ROLLOVER_VM_HOURS=4.0` 与覆盖 L4/T4 的 `ECOGYM_COLAB_GPU_SAFE_CAP_HOURS`，贯通死线钳位与旧 VM 延后滚动清晰提示；Cell 3 `_ensure_web_and_tunnel` 新增 `trycloudflare.com` 主动 HTTP 探活自动轮换；Cell 4 启动 `POST` 规范解码 HTTP 400 并强制执行 `INIT_SYNC`；`.mount_check` 与运行标签对齐真实硬件降并发。
- **WS-4 · Round-3 跨夜 11 路法医审计报告、主线实证文档晋升与跨工作流集成接缝齐平**（`README.md`、`docs/technical-appendix.md`、`CHANGELOG.md`、`reports/v44-v42-overnight-forensic-audit-2027-01-01.md`、`evolution/fold.py`、`episodes/{agent,judge,module_runner}.py`、`harness/__init__.py`、`tests/test_colab_release_sync.py`）：
  - 严守科学完整性：晋升两路新完结 SQLite 验真独立留出 PASS（`v42_mc2_mode_b` `#1319` `0.24727 → 0.31182`, `+0.06455`, `15/15` 格正, `100%/100%/100%/0%`, `B2 0.29720`；`v42_mc2_mode_a` `#1010` `0.25463 → 0.28894`, `+0.03431`, `5` 真实活跃模块 `570L`），严格保留既有 MC2 `@2` 顶部峰值；明确标定非 PASS / 未验证运行（`v42_gh1_mode_b` `#886` `adopted=False`、`v42_gh1_mode_a` 10/10 完结 + 7 真实模块 `596L` 留出 `complete=False` 可恢复、3 路跨夜 V44 `FAILED / UNVERIFIED` 及现场验证成效），新增完整 11 路 Round-3 法医审计报告与技术附录 `D0-V45`；
  - 跨工作流接缝齐平、对抗验真 P0/P1 闭环与 V45 Colab 确定性发行同步：`fold.py` 持久化折叠 `round_finished.wall_seconds` 与 `evolve_failed.quota_exhausted` 并在 `summary()` 透传 `stop_reason`/`model`/`evolver_model`；`agent.py` `Session` 透传 `gateway.quota_exhausted`/`quota_exhausted_error`；`verify.py` 捕获取消排队 future 的 `concurrent.futures.CancelledError` 并区分非配额 `ServiceDown`；`service.py` `resume_stopped` 启用 `quota_probe=True` 并持久化单运行 VM 寿命覆盖（`_vm_lifetime_overrides`）供后台滚动/延迟复用；`loop.py` `_detect_mass_provider_starvation` 豁免 `zvp_map`（`skip_candidate_tasks`）并修复 `_current_outage_seconds` 空 `_gates` 守卫；`loop.py`/`runner.py`/`judge.py`/`module_runner.py`/`harness/__init__.py` 全面切换至单模块故障隔离加载与物化；Colab Cell 3/4 同步 L4/T4 `ECOGYM_COLAB_GPU_SAFE_CAP_HOURS` 钳位、`_probe_run_models_ready` `quota_probe=True, refresh=True` 及 `deadline_relay_checkpoint`/`ServiceDown`/`rolling_over` 守卫；同步 6 份 V45 Colab 笔记本与确定性源码包（代码提交 **`d06a941`**，`EXPECTED_SRC_SHA = a6a23b5aa9a9`，**`3,204` 项**全量单测 + 6 项发布门控全绿）。

## ecogym 0.6.0（2026-12-31 V44 Round-2 10:12Z 增量法医审计、TSFM 能力真源、短面板安全与进化器根因闭环）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；在 V43（`0e8a2ad`，`EXPECTED_SRC_SHA = d3c2595cc91e`）之后，对双 Google Drive 账号在 `2026-12-31 06:51Z → 10:12Z`（`+3.34h`）期间全部 **4 路持续更新的 V42 实跑**（`v42_mc2_mode_a`, `v42_mc2_mode_b`, `v42_gh1_mode_a`, `v42_gh1_mode_b`；两账号尚无 V43 运行或新 `holdout_verified` 通过）执行只读 SQLite 增量法医审计，去重 5 类已在 V43 `0e8a2ad` 闭合项（`AF2-1..AF2-5`），并通过 4 条文件隔离工作流（`WS-A..WS-D`）彻底闭合残余与新增的全部 **3 项 P0 + 8 项 P1 + 2 项 P2** 根因（`NR-1..NR-7`、`PF2-1..PF2-5`），同步更新 `README.md`、`docs/technical-appendix.md` 与法医审计报告（全仓单测 **`3,142` 项**全绿，`EXPECTED_SRC_SHA = cece072cdd1d`［`cece072cdd1d279e69ff90ce5a3c50348ecbf24e5687a534ca6ef87977196869`］）：

- **WS-A · Mode B 宿主机缓存可达性契约、严重 OOD 短面板安全门控与 SDK 助手**（`episodes/models/{acquire,broker,policy_contract,sandbox_py}.py`、`tests/ecogym/test_v44_wsa_modeb_bridge_ood_safety.py`）：
  - **PF2-1 [P0]**：在 `broker._record_hf_catalog_fallback_provenance` 与 `acquire.AcquiredResourceRegistry` 持久化并惰性推断向后兼容的 `sandbox_accessible` 与 `storage_scope`（`acquired_models_dir` vs `host_hf_cache_only`），安全遍历 HF 符号链接（按 inode 去重并拒绝逃逸），离线填充 `capability_probe` 并单次自愈旧 V42 0 字节回退桩；
  - **PF2-2 [P0]**：在 `policy_contract.evaluate_artifact_inference_safety` 与 `broker._list_compliant_artifacts` 增加尺度不变（`INV-3`）、领域无关（`INV-2`）的严重 OOD 坍塌门控（`severe_ood_overfit_marginal_gain`：`drop > 0.10` 且 `drop > 0.35 * max(|pre|, 0.15)` 且 `effective_blend_uq_gain < 0.015`，或 `pre_uq_sign_inversion` 且 `drop > 0.10`），除非在线适配消除坍塌否则 fail-closed；
  - **NR-7a [P2]**：在 `sandbox_py.py` 及内嵌 `ecogym_train_sdk.py` 导出 `find_acquired_model_dir(repo_id, ...)`，规范解析 `ECOGYM_ACQUIRED_MODELS_DIR/<org>__<name>` 并严格拒收路径越界、空桩与宿主机符号链接逃逸。
- **WS-B · 进化器真实能力桥接、短面板隐藏引导、经验防清零、多制品 IPC、钩子隔离与克隆守卫**（`evolution/{evolver,diff_policy}.py`、`episodes/tools.py`、`harness/modules.py`、`tests/ecogym/test_v44_wsb_evolver_capabilities_lessons_hooks.py`）：
  - **NR-1 [P0] & PF2-1 消费端**：修复 `evolver.py:10552` 读取不存在的 `model_context.capabilities` 误报 `bridge_status=ecogym_models_missing_package` 锁死预装 Chronos TSFM 的根因——改由 `probe_capabilities` 真实状态（`available is True` / `status in ("ready", "uncached")` / `missing_packages == []`）判定，并由 `list_model_tools()` 透传 `capabilities=caps_models`；针对 `sandbox_accessible=False` 权重输出明确宿主机代理调用 vs `download_model_weights` 边界提示；
  - **PF2-2 [P0] & NR-7a [P2]**：扩展 `_detect_short_panel_sequence_steering` 纳入隐藏期退化候选（`incumbent_delta < -1e-4` 或 `LOCAL_TO_HIDDEN_ILLUSION` / `CONFIRMED_REGRESSION` 且零隐藏期采纳胜绩）；`train_standalone_model` 对所有触发 `ood_overfit_warning` 的序列模型（含内置训练器）强制运行 `eval_with_online_adaptation`；对 `uq_mean < -0.25` 自定义训练器输出 `catastrophic_custom_trainer_warning` 防止误记 `dead_end`；
  - **NR-2 [P1]**：在 `diff_policy.py` 与 `evolver.py` 为非在任 `beam_parent` 及垫脚石派生保留/合并在任 `memory/lessons.md`，在 `_inspect` 与 `classify_candidate_diff` 拦截无正当理由的大规模清零（`inc >= 4, deleted > 50%, cand < 3`）并置 `trivial_doc_edit_ok = False` / `bounded_lessons_only_ok = False`；
  - **NR-4 / NR-5 / NR-6 [P1]**：按 `template/model_tools.json` 声明的模型槽位将多制品 IPC 告警基线缩放至 `max(1.0, declared_model_slots) * 1.25`；在 `tools.py:_HOOK_RUNNER` 分离 `_real_stdout` 屏蔽用户钩子 `print()` 污染 JSON 并在 `hook_problems` 明确 `audit(summary, selection, files) -> list[str]` 契约；在 `_unimported_template_scratch_files` 等检查豁免扁平变体 `modules/` 与 `contract_test.py`；
  - **PF2-3 & PF2-5 [P1]**：统一 `_verified_pareto_modularize` 跨层条件、修正 `scaffold_module` 过时 `>= 30%` 文案、在 `harness/modules.py` 归一化 `scikit-learn`/`scikit_learn → sklearn` 别名；对极端近克隆兄弟（`share >= 0.95` 且 `corr >= 0.99` 且 `|Δ| < 0.005`）跨家族强制触发拦截。
- **WS-C · 经验手册因果不变量豁免、`gates.py` 跨层齐平、`antipatch.py` 收窄与 VOI 修错高亮**（`evolution/{playbook,loop,antipatch,evidence}.py`、`evaluation/gates.py`、`tests/ecogym/test_v44_wsc_playbook_gates_antipatch.py`）：
  - **NR-3 [P1]**：在 `playbook.py` 新增 `CAUSAL_INVARIANT_TAGS` 与 `is_causal_invariant_tag`，当组合失败候选通过反事实/主动控制探针且零探针退化时，豁免核心因果不变量标签免受 `overfit_trap` / `REFUTE` 精度归责（保持真正建模过拟合陷阱 100% 可反驳）；
  - **PF2-3 [P1]**：扩展 `gates.py:evaluate_pareto_modularize(..., new_module_lines=None)` 并接入 `loop.py`（`_active_predictor_modules_added_stats` 等），实现与 WS-B 比特一致的 `inc_l >= 500` & `new_module_lines >= 100 & lines_reduced >= 50` 统一真源，严格仅计非样板活跃模块且守恒全部硬门控；
  - **PF2-4 [P1]**：在 `antipatch.py` 新增 `_is_label_expr_pair_or_for_iter_tuple`，收窄 `ast.For` 与 `(str_literal, non_str_expr)` 内部标签元组检查，消除 `"event"` 独立误报；
  - **NR-5 & NR-7b [P1/P2]**：在 `evidence.py` `triage.md` 补全 `hooks/audit_submission.py` 三参契约，并新增 `collect_positive_voi_reprobe_episodes` 高亮 `delta_over_template > 0` 的在任 VOI 复探修错线索（仅透传可见/本地元数据，零隐藏期泄漏）。
- **WS-D · 文档实时里程碑刷新与 Colab V44 发行同步**（`README.md`、`docs/technical-appendix.md`、`CHANGELOG.md`、`reports/v42-v40-7runs-forensic-audit-2026-12-31.md`、`colab/*.ipynb`、`scripts/build_colab_release.py`）：
  - 严守科学完整性：主 `README.md` 已完结留出冠军总表保持零改动（`06:51Z` 后无新 `holdout_verified` 通过）；仅更新 4 路 V42 `10:12Z` 实时运行/在线留出里程碑（`v42_mc2_mode_a` G6b `0.3056` + 5 活跃模块 `570L`、`v42_gh1_mode_b` G2 `0.23084` `8/8` 正转入 `R=4` 在线留出、`v42_gh1_mode_a` G2 `0.22561` `9/9` 格正 + 首批真实 GH1 模块、`v42_mc2_mode_b` 快通解锁与 TabM 消融证实），在 `docs/technical-appendix.md`（`D0-V42`/`D5`/`E3`/`E4`）与法医审计报告第 7 节完整落账，并完成跨工作流接缝齐平（`evolver.py` 透传 `blend_stepdown_reason`/`blend_weight_curve` 与 `dry_obj_inv_failed` 在线适配守卫、`compare_suite`/`loop.py` 原生透传 `new_module_lines`、`antipatch.py` 修复 `if` 块内 `for` 标签元组回溯）与确定性 V44 Colab 发行包同步（`EXPECTED_SRC_SHA = cece072cdd1d`，`3,142` 项全量单测 + 6 项发布门控全绿）。

## ecogym 0.6.0（2026-12-31 V43 双账号 7 路 V40/V42 实跑法医审计、Mode B TSFM 基础设施全对齐与五大工作流根因闭环）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；继 V42（`f1ea3a6`..`25ff9a3`：T4 FP16 / 分块预热 / 无致盲经验手册 / 留出结算与 3,029 项单测）、`b1ba8c8`（`v2_disjoint` `ps=32` 精确门控对齐与动作掩码因果 FM 消融）与 `faa40e3`（解除 Mode B TSFM 代理层 6 项基础设施限幅）之后，对双 Google Drive 账号（`jiezhousmile` 4 路 + `zhinsist` 3 路）在 `2026-12-30 16:19 UTC` 之后的全部 **7 路实跑**（3 路 V40 `868a1f9` + 4 路 V42 `25ff9a3`）完成只读 SQLite 逐行法医审计，去重 5 类已闭环项（`AF-1..AF-5`），并通过 5 条文件隔离工作流（`WS-1..WS-5`）彻底闭合全部 5 项残余边界（`PF-1..PF-5`）与 7 项未解根因（`RC-A..RC-G`），同步升级主线文档与法医报告（全仓单测 **`3,100` 项**全绿，`EXPECTED_SRC_SHA = d3c2595cc91e`［`d3c2595cc91ee4bb18cb06dcb2542beb8f14ac102abbcb05a204199b8d607bc7`］）：

- **`faa40e3` · 解除 Mode B TSFM 代理层 6 项基础设施限幅**（`episodes/models/{broker,worker_main,catalog}.py`、`episodes/workspace.py`、`evolution/{evolver,pareto}.py`、`tests/test_v43_modeb_tsfm_parity_fixes.py`）：
  - 将协变量上限由 `10` 提升至 `32` 并实施活跃同行目标优先与全 NaN 死目标剔除；将 Chronos 单中位数 `q50` 升级为 `0.1..0.9` 九分位均值；以宽稳健毛刺守卫 + 独立 `fit_min` 非负零守卫取代过紧 `[p0.5,p99.5]` 裁剪；落地逐起点严格因果配对插补与 100%-NaN 省略、分段屏障感知漂移/锯齿滤波、T4 `including_emulation=False` 修正与 TiRex-2 完整对齐。
- **WS-1 · Mode B TSFM 批分组、分段 `valid_lengths` 裁剪与离线 TabPFN / HF 符号链接溯源**（`episodes/models/{worker_main,broker,catalog,sandbox_py,client_shim}.py`、`tests/ecogym/test_v43_ws1_tsfm_batch_segment_tabpfn.py`）：
  - **PF-1**：在 `worker_main._run_tsfm_batch` Chronos 分支按精确 `(past_keys, fut_keys)` 签名分组推理后散射回原索引，根治 `v42_mc2_b` 10 回合 HTTP 500（`All past_covariates must have same keys`），保持 `INV-1` 零跨起点耦合；
  - **RC-A**：为 `_build_dense_causal_windows` / `_build_sparse_causal_windows` 输出活跃段精确 `valid_lengths` 并透传至阶段/探针预热与批推理，根除 15 天分段面板 ~497 行前置 NaN 被插补为假中位数平台引发的稀释探针倒挂；升级 `tsfm_prep_version` 至 `10/11/12` 并隔离自定义 `future` 缓存键；
  - **PF-2**：为 `tabpfn_v2` 补齐 `repo_id="Prior-Labs/TabPFN-v2-reg"`，离线优先本地 `.ckpt`（兼容受限 HF 符号链接）并向 `sandbox_py`/`ecogym_train_sdk` 导出 `TABPFN_MODEL_CACHE_DIR` / `ECOGYM_TABPFN_CKPT_PATH`；修复 `host_catalog_hf_fallback` 符号链接统计（按 `(st_dev, st_ino)` 去重记录真实文件数与体积）。
- **WS-2 · 零进展 Shell 循环熔断、Mode B 二次方探针/棘轮加固与稳健去错平局采纳**（`episodes/{gateway,judge,tools,runner}.py`、`tests/ecogym/test_v43_ws2_runtime_loop_ratchet_probe.py`）：
  - **RC-D**：在 `_ToolLoopBreaker` 新增严格外生零进展 shell 轮次熔断（30/45 轮预警，无评估回合满 60 轮硬中止 `zero_progress_shell_loop`，已评估/进化器放宽至 120 轮），杜绝 `v42_gh1_a` 659 次 bash / 58.56M tokens 空烧并守恒 `INV-10`；
  - **PF-3**：`judge.py:_probe_quadratic_scaling_in_slot` 仅对纯 Python 拟合施加 `30s` 上限（Mode B 总墙钟封顶 `90s`）；`upgrade_ratchet_eval` 为 Mode B 提供 `180s` 升级宽限并在 `episode_finished` 记录结构化 `ratchet_upgrade_outcome`；
  - **RC-G**：`tools.py` 新增 `error_elimination_tiebreak`，仅当 `start_errors > 0` 且候选严格消除运行错误、非退化（`Δ >= -1e-4`）、全覆盖且探针不降时采纳稳健修复，保持常规 `0.003` 反噪门槛零放松。
- **WS-3 · `modules/` 归属同步与样板/僵尸拦截、纯 `pareto_modularize` 豁免、Track-2 列名不变性与反补丁去噪**（`harness/modules.py`、`evolution/{evolver,antipatch,experience,evidence}.py`、`tests/ecogym/test_v43_ws3_modules_antipatch_custom_invariance.py`）：
  - **RC-B**：新增 `_sync_workspace_ownership` 对齐所有宿主 MCP 写入归属（根治 4/7 路 `scaffold_module` root 只读）；导出 AST 归一化 `is_scaffold_boilerplate_impl`，在 `_inspect` 硬拒未改动样板与零调用死模块，并对已验真 `pareto_modularize` 豁免 `sig == ref_sig` 判重拦截；
  - **RC-C**：在 `dry_run_custom_trainer` 与 `train_standalone_model` 对 `trainer_source.py` 与 `model_def.py` 强制执行静态纯净度与黑盒双射列名置换不变性检验（`max_abs_diff <= 1e-6`），闭环拦截 Track-2 制品硬编码列名；
  - **PF-2 / RC-F / RC-G / PF-4**：`evolver.py` 统一查询 `acquire.classify_weight_execution_contract` 消除 `weights_sandbox_only` 矛盾；收窄 `antipatch.py` 内部字典/单位函数误报并在不变性严格通过时抑制 `schema_token_hardcoding`；`experience.py` 裁剪模块级常量关闭的死分支机制标签；`evidence.py` 在 `triage.md` 汇总白名单在任异常；低核主机（`cpu_count <= 4`）平滑扩展终检超时（`360s→540s`）。
- **WS-4 · 全硬件感知新跑并发、有原则 `seed` 逃逸、违约在任 `task_cap` 豁免与样板计分封堵**（`evolution/loop.py`、`service.py`、`evaluation/{suite,gates}.py`、`tests/ecogym/test_v43_ws4_hw_concurrency_seed_escape.py`）：
  - **PF-4**：新增 `recommend_hardware_concurrency` 综合 `cpu_count`/`ram_gb`/`gpu_tier` 约束**新跑（`ri=0`）与滚动**并发与最大裁判数（可由 `ECOGYM_FORCE_CONCURRENCY=1` 覆写），消除 2-vCPU + `c=8` 36% 超时抖动；
  - **RC-E**：新增 80/20 Bonferroni 拆分 `deterministic_template_beats_seed_agent`（仅将确定性候选模板与 `seed` 随机智能体回合配对检验，经蒙特卡洛验证严守 `INV-8` FWER `≤ 0.05` 与 `INV-3` 尺度不变）；零违约候选仅在 `task_cap` 检验中排除含诊断违约的在任回合（主套件 `Δ`/CI 完全不变）；
  - **RC-B**：`loop._count_active_predictor_modules_added` 接入 `is_scaffold_boilerplate_impl` 封堵样板模块误获计分。
- **WS-5 · Colab V43 发行同步与 SQLite 验真文档晋升**（`colab/*.ipynb`、`scripts/build_colab_release.py`、`README.md`、`docs/technical-appendix.md`、`CHANGELOG.md`、`reports/v42-v40-7runs-forensic-audit-2026-12-31.md`）：
  - **PF-5**：Colab 收官保活默认由 `6.0h` 降至 `0.25h`（15 分钟宽限，可配）并释放空闲 GPU 模型，同步 Cell 3/4 CPU 感知并发、动态版本横幅与 `v43` 确定性源码包；
  - **主线文档实证晋升**：在 `README.md` 与 `docs/technical-appendix.md`（新增 `D0-V42`、更新 `D4.2b`/`D5`/`E4`）晋升已完结的 **`v40_868a1f9_mc2_mode_a_cpu_c12`（`evo:6acc1bd3205b` / `1c6b0d12`）** 10/10 完结（训 `0.2243 → 0.3124`，首个 `319L` 活跃 `modules/segment_layout`）与 **`R=[4,4]` 独立留出 PASS ✅（`0.2806 → 0.3172`, `100%/100%/0%`, `15/15` 格正，`loaders/6` `B1_OOD_B 0.3689` 新高）**，如实归档 4 路在跑 V42 里程碑（标明 `RUNNING` / `exposures=0`），并新增 7 路全量法医报告。

## ecogym 0.6.0（2026-12-30 V41 V39–V40 六路实跑根因闭环：批量 OOF TSFM、增量 Mode A `modules/` 激活、分车道接力收缩与全量文档升级）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 1 路实时 V40 T4 自动滚动运行（R1）与 5 路 V39 长跑（R2–R6）的只读 SQLite 深度法医审计，针对 V40 实跑暴露的新 P0 GPU 争用与 V39 未解决的 0-模块/接力噪点/树超时根因，完成 3 条文件隔离工作流闭环重构并同步全部主线文档与图表：

- **V41-P0-1 · 批量 OOF TSFM、Broker 动态微批/公平调度、队列等待豁免熔断与二次方探针硬墙钟**（`episodes/models/{client_shim,broker,worker_main,artifacts}.py`、`episodes/{judge,module_runner,runner,workspace}.py`、`evolution/{evolver,pareto,experience}.py`、`tests/ecogym/test_v41_gpu_batch_and_probes.py`）：
  - 新增 `ecogym_models.forecast_tsfm_batch(model_id, history, spec, origins, ...)`，复用 `warmup_stage_tsfm` 缓存键与单次批量 `predict_quantiles` GPU 推理路径，将 `fit()` 折外 96 次串行调用压缩为单次 GPU 批处理；
  - `broker.py` 实现单起点并发 `forecast_tsfm` 的动态微批合并与跨会话公平轮转调度，防止冷缓存 `start_check` 风暴饿死在跑回合；严格区分队列等待超时与确定性模型/OOM 错误，队列等待绝不误触 `WarmupCircuitBreakerOpen` 毒化后续调用；
  - `judge.py:_probe_quadratic_scaling_in_slot` 增加包含 `model_tool_seconds` 的硬墙钟上限与纯 Python 耗时触发守卫，避免高速 Python Mode B 预测器在合成二次方探针中消耗 16–23 分钟无缓存 GPU 调用。
- **V41-P0-2 / P1-1 / P1-2 / P2-1 · Mode A `modules/` 增量激活、分车道接力收缩、比例不变性超时与高频探针归因**（`evaluation/gates.py`、`evolution/{beam,pareto,relay,loop,evolver,evidence}.py`、`episodes/module_runner.py`、`tests/ecogym/test_v41_modules_relay_invariance.py`）：
  - `gates.py` 将 `pareto_modularize` 门槛由单次 `-30%` 降至增量 `≥ 15%`（或向活跃 `scope="predictor"` 模块提取 `≥ 100` 行）并引入近并列模块化优先；`beam.py`/`pareto.py` 修复 `candidates == 2` 时 `names[2:]` 死代码并在 `predictor.py ≥ 500L` 且 `len(modules) == 0` 时激活 `modular_capability` 槽位章程；`evolver.py` 修正 `force_template_only` 提示并增加 `> 1000L` 零模块单文件膨胀守卫；
  - `loop.py`/`relay.py` 对 1-rep 随机 `agent_lane` 施加经验 SE 收缩并禁对纯文档/记忆编辑附加 `voi_shift` 加成，为无退化确定性 `fast_track` 胜者保留低成本决赛验证通道，并在 `check_candidate` 拦截弱模板期纯 `memory/lessons.md` 提案；
  - `module_runner.py:run_schema_renaming_invariance_probe` 将硬编码 `15.0s` 超时升级为 `45–60s` 比例缩放超时（解除 `fit_len>=320` 对合法 sklearn 树集成的误杀）；`evidence.py` 在 `triage.md` 增加跨任务 `≥ 50%` 高频失败探针汇总，`evolver.py` 为稀疏站点提供有界小样本塌陷缓冲。
- **全量 V39 突破结果同步至文档与图表**（`README.md`、`docs/technical-appendix.md`、`CHANGELOG.md`、`docs/images/{panel-overview.png,panel-generations.png,panel-versions.png,src/fig7.html,src/fig8.html,fig7-latest-benchmark-comparison.png,fig8-latest-pareto-frontier.png}`）：
  - 晋升严格同口径 `HEAD 423be42+` 温室 **V39 Mode B（`evo:f36b0d8fabc4` / `e1ac97999a`）** 训 `0.3232`（纯模板 `0.3285`）/ **首次独立留出通过 `0.2926`（`+0.1072`）** / 全 10 `0.3171`，升级 **V39 温室 Mode A CPU（`evo:113afc6e2e07` / `722724e410`）** 至 10/10 代完结 **`0.2654`**（7 次采纳、`7/8` 胜专家、`#1` 静态可行反超 `Control_Ridge 0.2530` 与 `TabM 0.2510`）并将其 2× Retina 高清面板截图替换进 `README.md`，同时增补微宇宙 `@2` **V39 Mode B 首次双 CUDA 留出通过 `0.3295`（`+0.0864`）**、**V39 Mode A 留出 `0.3264`（`100%` pr/AC）** 与 **NEON 首次 Mode A 采纳 `+0.0706`（纯模板 `+0.0789`、`8/8` 正、`100%` pr/AC）**，并在附录 D 新增 V39 五路完整法医账本与逐任务实测表。

## ecogym 0.6.0（2026-12-30 V40 24h 自动接续滚动、K=2 留出统计功效重构、解耦流式补偿与 Mode B 安全真源）

包版本保持 `0.6.0`；提交链 `ff85a72` → `09037f3` → `e9ecf0a` → `868a1f9` → `33fd208`（`src_sha256 = 390cfa157760`，新增 3 套专项回归测试 `test_v40_{rollover_and_loop,stats_holdout,runtime_modeb}.py`）：

- **24h 预算与幂等自动接续滚动（`loop.py`、`service.py`、`fold.py`、`colab/*.ipynb`）**：上线 `ECOGYM_COLAB_MAX_HOURS` 24h 跨会话幂等自动滚动（`Service.reconcile_rollovers` 单一真源、`rollover_index`/`remaining_generations` 继承、`Service.close()` 安全回收 `_rollover_threads`、阻止连续无候选熔断 `consecutive_no_candidates_circuit_breaker` 空转）。
- **统计功效与门控重构（`evaluation/suite.py`、`evolution/{relay,verify,loop}.py`、`gates.py`）**：落地 `K=2` 固定任务分层留出设计与 `C>=8` 默认 `R=4` 复本（共享 `resolve_holdout_target_repeats` 预留对齐）、偏态枢轴-`t` CI + 相关 Westfall-Young max-T FWER（零方差确定性帕累托轮解析 80/20 回退）与事前兄弟剪枝，解决 20 孔左偏分布导致的假阴性阻断。
- **运行时解耦补偿、网关 429 重试与 Mode B 安全真源（`episodes/{gateway,outcome}.py`、`episodes/models/{broker,policy_contract,worker_main}.py`、`evolution/{antipatch,evidence,evolver,experience}.py`）**：将硬停顿（`600s`）与 SSE 限速（`600s`）解耦为 `1200s` 补偿并引入 `not has_passing` 外生饥饿守卫；上线槽位释放式预响应头 `429` 重试与 `_filter_crashed_session_candidates`；收敛 `policy_contract.evaluate_artifact_inference_safety` 单一真源；修复 `min_passing_compliance_margin` 误报、稀疏站点 `_zero_skill_cell_collapse_split` 死锁与 `host_catalog_hf_fallback` 溯源记录，并同步 V40 Colab 发行模板。

## ecogym 0.6.0（2026-12-30 V39 五路长跑基线检查点：零 `exit=0` 误杀、真 Schema 抗补丁与三路独立留出验收突破）

包版本保持 `0.6.0`；检查点提交 `048455d`（`src_sha256 = 8667fcac5cd8`，涵盖 44 文件及 `test_v39_p0_gates_gateway_invariance.py` / `test_v39_p1_p2_modeb_loop_modules.py` 两套专项回归，全仓 2,901 项单测通过）：

- **P0 根治**：落地 `calibration_pre` 单任务否决与冷启动溯源；根治 `exit=0` `infra_failed` 误杀（实跑 5 路 378 回合达成 **`infra_failed=0, exit0_infra=0`**）并收敛单 AIMD 限流与 `noop_hard_errors_emitted`；对齐快通确定性优势与 `trivial_doc_edit`；将 `target_covariate_pairings`、`fit_len>=320` 与规范 Mode B 桩接入黑盒列名置换不变性探针并加固 `antipatch.py`（5/5 优胜模板零硬编码异味）。
- **P1/P2 与实跑验证**：升级生命周期留出预留与链式 Gen-0 波次规划、Mode B `dry_run_solver` ABI 预检 / 通配符 `"*"` 编译 / `dry_run_custom_trainer`、懒惰在任模板探针预热与 `pareto_modularize` 路径；实跑直接产出温室 `HEAD 423be42+` Mode B 首次留出通过（`0.2926`）、微宇宙 `@2` Mode B 首次双 CUDA 留出通过（`0.3295`）、微宇宙 `@2` Mode A 10/10 完结留出通过（`0.3264`, `100%` pr/AC）及 NEON 湖泊首次 Mode A 正式采纳（`+0.0706` / 模板 `+0.0789`）。

## ecogym 0.6.0（2026-12-28 V38 六路实跑法医审计全链路第一性原理根因重构与双模式加速闭环）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 V32–V37 六路长跑深度法医审计（涵盖 GH1 / MC2 / Lake1 的 Mode A 与 Mode B 实跑），通过 5 条文件隔离工作流（WS-1..WS-4 Wave 1 并行底座 → WS-5 Wave 2 进化器全链路集成、跨缝收口、集成验证与 `v38` 发行同步）及对抗验证加固，彻底根治全部 P0-1..P0-3 与 P1-1..P1-2 架构级根因，完成全仓 **2,868** 项单测闭环与确定性 `v38` Colab 发行同步：

- **WS-1 · 计数感知分桶探针门控、确定性模板探针基线覆盖、Pareto 运行时加速采纳与接力负 EB 留存**（`evaluation/{gates,probes,suite}.py`、`evolution/relay.py`、`tests/ecogym/test_v38_gates_and_relay.py`）：
  - `gates.py` 引入计数感知分组主动控制（AC）探针门控：当某分组 AC 探针总数 `N >= 16` 且全局 AC 总体不退化时，允许严格单探针翻转容忍 `max(tol, 1/N + 1e-6)`，消除高探针密度边界抖动误杀；同时支持 `ac_screen_jitter_tol` 与 `overall` 抖动容差解耦；
  - 对 `template_only` 候选自动采用确定性在任模板探针基线 `incumbent_template_probes` 替代随机内循环样本的通胀/噪点探针分，消除“快通道候选与随机在任错口径比较”的结构偏差；
  - 新增 Pareto `pareto_speedup` 采纳路径（加速比 `>= 2.0×` 且在任慢模板 `>= 30s`、技能无回撤且满足全部探针/违约门控），按严格词典序 `adoption_reason_rank` 排在 `improved` 之后；
  - `probes.py` 新增 `summarize_probe_compliance_margins()` 计算逐探针合规裕度与 `0.80..0.95` 临界告警列表；`relay.py` 修复负 Empirical-Bayes（EB）阶段偏移清零问题，并在 `RelayFinalistSelection` 中暴露 `crosscheck_candidates` 标记未在末阶段验证的 S1 优胜者。
- **WS-2 · TSFM 零拷贝阶段缓存与预热合并、网关合成空操作硬拒收与自适应 AIMD 并发控制**（`episodes/models/{client_shim,broker}.py`、`episodes/gateway.py`、`tests/ecogym/test_v38_runtime_tsfm_and_gateway.py`）：
  - `client_shim.py` 新增进程内 `_TSFM_STAGE_DENSE_CACHE` 稠密数组阶段缓存，`broker.py` 实现零拷贝阶段描述符缓存与同阶段并发 `warmup_stage_tsfm()` 请求合并，彻底消除多起点重复反序列化与 GPU 预热风暴；
  - `gateway.py` 硬拒收上游合成空操作响应（零工具调用且空回复），并落地 `AimdConcurrencyController` 动态调节在途并发窗口，平滑吸收 429/5xx 尖峰同时保活高吞吐。
- **WS-3 · 真 Schema 双生不变性探针、归因规范序列化与精准反补丁检测、诚实剪刀差与常驻 `modules.md` 指南**（`episodes/module_runner.py`、`evolution/{experience,antipatch,evidence}.py`、`evolution/evolver.md`、`tests/ecogym/test_v38_v37_fixes_and_evidence.py`）：
  - `module_runner.py:run_schema_renaming_invariance_probe(..., reference_schema=...)` 支持动态注入当前套件真实列角色/配对/时距 Schema 构造双生重命名世界，从根源封堵旧合成双生漏检的活跃套件列名正则/下标硬编码；
  - `experience.py` 补充 `HypothesisSpec.from_mapping/to_mapping` 规范往返、区分硬门控阻断增益 `HARD_GATE_BLOCKED_GAIN`、在 `summarize_screen_batch` 输出 `gain_concentration` 并以括号感知 `_parse_inline_list` 修复嵌套列表解析；
  - `antipatch.py` 为合法可选导入 `try/except ImportError` 守卫豁免 `silent_fallback_swallow` 误报，支持 `schema_tokens` 全列硬编码检测、否定感知症状正则防冠军误报与单一真源 `format_attribution_enum_reference()`；
  - `evidence.py` 修复 `_scissors_divergences` 抑制弱基线/无退化伪剪刀差并显式打印绝对分，**常驻**渲染 `evidence/modules.md` 脚手架指南与合法枚举；`evolver.md` 收敛至 `3,864` 字符区间。
- **WS-4 · 分车道接力赛马、全套件均衡在任池化、异常值稳健 Rule 3b / VOI 预探针、Gen-0 跨运行复用与自适应留出预留**（`evolution/loop.py`、`tests/ecogym/test_v38_loop_orchestration.py`）：
  - 落地按候选分车道双层接力（`_partition_relay_stage_lanes` 将 `template_only` 与非模板壳变更分流至确定性快通道 vs 配对智能体车道并统一排序归并）；
  - `_unbiased_incumbent_pool_entries` 强制全套件覆盖均衡（`require_suite_balanced=True`），阻断半套件接力子集污染外循环全套件门控，同时保留同阶段接力基线与缺口补齐；
  - 升级外循环 `auto_fast_track`：异常值稳健 Rule 3b VOI、强模板对称非退化校验、探针阻断停滞识别及 24-ep 重置前的 4-ep 在任 VOI 预探针；
  - 新增 Gen-0 跨运行安全复用（匹配 `(harness_digest, task_id, bench_digest, model_tools_digest)`）、分模式 `estimate_upcoming_round_seconds`、基于 `p90` 延展时长的自适应 `compute_holdout_verify_reserve_seconds` 及末阶段 S1 优胜者交叉验证钩子 `_crosscheck_unverified_s1_finalists`。
- **WS-5 · `evolver.py` 全链路集成、O(1) 摘要绑定 `collect()`、`scaffold_module`、`calibration_pre` 塌陷门控、Mode B 根治、Colab `v38` 与端到端集成测试**（`evolution/{evolver,loop}.py`、`evaluation/{gates,suite}.py`、`scripts/build_colab_release.py`、`colab/*.ipynb`、`tests/ecogym/test_v38_integration.py`）：
  - **真 Schema 不变性 + 全列反补丁 + `check_candidate` 增益集中度**：在 `_inspect`/`check_candidate`/`screen_templates` 动态提取套件 `reference_schema`（零领域硬编码）与全列 `schema_tokens`（targets + exogenous + actions + pairings），并在 `check_candidate()` 同步输出 `gain_concentration` 与集中风险提示；
  - **Mode A `modules/` 激活**：在 `EvolverTools.catalog()` 新增 `scaffold_module(candidate, module_id, kind, scope, root_cause_class, summary, overwrite=False)` 生成并通过预校验的 `modules/<id>/{module.toml,impl.py,contract_test.py}`；`brief()` 常驻指向 `evidence/modules.md` 并在在任 `predictor.py > 500` LOC 时给出非阻塞模块化建议（注明 `scope="predictor"` 保持快通道）；
  - **`calibration_pre` 塌陷硬门控 + 静默运行错误快败 + 主动控制探针零 0.10 遮蔽**：在 `check_candidate` 拦截严重早折塌陷（`pre_gain < -0.03` 或健康在任下 `uq - pre > 0.15`）；静态与动态插桩检测 `predictor.py` 中被宽泛 `except Exception:` 吞噬的 `NameError`/`TypeError`/`AttributeError`（完整豁免合法可选导入守卫）；取消 `screen_templates` / `check_candidate` 对主动控制探针退化的 `0.10` 抖动遮蔽（`ac_screen_jitter_tol=0.0`）并在两者中透传 `borderline_probes` / `min_compliance_margin`；
  - **Mode B P0-3 四项根因与 Mode A 笔记隔离**：① `collect()` 与 `validated/<name>` 回滚经基于 pre-normalize 不可变快照的摘要键实现 O(1) 校验（避免 360s 重复 `_inspect` 超时且免疫并发写篡改）；② `train_standalone_model` 解耦成功预算与单代失败上限（`max(3, model_max_trains_per_gen)`）并将 `_record_model_telemetry` 移入 `finally:` 块杜绝失败耗时漏计；③ 冻结权重触发 `ood_overfit_warning` 时自动追加 `eval_with_online_adaptation`（调用 `adapt_artifact_on_history` + `apply_artifact_calibration`）评估在线重校准后收益；④ `download_model_weights` 下载前预检配套库是否与受保护 `torch` ABI 冲突；⑤ `note()` 严格仅在 `model_context is not None` 时附加 Mode B 作用域标签，杜绝污染纯 Mode A 运行；
  - **跨工作流接缝、对抗验证加固、Colab `v38` 12h L4 守卫与全仓验证**：`suite.py` 与 `loop.py` 完整贯通 WS-1 全部新门控参数与 `pareto_speedup` 排序；修复 4 项跨缝 P1 与 2 项 P2 加固（`_crosscheck_unverified_s1_finalists` 仅对快通候选执行模板交叉验证并保留非模板工作流 S1 优胜者、`select_finalists`/`_promote_relay_finalists` 严格隔离分道快通与随机智能体在任探针基线、`_aggregate_probe_summaries` 与 `summarize_probe_compliance_margins` 对齐 `min_margin`/`min_compliance_margin`、`evaluate_candidate_gates` 对部分 `incumbent_template_probes` 逐任务回退合并至 `incumbent_probes`、`_dir_tree_digest` 为符号链接写入显式 fail-closed 哨兵以防 O(1) `collect()` 绕过、`train_standalone_model` 以 `finally:` 守护自动评测中断遥测并杜绝重复计费）；`scripts/build_colab_release.py` 升级 `DEFAULT_RELEASE = "v38"` 并在 Mode B Cell 4 增加 `ECOGYM_COLAB_MAX_HOURS > 11.0` 的 12h L4 抢占守卫（支持 `ECOGYM_COLAB_ALLOW_OVER_11H=1` 显式放行）；新建 `tests/ecogym/test_v38_integration.py`（15 项端到端集成与加固测试）并完成全仓 6 项发布门控验证：`make test`（**2,868 项单测全部通过，0 失败 / 0 错误**）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`tests/ecogym/test_layers.py` 与 `test_generalization_invariants.py`（全部通过）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`scripts/build_colab_release.py --check`（`v38` 确定性源码包、6 变体笔记本与核心纯净度 0 违约全部通过）。

## ecogym 0.6.0（2026-12-27 V37 Mode A 可复用代码能力模块与强制根因归因反“打补丁”进化闭环）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；在完整守护 Mode A/Mode B 边界与 V31 反 Goodhart 分层门控原则的前提下，通过 3 条文件隔离工作流（WS-1 运行时底座 → WS-2 归因/反补丁/VEEL → WS-3 进化器全链路集成与发布）原生为 **Mode A（纯 CPU Harness 进化，Mode B 自动继承）**引入一等**代码规则与功能能力模块（`modules/`）**与**根因归因 → 可泛化能力抽取 → 反“打补丁”验证**闭环，并完成全仓 **2,766** 项单测闭环与确定性 `v37` Colab 发行同步（完整设计见 [`docs/v37-mode-a-modules-and-attribution.md`](docs/v37-mode-a-modules-and-attribution.md)）：

- **WS-1 · Mode A 代码能力模块运行时、沙箱 MCP/审计执行与黑盒列名置换不变性探针**（`harness/{modules.py,__init__.py}`、`episodes/{module_runner.py,judge.py,tools.py,runner.py,workspace.py}`、`service.py`、`tests/ecogym/test_v37_harness_modules.py`）：
  - 新建 `harness/modules.py`（L7，纯 stdlib + `kernel`），定义 `ecogym.module/1` 清单规范（6 类能力 `rule_engine`/`transform`/`calibrator`/`constraint`/`diagnostic`/`audit_rule`、4 类作用域 `predictor`/`agent_tool`/`shared`/`audit_rule`、9 类根因枚举 `[attribution]` 与 `[contract]` 严格解析），实施 Mode A AST 纯净度校验（严禁 `ecogym_models`/深度学习/网络/子进程/`ctypes`/`pickle`/动态 `eval`/`exec`/宿主绝对路径）与模块零目标词干泄漏检查（`min_distinct=1`）；
  - `Harness.install()` 将 `modules/` 只读挂载至 `episode_root/harness/modules/` 并经 `materialize_modules_package()` 为 `predictor`/`shared` 模块自动物化自包含 `harness_modules/` 包（导出 `list_modules()`、`get_module()`、`invoke()`）；`tools.snapshot()` / `starting_program()` / `judge._fresh_copy()` 自动同步只读 `harness_modules/`，确保洁净重写不丢失且防篡改、封存评测 100% 自包含；
  - 新建 `episodes/module_runner.py`（L8），在 `confine_program()` 离线沙箱内提供 `run_module_contract_tests`、`run_sandboxed_module`（动态暴露给内循环 `EpisodeTools` 的 `list_modules`/`run_module` MCP 工具）、`run_audit_rule_modules`（接入 `_audit_submission`）与黑盒双世界列名置换不变性探针 `run_schema_renaming_invariance_probe`（`max_abs_diff <= 1e-7`）；`episodes/runner.py` 采集 `module_telemetry`（调用/报错/预测程序静态使用）写入 `episode_finished`，`service.py` 暴露 `modules` 元数据。
- **WS-2 · 强制根因归因 `HypothesisSpec` v2、非阻塞补丁异味预警、增益集中度遥测与 `evidence/modules.md`**（`evolution/{antipatch.py,experience.py,evidence.py,pareto.py,evolver.md}`、`docs/v37-mode-a-modules-and-attribution.md`、`tests/ecogym/test_v37_attribution_and_antipatch.py`）：
  - 新建 `evolution/antipatch.py`（L9，纯 stdlib），提供非阻塞 AST 补丁异味检测 `analyze_patch_smells`（按 `added_lines` 增量过滤，覆盖 `schema_fingerprint_branch`、`literal_horizon_ladder`、`silent_fallback_swallow`、`single_stem_branch`）、跨任务/跨组增益集中度遥测 `compute_gain_concentration` 与 V37 归因完整度校验 `validate_attribution_fields`；
  - 扩展 `experience.py:HypothesisSpec` 与 `PROPOSAL_FRONTMATTER_TEMPLATE` 支持四步归因链（`observed_failure` / `root_cause_class` / `root_cause` / `generalizable_capability` / `capability_form` / `why_not_patch` / `transfer_scope`，100% 兼容历史 V36 提案），在 `attribution_ledger.md` 与 `experience_bank.md` 汇总按载体形态与根因类别的采纳/隐藏期迁移统计；
  - `evidence.py` 新增 `render_modules_evidence` 并仅在在任 Harness 含 `modules/` 时生成 `evidence/modules.md` 与 `overview.md` 入口（零 legacy 膨胀）；同步升级 `evolver.md`（`3,818` 字符，位于 V31 目标区间）与 `pareto.py` 算子提示词。
- **WS-3 · 进化器全链路集成、分作用域快通策略、端到端验证与 Colab `v37` 发行同步**（`evolution/{diff_policy,evolver,loop,verify}.py`、`pyproject.toml`、`MANIFEST.in`、`scripts/build_colab_release.py`、`colab/*.ipynb`、`README.md`、`docs/technical-appendix.md`、`tests/ecogym/test_v37_integration.py`）：
  - `diff_policy.py` 扩展 `DiffClassification`（`modules_changed`/`module_paths`/`module_scopes`）与 `is_fast_track_template_only_changes`：将 `modules/` 作为一等层级（永不误归类为平凡文稿），仅当改动局限于 `template/` + `scope == "predictor"` 模块（及受限文档更新）时保留快速通道，凡增删改 `agent_tool`/`shared`/`audit_rule` 模块一律标记 `substantive_non_template_diff=True` 并路由至配对内循环智能体评测；
  - `evolver.py` 将 `"modules"` 纳入 `LAYOUT`、在 `reset_candidate(scope="template")` 保护 `modules/`（`scope="full"` 完整重置）、在 `_inspect`/`check_candidate` 接入硬不变量（`validate_modules` + 沙箱 `run_module_contract_tests` + 黑盒 `run_schema_renaming_invariance_probe`）与非阻塞软预警（增量 `analyze_patch_smells` + `hypothesis_warnings(..., require_attribution=True)`）、在 `screen_templates` 输出 `gain_concentration` 遥测与单任务补丁集中提醒，并同步更新 `brief()`（按需指向 `evidence/modules.md`）与 `evolver_follow_up()`；
  - `loop.py` 与 `verify.py` 全路径透传 `module_telemetry` 至 `evidence/modules.md`，并在 `_fast_track_templates`、`_template_direct_look`、`_extract_template_direct` 中经 `snapshot(..., harness_modules_dir=...)` 自包含物化 `harness_modules/`；更新 `pyproject.toml`/`MANIFEST.in` 打包规则与 `scripts/build_colab_release.py`（`DEFAULT_RELEASE="v37"`，将 `harness/modules.py` 纳入 `CORE_PURITY_EXTRA_FILES`）；
  - 对抗验证加固（P0/P1/P2 全项闭环）：`_warm_incumbent_evals()` 同步物化 `harness_modules/` 并将全仓模板缓存/前沿/跨代查找统一至 `_effective_template_digest()`（无模块时 100% 保持原 `template_digest()` 哈希一致）；仅改 `modules/` 同样强制触发局部塌陷、超时/二次方、多时距混叠、未来敏感性与黑盒完整性硬门控并输出 `cache_hit`，仅改辅助 `template/*.py`（`ecotk/backtest.py` 除外）亦强制触发黑盒列名置换不变性探针；`_run_episode()` 传入宿主只读 `harness.root / "modules"` 并对安装副本目录加 `0o555`/文件 `0o444`；`harness_modules/__init__.py` 隐藏 `importlib`/`json`/`Path` 并加固 Mode A AST 纯净度校验（封禁 `builtins`/`sys`/`os`/私有 `_*` 标准库/通配符与越级相对导入/动态 `open` 与 `Path` 写方法/受限 `from harness_modules import`）；`screen_templates` 与超时打捞完整支持变体本地 `variants/<v>/modules/`；`module_runner.py` 统一按包加载 `harness_modules.<id>.<stem>` 并对齐递归 `.py` 子包物化；`evidence/modules.md` 严格按在任 `incumbent.digest` 过滤遥测并区分快通道与内层 episode 观测；`EpisodeTools.catalog()` 按需暴露 `run_module`、`trajectory.py` 兜底回放支持 `harness_modules_dir`；
  - 全仓验证：`make test`（**2,766 项单测全部通过，0 失败 / 0 错误**）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`tests/ecogym/test_layers.py` 与 `test_generalization_invariants.py`（全部通过）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`python3 scripts/build_colab_release.py --check`（`v37` 确定性源码包、6 变体笔记本与核心纯净度 0 违约全部通过）。

## ecogym 0.6.0（2026-12-27 V36 四路实跑根因闭环重构：TSFM 动作掩码批量预热、多工池化与硬墙钟、池化单调编译、双层接力与全链路遥测）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 V35 后的 4 路真实运行深度法医审计，通过 4 条文件隔离工作流完成全部 6 项已证实根因的第一性原理闭环重构，并完成跨工作流接缝修复、`tests/ecogym/test_v36_integration.py` 集成验证、全仓 **2,725** 项单测闭环与确定性 `v36` Colab 发行同步：

- **WS-1 · TSFM 动作掩码批量预热、有界多工池化、硬 `wall_deadline` 与在线因果重校准**（`episodes/models/{broker,client_shim}.py`、`episodes/judge.py`、`tests/ecogym/test_v36_broker_tsfm_pool_wallclock.py`）：
  - `client_shim.forecast_tsfm` 新增 `mask_future_columns` / `mask_future_roles`，`broker.handle_judge_call` 自动检测全 `NaN` 列掩码与丢列子集并路由至单次批量 `warmup_stage_tsfm()` / `warmup_probe_tsfm()`（100+ 起点仅 1 次 GPU 批预热 + O(1) 内存命中，动作反事实探针零额外 GPU RPC，非动作环境探针保持精确），新增 `tsfm_batch1_storm`（`>16` 次未命中动态 batch-1）结构化诊断告警；
  - 将单例 `_worker`/`_gpu_worker` 替换为受 `gpu_governor()` / `cpu_model_governor()` 约束的有界 `_ResidentWorkerPool(lane, max_workers)`，实现无状态并发执行、有状态句柄严格 `worker_idx` 亲和与干净回收；
  - 全链路贯通严格单调时钟 `wall_deadline`（`time.monotonic()`），将默认 `max_tool_extension` 封顶至 `min(total_seconds, 1200.0)`，跨 `yield_slot` 重取传播外部取消信号，并在超限时立即中止并跳过冗余 `judge_steady` 重评；
  - 在 `ecogym_models` 新增并导出 `adapt_artifact_on_history()` 与 `apply_artifact_calibration()`：经严格因果 `predict_artifact_prefix_oof`（尊重 `segment_id`）拟合非负斜率（`a >= 0`，可证保单调）岭收缩仿射重校准器，并在分块 CV 中以“严胜持续基线 + 严胜常数折均值 + `a > 1e-6`”双重门控自动对无信号/反相关制品清零权重。
- **WS-2 · 池化 GBDT `universal_sign` 单调编译、非对称并集目标留存与短面板可行性守卫**（`episodes/models/{worker_main,policy_contract,tabular_features,sequence_features}.py`、`tests/ecogym/test_v36_modeb_policy_and_features.py`）：
  - 在 `_fit_tabular_estimator` 中为多目标池化 GBDT / 线模（`lightgbm`/`xgboost`/`catboost`/`builtin_ridge_mlp`）编译一致符号列 `universal_sign` 至 `monotone_constraints`（经 `kept_cols` 精确映射，冲突或部分无约束列保持 `0` 闭环失败；原生 PyTorch `tabm`/`realmlp` 保留完整逐目标头）；`policy_contract.build_tabular_policy_proof` 如实认证一致符号并继续对非对称/冲突保持 `enforced=False`；
  - `tabular_features.build_tabular_train_dataset` 在非对称多目标套件（如 5/4 目标）保留完整并集 `target_onehot_names`（消除第 5 目标 `[0,0,0,0]` 全零编码，同时保持跨域无共享目标列的列无关纯净度），`sequence_features` 经 NaN 掩码通道保留并集多变量目标；
  - 新增 `sequence_features.check_sequence_panel_feasibility()` 并接入 `worker_main._fit_sequence_estimator`（在 `import torch` 前）：对可压缩短分段面板自动钳位 `effective_lookback`，对不可行面板（`usable_windows < 64` 或 `effective_lookback < 4`）快速抛出结构化 `short_segmented_panel` 错误。
- **WS-3 · Mode B 进化器守卫、墙钟与智能重试、加速-ZVP 完整、双层接力、留出双复本与 Colab `v36`**（`evolution/{evolver,loop,verify}.py`、`scripts/build_colab_release.py`、`colab/*.ipynb`、`tests/ecogym/test_v36_evolver_relay_scaling_verify.py`）：
  - `train_standalone_model` 对探针套件无控制约束请求零开销快速拦截，调用 WS-2 `check_sequence_panel_feasibility` 做短面板预检，落地 OOD / `pre->uq` 泛化门控（`pre - uq > 0.08` 封顶 `recommended_blend_w <= 0.25`）并向进化器暴露在线因果重校准工具；
  - 统一 `EvolverTools._monotonic_wall_deadline` 透传、按阶段预算比例缩放快筛超时（`min(base_cap, max(60s, 0.25 * budget))`）、Mode B 无预热慢模板快速失败；`loop._run_evolver_session` 在 `(model_tool_seconds + screen_seconds) >= 0.35 * budget` 时抑制盲目 `high->low` 超时重试，并在丢弃超时会话前闭环打捞磁盘已验证洁净候选；
  - 全链路保留 `_verified_runtime_speedup`（`>=2x`）并免于随机轮 ZVP 克隆，在 Relay Stage 1 前预过滤非加速零壳 100% 比特等价空操作（`pre_relay_zvp_noop`）；修复 `_relay_template_keep_rate` / `_recent_template_keep_rate` 排除超时回退、将 `voi_reprobe` 的 `probes_healthy` 统一收口至规范 `evaluate_probe_gate`；
  - 落地双层接力快筛（模板/受限文档阶段确定性快筛、壳层修改阶段与外循环保持随机）、解析波次下界 `estimate_upcoming_round_seconds`、留出验证 `verify_holdout(..., repeats=2)` 与波次预留对齐、`model_tool_seconds` 全链路聚合，并同步 Colab `v36`（Mode B 多阶段 `evolver_minutes=75.0`）。
- **WS-4 · 探针失败明细可见性、`wall_deadline` 透传、`model_tool_seconds` 全路径遥测与慢流稳态补偿**（`episodes/{tools,runner,gateway}.py`、`tests/ecogym/test_v36_runtime_telemetry_and_gateway.py`）：
  - `summarize_local_probes` 与 `evaluate_local` 修复 `elif -> if` 截断并完整呈现 `failed_horizons`、`reason` / `zero_floor_violation` 与 `failed_horizon_reasons`（与 `workspace.py` 对齐）；`EpisodeTools._wall_deadline` 转换单调时钟并透传至全部内循环裁判/探针路径（保留超时后 `check_open=False` 棘轮免截断）；
  - `EpisodeTools.model_tool_seconds` 精准累计本地裁判/预折/探针 GPU 耗时（排除缓存命中与未执行内联探针超时桩重复计费），`runner.py` 在全部 3 条退出路径的顶层 `episode_finished` 与 `stats` 同步上报 `model_tool_seconds`、`local_model_tool_seconds`、`scored_model_tool_seconds`；
  - `gateway.py:_ThroughputTracker` 引入跨调用单调 P75 高水位锚点与名义下限 `THROUGHPUT_NOMINAL_FLOOR_TPS=16.0`（触发阈值 `12.0 tok/s`），自首通全局退化慢流 HTTP-200 即生效补偿且对正常长输出与健康模型严格补 `0.0s`。
- **全仓跨工作流集成修复与验证闭环**：
  - 合并 WS-1..4 后全量回归捕获并从根因修复 4 项跨工作流接缝：`evolver.py` 兼容 `TRAINER_CATALOG[...].default_params` 不可变元组、`_screen_seconds_total` 最小构造守卫、`_inspect` `_judge_template` 可选 `wall_deadline` 过滤与子秒级测试预算上限保真，`evidence.py` 将 `inference_track`/`device_used`/`action_policy_enforced` 置入诊断优先键并跳过 `_` 内部私键防挤出 `model_artifacts.md`；同步遗留单测 `test_v14_evolution_fixes.py`（并集 `target_onehot_names`）、`test_v17_evolver_relay_and_modeb_fixes.py`、`test_v31_loop_relay_holdout.py`、`test_v31_ecotk_models_and_colab.py`、`test_v35_modeb_service_colab.py`，并新增跨工作流集成套件 `tests/ecogym/test_v36_integration.py`；
  - 全仓验证：`make test`（**2,725 项单测全部通过，0 失败 / 0 错误**）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`tests/ecogym/test_layers.py`（通过）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`python3 scripts/build_colab_release.py --check`（`v36` 确定性源码包、6 变体笔记本、核心纯净度与 AST 全部通过）。

## ecogym 0.6.0（2026-12-27 V33–V35 全仓第一性原理架构重构、物理零泄漏加固与跨工作流集成验证）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；在 V30–V32 基础上连续推进 **V33（行为差异 ZVP、Mode B 执行契约与内循环弹性）→ V34（微宇宙切分与零底探针、早折退化校准与冷启动治理）→ V35（五大工作流第一性原理根因重构、删除补丁债与全仓 2,670 项单测闭环）**，同步生成确定性 `v35` 源码包与全部 6 变体 Colab 发行模板：

> **重要兼容性与默认配置说明（V35）**：
> 1. **微宇宙 `@2` 物理零泄漏切分修订与历史可比性变更**：V35 彻底消除了 `B1_POOLED`（4 孔）与 `B2_POOLED`（16 孔，40%）可见阶段（`calibration_fit ∪ calibration_uq`）向 `OOD_A.model_selection` 的双向训练内跨任务物理孔泄漏，在 `task/isolation.py` 新增第 4 项硬校验强制 `(fit(A) ∪ uq(A)) ∩ ms(B) == ∅`，并将 `LOADER_VERSION` 升级至 `"ecogym.loaders/6"`（连同 `loader_fingerprint` 缓存失效）。**V35 起 `@2` 套件的微宇宙分数与历史 V21–V34 `@2` 实跑不可直接跨版本混比**。
> 2. **Mode B 预训练默认口径**：框架核心库（CLI / `EvolveConfig` / `ModelToolsConfig` / DSH 插件）保持 **`model_pretrained_enabled=False`**（默认零预下载、按需动态获取）；**Colab Mode B GPU 发行模板**（`colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb` 及其 `dist/v35_notebooks/` 变体）则显式预设 **`model_pretrained_enabled=True`**，开箱支持已配置基座探索。

- **V33 · 行为差异 ZVP、Mode B 执行契约、克隆双生封堵与内循环弹性**（`evaluation/suite.py`、`evolution/{loop,relay,evolver,beam}.py`、`episodes/{gateway,runner,tools,models/*}.py`）：
  - 引入基于行为差异的零方差配对（ZVP）、末代 VOI 快通、统一 FWER 帕累托与小样本 Bootstrap、冷启动束搜索与接力检查点；
  - 落地 Mode B 执行契约、规范 HF 缓存与 `revision_aliases`、单调头与多尺度体制解析、完整套件探针强校验与克隆双生封堵；
  - 内循环加固 SSE 退化恢复与线程隔离、中段零评估/Token 检查点、组合饥饿检测与预中止循环提示。
- **V34 · 微宇宙切分与稀释零底探针、早折校准、冷启动毕业与 `ecotk` 物理基元**（`domains/microcosm/control_loader.py`、`evaluation/probes.py`、`episodes/tools.py`、`evolution/{loop,relay,evolver}.py`、`ecotk/*`）：
  - 重构微宇宙 `@2` 切分与稀释零底探针，补齐 `past_missing_share` 遥测与冷启动 `draft.json` 独立认识论 Schema；
  - 校准内循环 `calibration_pre` 早折门控、退化单元加权与主动控制探针修复路径，并同步增强进化器冷启动转向、Gen-1 克隆防线、草稿 `ecotk` 恢复与内建 `ecotk` 物理原语。
- **V35 · 五大文件隔离工作流第一性原理根因重构（删补丁、立真源、零妥协）**：
  - **WS-1 · 分组层析面板 CV、微宇宙 `@2` 双向零泄漏、加载器指纹与纯外生零底探针**（`protocol/panel_cv.py` [新建 L3]、`episodes/judge.py`、`domains/microcosm/control_loader.py`、`task/isolation.py`、`data/{loaders,catalog}.py`、`evaluation/probes.py`）：
    - 新建域无关 `select_panel_pre_split`（基于可见列活跃目标指纹与协变量分箱的确定性分组层析 62.5%/37.5% `fit_prefix`/`pre` 切分，对原始段顺序 100% 不变并保留尾部隔离屏障），`stage_stream(PRE_LOCAL_STAGE)` 整周期左移 `fit_time` 保证单调递增与隔离带；
    - 修复 `B1_POOLED.uq` 与 `B2_POOLED` 双向训练内泄漏并在 `task/isolation.py` 强制 Check #4（全 4 个 `@2` 套件 0 违约）；升级 `LOADER_VERSION="ecogym.loaders/6"` 并以 `loader_fingerprint` 替代 `README.md` 缓存 hack；
    - 零底探针彻底改为纯外生 `(s0, y_true)` 判定（仅限 `expected_sign == -1`，删除内生 `y_base <= floor` 豁免与 `min_active_share=0.50` 补丁，对全 NaN 与活跃 NaN 闭环失败）；`_deterministic_sample_indices` 改为 van-der-Corput 二叉树前缀序保证 `sample(n, 10) ⊂ sample(n, 24) ⊂ sample(n, full)`。
  - **WS-2 · 类型化回合记录、纯省算力 ZVP、统计严谨性与对称可行性优先门控**（`evolution/records.py` [新建 L8]、`evaluation/{gates,suite}.py`、`evolution/{loop,relay,verify}.py`）：
    - 新建 `TypedEpisodeRecord` 与 `episode_kind="zvp_compute_skip"`（禁止伪造 `"zvp:..."` 账本 ID，冷 `StartCache` 永不跳过，`verify.py` 跨 `validation`/`final_test`/`check_adoptions` 无损解析多跳 ZVP），删除 `suite.py` 中 `zvp_suite_sig`/`active_indices` 宽度缩水（ZVP 仅省算力、零统计特权）；
    - 修复 `compare_suite()` 在 `n_candidates` 增大时的单调性、小 `df_rep < 4` 解析 Welch-Satterthwaite Student-`t` 校准、预枢轴 `regressed_groups` 与 `improved ∪ pareto_improvement` 80/20 联合 FWER 拆分（蒙特卡洛零假设 FWER 严格 `≤ 0.05`）；
    - 统一对称词典序（可行性优先）门控，删除 `relay.py` 乘法折损与探针挑拣，消除不可行在任棘轮对可行候选的误杀并实现诊断+探针全链路 Relay↔Outer 严格对齐。
  - **WS-3 · 内外探针严格对齐、连续 $N_{\text{eff}}$ 早折、棘轮后结果真源与网关线程隔离**（`episodes/{tools,outcome,runner,gateway,agent,workspace,export}.py`）：
    - `apply_probe_non_regression_guard` 保留 `min_probe_pass_rate=None` 严格模式（`required=1.0`，删除 `None->0.0` 降级）、对齐 `CALIBRATED_PROBE_RATCHET_CAP=0.90` 并前置 `0%` 主动控制塌陷拦截；
    - 删除 `_assess_pre_fold_degeneracy` 跨阶段扫描、`abs(obs)>1e-12` 假设、0.25/0.50 阶跃断崖与 `-0.25` 逃生舱，改为纯折内连续 $N_{\text{eff}}$ 权重 `pre_weight ∈ [0, 0.5]` 与硬封顶 `-0.10`；修复 `_local_cache` 命中 `n=10` 后提交未升级 `n=24` 探针的漏洞；
    - 将 0.45 组合饥饿规则收口至 `outcome.py` 单一真源，重排 `run_episode()` 在工作区棘轮与 `n=24` 升级之后归类结果；加固 `gateway.py` 跨上下文压缩主线程识别、分叉子智能体 SSE 隔离与回滚分支，同步 8 项 V33 遥测至 `SESSION_TELEMETRY_KEYS`、`profile.md` 渲染与 `export.py` 采纳计数。
  - **WS-4 · `diff_policy` 单一真源、快筛↔检查对齐、档案卫生与 `ecotk` 因果修复**（`evolution/diff_policy.py` [新建 L8]、`evolution/{evolver,beam,pareto,playbook,experience,evidence}.py`、`ecotk/{backtest,features,models}.py`、`domains/greenhouse/knowledge_control.md`）：
    - 提取 `diff_policy.py`（净减 `evolver.py` `-255` LOC、`evidence.py` `-159` LOC），封堵常规轮单行注释绕过去重漏洞，修复全部 3 项冷启动转向缺陷并删除死重叠豁免栈；
    - 对齐 `screen_templates` 与 `_inspect` 的全部门控、去除探针模板 `calibration_uq` argmax 窥视、修复 `0.0 or -1e9` 假值排序、限定 `restore_missing_stock_ecotk` 至内置文件并支持版本漂移合成；
    - 消除 `beam.py` 跨尺度相减、统一 `pareto.py` 淘汰谓词与规范 `eval_scale`、保护 `playbook.py` 干线 `CONFIRMED_WIN`、`evidence.py` 复用 `ancestry.provenance_runs` 单趟缓存；加固 `ecotk/backtest.py` 零拟合泄漏因果掩码、`models.py` 零点连续性与 `features.py` `-1` 屏障一致性，并清理领域文档硬编码 `ecotk.*` 符号。
  - **WS-5 · `CompiledPolicyProof` 解耦、Mode B 数值/因果修复、持久化验证失败与 Colab `v35` 真源**（`episodes/models/{policy_contract,broker,worker_main,sequence_features,tabular_features,acquire,catalog,client_shim}.py`、`evolution/fold.py`、`service.py`、`cli.py`、`web/plugin/lib/client.js`、`scripts/build_colab_release.py`、`colab/*.ipynb`）：
    - 新建 `policy_contract.py:CompiledPolicyProof` 仅由真实拟合估计器产出（彻底与请求 `config` 解耦），未掩码多目标池化 GBDT/线模如实输出 `action_policy_enforced=False` 并被默认安全清单排除，全目标通用掩码则真实编译列丢弃（`column_drop`）；彻底删除 `spec["probes"]` 探针自动推断；
    - 修复 `TabMNet` 单调头 `weight_decay=0.0` + `softplus(w)` L2 消除 5.5× 膨胀与双头叠射、`timesfm25` XReg 逐起点无泄漏方差与统一策略过滤、内建序列与 ONNX 按目标名 `control_mask` 扇出、GPU 显存与 `_SESSIONS` CPU 卸载、`client_shim` `revision_aliases` 与跨模块统一能力探针真源；
    - 账本持久化 `verify_failed`（跨重启保留 `LeakageError` 守卫）、`Service.close()` `RunWriterLease` CAS 防覆写终态、`Service.resumable()` 实际采纳预留、`build_colab_release.py` 升级默认 `v35` 并从 `EvolveConfig` 派生 `bootstrap_max_steps`、Mode B Cell 2 CUDA ABI 约束钉住与 Cell 3 版本感知 `replay_code`。
- **全仓跨工作流集成验证与发布同步**：
  - 集成测试补捕获并从根因修复 7 项跨工作流接缝（`suite.py` 不可行在任晋级保留 `incumbent_probe_pass_rate` 与已通过门控、`pareto.py` 兼容无显式 `eval_scale` 的旧 `agent_episode` 归因视图、`evolver.py` 合成探针预筛/升级 `backtest` 标量基线/克隆双生冷启动提醒及最小构造 `limits`/`forbidden` 守卫、`worker_main.py` 池化全目标通用掩码真实列丢弃与桩对象 `.parameters()` 兼容），新增 `tests/test_v35_integration.py`；
  - 全仓验证：`make test`（**2,670 项单测全部通过，0 失败 / 0 错误**）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`tests/ecogym/test_layers.py`（通过）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`python3 scripts/build_colab_release.py --check`（`v35` 确定性打包、6 变体笔记本、核心纯净度与 AST 全部通过），并完成全 4 个 `@2` 套件 0 隔离违约、活体 `gollo` 预言机 PASS vs 49% 作弊 FAIL、C4 池化未掩码 GBDT `False` 与 `sample(n, 10) ⊂ sample(n, 24)` 实测核验。

## ecogym 0.6.0（2026-12-25 V30–V32 架构重构、全仓根因闭环加固与最终可交付版本）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；在 V26–V29（统一 `evaluation/gates.py` 门控模块、`active_control_pass_rate` 透传、NEON 气象与稀疏传感器协议、`auto_verify_on_finish` 管线与 `predict_artifact_batch`）基础上，连续完成 **V30（外生有效态与吞吐校准）→ V31（六大第一性原理去官僚化重构）→ V32（50 项跨模块高把握根因修复）→ 最终交付整体复核加固**，同步生成确定性源码包与全 6 变体 Colab 发行模板：

- **V30 · 外生有效态真源、生命周期吞吐校准与自动化发布流水线**（`episodes/{outcome,gateway,tools,models/*}.py`、`protocol/{origins,partitions}.py`、`evolution/{loop,relay,evolver}.py`、`domains/aquatics/*`、`scripts/build_colab_release.py`）：
  - 新建单一真相源 `episodes/outcome.py`（`EpisodeOutcome`、`classify_episode_outcome`、`is_provider_starved`），彻底移除全部按隐藏分数条件裁剪复用的 `REUSE_CRASH_*` / `incumbent_outlier_anchored` 补丁，实现“重试 ⇔ 不可复用 ⇔ 纯外生 `infra_valid=False`”零死区闭环并恢复 `_gen0_repeats()` 终结 Gen 0 `R=4` 四波空转；
  - `gateway.py` 上线运行生命周期高水位 `_ThroughputTracker`、独立限速补偿通道与 AIMD TCP 慢启动恢复；`relay.py` 消除单锚自抵消并按阶段子集校准探针；`auto_fast_track` 改用去零截断配对 Bootstrap；`protocol/origins.py` 支持 `min_history_finite` 逐 `(target, horizon)` 稀疏准入，Mode B 支持稀疏多目标掩码 GPU 训练与默认安全制品过滤；新增 `scripts/build_colab_release.py` 自动化确定性打包、AST/NEON 补丁结构与核心纯净度校验。
- **V31 · 六大第一性原理搜索力恢复与去官僚化重构**（`evaluation/gates.py`、`evolution/{evolver,evolver.md,beam,evidence,loop,relay}.py`、`episodes/tools.py`、`harness/seed/{instructions.md,template/ecotk/models.py}`、`colab/*.ipynb`）：
  - 单调化 `GatePolicy.effective_probe_target`（删除 `>=0.15` 倒挂惩罚与逃离 `seed` 时的回合探针棘轮，同时守住单组主动控制 `>=50%` 底线与预筛 `0.10` 抖动容差）；
  - 降级 ~32+ Goodhart 前置硬拦截（保留防硬编码、`O(T²)`、塌陷与探针硬契约），以 SHA-256 封堵内置 `ecotk` 行数免检漏洞，落地跨代持久化功能克隆去重与零搭便车双循环协同进化（快车道允许轻量 `lessons <= 40L` / `instructions <= 15L`）；
  - `episodes/tools.py` 统一 Phase-1/2 SE 校准视野上限与 `pre_floor`，上线 `10/24` 两级超集缓存内联探针；精简 `evolver.md` 与 Mode B `brief()`（修复三开关齐开丢工具 Bug），恢复 `seed/instructions.md` 基线；收敛 `boot=1`、`MIN_STAGE_MINUTES=20`、`ECOGYM_COLAB_MAX_HOURS=10.5` + 波次留出验证预留；`ecotk/models.py` 新增域无关 `apply_sign_preserving_blend` 原语并重开 Mode B 预训练适配。
- **V32 · 五条文件隔离工作流 50 项高把握根因修复**（`episodes/{gateway,agent,runner,outcome,tools,workspace,export,models/*}.py`、`evaluation/{gates,suite}.py`、`evolution/{loop,relay,lifecycle,verify,evolver,beam,playbook,experience,pareto,evidence}.py`、`service.py`、`cli.py`、`kernel/ledger.py`、`web/plugin/lib/client.js`、`ecotk/backtest.py`）：
  - **内循环与运行时**：同口径累加 `active_stream_seconds`/`qualifying_output_tokens` 防误杀健康长上下文回合、按对话线程隔离 `_ToolLoopBreaker` 并在续跑重置、补全 `SESSION_TELEMETRY_KEYS` 6 项字段、SFT 导出剔除 `tool_loop_aborted`、修复 `apply_probe_non_regression_guard` 透传 `incumbent_probes` 与 0% 主动控制塌陷拦截、打通 `n=10 -> n=24` 提交与超时自动棘轮探针升级、`ecotk/backtest.py` 实现与 `protocol/origins.py` 同口径逐格稀疏回测、`TASK.md` 按实际可用模型动态渲染；
  - **Mode B 模型层**：修复 `_apply_tsfm_nonneg_zero_guard` 窗口（由 `dynamic_lag_offsets` 推导并在活跃未来控制开机时跳过置零）、修复 `_extract_chronos_point` 3D 中位数提取、为 `chronos2_cov`/`chronos3_cov`/`tirex2` 与 ONNX/`sandbox_py` 补齐逐目标 `control_mask` 过滤与名映射分组扇出、修复 `warmup_artifact_stage` dict 列对齐与 `stage_dense` 特征版本门控 + 512 分块 OOF、修复 `estimate_causal_action_monotonicity` 稀疏多目标支持、镜像 `client_shim._STAGE_DENSE_CACHE` 全部守卫、消除裁判 `forecast_tsfm(use_raw_history=True)` 在 `fit()` 切片中的未来泄露，并上线零逐块同步的 GPU 分块序列验证与 LRU 显存驱逐；
  - **外循环、进化器、服务与 Colab**：为 `TaskPair` 补齐 `incumbent_active_control_pass_rate` 并将 `compare_suite()` 统一委托给 `evaluate_candidate_gates()`（消除双门控矛盾裁决）、修正小 $K$ 确定性单调性与接力子集探针校准、保护热启动强冠军不被误判朴素 `seed`、修复 `lifecycle.py` 滞回与全放弃死锁、打通 `verify_sealed` 逐任务混合配对（`hybrid_paired`）与 `verify_holdout` 统一经 `outcome.py` 重试；修复 `evolver.py` 一字键名拼错复活局部→留出衰减校准、收口 `trivial_doc_edit` 去重漏洞与 Track-2 同哈希干跑熔断、`screen_templates` 零额外拟合输出 `paired_block_se_stats`、`beam.py` 同尺度精英与 7 轴统一分类、`playbook.py` 确定性机制冷却、`evidence.py` 单趟 provenance 索引；加固 `Service` 锁外续跑/`close()` 终态保护/`Ledger._INITIALIZED` POSIX inode 复用安全、全栈对齐 `MIN_STAGE_MINUTES=20` 与 6 变体 Colab 发行（含 `MC2_ModeA_CPU_C12` 与 `MC2_ModeB_GPU_C8`）。
- **最终交付整体复核加固**（`episodes/{runner,history}.py`、`evolution/{loop,verify,evolver}.py`、`service.py`、`cli.py`、`web/plugin/lib/client.js`、`colab/*.ipynb`、`scripts/build_colab_release.py`、`README.md`、`CHANGELOG.md`、`tests/test_v32_final_delivery_review.py`）：
  - 提取 `loop.compute_holdout_verify_reserve_seconds` 单一真相源，使 `Service.resumable()` 与 `Evolution._holdout_verify_reserve_seconds()` 严格对齐波次留出验证预留（消除 `600s–3000s` 假续跑后立即触发截止收尾的窗口）；
  - 为 `verify_holdout()` 补齐同机死进程 `owner` 自动识别与 `force=True` 跨 VM 抢占遗留 `running`/未启动曝光锁安全回收（绝不重跑已完成的合法留出回合），并在 `Service.verify_evolution()` 与 CLI `ecogym evolve verify` 补齐 `allow_mixed_scope`（仅 `sealed`）、`force`/`concurrency`（仅 `holdout`）全链路参数转发与 400 校验；
  - 修复 `Service.evolutions()` 列表接口漏合并 `self._errors` 导致后台验证报错静默不可见的问题；修复 `verify._means()`、`cli.py`、`client.js`（`VersionsTable`/`Verification`/`MISSING_REASONS`）对 `infra_valid=False` 留出回合的均分/未完成计数与中文原因展示；
  - 修复 `evolver.py` `train_standalone_model()` 命中去重缓存（`reuse_dedup_eval`）时丢弃缓存 `probe_pass_rate`/`probe_passed`/`probes`/`task_diagnostics` 的问题；
  - 在双 Colab 模板 Cell 4 补齐“进化已 `finished` 但留出验证因 VM 抢占中断/未完成时自动补触发 `POST /verify {kind: holdout, concurrency, force: True}`（容错 409、跳过不可恢复的 `LeakageError`）”，移除 Cell 1 持久化目录 `<= 32` 版本号上限并在 `build_colab_release.py --check` 固化契约校验；在 `client.js` 将 `catalog` 透传至 `RunSummary` 的 `phaseOf(view, catalog)`，同步交付横幅、文档测试数与确定性打包制品。

## ecogym 0.6.0（2026-12-22 V25 四路 20h 过夜实跑与 V24 审计闭环修复：无偏在任池与双超时防绕过、交叉血统与非在任基线归因、同尺度交叉/本地退化硬门控、按序列隔离带表格早停与全链路 `device_used` 遥测）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 4 路 V24 20h 过夜实跑（`run1_cd_a`、`run2_cd_b`、`run3_mc2_a`、`run4_mc2_b`）及 V24 深度审计，完成 5 大工作流全部已证实根因闭环修复（新增 6 套 V25 专项与跨分支集成测试 `test_v25_{episodes_models,loop_relay,evidence_ensemble,experience_playbook,evolver,integration}.py`）、跨模块接缝对齐与双 V16 Colab 交付 Notebook 同步：

- **外循环在任无偏池解耦、2-超时防绕过、接力精英排序与 Gen 3 去重刷新**（`evolution/{loop,relay}.py`）：
  - **新鲜度判定与历史在任池解耦及接力 Mean/SD 统一**：将 `_incumbent_baseline` 的逐任务新鲜度确认（`STOCHASTIC_INCUMBENT_REUSE_MAX_AGE=2` / `INCUMBENT_REUSE_MAX_AGE_ROUNDS=4`）与历史无偏池化（上限 `_max_incumbent_pool_reps() = max(8, repeats*4)`）彻底解耦，消除 Gen 5 Age-4 与 Gen 7 Age-6 历史复本截断；跨全部 4 处基线/池化入口通过 `_round_relay_incumbent_entries` 纳入按回合 ID 去重的 `role=="incumbent"` 接力刷新回合，并统一 `relay.rank_stage_candidates` 的 `inc_mean_by_task` 与 `inc_sd_by_task` 至同一 `unified_pool` 消除 Mean/SD 分裂；
  - **封堵 2-退化超时在任臂绕过**：新增 `_is_timeout_only_incumbent_arm(entries, required_replicates=...)` 检测 `required_replicates >= 2` 且 `finished_inc_count == 0` 的全超时在任臂（无论欠复本 `len==1` 还是全额退化 `len>=required_replicates`），同步接入 `_replace_under_replicated_timeout_incumbents` 与 `_round` Manski 敏感性门控；
  - **接力精英排序、规范本地退化谓词与 P2 闭环**：`pick_stage_elites` 在 `len(chosen) >= 1` 时将正增益非在任精英排在 `incumbent (0.0)` 与非正精英之前；`relay.py` 导出规范 `is_locally_degraded_smoke()`；`_relay_propose` 预取接力在任刷新探针/诊断且 `_round` 直接复用接力刷新回合消除 Gen 3 重复 8 任务刷新；`relay._entry_kept_start` 严限干净完成回合，`_is_provider_starved` 豁免 `status=="finished"`，`_parse_check_candidate_rejection_result` 全文兼容紧凑 JSON，`_fast_track_templates` 完整透传 Mode B 延迟/缓存/错误/`model_tool_device_used` 遥测。
- **非在任 `base` 同因对比归因与交叉子代采纳干线保护**（`evolution/{experience,playbook}.py`）：
  - **非在任基线控制变量归因**：`experience.py:build_attribution_records()` 按同尺度（`template` vs `episode`）计算相对候选自身 `base_digest` 的 `base_hidden_delta`/`base_deficit`/`base_groups`；当候选相对自身 `base` 有正向增益或处于噪声带（`>= -0.0005`）而仅因既有 `base_deficit` 落后在任时，严禁误判 `LOCAL_TO_HIDDEN_ILLUSION`/`CONFIRMED_REGRESSION`；`playbook.py` 同步增加 `_has_non_incumbent_base_protection()` 纵深防护；
  - **交叉子代采纳干线防截断**：`_infer_prior_base_candidate` 与 `_inferred_parents_by_digest` 禁止按行重叠将旧于已采纳父代的交叉供体覆盖为 `base_digest`（改为记录次级 `crossover_donors`），`build_lineage_chain()` 新增 `_edge_reaches()` 保护已采纳 `parent` 干线不被截断并在 `render_lineage_chain()` 呈现 `[交叉←<donor>]`。
- **同尺度交叉基线、退化超时与过时 `seed` 对比降级及晚代内循环突破准入**（`evolution/{ensemble,evidence}.py`）：
  - **`version_diversity` 同尺度交叉排序**：新增 `incumbent_template_score: float | None = None`（由 `evolver.run_evolver` 透传并支持自动推导），`template_direct` 组合严格按模板尺度比较、`episode` 组合按智能体尺度比较，并持久化 `incumbent_ref_score` 与同尺度 `excess_over_incumbent` 杜绝跨尺度污染；
  - **`contrast_pairs` / `widest` 与晚代突破准入**：`_is_degenerate_contrast_episode` 过滤零进展/零分/崩盘超时对比回合；`incumbent != seed` 时将后种子/在任对比排为 Tier 0 并跳过过时 `seed`-only 对比作为 `widest`；`_extract_verified_inner_discoveries` 在 `incumbent != seed` 时提前计算 `lift_vs_inc`，准入同时超越自身模板与在任模板（均 `>= 0.005`）的晚代验证突破。
- **进化器交叉过滤、校验一致性、跟进过滤、基线纠偏与 Mode B 探针/设备遥测**（`evolution/evolver.py`）：
  - **祖先过滤、同尺度排序与规范本地退化硬门控**：`_collect_ancestor_digests` 停止无条件屏蔽未采纳的 Gen 1 毕业候选；`_rank_crossover_pairwise_rows` / `render_crossover_brief` / `version_diversity` 全线对齐 `incumbent_template_score`；复用 `relay.is_locally_degraded_smoke`，在 `screen_templates` 前置提示并在 `check_candidate` 拦截相对正基线在任退化的候选（保留单槽位、末 60s 与朴素种子豁免）；
  - **跟进去重、伪预置 `base` 纠偏与融合探针校准**：`_select_follow_up_widest` 过滤过时 `seed`、退化超时与已复核对并在无新后在任对比时跳过 `force_template_only` 散文跟进；`_reconcile_candidate_base` 根据提案声明与唯一行留存纠偏过期宿主预置 `self.bases`；`train_standalone_model` 融合探针门控对齐 `suite.py` 校准棘轮上限（`CALIBRATED_PROBE_RATCHET_CAP=0.90`、`probe_regression_tol=0.02`），空 `step_blend` 回退清空陈旧 `blend_*`/`frontier_blend_*` 键，并增加有界墙钟 `budget_event` 预算保护。
- **内循环单窗棘轮、按序列隔离带表格早停、获取目录加固与端到端 `device_used` 传播**（`episodes/{tools,runner,judge}.py`、`episodes/models/{tabular_features,broker,worker_main,catalog}.py`）：
  - **单窗棘轮严禁退步**：`EpisodeTools._select_best_passing(..., prefer_last_single_window=False)` 应用于 `evaluate_local()` 自动棘轮与 `runner.py` 超时工作区棘轮，确保棘轮始终锁定最高分（且探针合规优先）通过候选，同时保持 `final()` 单窗最新策略不变；
  - **按 `(task, target, horizon)` 因果验证切分 + `h` 步隔离带**：`tabular_features.build_tabular_train_dataset` 在 `resolved_schema` 写入连续 `series_slices`（保持 3 元组签名），经 `evolver._prepare_standalone_train_data` -> `broker.train_standalone` 透传至 `worker_main._per_series_embargo_split`（覆盖 PyTorch TabM、`realmlp`/TabM 回退与 GBDT 早停），使全部任务均进入训练与验证集并彻底消除跨任务尾部验证偏移；
  - **权重目录验真与 HF Hub 回退**：`catalog.py`、`_PROBE_SNIPPET` 与 `worker_main.py` 统一加固 `_dir_has_model_files`（要求至少一个常规非空权重文件，拒绝仅 `config.json` 目录、悬空/越界符号链接与零字节文件），`_load_chronos`/`_load_timesfm` 增加 `[acquired_source, repo_id]` HF Hub 回退；
  - **端到端 `model_tool_device_used` / `model_tool_devices_used` 遥测闭环**：自 `worker_main.py` -> `broker.py`（含 LRU 命中与未命中）-> `judge.py`（`_JudgeSession`/`Run`/`report_of`）-> `tools.py`/`runner.py` -> `loop.py`（快通、回合、恢复与 `evolver_finished`，含重试旧键清理、空值/空白回退与裸字符串防护）及 `evolver.py`（`_judge_template_stage`、多任务 `smoke` 安全聚合与会话遥测）全链路打通真实计算设备上报。
- **外部基准评测脚本审计闭环修复**（`benchmarks/external_baselines/{core,greenhouse_gpu,microcosm_gpu,microcosm_cpu,greenhouse_cpu}.py`，新增 3 套专项单测 `test_external_baselines_{core,gh_gpu,mc_gh_cpu}_fixes.py`）：
  - **反事实探针历史处理透传与 `R3_online` 逐时刻零泄漏回放**（`core.py`）：通过 `probes.probe_stage_values` / `probe_history_overrides` 同步扰动微宇宙恒定处理历史与未来且不修改共享数组；在线 `R3_online` 探针改为按严格因果时刻（`pos` 内联或干净快照前缀回放 / `point_in_time_probes` 钩子）评测，并补齐 `CausalBatch.history_fingerprint`、`select_origins`、MPS 缓存可用性守卫与目录权限容错；
  - **温室 GPU 基准与缓存遥测修复**（`greenhouse_gpu.py`）：对齐 `TimeXer_RevIN_Future`/`DLinear_RevIN_Exog` 季节锚点已知未来增量（零日周期波误差与零未来泄漏），为 `TimeXerRevINNet` 补齐变量/模态身份嵌入与零偏置未来交叉注意力读出，将 `DLinear_RevIN_Exog` 纳入 `uses_exog` 并改用按时距正则化特征头；为 `Online_Chronos2_Future_BiasCal` 接入 `point_in_time_probes=True` 逐时刻因果偏差查表与 `_CHRONOS_RAW_CACHE` 耗时/命中透明元数据；
  - **微宇宙脉冲稀释状态追踪与在线守卫**（`microcosm_{gpu,cpu}.py`、`greenhouse_cpu.py`）：`MiRNN_Masked`、`NSM_UDE_Pulse`、`Chronos2_ShortSeq_Control` 动态因果追踪实际/扰动 `post_dilution`/`days_since_dilution`；`MAR1_Gompertz_Pulse`/`gLV_Abundance_Pulse`/`PySINDy_Discrete_Pulse` 在 `post_d > 0.5` 时改用非负 `dsd`；`TabICLv2Online`/`ExtraTreesOnline`/`CatBoostOnline` 仅在非空重拟合时更新 `vary_env`；`OnlineEW4dAdaptiveARPredictor.predict_probe_causal` 改用拟合目标中位数兜底。
- **交付前整体复核与加固**：
  - **Mode B Colab 恢复权重校验与 `web.status()` / 设备遥测一致性**：将 `colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb` Cell 3 `replay_code._has_weight_payload` 统一委托给 V25 `catalog._dir_has_model_files`（防止仅 `config.json` 或零字节权重目录在 VM 恢复时误跳过重下后被运行时拒载）；修复 `src/ecogym/web/__init__.py:status()` 忽略 `ECOGYM_HOME`/`ECOGYM_RUNTIME_PYTHON` 环境变量且未捕获 `OSError` 的问题；统一 `loop.py`（`_extract_fast_track_model_telemetry`、`_extract_model_tool_device_fields`、`_log_evolver_finished`）与 `evolver.py`（`_aggregate_smoke_model_telemetry`、`_judge_template_stage`）的空白回退、裸字符串与 `frozenset` 设备遥测规范化；
  - **测试导入、真实 PyTorch 用例与文档对齐**：修复 3 项仅在安装真实 PyTorch 时暴露的滞后/精度单测（`test_generalization_invariants.py` 的 `RevIN` 仿射不变性改用 `float64` 消除 `b=5000` 的 `float32` 尾数截断误差并在更严 `1e-9` 下通过、`test_v16_live_audit_fixes.py` 与 `test_v13_model_tools_fixes.py` 对齐 `921ff90` 去 `episodic_wells` / 显式 `segment_id` 契约）；为 `benchmarks/external_baselines/data_fetch.py` 与 6 份可选跨环境测试（`test_v21_models_modeb_fixes.py`、`test_sequence_predict_artifact.py`、`test_v22_review_models.py`、`test_v23_models_episodes_fixes.py`、`test_microcosm_domain.py`、`test_framework_data_optimizations.py`）补齐 `OSError` 文件访问守卫，消除受限沙箱下 `unittest discover` 导入崩溃与 `PermissionError` 误报；同步修正 `README.md` / `CHANGELOG.md` 滞后的单测规模统计（`1,872 -> 1,895` 项）与 V24/V25 措辞；
  - **全仓验证与交付同步**：宿主全量 `make test`（**1,895 项单测全部通过，0 失败 / 0 错误**，79 项按预期跳过）、ML 环境（`pandas 3.1.2` / `scikit-learn 1.10.0` / `torch 2.11.0`）下全部 **22 项**外部基准回归单测 + `test_external_baselines.py` 全部 30 项 + 全部真实 PyTorch / pandas 3.1.2 单测实跑通过、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`worker_main.py` 独立零 `PYTHONPATH` 自检（通过）；基于最终源码提交通过 `git archive | gzip -9n` 可复现重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 并同步双 V16 Colab Notebook `EXPECTED_SRC_SHA` 与交付摘要。

## ecogym 0.6.0（2026-12-22 V24 四路实跑深度审计 13 项根因闭环修复：慢流饥饿防误采、进化器时间/预检/交叉治理、Mode B 紧凑负载与探针安全融合）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 4 路 V23 真实运行账本与轨迹深度审计，完成 13 项跨模块系统级根因修复（新增 5 套 V24 专项与跨分支集成测试 `test_v24_{episodes_models,loop_beam,evidence_ensemble,evolver,integration}.py`）、跨模块接缝对齐与双 V16 Colab 交付 Notebook 同步：

- **慢流 HTTP-200 上游饥饿遥测、分级重试与防假阳性采纳**（`episodes/{gateway,runner,agent}.py`、`evolution/{discovery,loop,beam}.py`）：
  - **上游慢流饥饿检测与全链路遥测**：`gateway.py` 严格按上游 LLM API HTTP 耗时统计 `slow_call_count`（`>=90s` 或 TTFB `>=60s`）、`excess_slow_wait_seconds` 与 `llm_wait_seconds`，并在 `Gateway.to_dict()`、`agent.Session.to_dict()`、`discovery.include_discovery()` 及 `runner.py` 顶层/`stats` 全链路导出 `budget_hints_emitted`/`noop_hints_emitted`/`slow_call_count`/`excess_slow_wait_seconds`/`llm_wait_seconds`；`runner.py` 将零进展慢流饥饿超时归类为 `infra_failed` 并打标 `provider_starved=True`（永不误伤本地计算密集型回合），`loop.py` 对 `provider_starved` 退化超时将重试上限升至 `min(2, retries)`；
  - **两层阻断欠复本全超时在任任务的假阳性采纳**：`loop.py` 在 `required_replicates >= 2` 轮次比对前，对全为超时的欠复本在任任务执行定向补跑（单轮至多 2 任务、每任务 1 次）；并在 `_compare_round` 增加纵深防御 Manski 最坏洁净任务敏感性复核（`under_replicated_timeout_incumbent`），仅当候选在未受损洁净任务与最坏保守插补下双双通过时才允许采纳（实测回放拦截 Run #2 Gen 5 假阳性 `g5a` 且保留 Gen 4 真胜 `g4a`）；
  - **降级在任前沿一致性与 `collect()` 门控隔离**：`beam.py:select_top_k_frontier` 在 `incumbent_changed` 时直接由当轮胜出 `decision` 推导旧在任的 `score`、`delta = -winning_decision.delta`、`win_rate`、`min_task_delta` 与倒置 `horizon_deltas`；`loop.py:_has_deterministic_gate_rejections` 仅统计会话内已完成的 `check_candidate` 确定性拒绝（剥离宿主后置 `collect()` 失效记录），恢复超时草稿的 `timeout_retry (high->low)`；
  - **归因 VOI 池化与 `fixed_replay` 预测落盘**：`loop.py:_recent_template_attribution_voi` 在检查 `min_episodes` 时使用池化在任回合数（解除 4 任务 `incumbent_refresh_repeats=1` 跳轮）；`_replay_templates` 原子持久化 `fixed_replay` `.npz` 预测并透传 `predictions_digest`，使 `ensemble.version_diversity` 稳定保持 `eval_basis="template_direct"`。
- **内循环探针合规选型与进化器时间感知/快筛预检/交叉治理**（`episodes/tools.py`、`evolution/{evolver,evidence,ensemble}.py`）：
  - **`EpisodeTools.final()` 探针合规优先**：提取 `_select_best_passing()`，开启 `require_probes` 时先优先无错达到 `min_probe_pass_rate` 的提交；即使在种子 `0.50` 下限下，只要存在达标校准探针（`>= 0.70` / `probe_passed`）且目标分落在 `PROBE_REPAIR_SKILL_TOL=0.015` 容差内的提交，优先保留探针修复成果；
  - **进化器预算节奏提示与 `screen_templates` 全量预检**：`run_evolver()` 挂载线程安全一次性 `gateway.budget_hint_callback`（在 ~55%、~75%/`<=6m`、~88% 预算节点通报未校验候选槽位并提醒收口运行 `check_candidate`）；`screen_templates` 复用每任务 `>=25%` 零技能格塌陷、模块化、硬编码与基于 AST 可达性的未导入临时脚本检测（`_smoke.py`/`debug_*.py`/`tmp_*.py`），前置输出 `check_candidate_blockers`/`warnings`，并将探针拒绝文案中的“门槛下限”与“实际在任通过率”明确区分；
  - **冷启动笔记留存与内循环突破防挤出**：`evidence.py` 在 `overview.md`/`archive.md` 去重渲染未毕业 `[冷启动 Step k]` 笔记（防止 `boot2` 关键诊断丢失）；`_extract_verified_inner_discoveries` 在 `incumbent != seed` 时按相对当前在任模板增益 `lift_vs_incumbent` 分层两阶段选优，将旧 `seed` 回合降级为兜底，避免 Gen 0 永久占满 `triage.md` Section 0；
  - **消除过期祖先复活与低分对抢排**：`ensemble.py:version_diversity` 与 `evolver.py:render_crossover_brief`（经 `run_evolver()` 统一透传 `ancestor_digests` 与 `tried_pairs`）同步剔除过期祖先（含 `seed`、历史采纳及 `bootstrap_graduated_candidate`）与已试配对，严格将超越当前在任的组合（`blend_score > eff_inc_score + 1e-6`）排在低于在任的组合之前，并保持 `agent_rep_evals` 纯净来源。
- **Mode B 紧凑负载、探针安全融合降权、动态权重发现与 Colab `--token=` 修复**（`evolution/{evolver,pareto}.py`、`episodes/models/{catalog,worker_main,acquire}.py`、`colab/*.ipynb`）：
  - **LLM 侧紧凑制品摘要与表格推理契约**：新增 `_compact_artifact_summary_for_llm()` 在 `list_model_tools()` 与 `train_standalone_model()` 返回中剥离 `*_col_stats*` 并将 `tensor_schema` 压至 `<200B` 计数摘要（磁盘完整清单不变），同时为全部就绪内置训练器（含 `tabm`/`realmlp`）标注 `artifact_predict_contract`；
  - **探针安全 `blend_w` 降权搜索与校准 `probe_passed`**：扩充 `BLEND_WEIGHT_GRID` 至 `(0.05..0.50)`，当无约束峰值 `blend_w` 未达探针基准时沿网格降权寻找最大探针安全正增益权重（保留 `unconstrained_blend_*` 供追溯），并将独立制品 `probe_passed` 与 `CALIBRATED_PROBE_FLOOR=0.70` 对齐（并列暴露严格 `all_probes_passed`）；
  - **`acquired_models_root()` 发现、伴随框架告警与 `unused_acquired` 常驻提醒**：`catalog.py` 与 `worker_main.py` 优先识别并离线加载 `acquired_models_root()` 下的 HuggingFace 权重快照；`acquire.py:download_model_weights` 在伴随框架未安装时返回清晰非阻断 `warning`；`pareto.py:operator_schedule_section` 在 `stagnant_rounds == 0` 下也持续展示 `unused_acquired` 并在 `generation >= 3` 且在任无 Mode B 族时给出专项提醒；
  - **Colab `dsh remote` 前导 `-` 令牌修复（V24-13）**：双 V16 Colab Notebook Cell 3 将 `"--token", service_token` 改为 `f"--token={service_token}"`，彻底消除 `secrets.token_urlsafe(32)` 偶发前导 `-` 触发 `argparse` 失败（1/64 概率）。
- **全仓验证与交付同步**：
  - 全仓验证：`make test`（**1,803 项单测全部通过，0 失败 / 0 错误**，57 项按预期跳过）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）；基于最终源码提交通过 `git archive | gzip -9n` 可复现重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 并同步双 V16 Colab Notebook `EXPECTED_SRC_SHA` 与 V24 摘要。

## ecogym 0.6.0（2026-12-21 V23 四路 18h 实跑深度审计闭环修复：Mode B 3D 未来与自主调度、晚代帕累托/交叉/岛屿解锁、接力排序与无偏复用）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 4 路 V21/V22 18h 真实长跑账本与轨迹深度审计（`run1_cd_a`、`run2_gh_b`、`run3_mc2_a`、`run4_mc2_b`），完成 3 大工作流晚代瓶颈与 Mode B 运行时系统级修复（新增 3 套 V23 专项回归测试 `test_v23_{models_episodes,evolver_modeb,late_gen_evolution}_fixes.py`）、跨模块集成收口、遗留单测同步与双 V16 Colab 交付 Notebook 同步：

- **Mode B 3D 序列未来输入、制品族解析、网关工作目录去重与内循环守卫**（`episodes/models/{client_shim,worker_main,artifacts}.py`、`episodes/{workspace,gateway,tools,runner}.py`）：
  - **修复 3D 已知未来字典压平与静默丢弃**：`client_shim.py:_to_future_array_with_cols` 对 `Predictor.fit` 传入的 `Mapping[str, ndarray(N, H)]` 改为沿 `axis=-1` 堆叠为 `(N, H, C_fut)` 并保留列序；`worker_main.py` 在 `_align_series_futures` 与 `_fit_sequence_estimator` 新增 `_validate_series_future_shape`，显式未来维数错配时抛出可操作 `ValueError` 而非静默降级 `n_fut=0`；
  - **契约与制品族对齐**：统一 `workspace.py` / `discovery.py` 的 `train_standalone_model(trainer_or_script=...)` 与 `model_tools.json` 对象清单示例；`artifacts.py` 细化 `validate_model_tools_manifest` 错误提示（拦截裸字符串与 `"trainer_id"` 误用），并新增 `resolve_artifact_family` 与可选 `artifact_family_map` 保留训练器具体模型族；
  - **网关循环熔断与内循环遥测修正**：`gateway.py` 将 `workdir`/`cwd` 纳入 `_ToolLoopBreaker` 动作签名并在切换工具调用时重置连续错误计数避免误杀；`tools.submit()` 在 `replaces=True` 时清空 `self.kept_start` 且 `runner.py` 按 `scored.get("start")` 落盘；扩展 `instruction_warnings` 拦截严于 `WALK_FORWARD_MEAN_MARGIN`（`0.015`）的中英硬编码提交增益门槛。
- **进化器自主 Mode B 调度、制品族死桥隔离、遥测去重与交叉/死胡同守卫**（`evolution/{evolver,experience}.py`）：
  - **死桥隔离与血统去重**：`_collect_run_family_inventory` / `_extract_model_families_resolved` 将独立制品摘要解析至真实训练器家族（`deep_ts`/`deep_tabular`/`sciml_neural`/`custom_model`），剔除 `0s` 或 `100%` 报错死桥，按训练器/制品血统根去重失败计数，永不将通用传输标签 `"standalone_artifact"` 列入饱和黑名单；`experience.py` 同步支持制品摘要解析与死桥剔除；
  - **自主 Mode B 调度与文档/遥测闭环**：将 `mode_b`、`mode_b_pretrained`、`unused_acquired`、`untouched_gpu_families` 直连 `operator_schedule_section`，在自主 Mode B（`mode_b_pretrained=False`）下无品牌泄漏激活 `artifacts == 0` 独立制品消融与停滞期未用 GPU/已获取资源提醒；在 `brief()` 补充 3 行规范 `template/model_tools.json` 示例；通过 `_suppress_inner_model_telemetry()` 与非重叠墙钟统计消除 `train_standalone_model` / `probe_pretrained_model` 的 `model_tool_seconds` 双重计费；
  - **交叉透传与死胡同基线修正**：`run_evolver` 将 `incumbent_digest`/`ancestor_digests`/`tried_pairs` 透传 `crossover_pairs`、`incumbent_score` 透传 `version_diversity` 与 `render_crossover_brief`；`EvolverTools._dead_end_family_escaped` 扣除 `incumbent_families` 防止在任家族逃逸误判。
- **晚代帕累托/交叉/岛屿解锁、凸尾损接力排序与无偏复用/前沿更新**（`evolution/{pareto,ensemble,relay,loop,discovery}.py`）：
  - **消除伪跨代交叉锁死与低分洞穴爬坡**：`crossover_pairs` 排除在任、祖先、直接父子边与 `tried_pairs`，要求生态位胜出严格超越 `incumbent_abs` 并按超额协同打分；`clade_progress`/`_clade_exhaustion` 将连续 2 子代未超在任或未超越前最优子代的低分洞穴支系标为耗尽；`build_island_table` 抑制被非崩盘后代严格支配的父代并为 Island 1 `novelty_rank` 加入降分惩罚；`ensemble.py:version_diversity` 优先排序全任务且具在任竞争力的互补对；
  - **接力凸尾损校准与双段胜者保护**：`relay.py:_robust_norm_from_deltas` 在 `<= 2.0 * task_cap` 温和单任务回撤区间采用 `0.5×` 原始 `per_task` 尾损（消除高在任基线 headroom 放大误伤 8 任务领跑者 `g3r1c`），在 `> 2.0 * task_cap` 严重尾崩区间升级为 `2.0×` 边际凸惩罚（守住全胜候选击败尾崩候选与 `parents_with_failed_final_child` 负稳健过滤），并禁止单阶段候选在 Stage-2 原始 `hl_delta` 与 `mean_delta` 均落后时抢夺 `h2h_champion`；
  - **对称复用清洗与 `relay_no_viable_candidate` 闭环**：`loop.py:_episode_healthy_for_reuse` 将 `REUSE_NAIVE_ZERO_EPS` 仅限基建/超时/零评估退化回合（不再删改正常完成 `local_evaluations >= 1` 的 0 分回合），`_pool_incumbent_entries` 对当轮与历史在任池施加完全一致的健康过滤；`relay_no_viable_candidate` 时仍执行 `_record_round_playbook` 并允许全覆盖高胜率接力领跑者竞争非在任前沿精英槽；`relay.py:_relay_tail_loss_rejected` 在 `paired >= 8` 下纳入 `R=1 kept_start` 方差缓冲（仍严格受 `3.5 * task_cap` 硬红线约束）。
- **全仓验证与交付同步**：
  - 全仓验证：`make test`（**1,743 项单测全部通过，0 失败 / 0 错误**，57 项按预期跳过）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）；基于最终源码提交通过 `git archive | gzip -9n` 可复现重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 并同步双 V16 Colab Notebook `EXPECTED_SRC_SHA` 与 V23 摘要。

## ecogym 0.6.0（2026-12-21 V22 全仓安全/Mode B 序列推理/进化器加速/领域物理与 Web 遥测闭环修复）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 Run #4 实跑审计与全仓逐模块深度复核，完成 5 大工作流系统级修复（新增 `sequence_features.py` 与 7 套 V22 专项回归测试 `test_sequence_predict_artifact.py`、`test_v22_diag_retry_api.py`、`test_v22_review_{models,episodes_sec,evolver,evo_domains,web_process}.py`）、跨模块接缝对齐与双 V16 Colab 交付 Notebook 同步：

- **Mode B 共享序列特征器与模型运行时加固**（`episodes/models/{sequence_features,tabular_features,client_shim,broker,worker_main,catalog}.py`）：
  - **共享零泄漏序列特征器（`sequence_features.py`）**：纯 NumPy/标准库独立模块（支持隔离 `model-python` 无 `ecogym` 导入），端到端打通 built-in 序列制品（`timexer_revin`/`patchtst_revin`/`dlinear_revin`/`itransformer_revin`/`mirnn_masked`/`nsm_ude_pulse`）的原生 `predict_artifact(digest, history, future=fut, spec=spec)` 与多目标批推理，修复短时距分区 `h_eff_s` 偏斜、pandas 3.1/非数值元数据列过滤、`list[dict]` 记录序列解析与 `segment_id` 隔离；
  - **训练/推理正确性与显存预算防护**：持久化并重载 Stage-1 `control_head_active`（加载 `best_state` 后对受约束未来线性层安全置零/中和）；跨分区与多输出回退共享墙钟预算 `_config_with_shared_budget`；完整当前段因果插补后再截取 `lookback`；`_release_model_cache` 驱逐同族旧变体并对 PyTorch TabM（2048）/序列（256）启用分块推理；`realmlp` 将 `pytabkit` 移至 `optional_packages`；`sandbox_py` 保留 `DatetimeIndex` 步坐标 `time`/`history_len`、`context_length` 尾切与 `control_blind=True` 动作列清零。
- **沙箱安全隔离、评判器 IPC/遥测与网关/导出加固**（`episodes/{judge,sandbox,tools,runner,gateway,predictor_runner,workspace,export}.py`）：
  - **消除 `_ecogym_ipc` 与 `_chown_tree` 符号链接竞态**：`_JudgeSession` 绑定规范 `run_dir` `(st_dev, st_ino)` 并以 `O_RDONLY|O_DIRECTORY|O_NOFOLLOW` 校验，`_prepare_ipc_file` 全程基于 `dir_fd` + `O_NOFOLLOW` + `fchown`/`fchmod`；`_chown_tree` 改用 `os.fwalk(..., dir_fd=..., follow_symlinks=False)`；
  - **macOS Seatbelt 与 Linux 沙箱收紧**：修复 Seatbelt `ports=[]` 默认放开外网漏洞（显式 `(deny network*)`）；对宽读根（`/usr`、`/opt/homebrew`、`/usr/local`）下暴露的 `protected_roots()` 在 Bubblewrap/Seatbelt 重掩蔽，收紧 `UserIsolationBackend` 校验；
  - **评判器 RPC 遥测、槽位计费解耦与网关/导出修复**：全链路透传 `model_tool_error_count`/`model_tool_errors`/`last_model_tool_error` 至 `tools.py`/`runner.py`/黑盒告警；`apply_probe_non_regression_guard` 在 `min_probe_pass_rate > 0` 下对 `skipped_low_budget` 闭环拒放；`slot_wait` 从模型超时/阶段计时完全剔除；网关拆分 `aborted_in_queue`/`aborted_by_close` 截断失速统计、仅在 SSE 帧边界注入心跳并接入尾部非 MCP 工具轮预算提示；`predictor_runner` 恢复 `random`/`np.random` 状态、`export.py` 扩展 `sk-` 密钥脱敏。
- **进化器快筛提速、探针模板版本门控、前沿过滤与契约对齐**（`evolution/evolver.py`）：
  - **单次拟合内联反事实探针与双轨快筛**：`_judge_template_stage` 与 `incumbent_smoke` 内联执行反事实探针消除每任务冗余第 2 次沙箱与 `fit()`；多任务全覆盖 `scope="fast"` 启用双轨 Top-3+2 晋级与满额内联探针复用；
  - **序列/表格探针模板门控与自锁回退**：`_render_artifact_probe_template` 按 `SEQUENCE_FEATURE_VERSION >= 1` / `TABULAR_FEATURE_VERSION >= 2` 门控直调并在不支持直调的旧桩/制品上首调自锁 `_direct_mode=False`，消除重复失败 RPC；
  - **预训练/独立训练与前沿门控修复**：统一 `probe_pretrained_model` 清单键为 `"pretrained"`、修正文档 `train_standalone_model(trainer_or_script=...)` 与 `control_blind` 签名；符号链接安全 `_resolve_variant_template`；统一 `by_check` 诊断聚合与 `model_tool_error*` 落盘；修复 `_is_disqualified_frontier_candidate`/`_resolve_frontier_blend_reference` 门控、零尾 `dry_run` 误杀及 Island 1/2 支系留存与 `abs_by_digest` 交叉透传。
- **外循环、帕累托/集成、经验情报与生态领域物理修复**（`evolution/{discovery,fold,loop,playbook,pareto,ensemble,evidence,experience}.py`、`evaluation/suite.py`、`domains/{aquatics,bioreactor,hydrology}/*`）：
  - **发现继承与外循环复用**：修复 Gen 1/续跑 `inherited_discovery` 复用与 `realmlp` `optional_packages` 识别；`fold.py` 跨引导/接力保留 `base_measurement`；`loop.py` 过滤 Gen 0 退化与崩盘异常复本；`suite.py` 严格 `-verdict.delta > gates.task_cap`；
  - **帕累托/集成/情报加固**：消除未来在任回灌与死 `.py` 文件家族泄漏、`crossover_pairs` 严守绝对分对比、分离智能体/回退版本多样性、阻断门控拒绝误计 `VERDICT_CONFIRMED_MICRO_STEP` 与快筛覆盖全量；
  - **水域/生物反应器/水文物理域修复**：水域 GEFS 小时原始值改用瞬时合理边界并对日均值执行 `vspec.admits`、去重日周期锚点并校验原始水温物理边界；生物反应器未来曝气步跃改在截断前判定覆盖率；水文对齐 2D 水平衡目标索引并跨 NaN/断档日重置高泄洪标记。
- **Web UI、进程视图与打包修复**（`evolution/process.py`、`web/plugin/lib/client.js`、`MANIFEST.in`）：
  - 打通 `BootstrapCard`/`EvolverStep`/`EvolverPage` 引导转录导航（`bootstrap_<step>` 令牌，修复 `NaN` 跳转与芯片高亮）；隔离未毕业 Gen 1 进行中状态与跨步笔记串扰；`process.py:_condensed` 透传紧凑 `diagnostics.by_check` 与 `model_tool_error*` 并在 `CheckView`/`ToolAction`/`EpisodePage` 渲染告警徽章；`MANIFEST.in` 纳入顶层 `tests/*.py`。
- **全仓验证与交付同步**：
  - 全仓验证：`make test`（**1,711 项单测全部通过，0 失败 / 0 错误**，57 项按预期跳过）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）；基于最终源码提交通过 `git archive | gzip -9n` 可复现重建精简归档 `dist/ecogym-src-v16-final.tar.gz`（含 `sequence_features.py` 并纳入 `test_v16_deliverable_audit_fixes.py` 断言）并同步双 V16 Colab Notebook `EXPECTED_SRC_SHA` 与 V22 摘要。

## ecogym 0.6.0（2026-12-20 V21 四路实跑深度根因闭环修复：确定性分层采纳、Mode B 训练/推理特征一致、探针解耦与进化情报加固）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 4 路 V20 真实运行 SQLite 账本与轨迹深度审计，完成 5 大工作流系统级根因修复（新增 5 套 V21 专项回归测试 `test_v21_{suite_tools,models_modeb,evolver,loop_relay,intel_playbook}_fixes.py`）、跨模块接缝对齐、遗留单测同步与双 V16 Colab 交付 Notebook 更新：

- **统计评测门控与内循环选型修复**（`evaluation/suite.py`、`episodes/tools.py`）：
  - **快通确定性 `stratified_bootstrap`**：`compare_suite` 在 `n_tasks <= SMALL_FIXED_SUITE_MAX_TASKS` 且 `deterministic=True` 时启用 Beran 有限块预枢轴分层自助法（`(B/(B-1))` 块方差缩放 + Welch-Satterthwaite 自由度，实测 `R=1` 零假设假阳性率 `<= 5%`），并将分组退化判定校准为实质性退化（`< -min(STRATIFIED_GROUP_TOL=0.005, task_cap)`）或统计可信退化（`< -0.002` 且组自助法上界 `< 0`），解锁快通微噪误拦同时严格拦截单组特化；
  - **封顶校准探针永久单调棘轮**：新增 `CALIBRATED_PROBE_RATCHET_CAP = 0.90`，将校准不退步下限封顶为 `min(inc_agg - tol, max(min_rate, 0.90))`（`<= 0.90` 全段保留严格不退步，解除 `96%+` 候选被 `98.4%` 棘轮锁死，同时持续拦截 `82.9%` 等真实探针坍塌）；
  - **内循环 `walk_forward/1` 守卫与探针修复容差**：将 SE 放宽后的 `wf_horizon_caps` 封顶至 `0.06`、新增正起点前折灾难下限（`-0.10`）；新增 `negative_pre_probe_relaxed`（负前折起点探针大涨 `>= +0.40` 且达标时放宽 `pre_floor` 至 `-0.05`）与 `strong_start_probe_repair`（修复探针失守强起点且 `probe_gain >= +0.15` 时允许 `uq/wf_delta >= -0.015` 有界技能容差，已通过探针的强起点仍严守 `wf_delta > 0`）。
- **Mode B 共享零泄漏表格特征器、训练/推理一致与 GPU 训练器升级**（`episodes/models/{tabular_features,worker_main,broker,client_shim}.py`）：
  - **零泄漏共享表格特征器（`tabular_features.py`，V2）**：纯 NumPy/标准库独立模块（零 `ecogym.*` 导入），按规范角色分配逐列未来槽位（`action <= 8, environment <= 12, state <= 4, other <= 4`）消除 V20 将多列未来环境平均为单标量的缺陷，内置共享物理后处理 `apply_physical_postprocess`（非负常零目标段精确保零 + `spec["bounds"]` 严格裁剪）；
  - **原生 `predict_artifact(digest, history_df, future=fut, spec=spec)` 端到端一致**：`client_shim.py` 与 `broker.py` 保留 `segment_id` 与列序，`worker_main._predict_from_artifact` 对全部 8 类内置表格制品自动完成零泄漏特征化、预测、重构与物理后处理（彻底消除 Run #4 HTTP 500 `(60,20) vs (1,57)` 维度错配崩溃，100% 兼容旧版 `{"X_test": X}`、V1 57 维清单、`sandbox_py` 与序列制品）；
  - **`_fit_pytorch_tabm` 100% 全前缀二阶段重训与独立 `realmlp`/`pytabkit` 升级**：保留严格因果 15% 尾部验证早停确定 `best_epoch` 后执行 100% 全前缀因果重训（带剩余预算与 NaN/Inf 保护）；移除独立 `realmlp`/`tabm` 的 `k_ensemble=1` 降级（恢复多头集成与余弦学习率默认配置）；模板内 `fit_tabular("realmlp" | "tabm")` 补全 `pytabkit` 参数翻译、有限中位数插补、CUDA→CPU 回退与显式回退原因上报。
- **进化器探针解耦、Mode B 契约、前沿持久化、重叠/相关/黑盒告警与 `evolver.md` 升级**（`evolution/{evolver.py,evolver.md}`）：
  - **非快通探针门控解耦与跨轮在任池化**：非快通模式下面对朴素在任模板，将 `check_candidate`/`screen_templates` 硬探针门控封顶为 `min_probe_pass_rate`（引导期下限 `0.60`）并输出非阻断参考提醒（快通与回合 `compare_suite` 维持完整不退步门控）；`_observed_incumbent_episode_probe_rate` 跨全部轮次去重池化有效在任回合；
  - **Mode B 独立训练与探针模板全链路接通**：`_prepare_standalone_train_data` 直连共享 `tabular_features.build_tabular_train_dataset`，`_render_artifact_probe_template` 优先直调 `predict_artifact(digest, history, future=fut, spec=spec)` 并同步修复 V2 零槽位回退路径宽度一致；内置表格训练器含动作列时默认 `control_blind=False`（显式 `control_blind=True` 时突出展示融合指标与掩蔽诊断违约率）；对齐 `train_prefix_schema.json` 键名并在 `run_evolver` 汇总 `model_tool_seconds` / `device_used` 遥测；
  - **引导前沿持久化、接力失格过滤、骨架感知重叠、宽容 `err_corr` 与黑盒完整性告警**：持久化多视角 `bootstrap_frontier`（总分/探针/分组专长）至后引导轮 `archive/` 与 `evidence/bootstrap_frontier.md`；阻止失败接力候选污染前沿基准；对新模型族或全任务一致正增益将 `err_corr >= 0.992` 降级为软告警；剔除版本号词干（`^v\d+$`）防误报；排除模板崩塌候选自动种入 `candidates/b/`；新增域无关单次拟合 `future_known` 丢弃告警与非对称原点 `y0` 变异告警；`evolver.md` 精炼补充 4 套领域通用第一性原理建模范式。
- **外循环指纹隔离、`auto_fast_track` 解锁、引导毕业统一与复用/接力加固**（`evolution/{loop,relay}.py`）：
  - **彻底隔离 Mode B 动态安装对 `_measurement()` 的扰动**：将 `_MODEL_CORE_RUNTIME_PACKAGES` 严格收窄至基础 ABI 集合（`numpy`/`scipy`/`torch`/`scikit-learn` + `model_python` + CUDA ABI），并对不使用 `model_tools` 的 Harness（如 `seed`）完全豁免 `model_libraries`/`model_python` 失效；
  - **消除 `auto_fast_track` 双死锁**：`_fast_track_eligible_candidates` 放行全部为 `template_only` 或 `trivial_doc_edit` 的候选集；`_auto_fast_track_status` 在 VOI 饱和（`eff_ucb < min_delta` 或强模板非正超额）时不再被 `keep_rate >= 60%` 死锁；
  - **统一引导毕业门控与前沿留存**：提取共享 `_bootstrap_graduation_gate`（早退平台组亏空收紧至 `0.07`）、在 `_frontier_rank` 纳入 Gen 0 探针亏空权重、通过 `_select_bootstrap_frontier` 保留至多 4 路正交引导前沿并由 `_run_evolver_session` 自动透传至后引导轮 `run_evolver`；
  - **随机在任 `n_pool >= 4` 补齐、门控拒绝防冷重跑、复用崩盘收紧与 SD 感知接力尾损**：随机在任 `< 4` 复本/任务时触发增量补跑至 `>= 4` 再盲复用；已有 `>= 2` 次确定性 `check_candidate` 拒绝时跳过无效冷重跑；`_episode_healthy_for_reuse` 拦截同行正分下的 `0.0` 朴素回退及 `score < -0.15, spread > 0.35` 负向崩盘；`relay.py` 为单复本高胜率（`>= 75%`）候选引入有界 SD 尾损容差同时严守 `3.5 * task_cap` 硬红线。
- **进化情报、防误证伪 Playbook、模板直评榜、高产支系保留与 GPU 原生发现**（`evolution/{experience,playbook,evidence,pareto,discovery}.py`）：
  - **Playbook 防误证伪**：提取并记录 `template_gain`，对 `|hidden_delta| < 0.005`、正向模板剪刀差（`template_gain >= +0.005` 或传递 `>= 50%` 本地增益）及跨零 CI 严禁判 `CONFIRMED_REGRESSION`/`LOCAL_TO_HIDDEN_ILLUSION`；拦截单候选多机制捆绑（`>= 3` 标签）、剪刀差与基线失配触发的永久 `REFUTE` / `overfit_trap`；
  - **一等模板直评 `Version × Task` 排行榜与防崩塌交叉**：提取统一 `TEMPLATE_TASK_CRASH_THRESHOLD = -0.03`，将 `relay_stages` 未晋级候选一并纳入回合与模板直评双榜，剥夺单任务模板崩塌候选的 `★` 纪录与推荐 50/50 融合/交叉资格（优先基于模板直评预测计算 `eval_basis="template_direct"`），并在 `overview.md`/`archive.md`/`archive/README.md` 自动标注“回合重写掩盖模板崩塌”警示；
  - **高产支系保留与 GPU 原生 Mode B 发现引导**：`_clade_exhaustion` 保留仍有正向产出（`positive > 0` 或 `max_gain >= 0.001`）的高产支系；`build_island_table` 与 `select_stepping_stone_parent` 驱逐模板崩塌候选；`discovery.py` 为就绪内置训练器标注 `execution_tier`（区分 `PRED_VENV` 零 IPC CPU GBDT 与 GPU 专属算子）并在 `TASK_PROFILE.md` 警示避免通过 IPC 封装 CPU GBDT。
- **全仓验证与交付同步**：
  - 全仓验证：`make test`（**1,608 项单测全部通过，0 失败 / 0 错误**，57 项按预期跳过）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`worker_main.py` 独立隔离自检加载 `tabular_features` v2 通过；基于最终源码提交通过 `git archive | gzip -9n` 可复现重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 并同步双 V16 Colab Notebook `EXPECTED_SRC_SHA` 与 V21 摘要。

## ecogym 0.6.0（2026-12-20 V20 实跑根因闭环修复：单次拟合 O(T²) 探针、Mode B 契约/GPU 训练优化、外循环与接力加固及任务级诊断）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 V19 真实运行 SQLite 账本与轨迹法医审计，完成 5 大工作流根因修复（新增 5 套 V20 专项回归测试 `test_v20_{episodes,models,evolver,loop_relay,intel}_fixes.py`）并同步前端/CLI、遗留单测与双 V16 Colab 交付 Notebook：

- **回合评判与内循环选型修复**（`episodes/{judge,tools,runner}.py`）：
  - **单次拟合 `quadratic_probe`**：`_probe_quadratic_scaling_in_slot` 改为单会话单次拟合（在完整长前缀 `512` 行上仅 `fit()` 一次，通过快照复原或同实例复用在 `64` 行与 `512` 行尾部历史对比 `forecast()` 耗时），彻底消除带 `fit()` 最小样本守卫的 `O(1)` 集成模型误报 `4.65x–6.93x` 假阳性 `O(T²)` 拦截，同时保留对真实 `O(T²)` 推理循环的完整检出；
  - **参考基线感知 `keep_start()` 与早退下限**：`EpisodeTools` 接入 `max_ref_local`；`keep_start()` 无条件拒绝 `<= 0.01` 的非平凡下限以下起点，并在 `0` 次本地评估时拒绝低于 `max(0.10, max_ref_local)` 的弱/中游起点；`runner._deliberate_strong_template_keep()` 与 `_follow_up()` 的早退及零评估卡顿门槛同步对齐 `max_ref_local`；
  - **内循环 `walk_forward_selection` 门控校准**：有 `pre_fold` 时延迟单折 `uq_h` 拦截至双折 `wf_h`（保留单折 `2×` 灾难保护），透传精确的 `tripped_horizon`/`tripped_horizon_cap`/`effective_horizon_loss_cap`；新增受探针约束的有界 `pre_floor` 放宽（负起点转正 `-0.05` 与前折非对称 `-0.025`）及强起点探针修复放行（`probe_gain >= +0.10` 且 `wf_delta > 0`、`uq_delta >= 0`）。
- **Mode B 代理、客户端垫片与 GPU 训练器修复**（`episodes/models/{broker,client_shim,worker_main}.py`）：
  - **保留 `sandbox_py` 列顺序与 `int64` 元数据精度**：`client_shim.py:predict_artifact` 传入 `align_targets=False`，`broker.py:predict_artifact` 在 `is_sandbox_py=True` 时跳过目标前置重排、严格保持 `spec["columns"]` 顺序并镜像 `history_tail`/`values`、`mem_key` 纳入 `history_columns`，同时通过 `_to_int_meta_array`/`_coerce_int_meta_array` 保留 `time`/`history_len` 等整数元数据 `np.int64` 精度；
  - **修复 PyTorch TabM 与序列模型 GPU 训练瓶颈**：新增设备自适应批大小（`_resolve_tabm_batch_size` / `_resolve_torch_seq_batch_size`），为 `_fit_pytorch_tabm` 增补严格因果 15% 尾部验证切分（仅在训练前缀拟合缩放器、零泄漏）、早停（`patience=8`）与 `max_seconds` 预算控制，并消除 `_fit_sequence_estimator` 与 `_fit_pytorch_tabm` 内循环逐批 `.item()` GPU-CPU 同步（改为每 epoch 同步一次 + NaN/Inf 早退）。
- **进化器 Mode B 契约、`check_candidate` 质量/模块化/防硬编码门控与 OOD 快筛**（`evolution/{evolver.py,evolver.md}`）：
  - **无条件 Track-2 `sandbox_py` 路由与诊断持久化**：`inference_track == "sandbox_py"` 或含 `model_def.py` 时强制走自定义探针模板，将紧凑 `task_diagnostics` 与 `eval_error` 完整落盘至 `manifest["metrics"]`、账本与 `evidence/model_artifacts.md`；
  - **自定义训练契约、`train_prefix_schema.json` 与多模式 `dry_run.py`**：重写 `control_blind` 文档与契约说明，内置未来条件化序列训练器在含动作列时默认 `control_blind=False`；工作区就绪时基于 `calibration_fit_prefix` 生成只读（`0o444`）零泄漏 `evidence/train_prefix_schema.json`；`dry_run.py` 覆盖每种唯一 `(group, targets, len(columns))` 模式并在 `control_blind=True` 与动作敏感冲突时快速失败；
  - **前沿参照自动融合与质量门控升级**：朴素在任时 `train_standalone_model` 改与最佳非朴素存档前沿融合（记录 `frontier_err_corr` / `frontier_blend_*`）；`check_candidate` 强化单任务塌陷下限（`max(-0.05, inc - 0.15)`）、新增零技能格塌陷门控（`>= 25%`）、时距混叠检测（`h_min == h_max`）、`template/predictor.py > 550` 行无 `ecotk` 模块化硬门控、会话起点前沿回撤保护及基于当前套件目标词干动态提取的防硬编码门控（零硬编码领域词）；
  - **含 OOD 的 `scope="fast"`、粘性 `auto_fast_track` 与提示词更新**：`_fast_benches()` 每组同时纳入基础任务与切片/OOD 任务及最大基线差距任务；`auto_fast_track` 激活后严格强制纯模板路径；更新 `evolver.md` 与 `brief()` 禁止无条件过早 `keep_start`、要求按可观测数据结构分体制记录经验并引导模块化模板。
- **外循环与接力调度器修复**（`evolution/{loop,relay}.py`、`cli.py`、`web/plugin/lib/client.js`）：
  - **修复 `_gen0_repeats()` 在 `C=8` 失效**：`gen0_auto_repeats=True`、`n_tasks <= 8`、`concurrency > 4` 且 `concurrency >= n_tasks` 时自动升至 `R=4` 降低种子基线标准误；
  - **强制 `max_steps` 引导毕业三重门控**：新增 `_bootstrap_max_steps_graduation_reason()` 校验相对在任智能体基线（`>= 0.85 * inc_agent_score`）、最差单任务（`>= -0.05`）与最大组亏空（`<= 0.12`），未达标时诚实拒绝毕业并记录原因；
  - **封堵接力过半胜尾损漏洞、提升阶段下限至 `35.0` 分钟并引入 SD 感知 `R=1` 垫脚石容差**：`_relay_tail_loss_rejected()` 同时作用于 `_relay_beats_incumbent()` 与 `select_finalists()`（过半胜也拦 `worst_loss > 2.0 * task_cap` 且 `hl_delta < 0.5 * worst_loss`，无条件拦 `> 3.5 * task_cap`）；`MIN_STAGE_MINUTES` 由 `15.0` 升至 `35.0`（同步 `client.js` 与 `cli.py`，使 `evolver_minutes=60` 稳定退化为不饥饿的单段，双阶段自 `>= 70m` 启动）；单复本高胜率垫脚石按在任复本 SD 有界放宽（封顶 `2.5 * task_cap`）；
  - **崩盘异常值复用过滤与粘性 `auto_fast_track`**：过滤 `tool_loop_aborted=True`、`0-eval/0-sub` `auto_ratchet` 异常及非探针套件同行崩盘异常（`score < -0.25` 且同行正分、极差 `> 0.50`）；`auto_fast_track` 在非末代自动保持 `force_template_only=True`。
- **进化情报、死枝驱逐与 Mode B 内置 GPU 训练器发现**（`evolution/{evidence,pareto,discovery}.py`）：
  - **逐任务/逐格诊断、`Version × Task` 排行榜与退化笔记标注**：`pareto.py` 与 `evidence.py` 在 `archive/README.md` 与 `evidence/archive.md` 顶部渲染有界 `Version × Task` 绝对分数矩阵（标注各任务纪录保持者 `★`），在套件均值下方补报逐任务逐格相对在任与纪录保持者的最差差值，并对引入单任务退化（`< -0.02`）版本的笔记、`lessons.md` 与 `prior_runs.md` 自动附加未核实退化警示徽章；
  - **驱逐耗尽/停滞支系**：`build_island_table()` 与 `select_stepping_stone_parent()` 驱逐已耗尽（`children >= 2`）或停滞支系（`stagnant` 或 `>= 3` 负子代无正后代），杜绝死枝反复占位；
  - **动态暴露全部就绪内置 GPU/神经/表格训练器**：`discovery.py` 动态内省 `TRAINER_CATALOG` 与 `probe_capabilities(device)` 填充 `ready_builtin_trainers` 并在 `TASK_PROFILE.md` 给出精确调用契约，优先复用内置训练器而非重复安装重依赖。
- **Colab Notebook 同步与最终全仓发布审阅**：
  - 双 V16 Colab Notebook（Mode A CPU C32 & Mode B GPU C16）100% 保留 V18/V19 安全加固（`SNAP_DIR`、`/tmp/dsh_web.log`、`/content/ecogym-*.tar.gz` 权限与清理、`concurrency=8`），将所有 `relay_stages=2` 套件配置的 `evolver_minutes` 同步提升至 `75.0`（确保每阶段 `>= 35m` 正常激活双阶段接力）；Mode B Cell 2 新增尽力而为可选 `pytabkit` 安装（保留 `numpy>=1.26` 与 `scikit-learn>=1.6,<1.10` 核心版本锁，开箱支持 `realmlp` 且下载异常不阻断环境构建）；
  - **发布前两轮全仓深度复核加固**：
    - 修复 `evidence.py:_collect_archive_task_cell_intel` 用终态 `view["incumbent"]` 预填 `running_best` 导致多代采纳运行中早期优胜版本被跨时间误判为“落后未来纪录”并误标退化警示徽章的问题（改为严格按 `seed` 与各代在任时序递推）；
    - 修复 `evolver.py` 前沿回撤门控（`frontier_local_scores`）未过滤探针/诊断失败或隐藏期净退化存档候选导致过拟合坏版本永久卡死后续诚实候选的问题（新增 `_is_disqualified_frontier_candidate` / `excluded_frontier_digests` 隔离）；修复 `_resolve_frontier_blend_reference` 误吞 `Cancelled` 信号及 `_evaluate_probe_template` 在前沿预热取消时未清理临时目录 `checks/probe-*` 的资源泄漏；
    - 修复 `worker_main.py` 两阶段序列训练（`two_stage_orthogonal=True`）在 Stage 1 提前超时或 NaN 中断时仍无条件启用未训练随机控制头（`control_head_active=True`）导致推理/重载注入随机噪声的问题（保持禁用并置零 `fut_scale`/`fut_linear`，上报 `stage2_ran`）；提取 `_resolve_max_seconds()` 与 `_resolve_val_fraction()`，在批大小与预算解析中统一拒绝布尔与非有限值；
    - 对齐 `loop.py:_auto_fast_track_force_template_only` 与 `_fast_track_note` 对显式 `template_fast_track=True` 的优先级一致性；同步 `cli.py` `--gen0-auto-repeats` 帮助文案；将 3 处可选离线账本回放单测改为环境变量配置（清除全部本机路径）；更新 `README.md` 至 19 套基准（13 套 v2、4 套 `@2` 物理孔隔离）与 1,559 项单测基线；
  - 全仓验证：`make test`（**1,559 项单测全部通过，0 失败 / 0 错误**）、`make lint`（0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`worker_main.py` 独立零 `PYTHONPATH` 自检通过，并基于最终源码提交通过 `git archive | gzip -9n` 可复现重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 与同步双 Colab Notebook `EXPECTED_SRC_SHA`。

## ecogym 0.6.0（2026-12-19 V19 全仓逐行深度审阅：沙箱/因果/评测/Mode B/进化/Web 与 Colab 全链路加固）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；在 V18 基础上完成覆盖全仓 8 个模块域的 100% 逐行深度审阅与闭环修复（共落地 8 组源码修复 + 4 项 Colab 安全/持久化加固与 8 套 V19 专项回归测试，升级 `LOADER_VERSION = "ecogym.loaders/5"` 并扩展至 19 套内置基准）：

- **核心协议、内核、评测与物理隔离加固**（`protocol/views.py`、`kernel/{ledger,fs}.py`、`evaluation/{harness,probes,suite}.py`、`task/{isolation,suite}.py`、`arena/genome.py`、`solvers/base.py`、`harness/seed/template/ecotk/features.py`、`data/catalog.py`）：
  - `Origins.future_known(..., allowed_roles=...)` 严格对 `self._known_future_roles` 取交集，彻底堵死 `known_future_roles` 为空时的未来列泄漏旁路；
  - `Ledger` 新增 `_harden_sqlite_files()`（以 `O_CREAT|O_EXCL|O_NOFOLLOW` `0o600` 预创建并全生命周期将 `.sqlite3`/`-wal`/`-shm`/`-journal` 锁定为 `0o600`）与 `Ledger.checkpoint(mode)`；`kernel/fs.py` 为安全打开补加 `O_NONBLOCK` 并将全部 `OSError` 规整为 `CopyError`；
  - `evaluation/{harness,probes}.py` 在 `np.clip` 前将 `+/-inf` 保留为 `np.nan` 以施加缺测罚分 `MISSING_PENALTY = -1.0`，`Bench.__init__` 对空/非有限校准目标保护 `SCALE_FLOOR`；`_predict_streaming_predictor` 按 episode 独立深拷贝并顺序推进全历史行（覆写步前克隆、基线步无污染推进），`deepcopy` 失败时显式抛 `RuntimeError`；`evaluate_probe_gate` 严格模式对 `failed`/未达标/失败探针名 fail-closed；
  - `task/isolation.py` 对 `strict_disjoint=True` 的多 episode 或未解析单元 fail-closed，按数据池命名空间隔离物理单元，免除非严格 `@1` 套件自检同时持续拦截 `@1 -> @2` 物理单元走私；`task/suite.py` 修正单侧置信水平文案；
  - `arena/genome.py` 修正 `int` 轴线性与对数映射返回 `int` 及 `edit_from_dict` 校验；`solvers/base.py` 校验 `Genome.from_dict` `Mapping` 字段；`ecotk/features.py:time_of_day` 改用时间差除 `Timedelta(hours=1)` 原生兼容 pandas 3.1 任意时间精度；`data/catalog.py` 升级 `LOADER_VERSION = "ecogym.loaders/5"` 自动失效 V19 之前缓存的水域帧。
- **领域包与 `@2` 多域物理隔离套件扩展**（`domains/hydrology/{__init__,expert}.py`、`domains/hydrology/suites/world_model_{4,5}domain_v2.toml`、`domains/aquatics/{fetch,loader,expert}.py`、`domains/greenhouse/{loader,control_expert}.py`）：
  - 新增 `ecology.world_model.4domain@2`（8 训 / 10 留）与 `ecology.world_model.5domain@2`（10 训 / 11 留）绑定微宇宙 `@2` 物理孔严格零交集任务卡，全仓内置套件增至 **19 套**（保留 `@1` 历史兼容）；
  - `aquatics/fetch.py` 补充 `wind_speed_unit=ms` 修复风速 3.6× 单位错位；`aquatics/loader.py` 消除 `generate_synoptic_nwp_vintages` 全回合 `np.nanmax` 未来泄漏（改用物理晴空包络上限实现严格切片不变性）、将 `compute_storm_flow_flag` 与 `compute_aquatic_event_flag` 升级为严格因果扩张分位数并要求相邻日步长 `diff == 1`、修复 Parquet V1/V2 全空 `RLE_DICTIONARY` 页解码 `IndexError` 与微负 GRIB 降水噪声截零；
  - `aquatics/expert.py` 按有效 `(op, col, eff_past)` 去重以保留 `h=1` 跨列差分并消歧特征命名；`hydrology/expert.py` 对精确节点命中短路避免 `0.0 * NaN` 污染；`greenhouse/{loader,control_expert}.py` 钳位 Tetens 公式避开 `-237.3 °C` 极点并在诊断中标记越界原始温度。
- **回合运行时、沙箱与工具链加固**（`episodes/{tools,sandbox,predictor_runner,agent,judge,trajectory,export,gateway,providers,governor,search}.py`）：
  - `tools.py:run_audit_hook` 改用最小白名单环境变量（零宿主 API Key 泄漏）与 `start_new_session=True` + 退出/超时无条件 `killpg`；`EpisodeTools._selection` 全路径透传 `candidate_probes` 与 `min_probe_pass_rate` 使朴素起点前折放宽真正受探针约束；
  - `sandbox.py` 为 macOS Seatbelt 封堵 `/private/var/tmp` 并切换为默认拒绝写白名单；`UserIsolationBackend` 硬化 `ledger.sqlite3`/`-wal`/`-shm`/`-journal`（`0o600`）与 `trajectories/`/`harnesses/`（`0o700`）并纳入 `verify_isolation()` 与启动自检；`BubblewrapBackend` 保留并重建受遮蔽软链（兼容轻量运行期桩对象）；
  - `predictor_runner.py` 与 `_HOOK_RUNNER` 在 `exec_module` 前注册 `sys.modules` 修复 `from __future__ import annotations` + `@dataclass`/`deepcopy`；`agent._stop` 与 `judge._Program.close` 无条件清理整个进程组；`judge._extract_reply_matrix` 拒绝 `+/-Infinity` 防止溢出被裁剪为有限值；
  - `trajectory.py` 与 `export.py` 准确归因 `auto_workspace_check` 与 `auto_workspace_ratchet`；`gateway.py` 修复含 SSE 心跳/usage 块的 `assemble()` 回复拼接及 `degenerate_graceful_stop` 分片分隔符；`providers.py` 丢弃 `reasoning` 字段并展开 `~`；`governor.py` 按对象身份弹栈；`search.py` 保护 EuropePMC 映射字段并为 arXiv 限流锁接入取消事件。
- **Mode B 模型代理、工作进程与按需获取加固**（`episodes/models/{worker_main,broker,client_shim,artifacts,acquire,config}.py`）：
  - `worker_main.py` 全面清理 JSON 输出中的非有限 `NaN`/`Inf`（`allow_nan=False`），修复 `_causal_impute_1d` 首段因果填充、跨批次独立性非有限/OOM 检测、独立制品 `future_columns` 透传、跨 TabM/RealMLP/RidgeMLP/GBDT 统一的 `action_monotonicity` 屏蔽持久化、GBDT `best_it > 0` 判定、空批短路以及 `RevIN` 符号保持分母 / `nsm_ude_pulse` 有序时距 / `TiRex-2` 未配对协变量 / `tabicl_v2` 真实设备记录；
  - `broker.py` 与 `client_shim.py` 补齐 `predict_sequence`/`predict_artifact` 列对齐与 `future_columns` 透传、修正 `_history_columns` 后对齐键与自定义预测器位置参数绑定，并将预执行算力槽等待超时（`_ComputeSlotWaitTimeoutError`）与预热熔断解耦；
  - `artifacts.py` 拒绝将预训练 `MODEL_CATALOG` ID 混入 `trainers` 声明；`acquire.py` 为长/清洗修订名追加确定性 SHA-256 后缀并拒绝 0 文件权重替换；`config.py` 加锁同步 `ModelToolsContext.ensure_broker` 与 `release_http_session`。
- **进化器、主循环与进化情报分析闭环修复**（`evolution/{evolver,loop,verify,relay,fold,process,ensemble,pareto,evidence,experience,playbook,discovery}.py`）：
  - `evolver.py` 修复无季节特征表格制品推理维度、停滞垫脚石保留在任壳体、活跃 `[agent]` 选项变更检测、7 处宽泛 `except Exception` 前补全 `except Cancelled: raise`、`task_diagnostics` 透传、自定义制品 `dict` 未来输入与 `CONTROL_BLIND` `NaN` 保留、`_transplant_template` 回测保留及 `model_artifacts.md` 文件锁原子写入；
  - `verify.py`/`loop.py`/`relay.py`/`fold.py`/`process.py`/`ensemble.py` 修复增量刷新合并（不覆盖 Gen 0 多复本）、训练回合 `EpisodeConfig.context` 补齐 `require_probes`、`holdout_leakage` 索引接力与剪枝候选、引导步 `generation=1` 与单调模型上下文、接力 `select_finalists` 任务并集与 `min_delta`/`task_cap` 透传、阶段续跑 `stage_seen` 去重、引导笔记归属隔离、`ThreadPoolExecutor` 异常取消、按时间序聚合 `ensemble_scores` 及在任模型监视刷新；
  - `pareto.py`/`evidence.py`/`experience.py`/`playbook.py`/`discovery.py` 修复不可哈希 AST 切片（如 `df[["a", "b"]] = 0.0`）崩溃、统一 Mode B 运行时家族表、过滤跨代/非有限目标与按轮去重分时距归因、修正 HDA 直接在任 `decision_delta` 与对比转录本实体化、补强 `experience.py` 缩进恢复/未解析代码双轨扫描与多步长单位 YAML 时距键、`playbook.py` 跳过 `timeout_contaminated` 并按时间顺序继承历史条目、`discovery.py` 覆盖引导步 `prior_search_broken` 与 `search_unavailable`/损坏 gzip 容错。
- **服务层、CLI、DSH Web 代理与前端修复**（`service.py`、`cli.py`、`web/__init__.py`、`web/plugin/lib/{index,client}.js`）：
  - `index.js` 在上游断流时及时销毁下游未结束响应（消除 JSON/SSE 永久挂起）并严格校验点段规整后的 `/api/ecogym` 前缀及 `new URL()` 异常处理；
  - `client.js` 修复 `Scoreboard` 对象型 `harness` 字段提取、Gen 1 引导毕业轮进化器页回退、`useResource` 并发竞态序号保护、后端重启/切换自动失效缓存、`TaskEvolutionMatrix` 重复候选去重、`ready` 状态暴露「重新启动后端」按钮，并在面板中置顶收录 `@2` 四/五域套件；
  - `service.py` 在 `episode()` 孤立判定前同步读模型、`close()` 有界等待在途 `start_evolution()` 并落盘中断状态、`resume_stopped()` 监视最新在任模型；`web/__init__.py` 修正 `status()` 路径与类型防护并以 `0o600` 原子替换写入 `dsh-plugin.json`；`cli.py` 修复 `episode run`/`runs`/`verify`/`expert answer`/`expert note` 的 `--json` 输出一致性。
- **Colab Notebook 安全加固与可复现交付**：
  - 双 V16 Colab Notebook（Mode A CPU C32 & Mode B GPU C16）落地全部 4 项安全与持久化修复：`DSH_WEB_LOG`（`/tmp/dsh_web.log`）改用 `os.open(..., O_WRONLY|O_CREAT|O_TRUNC, 0o600)` + `os.fchmod` 创建并纳入 Cell 3 `ecogym-agent` 隔离金丝雀；`SNAP_DIR` 在创建与 `_sync_backup()` 中强制 `0o700` 并纳入金丝雀探针；同步后将 `/content/ecogym-*.tar.gz` 锁为 `0o600`、临时打包改在 `0o700` 目录内配合 `try/finally` 清理、`TOKEN_FILE` 与 `WEB_URL_FILE` 经 `os.open(..., 0o600)` + `os.fchmod` 无竞态写入；Cell 4 保活循环在 `ecogym serve` 退出 `break` 前执行最终 `sync_fn()` 同步；同步升级至 `19/19` 套件校验与 V19 可复现归档 `dist/ecogym-src-v16-final.tar.gz`；
  - 新增 8 套 V19 回归测试（`test_v19_{core_data_eval,domains,episodes_runtime,episodes_models,evolver,evolution_loop,evolution_intel,surface_web}_fixes.py`），同步更新 `docs/datasets-and-suites.md` 至 19 套内置基准；全仓 `tests` 单元测试（含 pandas 3.1 运行时验证）、`uvx ruff@0.16.7 check` 与 `node --check` 全部通过（0 失败 / 0 错误）。

## ecogym 0.6.0（2026-12-19 V18 沙箱安全闭环、数据交错、进化门控与 Mode B 全链路根因修复）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 4 路 V17 真实运行 SQLite 账本深度审计，完成沙箱隔离防逃逸、微宇宙物理孔轮询交错、内循环诚实救援与小块校准、死胡同与 Playbook 归因修复、Mode B 自定义训练与动态获取闭环、复用指纹与小套件分层采纳门控，以及双 V16 Colab Notebook 安全加固与可复现归档交付：

- **P0 沙箱隔离加固、微宇宙孔序交错与二值动作探针修复**（`episodes/{sandbox,judge}.py`、`domains/microcosm/control_loader.py`、`data/catalog.py`）：
  - `sandbox.py` 将 `ecogym` 安装源码目录、仓库根、`host_venv` 与服务日志统一纳入 `protected_roots()`（Seatbelt/Bubblewrap 含共享只读根后置遮蔽）及 `UserIsolationBackend._harden_protected_roots()`（`0o700`/`0o600` 与 `root:root` 属主锁定），新增导出 `verify_isolation()` 与启动 fail-closed 自检，彻底封堵沙箱读取源码、基准配置、宿主 venv 与服务日志；
  - `domains/microcosm/control_loader.py` 新增 `_interleave_env_community()`，在 `@1`/`@2` 的 `calibration_fit` 与 `calibration_uq` 内按 `(env, community)` 轮询交错排布物理孔（物理孔集合 100% 不变且 5 阶段零交集），确保 `VAL_FRAC=0.16` 尾部与 `PRE_FIT_SHARE=0.55` 前折完整覆盖全部物种与群落；`catalog.py` 升级 `LOADER_VERSION = "ecogym.loaders/4"` 自动重建旧缓存；
  - `judge.py:build_joint_future_probe_scenario` 对二值 `{0, 1}` 未来动作列执行域内 `0.0 <-> 1.0` 翻转（替代 `+std < 0.5` 微扰），消除脉冲动作列的 `future_ignored` 误报。
- **P0 内循环诚实救援、小块前折校准、探针平局排序与首轮 MCP 预检**（`episodes/{tools,gateway,agent}.py`）：
  - `tools.py` 新增 `NON_TRIVIAL_START_SCORE = 0.01` 与 `_has_nontrivial_start()`，朴素起点（`<= 0.01`）下 `budget_rescue` 与 `_audit_submission` 不再误称“不会记 0 分/切勿提交”，而是明确提示回退朴素种子得 `~0.0` 并引导提交已验证正分方案；`walk_forward_selection` 引入基于有效块数的 `pre_block_scale` 缩放与朴素起点有界容差（`-0.025` 封顶，深退步与探针失败仍严格拦截）；
  - `final()` 与 `_rank_key()` 在 `1e-4` 得分窗口内优先采纳更高 `probe_pass_rate`；`apply_probe_non_regression_guard` 区分 `probe_below_required_floor` 与 `probe_regression_above_cap`；新增导出 `aggregate_runtime_blackbox_warnings` 跨任务去重并按任务标注 `O(T²)`/表格/序列基础模型/未来敏感告警；
  - `gateway.py` 与 `agent.py` 新增首轮 `mcp__ecogym__*` 预检（缺失即刻中止 `infra_failed` + `termination_reason="mcp_tools_missing"` 秒级重试，不耗上游额度）、连续第 2 次空转/轮询 bash 回合注入单次纠偏提示、修复裸 `:` 正则，并在 `Session` 持久化 `mcp_tools_missing` 与 `termination_reason`。
- **P0 死胡同与 Playbook 归因修复、`check_candidate` 硬门控与 Mode B 训练/获取加固**（`evolution/{playbook,experience,evolver,discovery}.py`、`episodes/models/acquire.py`）：
  - `experience.py` 与 `playbook.py` 支持无 `reset_candidate` 拷贝时的隐式父代自动推断（`base_inferred=True`），将父代差异归因扩展至全部负/混合裁决，并将 `credible_veto` 伴随过半胜率与强正向组增益的候选归类为 `TRADE_OFF_SPECIALIST`，避免正向核心机制被误判为 `harmful_pattern`；
  - `evolver.py:dead_ends` 与 `_dead_end_soft_exempt_reason` 排除活跃前沿/引导前沿垫脚石、共享模板骨架上的新非模板工作流编辑与冷启动实质性增量模板改动；`check_candidate` 移除 `min(ep_rate, min_rate)` 截断以对齐外循环探针下限，新增本地单任务/单元塌陷硬拦截与严重 `O(T²)` 实测硬门控，接入 `aggregate_runtime_blackbox_warnings` 去重汇总，加锁串行化并行 `check_candidate`、收敛 `_screen_templates` 嵌套并发并修正超时文案；
  - Mode B 自定义训练脚本在任务含动作列时默认 `control_blind=False`（启用 `control_blind=True` 时同步在训练载荷清零有限动作列保持训练-推理一致）；`dry_run.py` 升级为双输入窗口 + 动作扰动检测并 fail-closed 拦截全零/常数/动作不敏感输出；`acquire.py` 将导入冒烟超时升至 `45s`、区分 `passed`/`timeout`/`failed` 并在 `ImportError` 时先拦截后登账；`discovery.py` 注入已获取包/模型清单、将 `recent_competitive` 放宽至近 3 年，并衔接引导步研究记录以严格执行 1 轮调研冷却。
- **P0 复用指纹隔离、无偏池剪枝、崩盘异常值定向刷新与小套件分层采纳**（`evolution/{loop,fold,process,relay}.py`、`evaluation/suite.py`）：
  - `loop.py:_measurement` 仅对 `model_python` 二进制与核心科学计算/ABI 包计算指纹，Mode B 动态安装增量扩展包不再使 Gen 0 `seed` 复用失效；`_prunable_candidates` 基于无偏历史池与退化过滤后的在任分数施加 SE 感知负向门槛；`_episode_attribution`/`_template_attribution` 保留未完结复本的 `partial=True` 归因；未采纳轮次以无偏池分数更新前沿消除震荡；
  - `_episode_healthy_for_reuse` 在复用锚点过滤探针失守的灾难性崩盘回合（`score < -0.25` 且 `probe_pass_rate < 0.50`），`_targeted_incumbent_reuse_plan` 仅对双复本高离散/异常任务定向补跑刷新；冷启动引导步支持全硬门控达标平台早退；
  - `suite.py` 为 `3 <= K < 8` 多复本固定基准新增 Beran 预枢轴分层自助法采纳路径（`basis="stratified_bootstrap"`），保持同组日块相关与 Bonferroni 族错误率控制并配合零可信退化、Group-DRO 最差组非负与 `>= ceil(0.75 * K)` 任务胜率防特化护栏；
  - `fold.py` 与 `process.py` 在毕业轮透传 `bootstrap_evolvers`/`bootstrap_steps` 并修复 `evolver_session(view, 1)` 404；`relay.py` 不再以未晋级候选覆盖 `elites[0]` 在任指标（改存 `best_candidate_*`）。
- **Colab Notebook 安全加固与验证交付**：
  - 加固双 V16 Colab Notebook（Cell 2 锁定 `/opt/ecogym/repo` 与 `/opt/ecogym/venv` 为 `0o700`；Cell 3 锁定 `/tmp/ecogym_serve.log` 为 `0o600` 并扩展 `ecogym-agent` 隔离金丝雀强制断言 `/opt/ecogym/repo` 与 `ecogym.__file__` 均为 `BLOCKED` 及执行 `verify_isolation`；完整保留 `concurrency=8`、单线程 BLAS/OMP 与 V17 Cell 4 参数）；
  - 新增 4 套 V18 单元测试与实跑账本回放套件（`test_v18_sandbox_data_runtime.py`、`test_v18_episode_tools.py`、`test_v18_evolver_playbook_modeb.py`、`test_v18_loop_suite_adoption.py`），全仓 `tests/ecogym` **1,364 项单测全部通过（0 失败 / 0 错误**，51 项按预期跳过）、`uvx ruff@0.16.7 check` 0 错误，并可复现重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 同步双 Colab Notebook。

## ecogym 0.6.0（2026-12-19 V17 冷启动模板引导、6 项效率/统计闭环修复与 Mode B 双轨因果化）

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 6 路真实运行 SQLite 账本与轨迹深度法医审计（`62355e4..fe883fa`），完成冷启动模板引导、双端锚定低谷防护、6 项运行期/统计核心缺陷修复、门控与预算收敛，以及 Mode B 双轨因果约束与调研期动态获取闭环，并同步更新双 V16 Colab 交付 Notebook 与精简归档 `dist/ecogym-src-v16-final.tar.gz`：

- **P0-1 冷启动 Top-2 确定性模板引导 → 正式全智能体毕业验收**（`evolution/{loop,fold,verify,evolver}.py`、`web/plugin/lib/client.js`）：
  - `EvolveConfig` 新增 `bootstrap_max_steps: int = 3`（设为 `0` 可关闭）；当 `auto_fast_track=True` 且 Gen 0 归因显示在任模板大幅落后智能体基线（`inc_agent_score - inc_tpl_score > 10 * min_delta`）时自动进入冷启动引导态，持久化 `bootstrap_step_started`/`bootstrap_step_finished` 账本事件并由 `fold.py`、`verify.py` 与前端 `client.js` 完整支持断点续跑、账本校验与进度展示；
  - 维护 Top-2 `bootstrap_frontier` 正交多样性，每步仅执行单阶段 `force_template_only=True` 进化器（渐进预筛探针线 `max(0.55, min_probe_pass_rate - 0.10)`），通过全任务 `model_selection` 确定性直评推进前沿并配备 2 步无进展安全退出；满足全部硬门控且超越在任基线后经正式单侧 Wilcoxon 毕业对照晋升，零门控放松。
- **P0-2 双端锚定低谷防护与冷启动 Group-DRO 排序**（`evolution/{loop,evolver}.py`、`evolution/evolver.md`、`episodes/{runner,workspace}.py`）：
  - `loop.py:_extract_agent_local_baseline` 提取严格本地可见的 `calibration_uq` 在任中位基线（零隐藏期泄漏）并透传 `run_evolver`；`screen_templates` 逐任务报告 `agent_local_ref` 与 `gap_vs_agent_local`，在候选陷入中间锚定低谷（`>= 0.05` 且落后本地基线 `> 0.015`）时发出 `anchoring_risk_warning`，冷启动阶段启用 Group-DRO 排序键抑制单组塌陷；`evolver.md` 补充域无关多家族样本外凸融合指引；
  - `runner.py` 以相对局部参考 `max(WEAK_START_THRESHOLD, max_ref_local)` 触发弱起点快速重写引导；`workspace.py` 提供只读 `notes/start_backup/`（自动排除出 `submission/`）并在 `TASK.md` 增补两轮渐进失败后的干净重写逃生通道与轮询禁令。
- **P0-3 6 项运行期与统计核心缺陷修复**（`evolution/{evolver,loop}.py`、`episodes/{gateway,runner}.py`）：
  - **进化器分级超时保护**：`collect()` 为每个候选的 `inspect()` 绑定独立 `_DeadlineCancel`（Mode A `240s` / Mode B `360s`）杜绝超时后长挂；`screen_templates` 引入单变体分级超时（`fast`: `180s/300s`，`full`: `300s/480s`），并保持 `inc_tpl` 在 `sys.path` 上支持懒加载导入；
  - **VOI 快通解锁**：`_recent_template_attribution_voi` 新增截断正超额 `ucb_pos` 与 `max_over`，`_auto_fast_track_status` 取 `min(ucb, ucb_pos)` 并增加高留存低超额兜底条件（严格保持高噪声场景零误触）；
  - **零分超时池清洗**：`_episode_health_fields` 持久化 `kept_start`/`auto_ratchet`/`auto_workspace_ratchet`/`start_local_score`，`_episode_healthy_for_reuse` 与 `_should_retry_degenerate_episode` 精准过滤朴素起点零提交超时回退的 `0.0000` 污染条目并保留有效回合；
  - **健康起点边际收益早退**：`runner.py` 将 `CONTINUE_SHARE` 提升至 `0.35`，健康非弱起点连续多次不同代码本地评估无超噪声增益时主动早退并引导显式调用 `keep_start(reason)`；
  - **工具轮询死循环熔断**：`gateway.py:_ToolLoopBreaker` 识别 `sleep N` 与复合轮询 shell 命令（含 `/dev/null` 重定向）、将 `noop_threshold` 收紧至 `3`、新增连续轮询累计耗时 `>= 180s` 熔断及连续 3 次重复失败 Action-Error 熔断；
  - **独立训练 `segment_id` 透传**：`_run_custom_trainer_script` 写入 `int64` `segment_id` 至训练载荷并在 `manifest.json` 标记 `has_segment_id=True`。
- **P1 内/外循环门控校准、死胡同修复豁免、接力 EB 收缩与预算收敛**（`episodes/tools.py`、`evolution/{evolver,relay,loop}.py`、双 V16 Notebook）：
  - `tools.py` 更新 `MIN_PRACTICAL_GAIN=0.005`、`SE_LADDER_C0=0.85` 与前折最大退步封顶 `PRE_MAX_LOSS_CAP=0.025`（保留 `SE_PRE_Z=0.90`）；
  - `evolver.py` 将 `dead_end_problems` 移至 `_judge_template` 与探针/诊断聚合之后，持久化历史探针/违例/最差组指标并对实现定向修复的候选降级为软警告；
  - `relay.py` 对单锚点 `carried_leader` 施加 `0.25` 经验贝叶斯收缩并避免负偏移误伤未测亚军；
  - `loop.py` 保留 `STOCHASTIC_INCUMBENT_REUSE_MAX_AGE=2`，缓存过期且历史健康池已有 `>= 2` 复本时仅增量补跑 `1` 复本/任务并入无偏池，并支持高并发 Gen 0 自动扩展至多 4 复本（`gen0_auto_repeats=True`）；双 Colab Notebook 默认预算收敛至 `minutes=30.0`、`evolver_minutes=60.0`（双阶段）/ `45.0`（单阶段）并显式设置 `bootstrap_max_steps=3`。
- **P2 Mode B 双轨因果约束、Track-2 切片干跑与调研期预置动态获取**（`episodes/models/{worker_main,broker,client_shim}.py`、`evolution/{evolver,discovery}.py`）：
  - **Track A 跨任务独立训练 `control_blind=True`**：`train_standalone_model` 对通道独立跨任务模型默认启用 `control_blind=True`（经 SafeTensors 清单与 `broker.py` 完整持久化透传，推理期对控制列严格零敏感 `∂g/∂u_action == 0`），并评估最优样本外凸融合输出 `blend_probe_pass_rate` 与 `blend_diagnostic_violation_rate`；
  - **Track B 单任务因果单调与正交约束**：`fit_sequence`/`fit_tabular` 新增域无关 `action_monotonicity`（`-1 / 0 / +1`），在 `_FutureConditionedSeqNet` 中以 `sign * softplus(W)` 与 `0` 列结构屏蔽保证跨目标中性、配合仿射等变有限差分反事实正则与可选 `two_stage_orthogonal=True`，并在 GBDT 中透传 `monotone_constraints`；
  - **Track-2 沙箱切片干跑与调研期预置获取**：自定义训练脚本导出 `model_def.py` 后立即在沙箱执行单任务切片契约干跑输出精确诊断；`_discover_methods` 在 `model_acquire_enabled=True` 时预挂 `install_model_package` 与 `download_model_weights`（复用全部安全门控与导入冒烟检查）。
- **验证与可复现交付**：新增 3 套 V17 回归测试（`test_v17_episodes_and_models_fixes.py`、`test_v17_bootstrap_and_loop_fixes.py`、`test_v17_evolver_relay_and_modeb_fixes.py`）；全仓单测 **1,314 项全部通过（0 失败 / 0 错误**，51 项按预期跳过）、`uvx ruff@0.16.7 check` 0 错误、`node --check src/ecogym/web/plugin/lib/client.js` 通过、6 路真实 SQLite 账本离线回放与无 mock PyTorch/SafeTensors 端到端集成测试全部通过，并基于提交使用 `git archive` 可复现构建精简归档 `dist/ecogym-src-v16-final.tar.gz` 同步双 Colab Notebook。

## ecogym 0.6.0（2026-12-16 V15 / V16 全 5 域自主建模与最终交付版里程碑）— 零预下载自主 Mode B、按需动态获取与 17 项全仓审阅闭环加固

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；汇总 V15 五域可控生态世界模型扩展、V16 零预下载自主 GPU 建模与智能体按需动态获取架构重构，以及最终交付前全仓深度审阅 **P0–P2 共 17 项闭环修复** 与 V16 全 5 域最终交付包（`colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb`、`colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb`、`dist/ecogym-src-v16-final.tar.gz`）：

### V16 最终交付全面审阅闭环修复（2026-12-18：CPU 6 项 + Batch A 核心/Mode B/Colab 加固 + Batch B 微宇宙 `@2` 物理孔隔离协议 + 9 项对抗审阅加固）
- **CPU 进化平台期与门控 6 项修复**（`evaluation/suite.py`、`evolution/{evolver,loop}.py`、`evolution/evolver.md`、`episodes/{tools,runner}.py`）：
  - `compare_suite` 在确定性评测下新增严格平局帕累托解锁（`strict_tie_pareto`）：允许 8 任务存在精确平局（`interval[0] == 0.0`）且至少 1 任务增益 `>= min_delta`、零任务退化超过 `PARETO_TIE` 时以 `pareto_improvement` 采纳（非确定性评测严格禁用）；
  - `dead_ends` 排除纯净正增益且无探针/单任务退化的 `below_practical_delta` 微步迭代，避免将有效增量误记为死胡同；
  - `_fast_track_note` 精确呈现 `task_cap`/`PARETO_TIE`/`PLATEAU_TASK_TOLERANCE` 与区间跨 0 口径，新增 `_is_trivial_doc_only_shell_edit` 与 `_fast_track_eligible_candidates` 防止极小文档微调劫持退出快速通道，并统一 `_fast_track_regime` 末代对称性与单波早剪策略；
  - 冷启动（在任本地均分 `<= 0.05`）纯说明/无模板改动候选在 `evolver.md` 与 `check_candidate` 双端硬拦截；
  - `EpisodeConfig` / `EpisodeTools` 透传套件 `min_probe_pass_rate`，`apply_probe_non_regression_guard` 为弱起点本地探针引入有界二级棘轮上限。
- **Batch A 核心门控、进化循环、Mode B 与 `verify.py` / Colab 6 项加固**（`evolution/{evolver,loop,relay,pareto,verify}.py`、`episodes/{tools,judge,search}.py`、`episodes/models/{worker_main,acquire}.py`、两份 V16 Notebook）：
  - `_smoke_entries` 保留 `coverage`/`origins`/`diagnostics`，`_cacheable_stage_reports` 剔除瞬态诊断错误实现三态缓存并在后续调用自动重试；
  - `recover_invalid_start` 升级为独立自检（`recovery_score_below_floor`、前折与探针 fail-closed：`probe_eval_error`/`probe_unverified_low_budget`/`probe_below_recovery_floor`）；
  - `_pool_incumbent_entries` 拒绝缺失 `plan.measurement` 的历史条目，新增对称零进展崩溃过滤 `_filter_degenerate_arm_entries`（保护有产出超时回合）；
  - `select_finalists` 要求终段完整覆盖方可成为 `h2h_champion`，排名纳入 `full_coverage` 并在多槽位筛选校验 `calibrated_robust > 0`；
  - `_should_retry_degenerate_episode` 尊重 `kept_start=True`，`_recover_episodes` 仅恢复最新 `attempt` 忽略已废弃零进展尝试，`pareto._incremental_gain` 对零交集任务映射返回 `None` 杜绝跨任务伪增益；
  - Mode B 修复多控制槽位固定顺序（`action_future_slots` 不被前缀全零截断）、`BuiltinSequenceModel` 支持异构长度历史与按 `(step, horizons)` 分区落盘/推理、`extract_future_tensor` 按 `segment_id` 遮蔽跨段未来、`judge.reference_scores` 委托 `bench.reference_scores`、`acquire.py` 校验远端分支 SHA 防陈旧缓存且对 `installer=0` 但零包核验返回 `ok=False`、`search.py` 新增 `SearchDisabledError`（`raise_if_disabled=True`）并对 PyPI 多候选全失败显式抛错；
  - `verify_holdout` 优先复用完整未损 `.npz` 回合，全部既有尝试均损坏时严格拒重跑（杜绝留出二次偷看泄漏）；
  - 两份 V16 Colab Notebook 完成 6 项交付加固：Cell 1/2 写入 Drive 前双向 `EXPECTED_SRC_SHA` 校验防陈旧包覆盖、Cell 2/3 先停旧服务（含 `worker_main`）再替换代码或重启、Cell 3 先恢复 `harnesses`/`trajectories`/`verifications` 再原子 `os.replace` 写入 `ledger.sqlite3`、Mode A/B 彻底隔离本地 `ECOGYM_HOME` 与 `SNAP_DIR`、Mode B Cell 3 回放固定 `resolved_revision` 并重下仅含 `.metadata` 或未核验目录、就绪门控升级至 `17/17` 套件并校验 `@2` 套件加载、Cell 4 接入 `@2` 套件配置且精简源码归档排除 `colab/*.ipynb` 消除自引用。
- **Batch B 域无关物理单元隔离注册中心与微宇宙 `@2` 物理孔零交集协议**（`task/isolation.py`、`task/suite.py`、`evolution/verify.py`、`domains/microcosm/{__init__,control_loader}.py`、`web/plugin/lib/client.js`、6 份 `@2` TOML、`docs/datasets-and-suites.md`）：
  - 新增域无关 `src/ecogym/task/isolation.py`（`register_physical_unit_provider`、`check_suite_physical_isolation`、`dev_physical_units`、`sealed_physical_units`、`uses_strict_physical_isolation`），核心模块保持严格零领域词表；
  - 新增微宇宙 `@2` 物理孔严格无重叠数据集（`microcosm_algae_b1_2026_v2_disjoint`、`microcosm_algae_b2_2026_v2_disjoint`）、任务卡（`microcosm.b1.control@2`、`microcosm.b2.control@2`）与套件（`microcosm.control.world_model@2`、`ecology.control.cross_domain@2`），全仓扩展至 **5 域 · 14 份数据集 · 17 套基准（含 11 套 v2 套件）**，同步更新 DSH 面板（`client.js` 默认优先选中非旧版 `@2` 套件、规范显示名称与排序）与 `docs/datasets-and-suites.md` 目录，完整保留 `@1` 向后兼容；严格保证训练/留出开发物理孔零交集、开发/封存物理孔零交集、OOD `calibration_fit + calibration_uq` 零未见处理泄漏且原样保留封存群落；
  - `check_suite`、`verify.holdout_leakage`（含跨多跳仅提议祖先追踪）与 `verify._audit_version_artifacts` 全链路拦截 `@1`/`@2` 混用及跨运行物理孔走私（`leakage_kind="physical_well_overlap"`）。
- **9 项对抗审阅回归加固**：`check_candidate` 对局部缓存 `ref_probes` 自动补拉缺失任务全样本基准；`incumbent_smoke()` 自动刷新瞬态诊断错误；生成探针模板 `_extract_segment_id` 将复用标签规整为连续段 ID；`recover_invalid_start` 对缺失/未验证探针 fail-closed 且显式 `min_probe_pass_rate=0.0` 不归零非退步阈值；`_is_trivial_doc_only_shell_edit` 拒绝 `bool` 行数与空补丁；`worker_main.py` 混合类型分区制品（`torch_seq_partitioned` 内含 `builtin_seq` 分区）正常加载与推理；`v1` 群落 `microcosm_episode_stage_wells` 16/16 真实阶段孔数精确对齐并拒绝非法 episode ID；`holdout_leakage` 多跳祖先与 Mode B 制品物理孔交叉审计；Mode B Cell 3 回放严检 `.ecogym_download.json` `resolved_revision`。
- **验证与可复现交付**：新增 `tests/ecogym/test_v16_deliverable_audit_fixes.py`（18 项端到端回归测试）；`make test`（**1,264 项单元测试全部通过，0 失败 / 0 错误**，50 项按预期跳过）、`make lint`（0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`test_layers.py` & `test_generalization_invariants.py`（全绿）、`worker_main.py` 独立零 `PYTHONPATH` 自检通过，并基于提交 `HEAD` 使用 `git archive` 可复现构建精简归档 `dist/ecogym-src-v16-final.tar.gz` 同步双 V16 Notebook。

### V16 四路实跑二次深度法医审计 8 项闭环修复（2026-12-18：`evo:5c57fd1ed636`、`evo:cb0ea813e194`、`evo:bdb0efc4e43f`、`evo:bddc6182d85f`）
- **Fix 1 `check_candidate` 全任务非 smoke 覆盖率与诊断违例硬门控 + `screen_templates` 违例预警**（`evolution/evolver.py`）：`check_candidate` 以有限值安全记录全任务 `smoke["min_coverage"]`（杜绝 `NaN` 泄漏），硬拦截任意非 smoke 任务 `status != "ok"` 或 `coverage < 0.999`（杜绝 Run 3 `g1r1c` 微宇宙 81%–85% 覆盖率逃逸并引发 33 次 `recover_invalid_start` 旁路），同步拦截状态退化（`ok -> error`）并硬拦截 `max_violation_rate > suite_gates.max_diagnostic_violation_rate`（杜绝 Run 4 `g1r2b` 99.48% 违例白耗 32 回合终审；当在任已违例/缺损且候选未恶化时仅告警不死锁）；`screen_templates` 同步输出 `diagnostic_warning` 与汇总 `note`。
- **Fix 2 朴素在任模板下本地探针门控与实跑回合探针对齐**（`evolution/evolver.py`）：新增模块级 `_resolve_probe_gate_incumbent`，仅当在任模板为朴素基线（均分 `<= 0.05` 且模板探针低于 `min_probe_pass_rate`）且观测回合探针更高时，将筛查基准提升至 `min(incumbent_episode_probe_rate, min_probe_pass_rate)`（在套件 `0.70` 阈值下将 Run 3/Run 4 G1 下限由 `50.0%` 恢复至 `70.0%`、Run 4 G0 恢复至 `64.72%`），同时完整保持强在任与非朴素在任模板原行为。
- **Fix 3 接力 `select_finalists` 尾部崩溃惩罚与未验证早段候选拦截**（`evolution/relay.py`）：保留 `relay_origin["calibrated_delta"]` 为纯位置校准值并引入 `calibrated_robust = calibrated_delta - own_tail_penalty` 优先排序（使 Run 1 G2 4/4 未败 `g2r2b` 胜过尾部崩溃 `g2r2a`）；在 `limit <= 1` 早返回**之前**过滤直接终段子代失败且无正稳健增益的 `unverified_earlier` 候选（杜绝 Run 3 G1 `g1r1c` 于 `limit=1` 强行晋级暴跌 `-0.0466`）。
- **Fix 4 打破 `pre_fold_unavailable` 无限死锁同时严守候选前折检验**（`episodes/tools.py`）：保留第 1 次瞬态超时重试（`pre_retryable=True`，恢复后清零计数并复用 `StartCache`），遇确定性非超时错误或同一回合连续 `>= 2` 次起始前折超时标记 `pre_unhealthy=True`（打破 Run 3 `ep:cae93d01bcc0` 7 连拒死锁），随后强制校验候选自身 `PRE_LOCAL_STAGE` 完整性（`pre_fold_invalid`）与底线（`pre_fold_regression`，含 `pre_floor` 与 `submit()` 中文驳回说明），健康时安全放行；`Cancelled` 永不误标不健康。
- **Fix 5 Mode B 独立调研注册表检索闭环与 `discovery_handoff` 来源匹配**（`evolution/discovery.py`、`evolution/evolver.py`）：在 `AUTONOMOUS_MODE_B_DISCOVERY_PROMPT` 与 `acquire_guidance` 中明确引导直接调用结构化 `search_hf_hub` / `search_pypi`（并在 `model_acquire_enabled=False` 时切换 `AUTONOMOUS_MODE_B_NO_ACQUIRE_DISCOVERY_PROMPT` 避免误引未注册工具）；`_discover_methods` 包装注册表检索工具将返回 URL/标题与查询词经 `extra_sources`/`extra_queries` 注入 `discovery_handoff` 与 `search_leads`，确保 `record_discovery` 引用 HF/PyPI 官方链接 100% 匹配零丢失。
- **Fix 6 Mode B 序列独立训练 3D 按时距未来张量接入 `_FutureConditionedSeqNet` + 多变量共享未来支持 + 表格非抵消多控制槽位**（`evolution/evolver.py`）：通道独立序列训练保留 2D 历史向后兼容的同时，新增 `_role_future_tensor_3d` / `_role_future_tensor_specs` 传入 `(T, H_fut, (action_slots + 3) * 2)` 的 `futures`、`known_future_columns`、带 `role="action"` 的 `known_future_specs` 与 `trained_max_horizon`（保证 `H_fut >= max(horizons_sorted)` 消除 `h_fut == len(horizons)` 错位，修复 Run 2 `afb44b21` 与 Run 4 `ab292416` `n_fut=0`），探针模板在 `future_tensor_mode="horizon_3d"` 下经 `_step_fut_matrix` 传递逐位一致的 `payload["future"]`（旧制品自动保持原路径）；多变量序列分支（`channel_independent=False`）同步透传共享已知未来协变量；表格独立训练与探针模板支持非抵消多控制槽位 `action_future_slots`（上限 `6`，旧制品默认 `1` 保持 12 维向后兼容，修复 Run 2 `2262d8f1`/`cd7ed25c` 反向控制抵消）。
- **Fix 7 早期 `tool_loop_aborted` 无提交回合自动降档重试**（`evolution/loop.py`）：扩展 `zero_progress_abort` 覆盖预算前 50% 内 `tool_loop_aborted` 且无提交/无棘轮/非主动 `keep_start` 的回合（修复 Run 4 `ep:2858ac98f0d9` 在 28% 预算中断未重试，同时保护超半程、已提交或主动保留起始模板的回合）。
- **Fix 8 恢复精炼域无关时间预算与即时提交纪律**（`harness/seed/instructions.md`）：补充 `minutes_left < 20%` 不开大改/长扫参、单线程轻量验证与达标即刻 `submit` 规则，降低高并发超时率。
- **验证与审计报告**：新增 `tests/ecogym/test_v16_four_runs_audit_20261218_fixes.py`（20 项实跑回放、混时距对齐、跨领域分区纯 NumPy 验证、多变量未来条件闭环及边界回归）与完整审计报告 `reports/v16-4runs-live-audit-2026-12-18.md`；`make test`（**1,246 项单元测试全部通过，0 失败 / 0 错误**，50 项按预期跳过）、`make lint`（0 错误）、`node --check`（0 错误）、`uv lock --check --offline`（通过）、`test_layers.py` & `test_generalization_invariants.py`（全绿）、`worker_main.py` 独立零 `PYTHONPATH` 自检通过，并重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 同步双 V16 Notebook。

### V16 全仓泛化重构深度审阅闭环修复（2026-12-18：P0–P3 共 17 项缺陷修复）
- **P0 多步长单位时距键与缺省 `segment_id` 单步 NaN 切分修复**（`evolution/{pareto,evolver,evidence,experience,loop}.py`、`web/plugin/lib/client.js`、`episodes/models/worker_main.py`）：
  - 全链路原生支持 `int | str` 多步长单位时距键（如 `"1h:24"`、`"1d:7"`）：`pareto.py` 新增统一 `_parse_horizon_key`/`_horizon_sort_key`（杜绝混型 `TypeError` 与 `int("1h:24")` 崩溃）、保留多步长前缀不混同 `1h@1`/`1d@1`；`evolver.py`（`archive_readme` 垫脚石 `◇` 徽标与 `screen_templates` `horizon_deltas`）与 `evidence.py`（`triage` 快通及正式分时距汇总）按步长单位分桶；`experience.py` 改为引号感知键值切分使 `"1h:24": "+"` 在行内与块级 YAML 均可精确解析；`client.js` 仅对纯数字步长追加 `" 步"`。
  - `worker_main.py` 在缺省 `segment_id` 时仅于连续 `>= 2` 步全目标 NaN 屏障处分段（与 `evolver.py` 一致），单步偶发缺失不再打碎连续历史或吞噬 `h=24` 训练样本，同时保持 `PYTHONPATH=""` 独立可运行。
- **P1 裁判诊断/计时隔离、`predict_artifact` 缓存键、Mode B 角色对齐与端到端 `segment_id` 透传**（`episodes/{judge,predictor_runner,tools,runner}.py`、`episodes/models/{broker,client_shim}.py`、`evolution/evolver.py`）：
  - `judge.py`/`runner.py`/`loop.py`/`evolver.py` 在 `SCORED_STAGE`（`model_selection`）与 `calibration_pre` 关闭运行时黑盒诊断；`predictor_runner.py` 在 `deepcopy` 之前精确计时 `fit_seconds`；`judge.py` 在内联探针执行前锁定主阶段耗时与缓存遥测并授予有界探针余量；`tools.py` 对瞬态内联探针错误免缓存并回退独立探针（仍维持 fail-closed）。
  - `broker.py:predict_artifact` 内存 LRU 缓存键纳入 `spec_step`、`spec_season_steps`、规范化 `spec_digest` 与安全转换后的 `segment_id`，杜绝跨任务/跨步长或 `sandbox_py` 自定义 `spec` 碰撞。
  - `evolver.py` 生成探针模板 `_bucket(role)` 与 `data/spec.py:canonical_role()` 100% 令牌与优先级对齐，消除温室 `resource`/微宇宙 `population` 等角色训练-推理偏移。
  - 端到端打通 `Frame.segment_id` 契约：`judge.py` → `predictor_runner.py` 经 `history.attrs["segment_id"]`（1D `int64`、不修改 `history.columns`）透传至全部 4 类生成探针模板、`evolver.py` 独立序列训练载荷、`client_shim.py`（`fit_sequence`/`predict_sequence`/`predict_artifact`）与 `broker.py`，统一映射 NaN/Inf/None/`NAType` 至 `-1` 并无损保留大 `int64`。
- **P2 并发锁、结构指令、离线检索、诊断分母与留出探针一致性**（`episodes/{tools,search}.py`、`evolution/{evolver,pareto,verify}.py`、`evaluation/suite.py`、`harness/seed/template/ecotk/backtest.py`）：
  - `StartCache` 全面加锁并返回独立快照（`set_probes_if_absent`/`get_probes`/`probes_getter`），消除 C16/C32 并发下字典迭代竞争与重复探针；`run_evolver` 由 `runtime_blackbox_warnings` 填充 `inc_struct_warnings` 并在 `pareto.py` 替换为当前黑盒告警匹配；`search.py` 与 `evolver.py` 严格执行 `ECOGYM_DISABLE_WEB_SEARCH=1` 零外联；`ecotk/backtest.py` 内置 pandas 3.x 无告警步长规范化与短跨度高频窗口动态缩放；`check_candidate` 去重 `future_sensitivity` 告警；`suite.py:_is_empty_diagnostic_block` 排除异常/违约分子计数器避免误判空块；`verify_holdout` 透传 `require_probes` 并纳入 `holdout_conditions`/`_ran_under`。
- **P3 步长单位、VOI 最小回合门槛与 Colab 并发备份容错**（`evolution/{evolver,loop}.py`、两份 V16 Notebook）：
  - 生成模板 `_STEP_UNITS` 补齐 `'wks'`；`_auto_fast_track_status` VOI 分支严格执行 `min_episodes`；两份 V16 Colab Notebook Cell 3 `_sync_backup` 为 `harnesses`/`model_artifacts`/`acquired_registry.json`/`verifications` 实时目录打包加独立 `try/except` 并跳过瞬态 `.tmp`/`.lock` 文件，确保并发写入永不阻断 `ledger.sqlite3` 原子同步至 Drive。
- **验证结果**：`make test`（**1,226 项单元测试全部通过，0 失败 / 0 错误**，50 项按预期跳过，新增 40 项覆盖全部 P0–P3 修复）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`worker_main.py` 独立零 `PYTHONPATH` 自检通过，并重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 同步双 V16 Notebook。

### V16 全架构泛化重构与域无关不变量 CI 门控（2026-12-18：P0–P2 六大模块闭环重构）
- **P0-1 / P0-2 / P0-3 任意时间步长、规范列角色与显式分段协议**（`data/spec.py`、`data/catalog.py`、`evaluation/harness.py`、`domains/microcosm/loader.py`、`episodes/predictor_runner.py`、`episodes/models/broker.py`、`worker_main.py`、`evolution/atlas.py`）：
  - 在 `data/spec.py` 统一提供 `parse_step_seconds`、`steps_per_day`、`step_numpy_timedelta`、`step_timedelta_str`（支持任意 `Ns`/`Nm`/`Nh`/`Nd`/`Nw` 及 `15m`/`5m`/`30m`/`6h`/`2d` 等任意频率）与域无关 `canonical_role`（规范为 `target`/`action`/`exogenous`/`forecast`/`calendar`/`audit`/`other`）；
  - `Frame` 新增一等显式 `segment_id: np.ndarray | None` 并升级缓存格式至 `LOADER_VERSION = "ecogym.loaders/3"`（保持向后兼容 `ecogym.frame/2` 序列化与 `segment_id` 往返持久化），微宇宙加载器显式输出逐孔 `segment_id`，彻底取代隐式 NaN 长度猜测。
- **P0-4 / P0-5 统一单侧检验、Pareto 天级分块与平滑秩和接力检验力**（`evaluation/suite.py`、`evolution/relay.py`、`evolution/loop.py`）：
  - 统一 `compare_suite`、`t` / `signed_rank` 与分层自助法的单侧置信尾（`1 - level`），Pareto 模式引入自适应天级分块门控防止单日偶发噪声伪突破；
  - `effective_relay_finalists` 与 `select_finalists` 升级为平滑秩和检验力与尺度无关跨阶段锚定校准，消除硬编码 `N=8` 悬崖与 `-0.025` 偏置常数。
- **P1-1 / P1-2 / P1-3 RevIN 仿射不变性、移除结构零硬钳位与结构化 Hub/PyPI MCP 工具**（`episodes/models/worker_main.py`、`episodes/search.py`、`evolution/evolver.py`）：
  - 将 `RevIN` 尺度下限升级为严格仿射不变的 `std_floor`（对任意 `y' = a*y + b` 预测满足精确等变），删除破坏平移不变性的 `_structural_zero_clamp_mask` 与 `0.05` 绝对下限；
  - 将 HuggingFace Hub 与 PyPI 检索从自由文本 `web_search` 正则猜测解耦为结构化工具 `search_hf_hub` 与 `search_pypi`，同时 `evolver.py` 提供 `search_hf_hub`/`search_pypi` MCP 工具并保持 `worker_main.py` 独立无 `ecogym` 依赖的 `PYTHONPATH=""` 运行能力。
- **P1-4 / P1-5 单次 `fit()` 内联反事实探针、配对自助 SE 前滚门控与结构化 `keep_start`**（`episodes/judge.py`、`episodes/tools.py`、`episodes/runner.py`、`episodes/workspace.py`、`evaluation/probes.py`、`harness/seed/instructions.md`）：
  - `ProbeScenario` 新增 `stage_values` 支持裁判在同一次 `fit()` 内联完成反事实探针评估（大幅消除重复拟合开销与超时污染）；
  - `walk_forward_selection` 全面改用配对移动块自助标准误 `SE_paired`（`SE_wf_paired` / `SE_pre_paired`）与平滑连续 Ladder（移除 `0.15` 强弱悬崖及 `SMALL_WINDOW_ORIGINS_REF=35`/`-0.015` 常数），并统一收口至单一 `evaluate_probe_gate`；
  - 新增内循环结构化工具 `keep_start(reason)` 取代自由文本早停，并统一零进展超时与工具循环中断的重试策略。
- **P2-1–P2-5 外循环 VOI UCB 快通、纯样本外 `blend_uq_gain`、行为距离 Pareto、运行时黑盒诊断与客观实验账本**（`evolution/loop.py`、`evolver.py`、`pareto.py`、`atlas.py`、`experience.py`、`evidence.py`、`playbook.py`、`evolver.md`）：
  - `_auto_fast_track_status` 升级为尺度无关的配对 95% UCB VOI 门控（`UCB < min_delta` 且模板留存率 `>= 60%`）；
  - `screen_templates` 计算严格样本外因果凸融合增益 `blend_uq_gain` 并动态按 `season_steps`/`horizons` 推导上下文与滞后偏移（移除硬编码 `96` 与 `[1, 6, 24]`）；
  - `pareto.py` 引入仿射不变预测 RMS 行为距离与尺度自适应降幅下限；
  - 退役静态 AST 规则与 20 项关键词正则分类表（`template_structure_warnings`、TSFM/表格 AST 护栏、`MECHANISM_TAXONOMY`），全面替换为混淆不变的运行时黑盒诊断（`runtime_blackbox_warnings`：`quadratic_probe`、`tsfm_dropoff`、`tabular_calls`、`future_sensitivity`，并贯穿 `builtin_submission_audit` 与 `template_warnings`）及基于活跃 AST 模型家族（经 `collect_live_ast_modules` 死分支剪枝并兼容局部 diff 补丁）、改动文件与显式 YAML frontmatter 的客观实验账本；同步精简 `evolver.md` 与 `seed/instructions.md`。
- **P2-6 泛化不变量 CI 门控与层边界扩展**（`tests/ecogym/test_generalization_invariants.py`、`tests/ecogym/test_layers.py`、`tests/ecogym/test_{protocol,models_search,judge_probes,evolution}_generalization.py`）：新增域无关不变量 CI 门控（步长任意频率、角色规范化、目标仿射等变、黑盒探针混淆不变性、隐藏期零泄露与核心源码零领域词表泄漏校验）。
- **验证结果**：`make test`（**1,186 项单元测试全部通过，0 失败 / 0 错误**，50 项按预期跳过，含 `test_generalization_invariants.py` 与 `test_layers.py` 全绿）、`make lint`（`uvx ruff@0.16.7 check src tests`，0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`worker_main.py` 独立零 `PYTHONPATH` 自检通过，并同步重建精简归档 `dist/ecogym-src-v16-final.tar.gz` 与双 V16 Notebook。

### V15 里程碑：5 大生态领域 × v2 可控世界模型与反事实物理门控
- **扩展至 5 大生态领域、12 份数据集、15 套评测基准（含 9 套 v2 可控世界模型套件）**：在温室气候与微宇宙群落基础上新增淡水水域（`aquatics`：USGS 10 站小时河流 + NEON 10 站日尺度湖河及真实 NOAA GEFS 预报）、水文水库（`hydrology`：ResOpsUS + Caravan/CARS 控制调度）与生物反应器（`bioreactor`：Jena WWTP 曝气硝化，作为多域联合套件原生 LODO 零样本留出域），构成 `ecology.world_model.5domain@1` / `ecology.world_model.4domain@1` / `ecology.control.cross_domain@1` 等全谱系基准。
- **校准反事实探针门控与并行探针执行**：`evaluate_probe_gate` 升级为 fail-closed 校准门控（对 `error`/缺失/非法早退零容忍），并新增本地前滚探针诊断与并行探针调度，V15 Mode A 跨领域首代即在温室与微宇宙双域同步超越手工控制专家（`0.2925` vs `0.2878`，温室探针 `72.5%` 超全部外部温室基线）。

### V16 里程碑：零预下载自主 GPU 建模 + 智能体按需动态获取框架与权重
- **纯通用算子底座与双轨自定义模型运行时**（`episodes/models/catalog.py`、`broker.py`、`client_shim.py`、`episodes/sandbox.py`）：Mode B 默认关闭预置外部基座（`model_pretrained_enabled=False`、`setup --with-models` 默认不预下载任何权重），`model-python` 仅预装通用算子（PyTorch、`torchdiffeq`、LightGBM/XGBoost/CatBoost、ONNX/ONNXRuntime、SafeTensors、SciPy/scikit-learn 及下载客户端 `huggingface_hub`）；新增 Linux/macOS GPU 沙箱透传、`train_standalone_model(script=...)`（接收 v2 `fit_future` 并导出 Track-1 `.onnx` 或 Track-2 `model_def.py` + `.safetensors`/`.npz`）、单任务因果现训 `ecogym_models.fit_custom_model` / `predict_custom_model` 及自动 OOF/探针评测。
- **宿主机受控按需动态获取与无网沙箱离线复用**（`episodes/models/acquire.py`、`evolution/evolver.py`、`evolution/discovery.py`）：新增外循环宿主工具 `install_model_package`（PEP 508 校验、防注入、默认保护核心算子 ABI）与 `download_model_weights`（公开 HuggingFace 仓库元数据与磁盘配额校验、原子落盘、`registry.json` 审计账本与 `evidence/acquired_resources.md`），内循环与训练沙箱全程断网（`HF_HUB_OFFLINE=1`）并通过只读 `ECOGYM_ACQUIRED_MODELS_DIR` 与 `ecogym_models.acquired_model_path(...)` 安全加载；已在 Colab V16 Mode A CPU C32（`evo:922eb1cb9739`）与 Mode B GPU L4 C16（`evo:f271b01f7232`）完成全 5 域实机并发验证。

### V16 四路实跑进化逐条法医审计 10 项系统级加固（2026-12-17：`evo:922eb1cb9739`、`evo:f271b01f7232`、`evo:5c57fd1ed636`、`evo:cb0ea813e194`）
- **P0-1 封闭 `skipped_low_budget` / `status="error"` 探针 fail-open 漏洞、自适应探针拟合预算、收尾宽限透传、防缓存污染并加固超时棘轮**（`episodes/tools.py`）：修复 `run4 ep:64cd3223154c` / `run2 ep:bcf84c40f453` 因 `skipped_low_budget` 及 `run2 ep:6c73ede21200` 因 `status="error"`（`probe_run_fit_timeout`）绕过本地探针门控的缺陷——`apply_probe_non_regression_guard` 在 `require_probes=True` 下对候选及起始模板 `status="error"`/`skipped_low_budget`（无法排除超阈值退步时）按 **fail-closed** 拦截（`probe_eval_error`/`probe_unverified_low_budget`），`walk_forward_selection` 在 `start_probes=None` 时亦执行 fail-closed，`_apply_local_probe_guard` 对已报 `"error"` 的候选短路跳过冗余起始探针重算，`_probe_pass_rate` 将 `"error"` 归为未知 `None`，并在 `submit()` 输出清晰中文原因且透传 `grace_seconds` 防止收尾宽限期误拒；`_run_local_probes` 根据 `summary["fit_seconds"]`（起始模板回退 `report["fit_seconds"]`）动态放大探针拟合上限（最高 150s / 总上限 210s），在 `not ignore_deadline` 且剩余拟合预算不足以覆盖实测 `fit_seconds` 时直接返回 `skipped_low_budget` 不再启动必超时调用，且 `_run_local_probes` / `_start_local_probes` 严禁将 `"error"`/`"skipped_low_budget"` 写入 `_local_probe_cache` 或 `self.start["probes"]`，确保超时后 `evaluate_ratchet_snapshot(..., ignore_deadline=True)` 始终完整重算起始探针并拦截低探针候选。
- **P0-2 `screen_templates(scope="fast")` 同步运行轻量探针、子集在任参考缓存、瞬态错误免缓存重试与单任务塌陷预警**（`evolution/evolver.py`）：`scope="fast"` 启用 `FAST_SCREEN_PROBE_SAMPLE_SIZE=16` 反事实探针（消除 `run3` G1 调优前 35 分钟探针致盲导致的 6/6 全拒），`_judge_template_stage` 与 `_incumbent_probe_summaries` 均按任务与 `sample_size` 增量缓存升级（支持子集有效探针回填至全量缓存且绝不降级高样本缓存），绝不给 `probe_status="error"` 等瞬态错误探针打 `sample_size` 或写入 `_judged`/`_shared_judged`/`_incumbent_probes`（保留有效本地评估缓存并在后续更高/无上限预算调用时自动重试），且在 `budget_event` 触发探针 `Cancelled`（非父取消）时优雅转为瞬态错误而不中断评估，确保 `scope="fast"` 仅对代表子集以 16 样本评估在任参考探针而绝不阻塞全量 8 任务 32 样本；返回 `probe_warning`/`probe_note` 与单任务 `< -0.25` 严重塌陷 `collapse_warning`/`collapse_note`；抽取共享 `_naive_incumbent_probe_floor` 并将冷启动原始模板探针下限封顶于 `min_probe_pass_rate + 0.05`；同步更新 `brief()` 说明。
- **P0-3 全代（含 Gen 0）`episodes_finished` 持久化反事实探针与诊断元数据**（`evolution/loop.py`）：将 `_prefetch_round_v2_metadata` 提前至记录 `episodes_finished` 之前（包含 `generation == 0` 在任基线回合）并复用 `shared_probe_cache` 消除重复计算，彻底修复 4 路实跑全部轮次账本 `probes` 缺失（`0/16`–`0/48`）导致 Gen 1 `_observed_incumbent_episode_probe_rate` 恒为 `None` 的缺陷。
- **P1-4 强起点工具死循环零进展回合降档重试**（`evolution/loop.py`）：新增 `degenerate_tool_loop = tool_loop_aborted and no_local_evals and no_submissions and no_ratchet`，打破 `score_nonpositive` 限制使强起始模板下 67s–1255s 死循环回合（`run1 ep:4c43bd172dee`/`08203c397e09`、`run2 ep:1f9d2410a202`）自动获得 1 次降档重试，同时保护已有本地评估、提交或自动棘轮成功的回合。
- **P1-5 已锁通过提交的续跑 `_follow_up` 上游故障保护**（`episodes/runner.py`）：新增 `CONTINUE_PROVIDER_STALL_SHARE=0.25` 与 `provider_stalled_fn`，当 `final_sub is not None` 且上游正处于 `gateway.failing` 或累计停摆 `>= 25%` 预算时停止追加后续段会话，防止破坏已锁定的通过提交。
- **P1-6 Track-2 自定义制品评测模板精确步坐标 `time`（兼容 pandas 3.x / `RangeIndex`）与 `context_length=96`**（`evolution/evolver.py`）：Track-2（`model_def.py`）默认窗口由 `48` 扩至 `CUSTOM_TRACK2_DEFAULT_CONTEXT_LENGTH=96`（Track-1 ONNX 保持 `48` 不变），通过显式 `datetime64` 检查与 `to_numpy(dtype='datetime64[s]')`（兼容 pandas 2.x/3.x `ns`/`us`/`ms`/`s` 与带时区索引，且绝不误解析 `RangeIndex`）传入与训练 `d['time']` 完全一致的 1D `int64` `arrays['time']` 与 `arrays['history_len']`。
- **P1-7 搜索网关新增严格中立零密钥 HuggingFace Hub 与 PyPI 后端及 URL/斜杠词组精确门控**（`episodes/search.py`）：新增 `_extract_query_refs`、`_search_huggingface` 与 `_search_pypi`（零硬编码模型名/仓库 ID、零领域词表），显式区分 `huggingface.co`/`hf.co` 模型仓库（兼容反引号、中文标点、句末句点与数字开头组织如 `01-ai/...`）、`github.com`/`gitlab.com`/`bitbucket.org` 代码仓库名（绝不将非 HF URL 误抽为 `github.com/<org>`，且纯 URL 触发 PyPI 时不误爬散文词）与 `pypi.org/project/<pkg>`；纯学术/生态斜杠词组（如 `TiDE/N-BEATSx`、`temperature/vpd`、`state-space/ODE`）零 HTTP 开销直接跳过，且仅在显式提及 HuggingFace/HF/Model Hub 时才解析裸 `owner/repo` 并仅对精确匹配的 `owner/repo` 豁免零下载过滤；自动推断 `pipeline_tag` 并过滤跨模态文本/图像生成噪声，PyPI 元数据相关性校验杜绝同名误命中（429 自动冷却），实测纯学术斜杠查询耗时由 21s 降至 `< 0.1ms` 且 GitHub/HF/PyPI 在线查询全部精准命中。
- **P2-8 内循环探针失败告警可操作化与强起点 Ladder 阈值同步**（`episodes/tools.py`）：`summarize_local_probes` 保留 `reason`/`failed_horizons`，`evaluate_local` 告警明确展示 `合规率`、`中位Δ` 与 `失败步 h=...`（消除 `期望 -1，实测 -1` 歧义）；Ladder 告警改调 `self._ladder_free_evals()` 同步强起点 5 次免费阈值。
- **P2-9 Relay Stage 1 冷启动/调研预算倾斜**（`evolution/relay.py`、`evolution/loop.py`）：新增 `effective_stage_minutes(..., front_load=...)` 在总时长守恒与小预算不越界约束下向承担 Discovery + 从零构建的 Stage 1 适度倾斜预算（2 阶段 `56%/44%`，如 `85m -> 47.6m / 37.4m`）。
- **P2-10 消除 Colab pandas 3.x `Timedelta("1d")` 废弃告警**（`episodes/predictor_runner.py`）：`_step_delta` 将 `"1d"` 规范为 `"1D"`，保持 `stderr_tail` 洁净。
- **验证与审计报告**：新增 `tests/ecogym/test_v16_four_runs_audit_fixes.py`（17 项全链路单测、实跑故障回放与边界回归）与审计报告 `reports/v16-4runs-live-audit-2026-12-17.md`；`make test`（**1,108 项单元测试全部通过，0 失败 / 0 错误**，49 项按预期跳过）、`make lint`（0 错误）、`node --check`（0 错误）、`uv lock --check --offline`（通过）、`tests/ecogym/test_layers.py`（通过），并重建精简交付归档 `dist/ecogym-src-v16-final.tar.gz` 同步双 V16 Notebook。

### V16 13 小时隔夜实跑深度法医审计 9 项全链路进化解堵优化（`evo:922eb1cb9739` Mode A CPU C32 & `evo:f271b01f7232` Mode B GPU L4 C16）
- **P0-1 单侧符号秩门控、小规模接力单终审晋级与随机在任复本池化**（`evaluation/suite.py`、`task/suite.py`、`evolution/relay.py`、`evolution/loop.py`、`service.py`、`web/plugin/lib/client.js`）：
  - 将定向采纳的 Wilcoxon 符号秩区间改为**单侧检验**（`tail = 1 - level`，严格保持精确零假设 FPR `<= 0.05`；`N=8, conf=0.95, k=1` 时 `tail=0.050, crit=5`，精确 FPR `10/256 = 0.0391 <= 0.05`）；
  - 接力进化在 `len(tasks) <= 8` 且已完成接力快筛时终审收敛为 **1 名优胜候选**（避免 Bonferroni 折半 `alpha` 误杀 7/8 胜出、`+0.0406` 均增的真实突破；非接力束进化局部筛选保留独立上限以维持束多样性）；
  - 随机在任版本超过 `STOCHASTIC_INCUMBENT_REUSE_MAX_AGE` 重新采样后，将新采复本与历史无偏 `role=="incumbent"` 复本池化（取代直接丢弃 Gen 0 的 16 个复本），并在接力排名中以历史无偏得分平滑单复本高噪声抽样，大幅压缩在任基准标准误；实测回放证明 5 个缺陷隔夜候选仍全部拦截而 `g4a` Rep 1（`+0.0406`, 7/8）成功采纳。
- **P0-2 对齐朴素在任 `check_candidate` 反事实探针下限**（`evaluation/suite.py`、`evolution/evolver.py`）：`evaluate_probe_gate` 新增可选 `min_required_rate` 显式下限；当在任模板仍为朴素基线（本地均分 `<= COLD_START_NAIVE_LOCAL_SCORE`）时，将 `check_candidate` 探针通过率下限精确对齐至 `max(incumbent_template_rate, observed_incumbent_episode_probe_rate - tol, min_probe_pass_rate - 0.05)`（兼容任意 `probe_regression_tol` 无舍入跳变），在 60s 内前置拦截 57%–62% 低探针模板，避免空耗 48 回合全量终审。
- **P0-3 `walk_forward/1` 边缘悬崖精准修复**（`episodes/tools.py`）：在保留严格防过拟合门控前提下，允许微小前折扰动（`pre_delta >= -0.005`，强起点 `>= 0.15` 为 `-0.008`）在满足 `wf_delta >= eff_mean_margin` 时经 `pre_noise_tolerated` 放行；对强起点（`start_score >= 0.15`）将 Ladder 免费评估次数由 `3` 提至 `5` 并将步进惩罚由 `0.0025` 软化为 `0.001`。
- **P0-4 接力分批难度均衡、50% 分裂双层阈值与单锚崩溃偏置封顶**（`evolution/relay.py`、`evolution/loop.py`）：基于 Gen 0 基线得分在数据集及同域单任务前缀桶内按分差降序贪心平衡分配 Stage 1 / Stage 2 任务（将 `world_model_4domain`/`5domain` 阶段均分差由 `0.11–0.14` 压降至 `< 0.025` 且每阶段均衡覆盖各域）；新增温和 50% 分裂达标层（`mean >= 0.008, hl >= 0.005, min >= -0.025`）同时保留原有强 50% 分裂（`mean >= 0.015, min >= -0.04`）；仅当单一衔接锚点在后段真实崩溃时将其负向 `stage_offset` 封顶于 `-0.025`，防止单一模型崩溃连带误杀未复核 Stage 1 `3/4` 胜出者。
- **P1-5 置顶高增益内循环实证蒸馏与静默 NaN/常量截断特征告警**（`evolution/evidence.py`、`evolution/evolver.py`）：在 `evidence/triage.md` 顶部新增 `## 0. Top Verified Inner-Loop Discoveries`（直指 `>= +0.02` 隐藏增益提交与高增益 `best_attempt/` 代码目录与改动说明，且在总回合数超过 `MAX_MATERIALIZED_EPISODES` 时强制物化置顶发现回合确保代码指针落盘可达）；在 `screen_templates` 与 `check_candidate` 中接入 AST 与运行时诊断，自动捕获反转 `future_pairings`、极小上限截断 `runpos`（豁免已归一化变量如 `runpos_norm`/`_frac`）、`All-NaN` stderr 与分任务静默回退基线。
- **P1-6 修复 `atlas.py` 非因果重叠滞后-1 自相关**（`evolution/atlas.py`、`evolution/pareto.py`）：改算严格因果滞后-`h` 误差自相关 `corr(e_{t|t-h}, e_{t+h|t})`（消除最优 `h` 步随机游走预测误差的 `(h-1)/h` 重叠假相关），仅在因果 `ACF(h) > 0.25` 时输出持续漂移引导。
- **P1-7 修复 4 类外循环误导信号**（`evolution/evidence.py`、`beam.py`、`evolver.py`、`playbook.py`）：`triage.md` 模板耗时告警仅统计 `scored_start=True` 与快通模板耗时，并在 `generation <= 1` 或技能遥测不完整时抑制技能剪枝建议；`render_beam_brief` 在朴素在任时对 `b1`/`b2` 均禁用 `incumbent/template/` 移植指引并改引高增益内循环 `best_attempt/`；`_overlap_score` 对冷启动异构基线（`base=None` 对 `base=<archived>`）以增量改动包含度与误差相关性判定重叠（既放行正交增量改动又继续拦截真实克隆）；`playbook.py` 的 `TRADE_OFF_SPECIALIST` 仅归因于相对父代的新增差异机制（同时索引全量轮次候选与接力阶段父代）。
- **P2-8 升级内置 PyTorch 序列训练器为裁判基线残差 + 结构零延续 + 步长/时距分区 + 线性未来控制跳连**（`episodes/models/worker_main.py`、`evolution/evolver.py`）：默认预测相对因果裁判基线（持久/季节基线）的残差，并在残差 `RevIN.denormalize` 引入尺度下限 `max(std, 0.05*|mean|+0.05)` 避免首日零方差间歇孔预测坍缩；结构零延续优先依据 `known_future_specs` 动作角色（零域词表）并兼容 3D/1D 未来张量，在历史常零且未来 `1..h` 无正向干预时钳零（出现中间步脉冲时自动解除）；跨步长/时距任务按 `(step, horizons)` 独立分区头训练并单文件 SafeTensors 落盘，推理路由兼顾 `n_cols` 异构列数与缺省 `step`，修复 `predict_residuals=False` 顶层元数据及消除 PyTorch 2.11 `enable_nested_tensor` 警告；`_FutureConditionedSeqNet` 新增零初始化、独立 L2 正则的线性未来控制跳连 `fut_linear` 并完整兼容旧 checkpoint 加载。
- **P2-9 修复 Mode B 调研触发节奏、提升每代训练配额与零偏见能力提示**（`evolution/discovery.py`、`evolution/evolver.py`、`evolution/loop.py`、`episodes/models/config.py`、`episodes/runner.py`、`cli.py`、`web/plugin/lib/client.js`、Mode B V16 Notebook）：当 `adoptions == 0` 或 Mode B 尚无有效制品/获取资源时，允许在 1 个非采纳非调研代后重触发调研（打破 Gen 2–3 锁死）；默认 `model_max_trains_per_gen`（含旧版 dict 入口与 UI 提示）统一由 `3` 提至 `4`；Mode B 简报提示尚未测试的就绪通用 GPU/树训练器并在账本与磁盘均无已获取资源时给出严格中立的 `install_model_package`/`download_model_weights` 能力提醒（严禁硬编码任何预训练基础模型品牌或仓库 ID）。
- **验证结果**：`make test`（**1,091 项单元测试全部通过，0 失败 / 0 错误**，49 项因本地 `.venv` 未装可选重依赖或外域数据按预期跳过，且已在缓存 **PyTorch 2.11.0 + SafeTensors** 环境下 0 跳过、0 警告实测通过全部 59 项 V16 回归、全 6 架构实时神经残差/首日间歇孔/结构零/异构列数分区路由/旧 checkpoint 兼容与层隔离测试）、`uvx ruff@0.16.7 check src tests`（0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`tests/ecogym/test_layers.py`（通过），以及双 V16 Notebook 并发/零预下载约束与精简源码归档 SHA256 一致性校验全部通过。

### V16 双实跑进化深度审计修复与代码精简去重（`evo:922eb1cb9739` Mode A CPU C32 & `evo:f271b01f7232` Mode B GPU L4 C16）
- **内置 GPU 训练器设备标签全链路修正**（`episodes/models/worker_main.py`、`broker.py`、`evolution/evolver.py`）：`_save_standalone_artifact` 在顶层与 `metrics` 中均写入真实 `device_used`，`broker.train_standalone` 穿透缓存命中/未命中与 `backend.split(":")[-1]` 回退，`evolver.py` 优先解析 `backend` 后缀后再回退默认值，彻底消除 L4 GPU 内置训练器被误标为 `device_used="cpu"` 的问题。
- **Mode B 序列训练器协变量保留、多序列未来张量对齐与非抵消多控制通道**（`episodes/models/worker_main.py`、`broker.py`、`evolution/evolver.py`）：为 `DLinearNet` 与 `PatchTSTNet` 新增轻量级外生协变量残差头 `exog_proj`/`exog_scale`（取代原 `del ex_h`，零外生及旧 checkpoint 均向后兼容加载）；支持多序列对齐未来张量（`future_0`, `future_1`, ...）进入 `_fit_sequence_estimator` 与 `_wrap_torch_future_net`；`_role_future_series` 与序列探针模板对多控制域保留独立有符号控制槽位（上限 `MAX_ACTION_FUTURE_SLOTS=6`，单控制任务保持原 12/17 列兼容），避免反向控制平均抵消。
- **跨领域 `episodic_wells` 逐序列隔离检测**（`episodes/models/worker_main.py`）：将多步 NaN 间断检测下沉至单条历史序列级别（`_detect_series_runs` / `_prepare_torch_sequence_dataset` / `_slice_episodic_history_tail`），跨领域联合池化时连续域保留完整 `lookback=24` 不再被间歇面板压塌至 `4`，同时间歇序列训练/推理仍严格按孔界切分零跨孔泄漏。
- **内循环强模板/收益递减早停与挂载 `skills/` 激活引导**（`episodes/runner.py`、`episodes/tools.py`、`harness/seed/instructions.md`）：`_follow_up` 在 `n >= 1` 且已有通过提交时即启用收益递减早停（最近 2 次不同代码评估增益 `< 0.005`，或已超越 `>= 0.15` 强起始模板且近期无增益），显著削减提交后强制续跑的空转耗时；在 `runner.PROMPT` 与 `seed/instructions.md` 中显式引导按需通过 `skill` 工具查阅挂载的 `skills/` 技能库。
- **反事实探针量化鲁棒性、`step_1` 路径/自研架构指引与内外循环门控对齐**（`evaluation/probes.py`、`episodes/workspace.py`、`episodes/tools.py`、`evolution/evolver.py`、`evolver.md`、`loop.py`）：方向性探针（`expected_sign != 0`）改用聚合达标率 `>= min_compliance` 且禁止任意活跃时距反向/死响应（消除 `n=8` 单时距 `6/8=75%` 量化误杀，同时严格保留 `expected_sign == 0` 逐时距 `all()` 不变性门控）；`TASK.md` 与 `evolver.md`/Mode B 契约补充 `step_1` `1..h` 累计路径特征、相对朴素基线残差、结构零门控与紧凑未来控制头指引；`check_candidate` 在模板探针低于套件 `min_probe_pass_rate`（`0.70`）时显式告警，`walk_forward/1` 与 `EpisodeTools` 在 `require_probes=True` 时对探针大幅退步（`> 15%`）执行非退步拦截、中度退步（`> 5%`）发出警告。
- **安全死代码清理、跨模块去重与精简 Colab 交付包**：移除 7 处零引用死符号（`ModelCache.{has,delete}`、`ServiceGate.health`、`LOCAL_PROBE_WARN_THRESHOLD`、`CARAVAN_ZENODO_RECORD`、`NEON_LAKES`、`NEON_NONWADEABLE_RIVERS`）及 4 个旧版未追踪归档包；沉淀 `domains/_{control,loader,nwp}_utils.py` 并对 `judge.py`、`broker.py`、`evolver.py`、`tools.py`、`harness.py`、`artifacts.py`、`sandbox.py`、`client.js` 实施零行为变更去重；`dist/ecogym-src-v16-final.tar.gz` 改为排除 `docs/images` 与外部基线结果目录的精简 `git archive`（约 1.5 MiB）并同步双 V16 Notebook 的 `EXPECTED_SRC_SHA` 与基线标签。
- **验证结果**：`make test`（**1,062 项单元测试全部通过，0 失败 / 0 错误**，46 项因本地未装可选重依赖或外域数据按预期跳过，且已在缓存 PyTorch 2.11.0 环境下实测通过 `DLinearNet`/`PatchTSTNet` 外生协变量、多序列未来张量及旧 checkpoint 兼容加载）、`uvx ruff@0.16.7 check src tests`（0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`tests/ecogym/test_layers.py`（通过）、两份 V16 Notebook 零输出/零密钥/全 AST 与精简源码归档 SHA256 校验全部通过。

### V16 最终交付全仓深度审阅闭环修复（P0–P2 共 17 项）
- **P0-1 & P0-2 Colab V16 跨 24h VM 回收完整持久化与资源自动回放**（两份 V16 Notebook）：新增 `$ECOGYM_HOME/trajectories/` 紧凑产物（`workspace.tar.gz`、`*.npz`、`*.json`）与 `$ECOGYM_HOME/verifications/`（`verifications.tar.gz`）的增量原子 Drive 备份与新 VM 自动恢复，彻底消除 VM 回收后 `verify_sealed` `program_unavailable` 与在任回合无法复用问题；Mode B Cell 3 启动 `ecogym serve` 前自动恢复 `acquired_registry.json` 并按序回放已记录的 `install_model_package` 与 `download_model_weights`。
- **P0-3 & P1-11 Broker GPU 显存有界引用计数 LRU、无线程管道读与安装后热 Worker 回收**（`episodes/models/broker.py`）：为 `predict_custom_model` 与 `predict_artifact`（`model_def`）统一引入有界引用计数 LRU（`_borrow_sandbox_worker`），驱逐正在等待 `_gpu_slot` 的在途 worker 时延迟至引用归零再 `.stop()`，缓存未命中自动懒重建；以 POSIX `select.select`（高 fd 回落 `select.poll`）替代每调用创建 OS 线程读取管道；新增 `_ResidentWorker.recycle()`（锁内受 `can_recycle` 保护防 TOCTOU 误杀活跃句柄）与 `recycle_global_broker_workers()`，包安装成功后自动回收空闲热 worker，存在活跃句柄或在途拟合时记入延迟回收队列并在最终会话关闭时自动回收。
- **P0-4 & P1-11 动态获取进程级并发锁、有界可取消子进程、核心 ABI 锁定与双键账本**（`episodes/models/acquire.py`、`client_shim.py`、`evolution/evolver.py`）：新增进程级 `_INSTALL_LOCK` / `_DOWNLOAD_LOCK` 消除 `beam_width=2` 并发竞态；宿主机 `_fetch_hf_model_info` 与 `_download_hf_snapshot` 改为有界超时可取消子进程（`start_new_session=True` + `SIGKILL` 进程组），且 `evolver.py` 在外部 `cancel=None` 时亦始终透传会话关闭事件 `self.closing`；`uv pip install` 默认透传 `UV_LINK_MODE=copy` 防跨用户硬/软链权限风险；`protect_torch=True` 同步锁定已装 6 大核心包（`torch`/`numpy`/`scipy`/`scikit-learn`/`onnxruntime`/`safetensors`）防隐式 ABI 升级；`registry.json` 与 `acquired_model_path` 按 `(repo_id, revision)` 双键索引避免多修订覆盖；`_tree_stats` 排除 `.backup-*` 并在下载落盘后重算真实总字节执行配额硬拦。
- **P0-5 自定义独立训练脚本 GPU/CPU 限流槽位**（`evolution/evolver.py`）：`_run_custom_trainer_script` 子进程执行纳入 `gpu_governor().slot(...)`（`allow_gpu=True`）与 `cpu_model_governor().slot(...)`（CPU 模式），防止并发自训 OOM 互踩。
- **P0-6 & P1-13 全 9 套 v2 套件探针门控统一校准、强在任非退化下限与留出诊断探针**（6 份 v2 套件 TOML、`evaluation/suite.py`、`evolution/verify.py`）：为剩余 6 套 `require_probes = true` 套件（`world_model_5domain`、`world_model_4domain`、`control_climate_compact`、`reservoir_control`、`neon_daily`、`usgs_hourly`）补齐显式 `min_probe_pass_rate = 0.70` 与 `probe_regression_tol = 0.02`；`evaluate_probe_gate` 在 `inc_agg >= min_rate` 时收紧 `required_rate = min(1.0, max(min_rate, inc_agg - tol))` 防止高探针在任版本单代大幅退化；`verify_holdout` 在留出 `model_selection` 阶段记录非阻塞诊断探针通过率（严格禁止封存期 `validation`/`final_test` 触碰探针）。
- **P0-7 `fit_custom_model` 全链路家族归因**（`episodes/models/artifacts.py`、`evolution/pareto.py`、`experience.py`、`evolver.py`）：识别 `fit_custom_model` / `predict_custom_model` 为显式 `"custom_model"` 家族与 `causal_model_training` 机制，消除 Island 1 多样性失真与误报"尚无使用 `ecogym_models`"提醒。
- **P0-8 `verify_holdout` 透传 `model_acquire_enabled`**（`evolution/verify.py`）：向留出验收 `EpisodeConfig` 忠实透传 `config.model_acquire_enabled`。
- **P1-9 & P1-12 Colab V16 健壮性与 Canary 密钥隔离自检**（两份 V16 Notebook、`episodes/workspace.py`、`evolution/evolver.py`）：Mode A Cell 2 补齐 `--include-gefs` 并要求 5 域目录与 15/15 套件全就绪后才打包 `ecogym-data-all5.tar.gz`（防半成品缓存污染），清理过期 V15/`concurrency=4` 注释并补齐 `5domain`/`4domain` 配置；Mode B 缺失缓存包时自动拉取 5 域数据并修正 `"mode": "v16_mode_b_gpu_c16"`；Mode B Cell 3 安全自检升级为以 Canary `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` 验证 `custom_trainer_env(prog, allow_gpu=True)` 零泄漏；`TASK.md` 与 `evidence/acquired_resources.md` 明确说明动态包与权重仅在隔离 `model-python` 沙箱（`fit_custom_model`/`model_def.py`/`train_standalone_model`）内加载而非 `predictor.py` 顶层 `runtime.python`。
- **P1-10 Web UI / API / CLI / Fold 一致性**（`evolution/fold.py`、`service.py`、`cli.py`、`web/plugin/lib/client.js`）：`fold.py` 折叠 `evolver_resource_acquired` 事件；`GET /api/models/tools` 与 `catalog()["model_tools"]` 透出 `AcquiredResourceRegistry` 并在前端 `ModelToolsPanel` 与运行页展示；新建进化硬拦截切至 `suite?.train_data_ready === false`（仅缺失留出数据时给出非阻塞提示）；`service.py`、`client.js` 与 `cli.py` 在 `model_tools_enabled=False` 时强制门控 `model_acquire_enabled=False`（前端 `localStorage` 草稿保留用户 Mode B 子开关偏好，切回 Mode B 不被 Mode A 覆盖）。
- **P1-14、P2-15、P2-16 & P2-17 调研隔离契约、文档、卫生与清理**：保持构建阶段防泄漏隔离（`discovery` 运行后 builder 不重复开 `web_search`），强化调研提示输出核验过的 PEP 508 `pypi_packages` 与精确 `hf_repo_id`（`owner/repo`），同步更新 `evolver.md` / `README.md` / `CHANGELOG.md` / `docs/{architecture,evolution}.md` 与 `config.py` 文档串；清理历史死兼容垫片（`_FallbackProbeGateVerdict`、`_evaluate_probe_gate_compat`、`_model_tool_kwargs_for`、Linux 上无条件写 `.sb`、旧 `save_params` 自省），统一 `aquatics`/`hydrology`/`bioreactor` `fetch.py` 的 `--root`/`--dest` 参数别名；清除测试与清单中个人本机路径、脱敏报告中个人邮箱、`.gitignore` 补充 `.ruff_cache/`、删除残留 `.pyc` 与 7 个已合并的本地 `swarm-*` 分支。
- **验证结果**：`make test`（**1,041 项单元测试全部通过，0 失败 / 0 错误**，45 项因本地未装可选重依赖或外域数据按预期跳过）、`uvx ruff@0.16.7 check src tests`（0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、零个人路径/邮箱、两份 V16 Notebook 零输出/零密钥/全 AST 与源码归档 SHA256 校验全部通过。

## ecogym 0.6.0（2026-12-14 Colab V14 最终交付版里程碑）— V12/V13 双域全量审计 12 项系统级闭环修复

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；基于 Colab V12/V13 温室（`greenhouse.wide.climate@2`）与微宇宙（`microcosm.community@1`）双域实跑全量轨迹与账本深度审计，完成 **P0–P2 共 12 项闭环修复** 与 Colab V14 最终交付包（`colab/EcologyRSI_Colab_V14_Final_L4.ipynb` + `dist/ecogym-src-v14-final.tar.gz`）：

### P0 核心修复（4 项）
- **P0-1 修复接力终审 `select_finalists` 量纲错配、`is_h2h_champ` 失效与未复核亚军泄漏**（`evolution/relay.py`）：
  - `calibrated_delta` 改由与 `stage_offsets` 同量纲的无尾损 `stage_loc_scores` 计算（仅缺失时回退 `stage_scores`），保留 `robust_norm_delta` 作为次级排序与正性门控，彻底消除 V12 温室 Gen 1（`evo:8ce8a128f481`）因 Stage 2 尾损二次计入导致 Stage 2 冠军 `g1r2a` 被错排第 4 丢弃的缺陷；
  - 在 `score_key` 中正式激活 `is_h2h_champ`（`beats and key == h2h_champion_key and mean_delta > 0`），确保 Stage 2 面对面冠军优先锁定第 1 席（同时祖先去重自动跳过其父代 `g1r1c`）；
  - 收紧未复核早期亚军门控：已有 `final_stage` 复核胜出者后，后续 `unverified_earlier` 候选若 `calibrated_delta < RELAY_TAIL_CRASH_MIN_DELTA`（`0.005`）或其直系子代在 `final_stage` 测试失败（`not beats_incumbent` 或 `mean_delta <= 0`）一律拦截，防止拉高 Bonferroni 终审门槛；在真实 V12 账本 `evo:8ce8a128f481` Gen 1 回归中 `select_finalists(..., limit=2)` 精准返回 `[g1r2a]`（`calibrated_delta=+0.009051`）。
- **P0-2 建立 TSFM 首步批量预热契约与反平均耗时自杀 AST 护栏**（`episodes/workspace.py`、`episodes/runner.py`、`episodes/tools.py`、`evolution/evolver.py`）：
  - 在内循环 `TASK.md`、`_episode_prompt` 及评审 Mode B 简报中明确 `forecast_tsfm(..., use_raw_history=True)` 的摊销批量预热契约：第 1 步 GPU 批量预热耗时 10–200s（宿主独立延长 watchdog 且不计入 `forecast_seconds`），第 2..N 步命中内存缓存 `<1ms`，严禁编写包含第 1 步的平均/单步耗时熔断开关；
  - 在 `builtin_submission_audit`（`detect_tsfm_latency_kill_switch`）与 `evolver.template_warnings()` 新增静态 AST 护栏，精准拦截 V13 `5d47f624` 类 `total / calls > ...` 自杀熔断以及 `forecast()` 内每步重建全历史 `_Features`/`_Panel` 的 `O(T²)` 瓶颈（在真实 V13 7 份 harness 实测 3/3 精准告警、0 误报）。
- **P0-3 注册开源 Apache-2.0 `tabpfn_v2` 并区分短面板 TabFM 与长序列 TSFM 分流指引**（`episodes/models/catalog.py`、`worker_main.py`、`evolution/evolver.py`、`pareto.py`、`experience.py`）：
  - 注册免 `HF_TOKEN` 的开源 `tabpfn_v2`（`gated=False`、`group="tabfm"`、`family="tabfm_foundation"`），Worker 通过 `TabPFNRegressor.create_default_for_version(ModelVersion.V2, ...)` 调度并支持安全参数过滤、MPS 内存配置与 CPU 自动回退，同步纳入 `--smoke` 与 `probe_pretrained_model` 池化批量推理探针；
  - 在 `operator_schedule_section`、`unused_ml_families` 与 Mode B 简报中区分短轨迹多孔面板（优先 `tabpfn_v2`/`tabicl_v2`）与长序列任务（TSFM），避免短面板上 TSFM 偏弱时误跳整个 Mode B。
- **P0-4 新增内循环 `episode_reasoning_effort` 覆盖、强模板早停引导与分域差异化配置**（`episodes/agent.py`、`runner.py`、`evolution/loop.py`、`cli.py`、`service.py`、`evolver.md`、`colab/EcologyRSI_Colab_V14_Final_L4.ipynb`）：
  - 新增 `EvolveConfig.episode_reasoning_effort`、`EpisodeConfig.reasoning_effort`、`AgentSpec.of(..., reasoning_effort=...)`、CLI `--episode-reasoning-effort {off,low,high,max}` 与 `POST /api/evolutions` JSON 字段 `episode_reasoning_effort`，严格校验 DSH 合法档位（拒绝 `"medium"`）且不影响评审会话默认配置；
  - 在 `evolver.md` 与简报中引导强模板起点早停（前 2 次本地实验无净增即保留起始模板提前结束）；Colab V14 拆分微宇宙（`relay=1, beam=1, cand=2, conc=8, 35m/60m, low`）与温室（`relay=2, beam=2, cand=2, conc=8, 45m/90m, low`）配置并实施 90s 错峰启动。

### P1 工程与算法强化（7 项）
- **P1-1 修复 AST 死分支模型家族污染与 VEEL 注释误标**（`evolution/pareto.py`、`evolver.py`、`experience.py`、`evolver.md`）：新增顶层常量/字典传播与跨文件可达分支剪枝（解析 `CONFIG["use_trees"]`、`CONFIG["tsfm_model"]` 等常量条件与 `Subscript`），结合裁判零 Mode B 遥测过滤 `tsfm_foundation`/`tabfm_foundation`/`standalone_artifact`；`experience.py` 剥离 Python 注释与 docstring 并按活跃 AST/遥测门控 Mode B 机制归因；`evolver.md` 禁止跨正交候选复制巨型 `CONFIG` 开关单文件（V13 6 份真实进化 harness + seed 7/7 家族与机制归因全部精确修正）。
- **P1-2 `probe_pretrained_model` 剩余会话预算硬封顶**（`evolution/evolver.py`）：评审剩余时间 `< 300s` 立即拒绝探针；否则附加 `probe_budget = min(360s fast / 600s full, max(60s, 0.35 * rem))` 派生取消计时器，超时返回已完成任务部分结果与降载建议（`chronos3_univar` / `max_covariates=6`）；协变量 TSFM 探针默认 `max_covariates=8`，且在 CUDA `sm < 8.0` GPU 上将单任务预热上限收紧至 `240s`。
- **P1-3 `tirex2` CUDA 计算能力（`sm >= 8.0`）预检与免下载**（`episodes/models/catalog.py`、`worker_main.py`）：`ModelToolSpec` 新增 `min_cuda_sm`（`tirex2` 设为 `(8, 0)`），探针输出 `cuda_sm_major`/`cuda_sm_minor`；在 T4（`sm_75`）等 `< 8.0` GPU 上自动标为 `unsupported`（给出精确原因）并在 `setup_model_runtime` 与 Colab 预取阶段跳过 `NX-AI/TiRex-2` 权重下载。
- **P1-4 消除表格预测 `.npz` 磁盘/递归 chmod 风暴并新增 `predict_tabular_batch`**（`episodes/models/broker.py`、`client_shim.py`、`worker_main.py`、`artifacts.py`、`episodes/judge.py`、`workspace.py`）：
  - 小于 `64 KB`（`INLINE_IPC_MAX_BYTES = 65536`）且无 `±inf` 的预测数组直接经 JSON 内联返回（`predictions_inline` / `predictions_inline_batch`，零 `.npz` 写入）；
  - 新增 `ecogym_models.predict_tabular_batch(requests)` 将多句柄/多请求合并为单次 IPC 往返并复用 LRU 缓存；
  - `judge.py` 以单文件 `_prepare_ipc_file` 替代每次响应对整个 `ipc_dir` 的递归 `prepare_workspace_tree`；`workspace.py` 明确提示轻量 CPU GBDT 优先在沙箱内直调 `import lightgbm`/`xgboost`/`sklearn`（零 IPC 开销）。
- **P1-5 零评估超时 0 分回合纳入 `degenerate_zero` 降档重试**（`evolution/loop.py`）：朴素/种子起点回合若以 `status="timeout"`、`exit_code not in (0, None)`、`local_evaluations == 0`、`submissions == 0`、未触发 ratchet 且 `score <= 0.0` 结束，自动触发最多 1 次 `degenerate_reruns` 并通过 `_step_down_reasoning_effort` 将推理档位降级（如 `high -> low`）。
- **P1-6 内置训练器速度分层元数据与 Gen 2+ 轻量独立训练消融引导**（`episodes/models/catalog.py`、`broker.py`、`evolution/evolver.py`、`pareto.py`）：为全部内置训练器补充 `speed_tier`（`fast (~5-15s)` / `fast (~20-90s)` / `medium (~120-300s)` / `slow (~300-600s)`）并在 `list_model_tools()` 透出；在 `model_training_enabled=True`、`artifacts == 0` 且 `generation >= 2`（或停滞）时引导 1 个槽位执行 1 次快速独立制品消融（`dlinear_revin`/`lightgbm`/`tabm`，`eval_scope="fast"`）。
- **P1-7 评审重试日志保留 `activity` 与 `final_text`**（`evolution/loop.py`）：`_run_evolver_session` 重试写入 `evolver_finished` 事件时同步记录 `activity` 与截断至末尾 4000 字符的 `final_text`，与 `_log_evolver_finished` 完全对齐。

### P2 Colab V14 运维与持久化加固（1 项 / 5 子项）
- **P2-1 Colab V14 Notebook 全面升级**（`colab/EcologyRSI_Colab_V14_Final_L4.ipynb`）：
  - **Cell 1**：输出 GPU 型号、显存与精确 CUDA 计算能力 `sm_XY`（`sm < 8.0` 显著告警 TiRex-2 自动标记 `unsupported`），全链路迁移至 `v14_final_l4` / `ecogym-src-v14-final.tar.gz`；
  - **Cell 2**：在 `sm < 8.0` 跳过 `NX-AI/TiRex-2` 预取，新增 `worker_main.py --smoke` 端到端验证 `tabpfn_v2`（零 `HF_TOKEN`）、`chronos3_cov`、`tabicl_v2`、`lightgbm`、`dlinear_revin` 及 `probe_capabilities` 校验；
  - **Cell 3**：默认启用 `ECOGYM_MAX_CONCURRENT_EPISODES=10`、`ECOGYM_MAX_GPU_JOBS=2`（VRAM `>= 20 GiB` 自动开启，T4 等 `< 18 GiB` 自动回落 `1`）与 `ECOGYM_DISABLE_WEB_SEARCH=1`（对应 `episodes/agent.py` 新增开关，消除 DeepSeek `/anthropic/v1/` 401/403 噪音）；将 `cloudflared` 隧道创建由 3×4s + 致命 `assert` 升级为 5 次指数退避（`5, 10, 20, 40, 60s`）+ 非致命告警 + 120s 退避冷却，确保瞬时 Cloudflare 429 永不阻塞 `_bg_guard` 与 Cell 4 自动启动；修复 `_sync_backup(runs_summary=None)` 覆写 `meta.json` `"runs": []` 缺陷（改为直查 `/api/evolutions` 或保留 `_LAST_RUNS_SUMMARY`）；
  - **Cell 4**：以分域 `DOMAIN_EVOLVE_CFGS`（含 `"episode_reasoning_effort": "low"`）取代单配置并增加双域 90s 错峰启动；修复实时监控恒显 `r=0` 的缺陷，改读 `fold.summary()` 真实字段 `rounds_finished`、`episodes`、`fast_evaluations` 与 `adoptions`。

### 最终交付前全仓 Review 闭环加固（两轮深审共 17 项）
- **Colab V14 Notebook 实机与跨 VM 断线续跑修复**（`colab/EcologyRSI_Colab_V14_Final_L4.ipynb`）：修复 Cell 2 `probe_capabilities(device='auto', force=True)` 参数名错误（改为 `refresh=True` 并校验返回码）；修复 Cell 4 跨 Colab 容器换主机名（`socket.gethostname()` 变化导致 `stale=False`、`status="running"`、`active=False`）时续跑漏检与保活循环误判 `active_any=True` 长期空转的致命缺陷（改为按最新运行对非 `active` 的 `"running"` 强制 `force=True` 续跑、监控仅认 `active`/`verifying`，并处理 `auto_resume` 409 竞态、避免 `_TUNNEL_LOCK` 阻塞监控循环）；加固 Cell 3 Cloudflare 429 边界匹配、隧道失败清理死链接与子进程日志句柄关闭。
- **Broker 并发锁取消、超时感知与预热熔断防污染**（`episodes/models/broker.py`）：`_ResidentWorker.call` 与 `_warmup_key_lock` 均支持轮询 `cancel` 与剩余 `deadline`（避免 `ECOGYM_MAX_GPU_JOBS=2` 或多 CPU 槽位并发时死等）；`_flush_pending_closes` 透传 `cancel` 并受调用方剩余 `timeout` 约束；`warmup_stage_tsfm` 熔断器不再因锁等待超时或短时探针上限（如 `240s`）污染后续全额 `600s` 预热。
- **探针预热上限贯通、禁止搜索时跳过 DeepSeek 调研与 `O(1)` 尾部切片**（`evolution/evolver.py`）：`_judge_template_stage` 将 `total_seconds_cap`（如 `sm < 8.0` 的 `240s` 上限）钳制到派生 `ModelToolsContext.tool_call_seconds` / `warmup_call_seconds`；`run_evolver` 判定 `search_available` 时同步校验 `gateway.search_enabled` 与 `not web_search_disabled()`（修复 `ECOGYM_DISABLE_WEB_SEARCH=1` 搭配 DeepSeek 评审模型时仍启动无效网页调研会话的缺陷）；表格基座探针模板 `forecast()` 改为仅截取 `history.iloc[-33:]` 消除 `O(T²)` 拷贝。
- **TabPFNv2 / 2.5 大样本与 CPU 回退保护**（`episodes/models/worker_main.py`）：默认注入 `ignore_pretraining_limits=True`（经参数过滤且支持调用方覆盖），消除池化探针（最高 1800 行）在 CPU 回退路径触发 `>1000 samples` 崩溃；`tabpfn_25` 补齐 `fit()` 异常 CPU 回退与 `used_dev` 回报，且多目标回退后后续目标直接复用 CPU 不再重复 OOM。
- **统一且支持跨模块的 TSFM 自杀熔断 AST 引擎**（`episodes/tools.py`、`evolution/evolver.py`）：修复 `tools.py` `if calls == 1: ... else:` 与 0 基计数器 `if calls == 0: calls += 1; return / elif` 的步 1 排除误报；新增 `find_tsfm_latency_kill_switch_in_files` 支持跨文件辅助函数追踪，并解除 `evolver.py` `_template_ast_guardrail_warnings` 对 `template/ecotk/` 业务模块（除 `ecotk/backtest.py`）的误过滤。
- **接力终审局部覆盖率门控与重叠阶段去重对齐**（`evolution/relay.py`）：`select_finalists` 向每段与合并后的 `_relay_beats_incumbent` 补传 `total_tasks`，同时从 `task_deltas` 推断跨阶段任务并集（既防止 1/4 崩溃侥幸高分候选绕过 `_min_paired_tasks` 抢占 `h2h_champion`，又避免缺失显式 `tasks` 字段的重叠阶段重复累加 `total_tasks` 误杀胜出候选）。
- **留出验证、CLI、Pareto、VEEL 遥测与 UI 一致性补齐**（`evolution/verify.py`、`cli.py`、`evolution/pareto.py`、`evolution/experience.py`、`web/plugin/lib/client.js`）：`verify_holdout` 透传 `config.episode_reasoning_effort`，`ecogym episode run` 新增 `--reasoning-effort`；`pareto.filter_families_by_runtime_telemetry` 与 `experience._has_zero_model_tool_telemetry` 统一兼容解包带顶层 `status` 的嵌套 `tasks` 遥测，`pareto._eval_const_expr`/`_eval_truthiness` 支持安全标量转换折叠与 `not (dynamic and False)` 剪枝；`client.js` 离线兜底目录补齐 `tabpfn_v2`。

- **全链路混合多源文献与网页检索（Mode A & Mode B 通用）**（`episodes/search.py`、`episodes/gateway.py`、`episodes/agent.py`、`evolution/evolver.py`）：
  - 在宿主 `Gateway` `/deepseek/anthropic/v1/messages` 层实现零第三方依赖的 `HybridSearchEngine`（默认 `ECOGYM_SEARCH_MODE=hybrid`），**无论是否配置 DeepSeek Token，均并发融合多源公开检索**：DeepSeek 原生网页检索（有可用 Key 时并发加入；首次遇 401/403 即刻进程级 30 分钟熔断且当次调用无缝由免费源返回 HTTP 200）+ **9 个免费免 Key 学术/代码/网页源**（CrossRef 期刊/会议论文、OpenAlex、Semantic Scholar、arXiv 含 3s 礼貌限速锁、PubMed、Europe PMC `lite`、GitHub、Wikipedia、DuckDuckGo）+ 可选通用网页/提额 Key（`TAVILY_API_KEY` / `BRAVE_API_KEY` / `SERPER_API_KEY` / `SEARXNG_URL` / `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` / `NCBI_API_KEY` / `GITHUB_TOKEN`）；
  - 针对云主机（Colab GCP 共享出口 IP）加固单源限流与尾延迟防护：单源遇 HTTP 429 / GitHub 403 / DDG 202 反爬时独立冷却 3 分钟不拖累其余健康源；引入 4.5s 软超时提前返回（`>=2` 源命中 `>=6` 条即放行，消除单慢源 10s+ 拖尾）；`Gateway.close()` 通过 `_close_event` 毫秒级取消在途检索；按规范化 URL / DOI / arXiv ID 去重并轮询交错合并，输出标准 Anthropic `web_search_tool_result` JSON，原生兼容 DSH `web_search`、`discovery.py` 的 `search_source_results` / URL 防幻觉校验、前端统计与断线续跑检索恢复；
  - 同步升级 Mode A（`EcologyRSI_Colab_V14_HarnessOnly_CPU.ipynb`）与 Mode B（`EcologyRSI_Colab_V14_Final_L4.ipynb`）Notebook：默认开启 `ECOGYM_SEARCH_MODE=hybrid`，透传全部 8 项可选检索 Key，并在 Cell 3 启动阶段执行非致命 `HYBRID_SEARCH_SMOKE` 外网连通性自检。
- **V9–V14 最近 6 轮进化逐日深度复盘、实时 V14 瓶颈闭环与全仓冗余代码清理**（详见 `reports/v9-v14-evolution-audit-2026-12-14.md`）：
  - **实跑验证突破**：V14 Mode B 温室 Gen 1（`evo:96b307eb56ea`，`chronos3_cov`）一举登顶 **`0.2464`**（`+0.1092`，8/8 全胜，大幅超越历史 Mode A 峰值 `0.2067`）；微宇宙 Gen 2（`evo:0139a044b0f2`，`tabpfn_v2`）8/8 全胜至 **`0.4573`**（`+0.0286`，峰值 `0.5806`）。
  - **TabPFN KV-Cache + 双向零磁盘内联 IPC + 批量推理 AST 护栏**（`episodes/models/worker_main.py`、`client_shim.py`、`broker.py`、`episodes/tools.py`、`workspace.py`、`evolution/evolver.py`）：修复 V14 微宇宙 `tabpfn_v2` 快通单任务耗时 `1,873s`（31 分钟）瓶颈——`tabpfn_v2`/`tabpfn_25` 在训练行 `<= 3000` 时默认启用 `fit_mode="fit_with_cache"`（带 `fit_preprocessors → CPU` 优雅回退，仅在全部列均启用 KV-cache 时上报 `kv_cache=True`）；`client_shim.py`/`broker.py` 新增请求侧小数组 `arrays_inline` 内联传输（`< 1 KB`、JSON `<= 1,600 B` 且整包 `<= 1,900 B`，NaN 安全、零 `.npz` 磁盘写入、`broker.py` 统一纳入 `try` 错误信封并拒绝复数/非法 dtype）；`tools.py`/`evolver.py` 新增 `find_unbatched_tabular_predict_in_files` 静态 AST 护栏（支持嵌套推导式与任意多跳包装链，精确隔离无关 sklearn `.predict()` 与 `scaler.reshape(1, -1)` 避免假阳性，在真实 V14 9 份归档 harness 上 1/1 精准命中 `3a58b63f50`、0 误报）并在 Mode B 提示词要求 `(n_targets, F)` 批量拼接 + `predict_tabular_batch`。
  - **修复 SSE 保活掩盖 1,200s 僵死流、半开复用连接写超时与 `_ToolLoopBreaker` 误杀**（`episodes/gateway.py`）：新增 `_SseProgressTracker` 过滤纯注释 `: keepalive` 与空 `delta: {}` 心跳帧，并增加 `call_timeout` 后 60s 滚动窗口低速龟流熔断（修复 V14 温室 Gen 2 `seq=523` 单流卡死 1,200s 导致 0 候选超时）；对复用 keep-alive 套接字写阶段采用 `min(connect_timeout, upstream_timeout)` 快失败并在写超时时透明重连重试一次（修复 V14 微宇宙 Gen 2 `seq=312` `write timed out` 丢时 2,303s）；`_ToolLoopBreaker` 仅对短单行 shell 命令做数字抹除骨架归一化，对多行/长命令及 `read` 等非 shell 工具保留完整规范化 SHA-256 指纹（消除多行 Python 脚本与分页 `read` 误杀）。
  - **校准强模板快通饱和下限并重新对齐 V14 Notebook 时限**（`evolution/loop.py`、两份 V14 Notebook）：将 `AUTO_FAST_TRACK_SATURATED_TEMPLATE_MIN` 由 `0.25` 校准为 `0.15`（消除 V11 温室 G4–G6 `tpl=0.1872` / 净增 `+0.0001..+0.0003` 却空耗 4 代 / 24 小时未切快通的问题）；依据 12-14 上游 `63–89s/call` 实测延迟将两份 Notebook 的微宇宙/温室回合预算调至 `45m`、微宇宙评审调至 `70m/75m`，消除 30m/35m 引发的 45%–56% 超时与 0 分超时。
  - **删除零引用死代码与消除重复实现**：清理 8 处零引用死函数/死方法（`broker.py` `ensure_http_server`/`_clear_all_session_handles`/`start_worker`、`worker_main.py` `_causal_impute_2d`、`cache.py` `reset_stats`、`catalog.py` `_parse_version_major`、`config.py`/`models/__init__.py` `build_model_tools_context`、`governor.py` `configure_cpu_model_limit`、`loop.py` `Evolution._incumbent_local_evals`），并合并 11 处大段重复逻辑（`evolver.py` 70 行 OOF 融合与 `budget_capped` 报告、`pareto.py`/`experience.py` 65 行 `ecogym_models` 可达 AST 决议、`worker_main.py` TabPFN v2/2.5 + TabM/RealMLP + TSFM 窗口插补、`broker.py` `list_available` 与 `predict_tabular_batch` 拆包、`gateway.py` 重复准入检查、`tools.py` 步 1 比较拆包与 TSFM 告警文案）。
- **2026-12-15 隔夜 V9–V14 逐日深度复盘、新增 P0 根因闭环与深度冗余清理**（详见 `reports/v9-v14-evolution-audit-2026-12-15.md`）：
  - **隔夜实跑新里程碑**：V14 Mode A 纯 Harness 温室（`evo:94d45c01d94b`，CPU 零模型工具）于 G5 登顶 **`0.2094`**（8/8 全胜，刷新历史纯 Harness 峰值 `0.2067`），微宇宙 Mode A 于 G3 达 `0.4233`；V14 Mode B 温室（`evo:96b307eb56ea`）G3/G4 产出 **`0.2519` / `0.2529`**（相对 `0.2455` 模板均 8/8 全胜），但因强模板饱和净增上限过紧而被复用在任噪声错杀。
  - **修复 `train_standalone_model` 内置表格训练数值爆炸、跨井污染、周期锚点缺失与尾段筛选超时**（`evolution/evolver.py`）：根治双域首训负分（温室 `-0.1142`、微宇宙 `-0.2486`）——新增 `O(1)` `_segment_gap_prefix` 仅拦截 `>= 2` 步连续 NaN 跨井分隔带（零跨井样本且完整保留连续 `h=24` 孤立 1 步缺失传感器样本）、严格前缀仿射（平移+单位）不变尺度地板 `max(w_std, 0.20 * target_scale, 1e-6)`（`y` 与 `y+1000` 误差 `< 1e-12`）、特征/目标/预测双侧截断（`[-10, 10]` / `[-5, 5]`）、多目标 `shared_targets` one-hot 身份编码、协议 `season_steps > 1` 前缀季节锚点与 4 维因果季节滞后特征，以及探针尾值 NaN 回溯最近有限值；真实微宇宙样本外技能由 `-6.58` 提升至 **`+0.1451`**，仿真昼夜三目标周期序列由 `-0.1678` 翻转至 **`+0.0374`**；同步在 `screen_templates` 主筛/前折筛波次透传 `total_seconds_cap = max(30, left - SCREEN_RESERVE)` 防止晚段慢变体耗尽会话。
  - **校准强模板饱和上限并为 `FAST_TRACK_STALL_RESET` 加装慢模板耗时保护**（`evolution/loop.py`）：将 `AUTO_FAST_TRACK_SATURATED_GAIN_CAP` 由 `0.001` 校准为 `0.0025`（覆盖 V14 温室 G3/G4 `+0.0023` 饱和区且仍低于 V9 微宇宙 G6 `+0.0037`）；新增 `FAST_TRACK_STALL_RESET_MAX_RUNTIME_SHARE = 0.50` 与 `_recent_fast_track_median_seconds`（严格按当前在任摘要匹配防跨版本污染，且纳入 100% 超时快通记录防绕过），当在任模板单任务耗时已占单回合预算 `>= 50%` 时暂缓停滞重置全回合探针（避免 V14 微宇宙 G6 退回全回合导致 82.5% 超时雪崩）。
  - **全仓深度冗余代码清理（10 个模块）**：统一 `broker.py` Judge/HTTP 8 项共享 RPC 分发、`_governor_slot`、`.npz` 编解码校验与 `_prepare_tsfm_params`；清理 `config.py` 死字段 `ModelToolsContext.owns_broker`；删除 `tools.py` 死包装 `horizon_objectives` 并精简 `StartCache` 键透传；合并 `catalog.py` 依赖表与删除重复 `_ecogym_home`；合并 `artifacts.py` `manifest`/`identity_payload`；合并 `worker_main.py` 表格预处理、三大 GBDT 早停拟合循环、Torch 权重加载与 GBDT 保存分支；合并 `search.py` 9 处 `_fetch_json`、`_collect_web_results`（含 SearXNG）、冷却读写助手与 `HybridSearchOutcome` 构造；合并 `loop.py` `_round_agent_episodes` 与在任臂提取；消除 `classical.py` `reference_scores` 与 `domains/microcosm/expert.py` 重复构造。
- **验证结果**：`make test`（**872 个测试全部通过**，含完整 loopback HTTP、Seatbelt 沙箱、混合多源检索、SSE 保活僵死流与复用写超时重试、TabPFN KV-cache、双向内联 IPC、未批量表格预测 AST 护栏、多行脚本与分页 `read` `_ToolLoopBreaker` 回归、2026-12-15 隔夜独立训练仿射不变/单步 NaN/尾值 NaN/昼夜季节性、晚段 `screen_templates` 限流、饱和快通/100% 超时与换任无泄漏慢模板停滞防护、GBDT 拟合保存加载闭环与统一 RPC 回归及 V9–V14 审计回归测试）、`ruff check src tests`（0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`、`python -m compileall -q src tests`、`uv lock --check --offline`、真实 V12 账本 Gen 1 回归（`[g1r2a]`）、真实 V13 7 份 & V14 9 份 harness 实测，以及 Colab V14（Mode A & Mode B）Notebook 全单元 AST 与源码归档 SHA256 校验均通过。

## ecogym 0.6.0（2026-12-02 至 2026-12-11 最终可交付版里程碑）— Linux 沙箱与远程代理、VEEL 经验闭环、微宇宙内置领域、Top-K 束进化与 Colab V1–V9 实证闭环修复

包版本保持 `0.6.0`（与 `uv.lock`、`pyproject.toml`、`plugin/package.json` 一致）；汇总 0.6.0 首发后至 2026-12-11 的全部架构升级、双域 Colab V1–V8 实跑归因与 V8/V9 最终交付审阅闭环修复（完整数据与分析见 `reports/colab-evolution-review-and-delivery-2026-12-11.md` 与 `reports/v8-trajectory-audit-2026-12-10/README.md`）：

- **Linux 沙箱与 DSH 远程后端代理**（`8bff056`、`b36e0e4`；`episodes/sandbox.py`、`episodes/agent.py`、`cli.py`、`web/plugin/lib/index.js`）：新增 Linux 用户隔离沙箱（`bwrap`）与 Ubuntu `dist-packages` 运行时检测，支持在 Colab/Linux 服务器上完整运行智能体与裁判；新增 `ecogym dsh remote <url> [--token ...] [--proxy ...] [--off]`，本地 DSH「生态进化」面板可直接代理连接远程 `ecogym serve`。
- **可配置网关/裁判超时、SSE 共享广播与精确卡顿记账**（`19e18e8`、`b36e0e4`；`episodes/gateway.py`、`service.py`、`web/plugin/lib/client.js`）：支持按运行配置 `GatewayTimeouts`（含首字节/流静音/流上限/收尾宽限/卡顿补偿）与 `Limits`；引入 FIFO 排队与 AIMD 429 平滑退避；共享 `_LedgerBroadcaster` 增加 SSE 保活、账本截断与原位重写哈希链检测（触发前端 `sync(reset)` 自动重载），并修复排队截止与 `lost_seconds` 统计。
- **分组数据图谱与可验证进化经验闭环（VEEL）**（`15176ec`、`a35014a`；`evolution/atlas.py`、`experience.py`、`playbook.py`、`evidence.py`）：新增 Stage 0–1 分组数据图谱 `data_atlas` 与双折 Thresholdout 残差筛选；落地完整 VEEL 闭环（4D 归因账本 `attribution`、谱系链 `lineage_chain`、实验日志 `trial_journal`、防幻觉经验库 `experience_bank` 与 `playbook` 饱和死胡同预警）。
- **全新内置微宇宙藻类群落领域与跨领域套件**（`0fd7ed0`、`02ae13a`、`b36e0e4`；`domains/microcosm/`、`MANIFEST.in`）：新增 `microcosm.community@1`（含内嵌实验 CSV、`ecogym.loaders/2` 与严格 15 天孔槽零撕裂对齐 `BALANCED_COMMUNITIES_B2`）、均衡跨领域套件 `ecology.cross_domain@1` 与全领域套件 `ecology.all@1`；V8 微宇宙实跑 3 代正式采纳由 `0.3581` 升至 **`0.4033`**（G2a，纯模板 `0.3951`；未采纳候选 `g3a` 达 `0.4256` / 模板 `0.4186`，6/8 任务为正，区间下限 `-0.00080` 跨 0）。
- **有限宽度 Top-K 束进化与默认独立起点**（`ace98e1`、`0fd7ed0`、`02ae13a`；`evolution/beam.py`、`loop.py`、`cli.py`、`client.js`）：新增 `--beam-width 1..4` 有限宽度 Top-K 束进化（将固定候选预算均分给 Top-K 互异精英父代独立并行进化，评估后严剪回 Top-K，不膨胀回合数）；默认起点调整为独立 `seed`（`--use-prior-runs` 默认关闭），防止跨运行先验泄漏；新增 `--reuse-incumbent` 与多评审模型轮换 `--evolver-models`。
- **Colab V1–V6 双域实证优化**（`371f0cf`、`02ae13a`、`b36e0e4`）：
  - `effective_relay_finalists` 按 N=8 符号秩 Bonferroni 检验力上限自动收紧终审名额（消除 `k=4` `c=0` 悬崖，温室 `evo:49ad7dfb2550` 首代即采纳，`evo:f517a068ef03` 在 468 回合内 3 次采纳登顶 **`0.2067`**）；
  - 功能正交放行（`err_corr < 0.95` / 异族 `< 0.985`）、性能重构免判重复、`AUTO_FAST_TRACK_KEEP = 0.85`、搜索 401/403 跨代熔断、接力噪声过滤与锚点校准排名；
  - `select_local_finalists` 仅用可见数据预筛保 Beam 多样性且防 Bonferroni 坍塌（`local_pruned`）；随机型采纳轮 Winner's Curse 复用防护（保留率 `< 85%` 禁复用、随机基线缩至 2 代）；本地耗时硬上限收紧至 `90s` + `sort_index()` 性能诊断；面板新增逐代漏斗、接力/实时面板与经验诊断视图。
- **V8/V9 逐轨迹深度审计与最终交付审阅闭环（2026-12-10 ~ 2026-12-11）**：
  - **Fix 1–4**：超时且无合格提交（按 `tools.final() is None` 判定）并伴随高未补偿失时（≥25% 且总失时 ≥45%）判 `infra_failed` 重跑；小样本子窗（`< 35` 起点）`1/√n` 自适应子窗上限（同步 `submit()` 拒绝文案与 `selection_rule_text()`）与强双折增益时有界前折微噪容忍（`-0.015`）；搜索 401 正常/异常退出统一钳制假性卡顿；`screen_templates` 透出 `template_digest`/`cached` 与两两高相关预警。
  - **5 项系统级进化修复与两轮 Review 15 项闭环**：过滤 `calibrated_delta <= 0` 的未复核早期亚军保 Bonferroni 检验力；中间接力阶段 0 严胜时允许最多 1 个正向踏脚石晋级下段跨批复核（全链路对齐 `render_relay_brief`/`render_beam_brief`/`loop.py`/`client.js` 标识，不放松终审门槛）；`_incumbent_baseline` 强制随机基线 2 代过期并安全池化近期无偏新鲜回合（含接力在任回合与 `src_gen < generation` 防护）；Gen 2+ 朴素起点非克隆强基线骨架重叠放行（仅在共享任务配对比较防跨子集错配）与 `_dead_horizons` 死时距检测（完整覆盖 `template/ecotk/` 业务模块）；VEEL 检测 `local_baseline_mismatch` 且 `render_experience_bank` 将单次混杂 `provisional` 条目独立展示，不再误印进「已证伪死路」。
  - **Beam + Relay Stage 2 协同保活与测试去竞态**：`effective_relay_candidates(..., beam_width=...)` 在 `beam_width > 1` 且自动模式下至少分配 `beam_width + 1` 槽位（同步 `loop.py`、`cli.py` 与 `client.js`），避免 Stage 2 扣除携带槽位后静默禁用束搜索；`render_beam_brief` 按 `incumbent_digest`/角色准确标注在任主干、上段胜出分支与上段踏脚石并渲染 `mean_delta`；消除 `test_codebase_audit_fixes.py` SSE 原位重写竞态。
- **Colab V9 双域实跑深度复盘与 V10 优化（2026-12-11）**：基于 V9 温室（`evo:b01313f21b48`，正式采纳峰值 G6d **`0.2023`**，3 次采纳，起点 `0.1569`；未采纳候选峰值 G9c `0.2037`）与微宇宙（`evo:34c1dafba48d`，正式采纳峰值 G7a **`0.4923`**，3 次采纳，起点 `0.3878`；未采纳候选峰值 G8a `0.4947`，纯模板 `0.4938`）共 458 回合全量诊断，新增 4 项面向多运行并发与长周期演进的闭环优化：
  - **跨运行全局回合并发槽位门控**（`evolution/loop.py`）：新增环境变量 `ECOGYM_MAX_CONCURRENT_EPISODES`（默认关闭，正整数启用），在 `run_episode` 计时器启动前按进程级 FIFO 信号量排队并响应取消，消除双进化并发抢占 16 上游槽位导致的 20 分钟/回合队列饥饿与误判 `infra_failed`/超时；
  - **智能自动快速通道**（`evolution/loop.py`）：新增连续 `FAST_TRACK_STALL_RESET = 3` 代未采纳快通自动回切 1 代全量智能体回合破局；同时新增强模板饱和次判据（保留率 ≥65%、固定模板隐藏分 ≥0.25 且智能体相对固定模板净增 ≤ `+0.001` 时自动切快通，避免微宇宙 `0.4938` 强模板饱和后仍耗 3 小时跑负净增 LLM 回合）；
  - **Top-K 束分时距互补追踪与双向杂交指令**（`evolution/beam.py`）：`select_top_k_frontier` 持久化并在新在任采纳后重锚各精英的 `horizon_deltas`，`render_beam_brief` 在检测到跨时距互补（如 Branch 2 `h=6/24` 领先而 `h=1` 固定负亏空）时向在任主干与精英分支双向发出定向杂交指令；
  - **快通期反自杀岛屿预置与 Branch 2 自检结构指令**（`evolution/evolver.py`、`pareto.py`）：快通模式下不再强制把落后 `-0.025 ~ -0.033` 的旧岛屿遗迹或 `0.0` 种子塞进 Branch 1 槽位 `b`（防被 `select_local_finalists` 秒剪浪费半数预算），优先推荐/预置近优专长岛；修正 `build_structural_directives` 匹配 `O(T² log T)` 并让非在任束分支独立检查自身模板的 `O(T²)` 瓶颈。

## ecogym 0.6.0 — macOS 27.2.1 上的智能体启动、修好两个停止运行的错误、确定性快速通道、从最新版本起步、更省的接力

依据 2026-11-30 对 200 个进化例子的逐条复盘，以及之后的整体复查。

- **修复：macOS 27.2.1 上每个智能体会话都在启动时退出**（`episodes/sandbox.py`、`episodes/agent.py`）。在 27.2.1 上实测，沙箱不允许程序对它读不到的文件调用 `fstat`（返回 EPERM）；智能体的 stdout 和 stderr 是宿主打开的、轨迹目录里的文件，在受保护的 `ECOGYM_HOME` 下面，node 在启动时对它们 `fstat` 失败就中止（SIGABRT，退出码 −6）。同一个沙箱规则在系统于 2026-11-30 14:03 更新之前一直能跑智能体，更新之后每次都失败；更新前的系统没有测过，“是这次更新改了沙箱”是按时间推断的。`evo:510569dbe1ab` 的 138 次尝试都这样在 1.5 秒内结束，没有一次模型调用；评审会话和调查会话也一样。现在智能体的沙箱对这两个文件（且只对这两个文件）允许读元数据，仍然不能读内容。测试 `test_the_agent_starts_with_its_output_in_the_protected_home` 在真实的 node 上检查：去掉这条规则时它失败，退出码同为 −6。
- **一次调用也没有到达网关的会话记为本机出错，不当作服务故障**（`episodes/agent.py` 的 `AgentCrashed`、`episodes/runner.py`、`evolution/loop.py`、`verify.py`、`discovery.py`、面板）。这样的会话一次回复也没有，以前记为服务故障，循环按不稳定的服务重跑、按故障等待：`evo:510569dbe1ab` 做了 138 次尝试、等了 6 次故障，其实一次模型也没有调用。现在：
  - 判定看进入网关的调用数（`Gateway.calls_started`，含会话关闭时还没记完的调用），不看退出码：智能体出错退出、正常退出还是到时被停，只要一次调用都没到网关、也没有被网关拒绝，就是 `error`。
  - 报错写出退出码和 stderr 的开头，去掉用时、回合目录、内存地址和 id，同一个原因每次文字相同；一代里没有一个回合跑起来时，原因按次数合并（如 “16× …”），运行以 `HostFailure` 停下，不再以 `ServiceDown:` 开头，不等服务恢复，也不自动继续。
  - 回合记为 `error`，记录退出码和轨迹，重试只占 `retries`；运行页上这次尝试链接到它的回合。
  - 评审会话这样出错时重做一次（以前按服务故障也会重做），第二次运行停下；调研会话这样出错时评审照常进行，只是没有调研结果。
  - 留出验证里这样的回合记为缺项（`unscored_episode`），验证照常完成，已跑完的回合保留；下次验证时它重跑（`error` 不占着这次曝光）。
  - 判定规则最初来自 2026-11-30 主工作区里那份未提交的修改，按其复查意见改过；那份修改另把智能体的输出改写到回合目录里，0.6.0 用的是上一条的元数据许可。
- **智能体的输出在轨迹里有上限**（`episodes/agent.py`）。智能体通过宿主打开的描述符写 stdout 和 stderr，可以写得很大，也可以移动写入位置造出名义很大的稀疏文件；以前宿主对它们整个求哈希、整个读进内存取最终回复。现在两个文件以追加方式打开，会话结束后超过 8 MiB 的只保留头尾各 4 MiB（中间写明截掉多少，按定位读取，稀疏文件不会变成真的大文件），续跑和最终回复只读文件末尾。
- **裁判运行的程序也可以读它的 stderr 文件的元数据**（`episodes/sandbox.py`、`judge.py`）。这个文件在程序目录外面，和智能体的输出是同一种写法：Python 读不到它的属性也照常启动，所以评分一直正常，但程序里启动 node 这类检查标准输入输出的程序就会失败。测试在真实沙箱里检查两种情形。
- **修复：没有预报的格让写证据失败**（`evolution/evidence.py`）。账本把 NaN 存成 null，一个格一次预报都没有时它的 RMSE 和技能读回来是 `None`，回合摘要按数字格式化它就抛 `TypeError`（“unsupported format string passed to NoneType”）；总览的分格均值也会因此出错。`evo:cd3b3de10d82` 写证据时报过这个错，触发它的回合已经从账本里删掉，测试用同样的记录复现了它。现在这些值写作“–”，不进均值。
- **修复：一代的回合记录指向账本里没有事件的回合时，写证据就失败**（`evolution/evidence.py`）。每代的回合记录列出它做过的每次尝试；今天的账本缺少一部分回合的事件（见下一条），`evo:cd3b3de10d82` 续跑时下一次评审会在写证据时停下。现在没有事件的回合不进证据。
- **`ecogym verify` 能发现被删掉的事件**（`kernel/ledger.py`）。删掉事件后重算的哈希链仍然连贯，以前的检查发现不了；序号（`AUTOINCREMENT`）从不复用，追加回滚也不留空位，所以序号的空缺就是被删掉的事件。有空缺时 `verify` 报错并列出空缺，命令退出码为 1。现在的生产账本 `~/.ecogym/smoke-20261029/ledger.sqlite3` 缺了 4,065 个事件（序号 1–1160 和 548 处空缺，链已重算）：上午复盘时还在的 5 次运行、11 月 17 日以来全部 601 个服务故障的回合都不在了。ecogym 的代码里没有删除事件的地方。
- **修复：一个任务少一个重复回合时运行停下**（`evolution/loop.py`）。放宽“重复不足”时写错了变量名（`too_few_replicated`），第一次遇到这种情况就抛 `NameError`：`evo:cd3b3de10d82` 第 1 代因此失败。最多四分之一的训练任务回合不足时照常比较（`under_replicated`），更多时这一代不采纳。
- **修复：快速通道的条目让下一代的评审停下**（`evolution/evidence.py`、`verify.py`、`ensemble.py`）。快速通道（`fast:`）的条目只是模板评分，没有回合事件；写证据时按回合折叠它们会抛错。现在证据只折叠真实回合，模板成绩单列在 `overview.md` 的“模板直评（快速通道）”表里；封存验证和平均预报跳过这些条目，接力筛选的在任基准也只用智能体回合。
- **修复：在本机网关排队的时间算进了单次调用的 180 秒上限**（`episodes/gateway.py`）。同一台机器上的会话共用每个上游主机的限流（最多 16 个在途调用），单次调用的上限（`CALL_TIMEOUT`）以前从调用进网关时算起。检查运行 `evo:173a8ea6a062`（并发 32）第 0 代的 506 次调用里，有 39 次在连上提供方之前已经排了中位数 183 秒的队，一拿到名额就在第一个数据块处以 “single LLM call exceeded 180s” 被切断。现在上限从拿到名额时算起；调用记录多了排队时间 `queued_seconds`，`connect_seconds`、`headers_seconds`、`first_byte_seconds` 也从拿到名额时算起，`seconds` 仍是整个调用。
- **同时评分的程序不超过本机的 CPU 数**（`episodes/governor.py` 的 `configure_judge_limit`）。以前一次运行同时评分的程序数等于它的并发数。裁判按墙钟计时（每次预报 30 秒、全程 900 秒），程序多过 CPU 时每个都变慢，在空闲机器上能评完的程序也会超时。检查运行 `evo:173a8ea6a062` 第 0 代的前 16 个回合同时结束、同时评分（12 个 CPU 的 Mac）：拟合从约 3 秒变成最多 26 秒，31 次里有 9 次没改过的起始模板超时，得分低到 −0.74，同一个程序在同一个任务上稍后评分是 +0.17 到 +0.27；这些低分又进了第 1 代评审的证据。账本里并发 16 及以下的运行没有这样的超时。`ECOGYM_MAX_JUDGES` 照旧可以指定。
- **上游限流只在提供方说过载时收紧**（`episodes/gateway.py` 的 `_UpstreamLimiter`、`OVERLOAD_STATUSES`）。以前每个失败的调用都算过载：最近的调用失败超过 15% 就把限额减半，最低到 4。token-plan 上的连接失败（TLS 断开、握手或读取超时、回复读到一半断开）和负载无关：3 个并发会话时占调用的 16%–26%（11-24 至 26），16 或 32 个时占 3%–8%（11-28 至 30）。按过载算，它们让限额停在低处，32 个会话排在几个名额后面：第 0 代有 4 次调用在拿到响应头之前已经等了 354–479 秒，DSH 等过 300 秒的空闲上限就先放弃了。现在只有 429 和 500/502/503/504 收紧限额，有回复的调用放宽限额，连接失败和网关自己切断的流不改变限额；11-28 那次 32 并发时 857 次 429 的情况照样会收紧。
- **快速通道上的确定性采纳**（`evaluation/suite.py`）。快速通道上每个版本在每个任务上只评一次模板，任务增益没有随机误差：平均增益过门槛、没有任务变差超过 0.0005（`PARETO_TIE`）、关键时距不超限时就采纳（`pareto_improvement`），不论区间是否跨 0。`evo:7fa21a9920cd` 第 2 代的 g2b 只加了 19 行数值卫生，健康任务逐位不变，+0.048 的增益全部来自修好的那个 −0.957 任务，符号秩区间不可能排除 0，在任版本带着这个已知的错误又跑了很多代；`evo:f66f49531b52` 第 1 代的同类修复也被拒绝。单任务否决在快速通道上评一次就生效（以前要两个回合，快速通道上永远不生效）：一个任务确定地变差超过 `task_cap`，区间再好也不采纳。
- **自动快速通道**（`EvolveConfig.auto_fast_track`，默认开启，`--auto-fast-track/--no-auto-fast-track`，面板勾选项）。上一代跑过智能体的回合里至少 90% 按起始模板评分、这一代的候选又都只改模板时，这一代走快速通道；最后一代总是跑智能体。11 月 17 日以来跑完的 1,325 个进化回合有 73.0% 按起始模板评分（此前写的 80.2% 把服务故障、智能体没有运行的回合也算了进去）。代计划记下 `fast_track`，续跑时照计划执行；快速通道的轮次不再让下一代的保留率算成 0。评审的 `EVOLVE.md` 在可能走快速通道时写明这条规则。0.6.0 之前记录的运行保持关闭。
- **默认从最新版本起步**（`EvolveConfig.harness = "latest"`，CLI 与面板同）。起点取最新一次有采纳的运行的最终版本：它的整条来历（`ancestry`）都只在这个任务组的训练任务之内进化过，方法调查模式相容，本机能解析到它；没有时用 `seed`。`evolve_started` 的 `seed` 记下 `requested` 和 `from_run`。在现在的账本里，`greenhouse.wide.climate@2` 会从 `52a58c8ce037-g1b`（`1d4319a01d8f`）起步，而不是朴素的 `seed`。
- **接力更省**（`evolution/relay.py`、`loop.py`）。筛选增益为 0 或负的候选一律不进终审（以前只有 `--early-prune` 且全部候选都差过 `min_delta` 时才不进；筛选没测到的候选仍然进）。每段至少 15 分钟评审时间（`MIN_STAGE_MINUTES`），不够时少分几段，每段的时间是评审分钟数除以段数；面板和回合估算用实际段数。第 1 段做过独立调查时（第 1 代或停滞期），第 2、3 段沿用它（`inherited_discovery`，这几段的评审不再开网页检索）；以前后几段拿不到调查结果，评审自己开着检索，账本里 17 次这样的会话一共只搜了 2 次。
- **一代的方法调查按所有接力段合并**（`fold.round_research`、`round_discovery`）。一代的 `evolver` 记录是最后一段的，第 1 段的调查以前对所有读者都不可见：停滞期调查的冷却、后几代的调研记录、公开方法对照和面板。现在都读合并后的结果，面板读 `round.method_research`。
- **测试请求拒绝不会调用工具的模型**（`episodes/providers.py`）。开始前的测试请求回答 400 且说的是工具调用时，运行不能开始：2026-11-02 pjlab 一个小时里对每次调用都回答 400 “auto tool choice requires --enable-auto-tool-choice”，那时开始的 `evo:d62a09136dac` 第一次评审调用就失败。运行中途遇到同样的 400 仍按服务故障等待。
- **评审没写提案时不再作废候选**（`evolution/evolver.py`）。宿主用摘要和改动文件生成占位提案，并给出提醒；会话只剩三成时间时，`task_info` 的 `reminders` 列出还没检查、没通过检查或没写提案的候选。
- **跨运行提醒死路**（`evolver.dead_ends`）。候选新增的行有一半以上和本次或以往运行里没采纳、增益不到 `min_delta` 的候选相同时，`check_candidate` 提醒（不阻止）。复盘里评审跨运行反复提出同样失败过的方向。
- **调查会话的检索词不依赖 DSH 的措辞**（`discovery.search_query`）。以前只认 “Perform a web search for the query: ”；现在读请求里第一段用户文字，并合并会话工具调用里的检索词。
- **面板**：快速通道的一代在回合格子上方说明没有智能体回合，模板成绩的格子不能点开；`pareto_improvement` 有对应的说明；选代内接力时，评审分钟数不够每段 15 分钟就自动加到够；同一件事统一叫“快速通道”。插件的 `package.json` 版本改为 0.6.0。命令行开始运行时写出实际的接力段数和评审会话数。
- **删掉不用的代码**：`evolver.py` 里指向 `discovery.py` 的别名（`_should_discover_methods` 等 7 个）和 `_report_horizons`、`loop._model_key`、`sandbox.backend_name`、`select_finalists` 的 `min_delta` 与 `skip_if_all_worse` 参数，以及未用的导入（`json`、4 个调查常量、`PROBE_EVERY`）。`ruff` 从 53 处问题到 0。
- 本版本也包含 0.5.0 之后没发布的三次提交：代内小批接力、模板快轨、首重复剪枝、SSE 广播与缓存（`a68c287`）；零 LLM 分诊 `triage.md`、可进化的提交审计与救援钩子、DGM 父本权重（`97a6d52`）；内循环踏脚石池、Ladder 门槛、新颖性拒绝、接力余量排名与 AIMD 限流（`0c891d6`）。
- **2026-12-01 回合级审阅后续修复**（依据 `reports/episode-review-2026-12-01/README.md` 甄别出的非 API 外部故障类真问题与卡顿记账缺陷）：
  - **裁判负载异常自动复判与伪分拦截**（`episodes/judge.py`、`history.py`、`evolution/loop.py`、`verify.py`、`evidence.py`、`relay.py`、`ensemble.py`、`web/plugin/lib/client.js`）：新增 `judge_steady`（遇到 `timeout`/`fit_timeout`/`crashed` 自动复判一次并记录 `rejudged`）与 `score_usable`；全链路过滤未经复判确认的裁判异常，避免单次高负载超时伪分（如 `evo:173a8ea6a062` 将 +0.224 拉低到 +0.098）污染版本比较、证据总览、接力排序、集成预报与封存验证；同步修复 `verify._seal` 调用 `judge_steady`；`episode_summary` 并列展示隐藏期与本地逐格技能。
  - **在途与排队调用纳入卡顿统计**（`episodes/gateway.py`）：新增下游断连检测（`_client_disconnected`）让排队调用及时退出；因会话结束被取消的排队等待（`aborted_in_queue`）与首字节前/静默中断的在途调用以有界区间并集计入 `stalled_seconds()`；流写入中途断开不再误标 `aborted_by_close`，修复如 `ep:35ac72847a97`（实卡 55%、账本只记 25%）逃过 `infra_failed` 的问题。
  - **全工具返回真实剩余时间与续跑/保底修复**（`episodes/tools.py`、`classical.py`、`runner.py`、`workspace.py`、`evolution/evolver.py`）：内循环和评审的全部工具调用均返回 `minutes_left`（评审后期自动附带 `reminders`）；Auto-Ratchet 在 `finished` 与 `timeout` 会话统一生效，保护朴素模板起步已过门槛却忘 `submit` 的回合；移除救援提示中鼓励未过门槛也 `submit` 的表述；续跑改按非缓存检验 `fresh_evaluations` 计数且不再要求重读 `TASK.md`。
  - **消除 macOS 沙箱环境摩擦**（`episodes/agent.py`）：`install_shims()` 在会话 `PATH` 末尾按需补齐系统缺失的 `timeout`/`md5sum`/`nproc` 垫片；`session_env()` 自动将 `work/submission` 加入 `PYTHONPATH` 消除切换目录后的 `No module named predictor/ecotk`。
  - **Harness 规则矛盾检测与种子修复**（`episodes/tools.py`、`workspace.py`、`evolution/evolver.py`、`evidence.py`、`evolver.md`、`harness/seed/`）：`builtin_submission_audit` 增加单窗逐格置零与强模板纯标量微调告警；新增 `instruction_warnings()` 在 `check_candidate` 与 `triage.md` 提醒过时评分规则、空跑基线要求与逐格置零；修正种子技能 `forecast-experiments/SKILL.md`、种子 `instructions.md` 与 `data/profile.md`（去除“最弱格优先攻克”误导）。
  - **自动快速通道覆盖第 0 代与接力阶段**（`evolution/loop.py`）：`_recent_template_keep_rate()` 不再跳过第 0 代基线，并在顶层回合为空或走快通时回退读取 `relay_stages`；`auto_relay_fast` 正确遵循 `config.auto_fast_track`。
- 测量身份包含 `loop.py`、`evolver.py`、`evolver.md` 和各层代码，在一代中途换成 0.6.0 会让这一代重跑，所以在两代之间部署。`make test`（269 个；设好 `ECOGYM_DATA_ROOT` 时全部运行，否则 21 个因缺数据跳过）、`ruff check src tests`、两个面板脚本的语法检查和 `uv lock --check --offline` 通过。原因和数据见 `docs/evolution.md` 第 29 节。

## ecogym 0.5.0 — 双折因果前滚选拔、回合内同摘要缓存、分时距归因与停滞期方法调研

- **双折因果前滚提交选择成为新建运行默认规则**（`episodes/tools.py`、`episodes/judge.py`）：新增 `walk_forward/1`（`calibration_pre` + `calibration_uq`）。仅在候选通过近期窗口 `calibration_uq`（总分提升 ≥ 0.02、单时距退化不超过 0.05）后，惰性在拟合期内部切分出的更早因果前滚折 `calibration_pre` 上复验，要求早折不退化（≥ 0.0）、单时距退化不超过 0.05 且双折均值提升 ≥ 0.015，按双折均分排序选优；拟合期过短的任务自动退回近期窗口最高分规则。已记录运行仍保持各自的 `local_selection` 不变。48 个历史回合重放中，有害替换从 8 个降至 4 个（4 个番茄过拟合回合全部拦截），全回合均分由 +0.1987 升至 +0.2002；在 `thermal` 与 `mobility` 公开基准上均选出隐藏验证期正收益方案。
- **回合内相同提交摘要的确定性评测结果直接复用**（`episodes/tools.py`）：同一回合内 `start`、`evaluate_local` 与 `submit` 遇到内容摘要相同的健康程序时复用同一本地阶段评测结果（仍保存快照与账本事件，标记 `reused_local`），消除生产账本中约 44%–58% 的重复子进程开销。
- **修复 `seed` 工具包双重拟合与在线流式偏差**（`harness/seed/template/ecotk/backtest.py`、`harness/seed/instructions.md`）：`backtest.windows` 默认留出 `evaluate_local` 检验期尾部、只在拟合期内部取滚动窗口；`backtest.run` 按裁判流式协议在窗口内每一步调用 `forecast`（即使该时刻存在缺失值），并返回分时距均值；更新 `instructions.md` 与回合提示词，避免对未改动的起始程序重复跑 `evaluate_local` + `submit`。
- **模板筛选、证据包与存档说明显式输出分时距变化与长时距踏脚石**（`evolution/evolver.py`、`evolution/evidence.py`、`evolution/evolver.md`）：`screen_templates` 返回跨任务分时距平均增益（`horizons`）与最差时距变化；`overview.md` 和 `archive.md` 展示 `SuiteDecision.horizons`；`archive/README.md` 为最远时距显著占优且总分未明显退化的未采纳版本标注 `◇`，便于组合突破 6h/24h 瓶颈。
- **连续停滞时触发独立预算的自主方法调研**（`evolution/evolver.py`）：`autonomous` 模式除第 1 代外，当最近连续 2 个已完成轮次均未采纳且均未执行独立调研时，再次启动独立计时的外部方法调研会话，打破局部参数平台期。

## ecogym 0.4.3 — 方法调查单独计时

- **自主模式第 1 代的调查会话不再从评审预算里扣**（`evolution/evolver.py`）。调查仍用评审时间和计费 token 的 30%（`DISCOVERY_SHARE`），但这是额外的一份：评审员在调查结束后才开始计时，拿到完整的 `evolver_minutes` 和 `evolver_tokens`。以前调查从评审员的预算里扣：`evo:ee1aa9c321df` 第 1 代评审 15 分钟，调查用了 272 秒，评审员开始时只剩 8.4 分钟，写好的 5 个模板变体只评了 1 个，候选只改了说明和笔记，比较 −0.0026；没有调查的 `evo:d3f6ea3ea937` 第 1 代（同一提供方、15 分钟）5 个变体都评完，采纳 +0.0165。现在第 1 代的评审一步最多用 1.3 倍的时间和 token。
- **评审会话的服务故障判定只算评审员自己的等待**（`loop._builder_stalled`）。轮次记录合并了调查会话的用时和等待；调查有了自己的时间以后，如果仍拿合并后的等待和评审预算比，调查等得久会让一个正常工作、没留候选的评审被当成被故障拖垮，重做这一代。
- 面板的“方法调查”写出调查会话的用时；`--method-research` 的帮助说明调查另有时间和 token。
- 测量身份包含 `evolver.py` 和 `loop.py`，在一代中途换成 0.4.3 会让这一代全部重跑，所以在两代之间部署。
- 原因和数据见 `docs/evolution.md` 第 27 节。`make test`（169 个）、`make lint`、两个面板脚本的语法检查和 `uv lock --check --offline` 通过。

## ecogym 0.4.2 — 验证与训练数据的边界、评审员看到的证据、不稳定提供方下的网关

修 2026-11-18 审阅（`reports/0.4.0系统审阅_2026-11-18.md`）里会让结论、训练数据或评审员证据出错的几项，并按 11-24/25 两次 token-plan 运行的模型调用数据调整网关。每一项都先在代码和账本上核对过；修复前后的对照和没有改的项见 `docs/evolution.md` 第 26 节。

**验证与训练数据**

- **留出验证的回合不再进入训练数据**（`episodes/export.py`）。默认导出以前把运行的留出验证回合（`context.role = holdout`）当普通回合筛选，审阅数出账本里 23 个留出回合有 20 个会进 SFT。现在它们不进 `sft.jsonl`、`preferences.jsonl` 和 `notes.jsonl`；审计导出（`--all`）照样写出，标 `independent_validation`，永远不通过筛选、不配对。`--holdout-of SUITE`（服务接口 `holdout_of`）还排除这个任务组留出任务上的全部回合。生产账本副本上实测：默认导出里留出回合的线程、偏好对和笔记都是 0（跳过 23 个）。
- **重复数不够的封存结果不再算完整，也不再用掉一次封存评测**（`evolution/verify.py`）。训练任务上的一项要有 `repeats` 个程序；不够的（某个重复回合没有成绩，或沿用的旧结果只评过一个程序）记为 `missing_replicates`，旧结果照样列出作证据，但验证不完整、不给结论，也不为它在封存期上开新的一次评测。以前计划已经列出 `missing_replicates`，仍把仅有的一个程序送去评，用掉这个版本在这个任务上唯一的一次机会；另一次有两个程序的运行再沿用这个单程序结果时标成完整。采纳复核同样处理。

**评审员和面板看到的证据**

- **证据总览写出这次运行实际的提交选择规则**（`evolution/evidence.py`）：0.4.0、0.4.1 对所有运行都写“最后一次被接受的提交”，而默认的 `best_local/1` 用本地分最高的一次。
- **模板诊断按任务列出**：固定模板分、回合均分减模板分、有成绩的重复数、其中按模板评分的个数，以及替换了模板的每个回合的本地增益和隐藏期增益（从最差的开始）。基线代没有比较，以前只写“匹配 5/8”；用 `evo:ee1aa9c321df` 第 0 代重放，现在写出 13/16 个重复有成绩，3 个替换了模板的提交本地 +0.0214、+0.0200、+0.0220，隐藏期 −0.0275、−0.0118、−0.0011。
- **方法调查交接数全部检索**：`distinct_queries` 以前从交出的两条线索里数，最多是 2（那次实际 14 条）。轮次记录把评审会话自己的检索（`web_search_calls`）和独立调查会话的（`discovery_web_search_calls`）分开，面板两个都写。
- **面板的结论只说验证真正说明的事**：以前留出或封存验证只要有两个均值，就写“提升不只出现在训练任务上”，不管是否完整、区间是否跨零（审阅里两次运行的留出区间是 [−0.004, +0.056]、[−0.006, +0.050]）。现在只有做过的独立验证全部完整且可信地更好时才这样写，否则写明哪一项不完整、跨零或可信地更差。运行列表里只评了一部分的验证标“未完成”（以前是“已验证”），留出验证不完整也列进 `verified.incomplete`。

**进化循环**

- **用别的模型、预算或提交规则比较过的版本可以在本次条件下再比较一次**（`evolver.comparison_conditions`）：以前只看训练任务和提交规则，一个模型的 8 分钟回合比较过的版本，换了模型和 20 分钟回合也会被当成重复挡掉。
- **代的测量身份覆盖智能体读到的东西**（`loop.measured_sources`）：以前只算六层的 `*.py`，领域包里的任务背景、预设、领域知识、专家，以及任务和账本的代码在中断期间改了，恢复的代仍会复用之前的回合。现在 data、domains、episodes、evaluation、harness、kernel、protocol、solvers、task 的全部文件都算（75 个文件、639 KiB；不含字节码和隐藏文件）。所以在一代中途换成 0.4.2，这一代会全部重跑。
- **运行一开始就记下所属进程**：以前要到第一代开始才记，服务在新运行打开数据时退出，这次运行就没有归属，自动继续永远不会接手。

**网关与数据缓存**

- **上游调用失败得更快**（11-24 起在工作区里运行、未提交的改动，这次原样收进来）：连接、响应头和第一个字节最多等 75 秒（以前 900 秒），流开始后两段之间最多停 45 秒；等待失败调用的时间按调用开始的先后计算，乱序结束的调用不会错开或错合一段失败。对照同一提供方：改动前的两次运行失败调用的 90 分位是 235 至 304 秒，改动后是 90 秒，失败率没有升高（25% 至 30% 对 28%），成功调用里超过 75 秒的比例也没变（3% 至 4%）。
- **TLS 握手卡住时 15 秒就放弃**（`CONNECT_TIMEOUT`）：`evo:27d3aaf8aee2` 的 2,130 次调用里有 98 次在握手上等满 75 秒（共 7,352 秒）。连上之后照旧有 75 秒等响应。部署后第一次运行（`evo:6d4ce135c941`）的前 59 次连接（TCP、代理和 TLS）中位 2.8 秒、90 分位 6.2 秒、最长 10.6 秒，比一般的网络慢；15 秒仍在最长值之上，但余量不大，之后按 `connect_seconds` 再看是否放宽（代码注释里“一两秒”的说法偏乐观，下次改网关时一并改，免得现在改动测量身份）。
- 调用记录另记连接、响应头和第一个字节的用时（`connect_seconds`、`headers_seconds`、`first_byte_seconds`）：只有总用时时分不清预填充慢和流已断，以后按这些数据再定超时。
- **数据缓存的每个写者用自己的临时文件**（`data/catalog.py`）：两个进程同时第一次打开同一数据集时共用一个临时文件名，后一个改名时报 FileNotFoundError、打不开任务；写不了缓存时跳过，不影响读数据。
- `uv.lock` 里本项目的版本同步为 0.4.2（以前停在 0.3.0，`uv lock --check` 不通过）。

`make test`（166 个）、`make lint`、两个面板脚本的语法检查和 `uv lock --check --offline` 通过。

## ecogym 0.4.1 — 提供方时好时坏时，回合重跑不占重试次数

- **`infra_failed` 的回合在服务仍有回复时也重跑，不占 `retries`**（`evolution/loop.py` 的 `SERVICE_RERUNS`，每个位置最多 3 次）。回合没有得到回复，或大半时间在等失败的调用时记为服务故障；以前只有测试请求也没有回复（确认的故障）才不占重试次数，测试请求有回复时算作这个会话自己的问题、占 `retries`。2026-11-17/18 pjlab 连续几个小时大半调用返回 503 而测试请求时通时不通，`evo:ee1aa9c321df` 第 0、1 代 31% 至 46% 的尝试这样结束；默认 `retries = 1` 时一个位置两次失败就放弃，0.4.0 的同代比较要求双方每个任务都有全部重复回合，候选在这个任务上缺回合，这一代就不能采纳。现在一个位置最多跑 1 + 3（确认的故障）+ 3（不稳定的服务）+ `retries` 次；宿主一侧的错误照旧只占 `retries`。重跑记在回合记录的 `service_reruns`，全部尝试照旧计入成本。
- 测量身份（`loop._measurement`）包含 `loop.py`，所以在一代中途换成 0.4.1 会让这一代全部重跑；`evo:ee1aa9c321df` 在第 1、2 代之间换。
- `make test`（149 个）和 `make lint` 通过。

## ecogym 0.4.0 — 冻结的代计划、不透露计分起点的裁判、提交选择策略、模板诊断、方法调查

建立在 0.3.7 之上，两者一起发布。新功能和改动的说明在 `docs/evolution.md` 第 3、5、24 节，发布前的复核（保留什么、改了什么、在账本副本上的空跑）在第 25 节。

**比较与恢复**

- 每代在回合开始前记下冻结计划（`round_planned`）：候选、在任版本、专家意见和测量身份（运行配置、数据、ecogym 源代码、运行时、DSH 和库）。中断后继续时沿用这批候选，复用摘要一致的已完成回合，只补缺项（以前整代重跑，评审会话也要重做）。中断期间数据、代码或运行环境变了时，同一批候选在一份新计划下重跑这一代的全部回合（`replaces`、`reason: environment_changed`）。
- 候选只和同一代的在任回合比较，双方都要有 `repeats` 个可用回合（以前在任版本的回合跨代累积）。
- 评审会话的宿主一侧出错（例如写证据时）会停下运行并留下错误，不再当作“这一代没有候选”继续。

**裁判 `causal_stream/2`**

- 每个可见时间步都请求预报，宿主只在计分起点计分。以前只在计分起点请求，程序能从请求本身知道这一刻之后的标签齐不齐。每个回合和封存结果记下 `judge_protocol`。依赖预报调用次数的程序结果可能不同；请求变多，评分也更慢（model_selection 上评一个程序中位 49 秒）。
- 解释器参数 `-I` 改为 `-P -s -B`，`PYTHONHASHSEED=0` 真正生效；stderr 写到程序目录之外。
- 宿主在智能体的工作区之外保存提交的快照（`programs`），评分和归档用同一份，智能体改不了已经提交的程序；回退程序先快照再归档，工作区归档原子写入。

**统计**：比较结果写明区间的统计量（`basis`，符号秩区间是 Hodges–Lehmann 位置）、按数据组（`groups`）和按时距（`horizons`）的分项；自定义任务组可以用 `[gates.max_horizon_loss]` 给关键时距设损失上限。

**提交选择 `local_selection`**

- `best_local/1`（新运行默认）：覆盖完整、精确本地分比健康起始程序高至少 0.02 的提交里，本地分最高的一次。`rolling_blocks/1` 另要求三个时间窗口的条件。`single_window/1` 是原来的规则（最后一次过门槛的提交），旧运行继续时沿用。起始程序无效时，健康的提交可以替换它。
- 依据：`evo:d3f6ea3ea937` 的 48 个回合离线回放，45 个选到同样的程序，后段均分 +0.00034，后段下降至少 0.02 的回合从 5 个变成 3 个。差别很小；主要好处是靠后的一次较差提交不再顶掉更好的那次。

**模板诊断**（`template_attribution_checked`）：每代结束后在同样的开发期起点上对比固定模板和回合实际评分的程序，分出模板的增益和智能体相对各自模板的增益，写进评审员的证据和面板。`evo:d3f6ea3ea937` 第 1 代：采纳时的 +0.0165 里，模板 +0.0169，智能体 −0.0004。

**方法调查**（`method_research`）

- `autonomous`（新运行默认）：第 1 代先开一个独立的调查会话（评审时间和 token 的 30%），只有链接确实来自搜索结果的记录被冻结交给评审员（`METHOD_RESEARCH.md`）；以后各代评审员可以联网，读到以往的调查和取舍记录（`record_method`）。`supplied`：只给宿主登记的方法卡。`internal`：原来的评审流程，旧运行继续时沿用。
- 宿主方法库：`ecogym evolve register-method`、`--method-registry`、`ECOGYM_METHOD_REGISTRY`，登记审阅过的本地实现和它的来源、许可、版本；配置后评审员可以用 `probe_method` 按同样的裁判协议在本地检验期试跑。
- 回合里的智能体可以用 `classical_reference` 试算持久、季节朴素和任务登记的经典方法（只在本地检验期，只返回汇总成绩）。
- 证据还不支持“自主调查提高成绩”：2026-11-10 两个公开序列各一次会话的三臂试跑里，自主的留出技能（+0.003 / +0.075）没有比内部（+0.036 / +0.083）好，两两区间多数跨零；现在的“先调查、再冻结交接”流程只验收过能跑通。默认值沿用项目的方向，`internal` 是对照。
- 用了另一种调查模式（`supplied` 或 `autonomous`）或另一个方法库的其他运行不进入证据，免得提供的来源混进自主调查（`internal` 的运行照常进入）；以前比较过的版本在另一种提交选择规则下可以再比较一次。

**验证与复核**

- `check_adoptions` 新运行默认关闭（`--check-adoptions` 打开）：每次复核用掉这些版本在 validation 上唯一的一次评测，评的又是被采纳挑出来的程序样本；validation 留给运行结束后的确认。
- 封存验证先定计划（程序摘要、冻结的 validation 计划、逐份程序续评、留出回合条件核对），不完整时不给结论。一个版本第一次被评时的程序代表它，之后的运行沿用那次的程序和结果。
- 0.4.0 之前评的封存结果和留出回合没有协议标记，不与新协议的成绩混比，也不在同样条件下重评。从这些版本出发的运行（包括还没验证的 `evo:23336384a1aa`、`evo:d3f6ea3ea937`）在 0.4.0 下得不到完整的验证（第 5 节）。

**其他**：训练数据导出只把产生了被评分提交的那条会话线程算作回合的成果；账本给进化运行的回合事件建了部分索引（`evolution_episode_events`）；网关可按会话关闭网页搜索；面板写出方法调查、模板诊断、分组与分时距的分项和验证缺什么。

**发布前复核的修正**（相对复核时的预发布代码，第 25 节）

- 验证计划沿用别的运行已评过的程序（`verify._first_looks`）。以前按本次运行自己的程序计划，曝光已被别的程序占用，从已验证版本出发的运行永远验证不完整；在 2026-11-17 账本的副本上，每个这样的运行都是这种状态。
- 中断期间环境变了也能继续（以前报错，要求把环境恢复原样）。
- `TASK.md` 和 `submit` 恢复“本地检验期比隐藏期短得多”的提醒，没过门槛的提交再次被告知增益和门槛；`TASK.md` 列出 `classical_reference`。
- 模板诊断的补测预算从 120 秒放宽到 600 秒。

**兼容**

- 旧运行继续时沿用记录的规则：`method_research = internal`、`local_selection = single_window/1`、`check_adoptions` 按记录。
- `evo:d3f6ea3ea937`（11-09）和 `evo:ca49b95fd616`（11-17 开始）记录的版本号是 0.3.7，跑的是含本版部分改动的预发布代码（前者有冻结计划和 `causal_stream/2`，后者还有方法调查和 `best_local/1`）；每代 `round_planned.measurement` 记着准确的代码身份。
- `make test`（145 个）和 `make lint` 通过。

## ecogym 0.3.7 — 审计后的修复：封存验证的身份与完整性、如实的成本、会话封账、裁判时限、沙箱读取边界

2026-11-07 外部审计（`reports/audit-20261107/`）的 23 项发现里，只修会让结论、成本记录或隔离出错的几项；逐项复核和在真实数据只读副本上的测量见 `docs/evolution.md` 第 23 节。门槛、裁判的打分和内循环不变。

- **封存验证按（版本，模型和预算，任务，分区）只评一次**（`verify.look_key`）：同一版本换了模型或预算另评一次，不再复用测量条件不同的结果（`evo:9eca5239360b` 的起点版本在 3 个隔间上用过冒烟运行的 4 分钟 deepseek-v4-flash 程序）。0.3.7 之前的结果，程序所在回合的条件相同时照样复用。
- **封存验证和采纳的复核评全部重复回合**：每个版本取它最后一个完成的代里在这个任务上的全部重复回合的程序（以前只取存储在最后的一个），任务的成绩是它们的平均，比较时它们是这个任务的重复。
- **封存验证先定计划、标明是否完整**（`verify.sealed_plan`）：两个版本 × 任务组的全部任务；评不了的列在 `missing` 里（`no_program`、`awaiting_holdout`、`awaiting_validation`、`program_unavailable`、`holdout_conditions_differ`），结果带 `complete`。以前缺任务也照样记为验证过、以后不再补；现在再验证只补能补的，评过的不重评；`final_test` 要等 validation 能评的都评完；任务组变了拒绝验证。采纳的复核同样记下缺的任务。面板和 `ecogym evolve show/verify` 写出不完整的验证缺什么，面板可以补评。
- **重评的程序必须和评分时一致**（`trajectory.extract_submission`）：按快照规则重算摘要，不一致不评。裁判每次在程序的新副本里运行，程序写进自己目录的东西不会留到存储的程序里。真实轨迹上 1,352 个评过分的程序全部一致。
- **运行的成本数全部尝试**（`fold.spending`）：重试、被中断的一代、留出验证和全部评审会话（被中断的也记下用量）；没有结束记录的尝试单列。`evo:23336384a1aa` 从 262,924,590 改为 285,483,916 token、401 次尝试（进入比较的仍是 352 个回合）。面板标题行、`ecogym evolve show/list/run`、`evolve_finished` 都用它。
- **会话按顺序封账**（`agent.run_agent`、`gateway.Gateway.close`、`mcp.McpServer.stop`、`tools.EpisodeTools.close`）：先让工具停止（正在跑的本地检验被取消），等工具调用结束，切断并记下还在等提供方的模型调用，然后才归档和读数。以前迟到的调用会在归档之后另写原始日志（真实轨迹里 31 个会话、44 次），正在评判的提交会在会话记录定下之后才被接受。到时没结束的调用数记为 `unsettled`。
- **裁判的时限对不读输入的程序也有效**：看门狗在总时限之后 5 秒或取消时杀掉程序的整个进程组；以前往不读输入的程序写数据会一直阻塞。读回复的队列和单行长度有上限。
- **沙箱拒绝读 ecogym 自己的数据、缓存和 home，无论配置在哪里**（`sandbox.protected_roots`）：以前只有它们在 /Users 下时才读不到。
- **评审员的证据里没有隐藏期的错误信息**：只写固定列表里的错误类型和次数（以前只隐去数字，`line 23.5`、base64 能带出数值）。
- 没有改的审计建议和原因见 `docs/evolution.md` 第 23 节末。`make test`（97 个）和 `make lint` 通过；复现脚本在临时目录和账本副本上运行，没有调用模型、没有打开真实的封存期。

## ecogym 0.3.6 — 批量试模板给评审员留出做候选的时间

- **`screen_templates` 不再跑过会话的截止时间**（`evolver.py`）。剩下的时间减去这次会话里最慢的一个变体的用时不到 3 分钟（`SCREEN_RESERVE`）时，后面的变体不再试，标为 `skipped`、不计入次数，结果的说明里点名它们，并请评审员立即把最好的结果做成候选。`evo:23336384a1aa` 继续后重新评审第 3 代时，评审员在截止前 8 分钟开始第二次试 4 个变体，一直跑到会话结束，两个候选仍是在任版本的原样，这一代没有候选（第 2 代也是这样空掉的）。离线检查过：只剩 3 分钟出头时试 3 个变体，第 1 个照常评，后 2 个跳过；时间够了再试，它们照常评。评审员的工作方式（`evolver.md`）写明先把候选做出来，再用剩下的时间多试。面板的评审会话页把跳过的变体写作“没时间试”。

## ecogym 0.3.5 — 沙箱里的程序默认只用 1 个线程

- **沙箱里的程序默认只用 1 个线程**（`sandbox.thread_limits`、`judge.JUDGE_THREADS`）。这里拟合的都是小模型：在 `evo:23336384a1aa` 第 1 代采纳的模板上（两个训练任务、各评两次），2 个线程比 1 个线程慢 1.4 到 1.8 倍，多用 3.6 到 4.6 倍的 CPU（等着的 OpenMP 线程空转），成绩逐位相同。智能体的实验默认也是 1 个（`ECOGYM_THREADS` 可以调大）。`LOKY_MAX_CPU_COUNT` 一起设上，scikit-learn 的 `n_jobs=-1` 不再一下子开 12 个进程。被评分的程序从 2 个线程改成 1 个，理论上可能让一部分程序的成绩在最后几位上不同；同一次运行里前后的回合仍一起比较，差别远小于门槛。

## ecogym 0.3.4 — 长程运行中的修复：超过 5 分钟的工具调用、同一模板不重复评、检查模板跟着负载走

- **超过 5 分钟的工具调用不再失败**（`episodes/mcp.py`）。DSH 的工具客户端用 Node 的 fetch，响应头 5 分钟没到就放弃，智能体收到 “fetch failed”。`evo:23336384a1aa` 第 2 代的评审员批量试 6 个变体，调用要 378 秒，失败后原样再调，又排在宿主还在算的上一次后面，整个 15 分钟的会话没留下候选。现在接受事件流的工具调用立即回复响应头、运行期间每 15 秒发一行注释、算完再发结果；用 DSH 自带的 MCP 客户端测过 320 秒的调用（普通 JSON 回复在 320 秒时失败，事件流正常返回）。内循环的 `evaluate_local` 和 `submit` 走同一个服务。
- **同一个模板在一次评审会话里只评一次**（`evolver.py` 的 `_judge_template`）：按模板文件的内容记住结果，原样复制的变体、用刚试过的变体做成的候选、只改了说明的候选再检查，都直接用上次的结果；没有正常完成的不记，下次重评。`screen_templates` 的结果带上用时（`seconds`），工具说明和评审员的工作方式写明模板慢时一次可能要几分钟。
- **评审检查模板时同时评几个训练任务，跟着运行的并发走**（同时运行几个回合，就同时评几个任务；`ECOGYM_CHECK_WORKERS` 设了就用它）。0.3.3 固定 4 个：并发 2 的长程运行里，评审批量试模板时 4 个被评分的程序各用 2 个线程，12 核的笔记本负载到 10，比跑回合时（3 到 5）高一倍多。
- 面板的评审会话页写出每次批量试模板的用时。`docs/evolution.md` 第 22 节记录这次运行。

## ecogym 0.3.3 — 面板改版：先讲清在做什么，运行页按问题分成四部分；本机低负载运行

- **先讲清项目在做什么**：进化页开头用一行五步讲方法（研究智能体按 Harness 解任务 → 宿主在隐藏期打分 → 评审智能体改出候选 → 可信地更好才换上 → 最后独立验证），下面是最近一次有结果的进化（采纳几次、每次的增益、独立验证的结果），运行列表每一行也带独立验证的结果。顶栏每一页悬停有一句说明。
- **运行页分四部分**（以前是一条很长的页面）：概览（正在进行、结论、成绩图、独立验证）、每一代、版本与成绩（谱系图、逐任务成绩、在任 Harness）、设置。标题下一行写进度、采纳次数、回合数、token 和用时。在成绩图或谱系图上点一个版本，跳到「每一代」里的那一代。
  - 正在进行：这一代结束了几个回合、一共几个（进度条；因服务故障重跑的回合只算一次），和运行中的回合；点开一个回合，返回时回到运行页。服务只折叠这一代的回合（`GET /api/episodes?evolution=…&generation=…`），运行中轮询的开销不再随回合数增长。
  - 每一代：一代一行，写着结果和一句话的数字（被采纳或最好的候选比在任高多少、几个任务更好、为什么没被采纳、封存期复核）；点开是评审、候选、回合、比较与结果四步（以前五步）。一代被中断后重跑的，只列算数的那一次（行里写着跑了几次），被中断的那几次的回合仍在「回合」页。回合格子的底色改成相对在任版本在这个任务上的均值，逐任务成绩表的底色改成相对起点版本，一眼看出在哪些任务上变好了；没能开始的回合，悬停能看到原因。切换四个部分时，展开的代保持展开。
  - 结论里没被采纳的候选合成一句：各属哪种情况、在几个训练任务上更好。这次在做什么、从哪里开始、怎么读成绩收进“背景”。
  - 设置写全故障时等多久、是否自动继续和复核，以及完整的采纳门槛。专家建议只在「专家」页写：运行页的建议卡片去掉了，同一个表单不再出现在两处。
  - 成绩图在代数多时变宽、可以横向滚动，谱系图不再缩到看不清；采纳后横线上只写版本名，不再和候选的标签叠在一起。
- **新建进化**分三步（进化什么、进化多久多快、用哪个模型），加“电脑负载”（同时运行的回合：低 2 个、中 3 个、高 6 个）；回合与评审的预算、故障时等多久、自动继续和采纳后复核放进“高级设置”；开始按钮旁写着回合数、时长和 token 的上限。“这个任务组怎样决定采纳”缩短，不再和推荐的任务组逐项比较，服务的目录也不再给它用的 `interval_per_sd`。
- **介绍页**：整体流程（和进化页同一张五步表）、术语、时间分段（每一段谁能看到、做什么用，并入了以前的“三层评测”）、一个回合里有什么。面向开发者的分层和接口一览移到 [docs/architecture.md](docs/architecture.md)（`GET /api/routes` 照旧）；完整的采纳门槛在「任务」页。
- **面板不再显示几个回合预报平均后的成绩**，成绩表只列门槛用到的数；评审的 `overview.md` 照旧有它。服务去掉了为面板算它的缓存（`view["ensembles"]`）。
- **本机负载**：智能体在沙箱里做实验时，数值库的线程数由 `ECOGYM_THREADS` 决定，默认 2；以前不限，几个回合同时拟合时会占满全部核。被评分的程序仍固定用 2 个线程（`judge.JUDGE_THREADS`），成绩不随这个设置变。评审检查模板时同时评 `ECOGYM_CHECK_WORKERS` 个训练任务，默认 4（以前 8 个）。
- 评审会话页能分清“等模型服务恢复后重新评审”和“运行停下、继续时重跑”（会话信息带上 `rerun`）；只做过验证、没有可比较版本的运行，列表里标“已验证”；`GET /api/episodes` 的 `generation` 必须和 `evolution` 一起给。
- **代码**：`client.js` 从 3,372 行（257,816 字节）减到 3,236 行（243,710 字节），少 4% 的行、5.5% 的字节。新的基础组件 `PageHead`、`Table`、`hint`、`Link`、`GainTags` 代替各页手写的标题、表格、说明段落、链接和标签；去掉 `GainChart`、`RunStats`、`AdviceCard`、谱系图里重复的版本命名、结论里三段特例文字（`spread`、`rankedOnly`、`rankTail`）和不再用到的样式。

## ecogym 0.3.2 — 分析长周期运行后的修复：批量试模板、每次采纳的复核、结束运行、故障时等待与自动继续

- **发布前审查的修复**（独立审查，`docs/evolution.md` 第 3、5 节）：
  - 继续一次运行之前先记下由哪个进程运行（`evolve_resumed` 带 `owner`，运行立即显示为运行中），而且只在账本里这次运行没有更新的事件时写得进去（`Ledger.append(after=...)`，检查和写入在同一个事务里）：两个进程（两个 DSH profile 的服务，或服务和命令行）不会同时继续同一次运行。命令行 `--resume` 也这样做，遇到在别的活着的进程里运行的运行会拒绝（`--force` 跳过）。面板、命令行和服务共用 `loop.claim_resume`。
  - `evolve_finished` 是最终的：之后只有验证类的事件算数，还在运行它的进程再写什么都改变不了最终版本，也不会让服务把它当成停下的运行自动继续；验证用的最终版本取自 `evolve_finished`。结束运行时也检查运行是否还在别的进程里运行。
  - 测试请求整体最多 30 秒（以前每次读取 30 秒，只发心跳的回复能一直拖住）；提供方拒绝（401、403、404，路由、模型或密钥不存在）不再当成故障等 120 分钟，运行立即停下，不自动继续；`outage_minutes` 不接受 NaN 和无穷大。
  - 同一次运行的同一个封存时期一次只有一个进程在评（文件锁），每个任务评之前重新读一遍账本里已有的结果：两个进程不会对同一个版本、同一个任务各评一次。复用的结果标出它当时是作为什么评的（`judged_as`）；被中断的登记挡住其他运行时，错误信息写明该补做哪个命令。
  - 0.3.2 之前开始的运行继续时不做每次采纳的复核（和不自动继续一样，保持原来的行为）；`check_adoptions` 可以在命令行（`--no-check-adoptions`）和服务接口里设置。命令行的 Ctrl-C 记为按要求停下。
  - 面板写的自动继续来自服务自己的判断（`resume_plan`：是否开启、还剩几次、在等哪个模型）；复核的“还没复核”和服务用同一条规则。
  - `screen_templates` 只为真正评过的变体计数；在任版本的模板在某个任务上失败时，增益在其他任务上算，而不是全部空着。没有在全部训练任务上比较过的候选不再标 ★。
  - launchd 的任务文件和日志只有自己能读（日志里有网页令牌）；`ECOGYM_CREDENTIALS_FILE` 带进任务；只在当前 shell 环境变量里的密钥会提示。
  - 统一：模型名的规范写法（`providers.canonical`）和一次运行用到的模型（`loop.run_models`）各只在一处计算。

- **被故障拖住的评审会话不再浪费一代**（`evolution/loop.py`）。评审会话有超过一半的时间在等失败的模型调用、又没有留下能比较的候选时，记为服务故障，这一代不算数：先在原地重新评审一次（服务故障时等它恢复），还不行运行停下（可以继续）；以前只有一次回复都没得到时才这样，而且直接停下。起因：长周期运行 `evo:0f0d4068b8b1` 的第 5 代，评审会话 900 秒里有 871 秒在等，只交了两个和以往相同的候选，这一代以“没有候选”结束。重放账本里 35 次评审会话，只多停下 2 次，两次都没有留下候选。评审会话页和每一代的过程写明原因（`evolution/process.py`、面板）。
- **长周期实测**（`docs/evolution.md` 第 20 节）：`evo:0f0d4068b8b1` 从 `440adc3a7ab0` 出发，跑完 6 代（第 5 代被故障浪费），采纳 2 次（+0.0070、+0.0064），每次采纳的增益在之后的新测量里都保持住了；第 2 至 4 代的候选在门槛以下（+0.004 左右），经存档叠加后在第 6 代被采纳。
- **分析这次运行后的修复**（`docs/evolution.md` 第 21 节）。294 个正常结束的回合里 81% 最后按模板评分（智能体的提交在本地没比模板高出 0.02），用了运行 69% 的 token；智能体自己的程序在隐藏期上平均比模板低 0.0056。所以比较的大多是模板，评审员却只能每代试两个候选，多是微调参数。内循环智能体的定位没有改，留给用户决定；其余问题：
  - **批量试模板**（`evolution/evolver.py` 的 `screen_templates`）：评审员把模板的变体放进 `variants/`，一次调用就在每个训练任务的本地检验期上跑完、按平均增益排序（每次至多 12 个、每个会话至多 48 个，约一两分钟）。只用本地检验期。按 8 个任务的平均，模板的本地增益和隐藏期增益相关 +0.86，单个任务上只有 +0.21，所以结果按平均看。
  - **引导更大的改动**：`overview.md` 末尾加上在任版本的采纳记录（每次的增益和几个任务更好，只读训练任务都在本次之内的运行，不读任何验证结果）；`archive/README.md` 给没过门槛、但每个训练任务都更好的版本标 ★；评审员的 `AGENTS.md` 新增“先批量试模板”和“增益越来越小时”（一个候选保守叠加，一个结构性）。`min_delta` 不变。
  - **每次采纳的复核**（`evolution/verify.py` 的 `check_adoptions`，事件 `adoption_checked`）：每个采纳的一代结束后，被采纳的版本和被它替换的版本的程序在训练任务的封存时期 validation 上重评一次，看隐藏期上选出的增益在更晚的时期还剩多少。每个版本每个任务只评一次，`final_test` 不碰，评审员看不到。面板的「独立验证」卡片、每一代的结果和文字结论写出复核；`ecogym evolve check-adoptions RUN` 或面板按钮补做。
  - **结束运行**（`loop.finish_run`，`POST evolutions/{run}/finish`，`ecogym evolve finish RUN`，面板「结束运行」）：停下的运行以现在的在任版本作为最终版本结束（`ended_early`），然后就能验证；之后不能再继续。
  - **用在 `evo:0f0d4068b8b1` 上**：两次采纳的复核 +0.0069 [−0.009, +0.017] 和 +0.0037 [−0.003, +0.010]（都是 7/8 个隔间更好）；隐藏期上共 +0.0134 的增益，在训练隔间的 validation 上还有 +0.0106（约 80%）。最终版本 `317717f29148` 相对起点：留出 2 个隔间 +0.027 [−0.004, +0.056]（两个都更好，区间含 0）；封存 validation 10 个隔间 +0.0094 [+0.0003, +0.0175]（9 个更好），通过门槛。
  - **故障时等待**（`episodes/providers.py` 的 `answers`、`evolution/loop.py` 的 `ServiceGate`，设置 `outage_minutes`，默认 120）：会话拿不到回复时先发测试请求（回复里要有内容）。服务还能回复就照常重试；不能回复就是故障，这期间不开始新回合，每分钟试一次，恢复后接着运行，被打断的回合重跑、不占重试，被打断的评审会话重新评审一次。等满还没恢复，运行停下。故障的起止记在账本里（`outage_started`、`outage_ended`），面板写明在等哪个模型。
  - **自动继续**（`service.py`，设置 `auto_resume`：面板默认勾选，命令行 `--auto-resume`，以前的运行一律不自动继续）：停下的原因记进账本（`user`、`shutdown`、`service_down`）；服务每 5 分钟查看一次，因为服务关闭、进程不在了（包括机器重启）而停下的运行自己继续，因为故障停下的等模型能回复再继续，每次运行最多 12 次；按要求停下的、宿主出错的不继续。谁继续的记在 `evolve_resumed`。`ecogym serve --no-auto-resume` 关掉。
  - **DSH 网页端自动启动**（`web/__init__.py`，`ecogym dsh autostart on|off|status`，仅 macOS）：launchd 在登录时和崩溃后启动 `dsh --profile web --no-open`，日志在 `~/.ecogym/dsh-web.log`，`status` 给出这次启动的网页地址。不再依赖终端或编辑器的进程；第 20 节的看门狗脚本不再需要。
  - 检查：离线模拟故障的四种情形和自动继续的九种情形，真实的测试请求，launchd 下 `kill -9` 后的重启，面板截图；`make test`（97 个）和 `make lint` 通过。没有新增单元测试。

## ecogym 0.3.1 — 面板里看进化的过程；更多训练任务和符号秩门槛；提供方故障不再污染比较

### 进化停在起点版本：原因与改动

11-01 之后从当时最好的版本出发的 3 次运行比较了 8 个候选，平均增益全部为正（平均 +0.014），一个也没有采纳。逐个重算账本里的 20 次比较并模拟门槛后（`docs/evolution.md` 第 19 节），原因是 4 个训练任务的检验力：两个候选时区间半宽是各任务增益标准差的 2.09 倍，真实增益 +0.015 时只有约 7.5% 的机会通过；各任务增益的差别主要来自隔间本身（候选的模板修好了在任模板在番茄 AICU 上的数值问题，那里高 +0.03 至 +0.09，其他任务在 ±0.02 以内），在同样的任务上多跑回合缩不小它。第一轮改动不动门槛的统计方法；验证运行之后，第二轮在新的任务组上把 t 区间换成了符号秩检验；第三轮修好了提供方故障对回合的影响，并把 `@2` 改为每个隔间 2 个回合。裁判和内循环都不变。

- **符号秩门槛**（`greenhouse.wide.climate@2`，面板默认推荐）：任务组的 `[gates]` 可以写 `test = "signed_rank"`，这时 3 个及以上任务的区间是 Wilcoxon 符号秩检验对应的 Hodges–Lehmann 区间（各任务增益两两平均后的次序统计量，`basis: "tasks_signed_rank"`），下限大于 0 正好等于精确的单侧检验拒绝。`@2` 的任务与 `@1` 相同；8 个任务、两个候选时，要 8 个任务全部更好，或者只有一个变差且它的变化是最小的两个之一。起因：验证运行 `evo:f66f49531b52` 里，原样重测的 `35ad33-g1b` 在全部 8 个任务上都更好（+0.003 至 +0.110），t 区间却是 [−0.015, +0.057]：番茄 AICU 上修好崩溃带来的 +0.110 把各任务增益的标准差从 0.004 拉到 0.036，只看另外 7 个任务反而能通过。用同一份回合记录重算，符号秩区间是 [+0.005, +0.060]。模拟中误采纳和 t 区间相同（约 1%），一个任务修好崩溃时的通过机会从 12% 升到 41%；7 个任务变好、1 个任务变差 0.03 或 0.05 的候选，采纳机会从 23%、8% 降到 12%、1.6%。依据：Demšar 2006（JMLR 7）推荐用符号秩检验比较两种方法在多个数据集上的表现。4 个任务时这个检验永远通不过，所以 `greenhouse.climate@1` 和 `greenhouse.wide.climate@1` 不变；`test = "t"` 不进摘要，以前的任务组摘要和比较都不变。训练任务太少、检验达不到水平的任务组文件加载时报错，候选数太多、达不到水平的运行不开始。评审员的说明、面板（新建页、运行页结论、增益图、验证、介绍页）和 `ecogym suites` 都按任务组的检验方法解释。
- **任务组写明自己的设计**：任务组文件可以写 `repeats`（每个版本每个任务几个回合）和 `recommended`，两者都不进摘要。`greenhouse.wide.climate@1` 改为每个任务 1 个回合（当时推荐它，现在推荐 `@2`）：每代回合数和 4 个任务各 2 个回合相同，区间半宽降到标准差的 1.00 倍，模拟中 +0.015、+0.02、+0.03 的通过机会从 7.5%、12%、25% 升到 18%、31%、63%，误采纳率不变（约 1%）。代价：单任务否决不起作用，留出验证只剩 2 个隔间。
- **默认值**：`ecogym evolve run` 不写 `--repeats`、服务接口不传 `repeats` 时用任务组的值；面板新建进化默认选推荐的任务组，换任务组时回合数跟着改，并写出采纳区间的宽度和推荐任务组能缩到多少。运行页的结论在候选都在误差内时写出更多训练任务能把区间缩到多少。
- **在更多任务上再比较一次**：训练任务是本次一部分的以往运行，现在也进入评审员的 `prior_runs.md` 和存档（以前要求训练任务完全相同；那些运行只看过本次训练任务的隐藏期，不涉及本次的留出任务）。在那里比较过的版本可以原样在本次的全部训练任务上再比较一次；在完全相同的训练任务上比较过的仍不再运行。依据：DGM 的分阶段评测、HGM 把评测和扩展分开、SMAC 的 intensification。
- **修复：空的 200 不算回复**（`episodes/gateway.py`）。提供方从故障恢复时，对带工具的请求先返回空的 200、再返回 400；网关把空的 200 算作回复，智能体一步没做的回合于是记为正常结束、按模板评分，进入了比较（`evo:d62a09136dac` 的第 0 代因此记为完成，在任版本的基线成了模板分）。现在空的 200 算作失败，这样的回合是服务故障（`infra_failed`），会重试，不进入比较；一代都是这样时运行停下，可以继续。
- **修复：断流后智能体干等约 4.5 分钟**（`episodes/gateway.py`）。提供方在流式回复中途断开时，网关没有关掉和智能体的连接，DSH 一直等剩下的回复直到自己超时才重发。3 次运行的 168 个回合里这样的断流有 12 次，每次后面都隔了 200 秒以上；12 个回合等掉了 8 分钟时限的一半以上，`evo:7fa21a9920cd` 里在任版本在番茄 AICU 上那个 −0.958 的回合就是其中之一（等了 381 秒，没来得及提交）。现在回复头已发出后上游断开时，网关立即断开连接；本地复现中 Python 客户端从等满 20 秒的超时变成 0.5 秒看到失败，Node 的 fetch（DSH 用的 undici）0.6 秒。
- **故障拖住的回合不计入比较**（`episodes/gateway.py`、`agent.py`、`runner.py`）。网关记下失败调用让会话有多久没法工作（`stalled_seconds`，按醒着的时间计；会话在调用一直失败时提前结束的，剩下的时间也算）；超过回合时限一半的回合记为服务故障（`infra_failed`），照常评分、留在账本里，但会重跑，不进入比较。回合页写明它有多久没法工作。按这个规则重算 4 次运行的 186 个回合，有 18 个会记为服务故障，大多是断流后的卡顿。
- **运行前的模型测试带一个工具**（`episodes/providers.py`），和智能体的每次调用一样：提供方只对带工具的请求出错时也能在模型检查里看到。
- **`@2` 按每个隔间 2 个回合设计**（`repeats = 2`，不进摘要）。成本翻倍，单任务否决重新起作用；模拟中误采纳不变（约 1%），小增益通过的机会高 3 至 14 个百分点。单个隔间上 0.02 左右的差别仍分不清（DeepGreens 一个回合的标准差约 0.016，故障之外的回合间差异），上一轮“能分清”的说法已在文档里更正。新建页在每个任务 1 个回合时注明单任务否决不起作用。
- **验证**（都从 `bcf9e0d9d9d9` 出发，2 代 × 2 个候选，`pjlab/deepseek-v4.1-flash`，`docs/evolution.md` 第 19 节）：
  - `evo:f66f49531b52`（`@1`，每个隔间 1 个回合，56 个回合、4,860 万 token、79 分钟）没有采纳；评审员用上了重测规则，第 2 代的两个候选都从重测的 `35ad33-g1b` 出发。
  - `@2`、每个隔间 1 个回合：`evo:d62a09136dac` 受提供方故障影响作废，重开为 `evo:7fa21a9920cd`（56 个回合、5,490 万 token、69 分钟），没有采纳。4 个候选只在 4～6 个任务上更好，在 DeepGreens 和 Croperators 上都更差；平均增益 +0.05 至 +0.08 几乎全来自番茄 AICU 上在任版本一个被故障拖住的回合（−0.958），符号秩门槛没有被它带过关。运行页的结论对符号秩的比较改为写出几个任务更好、哪些任务都更差。
  - 修好卡顿、改了故障回合规则、改为每个隔间 2 个回合以后：`evo:c4d2ddd95d76` 的第 0 代按当时的规则收进了两个被故障拖住的回合，作废；`evo:dff1826d9d8e`（112 个正常结束的回合、1.35 亿 token）在第 1 代采纳了候选 a（`440adc3a7ab0`）：+0.014 [+0.004, +0.029]，8 个隔间都更好；留出 2 个隔间 +0.020 [−0.006, +0.050]（两个都更好），封存 validation 10 个隔间 +0.016 [+0.005, +0.027]（8 个更好）。这是 11-01 以后第一次采纳。
  - `make test`（97 个测试）和 `make lint` 通过；用同一份回合记录重算的 t 区间决定和账本逐位相同；符号秩区间的决定与精确 p 值在 10 万组随机数据上全部一致。没有新增单元测试。

### 面板里看进化的过程

运行页能看出每一代进化了什么、为什么、评审和回合怎样交互，不了解项目的人也能从页面顶部看懂结论。只改了面板、服务的只读接口（两个新接口，运行详情多一个字段）和会话记录的生成方式；门槛、裁判、内循环、评审员看到的证据都不变（`transcript.md` 和改动前逐字节相同，`evo:35ad338b60c3` 的 32 份）。验证：`make test`（97 个测试）和 `make lint` 通过；2026-11-02 在 DSH 网页端用无头 Chrome 检查了 4 次运行，深色和浅色主题都看过。没有新增单元测试。

- **文字结论**（运行页顶部）：一句话结论，加上这次在做什么、从哪里开始、结果、这说明什么、怎么读成绩。起因：从一个已经进化过的版本继续的运行（如 `evo:01303fc4864c`）页面上只写“采纳 0 次”“最终版本（起点）”，看起来像系统从来没有进化过；而它的起点是 `evo:9eca5239360b` 采纳的版本，那次训练成绩从 +0.098 提到 +0.172，留出任务上从 +0.109 提到 +0.171，封存时期上从 +0.093 提到 +0.150。现在页面直接写出这些，并说明这次的 4 个候选平均高 0.005～0.017、误差范围约 ±0.02～±0.05，分不清好坏。
- **成绩图**：横线是在任版本的成绩（平着就是没换版本，跳一次就是采纳），每个候选一个点和误差范围；起点来自以前的运行时，左边用虚线画出那次的提升；专家模型作对照。
- **起点的来历**：`GET evolutions/{run}` 多返回 `ancestry`（`evolution/ancestry.py`）：从账本里的采纳事件往回追，起点版本是哪次运行第几代采纳的、那次比较前后的成绩和独立验证。
- **进化谱系图**（改名“版本从哪里来”）：每一列是一代，上面是这一代开始时的在任版本和它这一代回合的均分，下面是候选；候选写成“比在任高 0.016 · 在误差内”或“可信地更好”，不再用 Δ。连线表示候选从哪个版本改出和采纳。点一个版本跳到那一代。窄屏时整图缩小，不再横向滚动。
- **每一代的过程**（取代“各代详情”，内容都保留）：评审看过的材料和它的判断、笔记；每个候选的起点、相对出发的版本或在任版本的改动、提案、宿主检查（各训练任务上候选模板与在任模板的本地分）；各版本在每个训练任务上的回合，在任一行含比较时一并计入的早先回合；逐任务增益和区间，以及按门槛写出的结论；结果。
- **评审会话页**：看过的材料（点一项跳到那一步）、关键动作（宿主工具的调用和结果、改动候选或提案文件的步骤）、产出的候选、总结和每一步。
- **回合的会话记录**：回合页可以展开智能体每一步的思考、工具调用和结果。从回合或评审会话页返回时，运行页回到原来那一代。
- **接口**：`GET evolutions/{run}/evolver/{代}`（`?steps=0` 不带每一步）、`GET episodes/{episode}/transcript`。
- **会话记录的生成**移到 `episodes/transcripts.py`，面板和评审的 `transcript.md` 共用；`evolution/process.py` 从评审会话里整理看过的材料和关键动作，命令行改了哪些文件是从命令里推断的。
- **修复**：面板里的 Markdown（评审总结、提案）一直显示成纯文本，因为 DSH 的 `MarkdownText` 是 `memo` 组件、不是函数，面板的检查把它漏掉了；现在用 DSH 的渲染。

## ecogym 0.3.0 — 评审会话的会话记录、回合对照与存档起点；起始程序规则；按醒着的时间计时

0.2.0 之后网页端实测发现的问题的修复，以及参考 2025–2026 年文献接入的评审模块。验证：`make test`（97 个测试）和 `make lint` 通过；wheel 和 sdist 在干净环境里安装后命令行可用；新的评审模块在 0.3.0rc1 上用一次 2 代运行（56 个回合）和一次不跑回合的评审会话检验过（`docs/evolution.md` 第 18 节）。这次的改动没有新增单元测试。

### 评审会话（参考文献调研后接入）

对 2025–2026 年 Harness 自进化、AI 研究智能体、经验记忆、评测统计和轨迹训练的文献做了调研（[docs/rsi-survey-2026-11.md](docs/rsi-survey-2026-11.md)），只接入与实测问题对应、且有多方或消融证据支持的做法。全部在评审会话一侧，门槛、裁判和内循环不变。

- **会话记录**（`evidence/episodes/<回合>/transcript.md`）：从模型调用记录重建每个回合的主会话、续跑和子智能体线程，过长处保留首尾，路径和令牌按训练数据导出的规则处理（`episodes.export.sanitize`）。依据：Meta-Harness 的消融里，给提议者原始轨迹远好于只给分数或摘要。
- **评审员的续跑**：评审员结束时剩余时间超过一半的，宿主在同一工作区开一段续跑（最多一段），请它先对照 `contrasts.md` 里差距最大的一组的两份会话记录，再决定候选要不要改；段数记在 `evolver_finished.continuations`，面板显示。起因：0.3.0rc1 的实测里两次评审都只用了 15 分钟里的 4.5 分钟，一份会话记录都没打开；加上续跑后，在同一份证据上检验的评审会话读了两份会话记录，找到了只看摘要和程序 diff 看不出的问题（差回合照着“任一滚动窗口转负就收缩”的说明误收缩了有效的格）。
- **同版本回合对照**（`evidence/contrasts.md`）：同一版本在同一任务上隐藏期最好和最差的回合、评分程序的 diff 和会话记录位置。依据：Training-Free GRPO、ReasoningBank。账本里 62 组这样的回合，同组相差最大 0.164。
- **存档起点**（`archive/`、工具 `reset_candidate`）：本次运行比较过的候选、训练任务完全相同的其他运行比较过的候选（先放和本次在任版本比较过的）和起点版本的完整副本，至多 24 个；候选可以从其中任何一个出发，起点记在 `candidate_proposed.base`，面板的候选卡片显示；比较仍相对在任版本。依据：Darwin Gödel Machine、Huxley-Gödel Machine、GEPA、AIRA₂、DarwinX。起因：`evo:35ad338b60c3` 的候选 b 在四个任务上都好于在任版本，没通过门槛后就无法被继续。
- **重复与雷同检查**：`check_candidate` 直接把与在任版本、本次运行或训练任务相同的其他运行里比较过的版本行为相同的候选标为 `duplicate`，不运行（以前要到会话结束后才发现，而且只认本次运行的版本）；两个候选新增或改动的行有一半以上相同时提醒，两个候选从同一个存档版本出发时，提醒里写明共同的起点和它们在起点之上各自的改动有多少相同。起因：9 代里 3 代两个候选的改动 52% 至 96% 相同；0.3.0rc1 的实测里两个候选都从同一个存档版本出发，旧的提醒把它说成“方向几乎一样”。
- **跨运行的评审经验**（`evidence/prior_runs.md`）：训练任务完全相同的以往运行的候选结果和评审笔记；训练任务不同的运行不取。依据：MetaShare、Group-Evolving Agents。
- **评审员说明**：经验逐条修改、不整篇重写；技能不写死任务细节，不把一次失败的修法写成通用规则，少而精。依据：ACE、技能泛化研究、Skill Shadowing。
- 考虑过但没有接入：一代中间按第一个重复提前停掉明显不行的候选（离线重放只能省 64 个候选回合里的 4 个）、随时有效的序贯检验、让评审员修改自己的工作方式、改起点 Harness。见调研文档第 5 节。
- **实测**（`docs/evolution.md` 第 18 节）：`evo:01303fc4864c` 从 0.2.0 后采纳的版本出发，2 代 × 2 个候选，没有采纳。第 1 代的两个候选都从另一次运行里四个任务都更好、但没过门槛的候选出发，在四个任务上都好于在任版本（+0.014、+0.016），区间仍跨 0：在当前最好的版本附近，4 个训练任务确认不了这样大小的增益，要用 8 个训练任务的 `greenhouse.wide.climate@1`。

### 内循环、评分与验证（网页端实测后的修复）

- **时限按醒着的时间计**（`kernel/clock.py`）：回合、评审会话、网关和工具的截止时间用单调时钟（macOS 休眠时停走），合盖休眠不再耗掉时限；进化和会话运行期间用 `caffeinate -i -s` 阻止闲置睡眠和接电源时的合盖睡眠；回合记录 `asleep_seconds`，休眠超过 1 分钟时面板和评审证据会注明。起因：2026-10-30 夜里的运行合盖休眠后，6 个回合 20 分钟的时限里醒着的只有 100 至 224 秒，最后一代的评审没有改出候选。
- **模型调用的重试**：会话里的 DSH 对失败的模型调用最多重试 10 次，间隔从 1 秒加倍到 30 秒（约 3 分钟；DSH 默认 5 次、约 15 秒），pi-ai 提供方和 DeepSeek 路由都设；网关的拒绝（时限或预算用完）DSH 不重试，会话随即结束。起因：pjlab 一分钟左右的 503 让 3 个留出回合在 8 分钟里只跑了 21 至 59 秒。
- **模板检查**：评审员改了模板时，`check_candidate` 和宿主的检查在每个训练任务的本地检验期上并行运行模板（第一个任务上要能正常完成，否则不运行），同时给出在任版本模板在各任务上的分数（一个会话只评一次，并发的检查等它）；模板每一格都等于朴素基线、在某个任务上比在任模板低 0.02 以上、比朴素基线差很多（技能低于 −0.2）或运行出错时给出提醒，不阻止运行。评审员的说明写明残差方向，面板的候选卡片和评审证据显示提醒和模板分数。起因：11-01 运行第 1 代两个候选的残差方向都写反了，模板等于朴素基线，评审员把 0.000 当成“安全的下界”；那天采纳的模板在番茄 AICU 上是 −0.957（其他 9 个隔间 +0.11 至 +0.22），只在黄瓜 AiCU 上运行的检查没有发现。
- **留出曝光含模型和预算**：同一版本换了模型或预算再做留出验证时重新跑回合，不再复用测量条件不同的回合（11-01 的验证里起点版本在 Sonoma 上用的是冒烟验收的 4 分钟 deepseek-v4-flash 回合）。封存验证仍按版本每个分区只评一次。
- **自动快照的程序能读回**：没有被接受的提交、按会话结束时 `work/submission/` 的快照评分的回合，工作区在快照之前就已存档，封存验证读不到它的程序而整体失败（11-01 的 validation 就停在这里），评审证据里也没有它的代码。现在从存下的 `work/submission/` 读回，按宿主的快照规则重算摘要，与评分时的摘要一致才使用。重评程序时不再丢掉大于 400 KB 的文件。
- **评审证据**：回合的程序在隐藏期每一格都恰好等于朴素基线、而本地检验期上不是时，回合摘要写明这一点（11-01 有一个回合本地 +0.105、隐藏期 0.000：程序的启用门槛在全部可见数据上拟合时关掉了每一格）。
- **起始程序规则**（`episodes/tools.py`、`runner.py`）：智能体开始前宿主先在本地检验期上运行起始程序（Harness 的模板，`submissions/start`），`TASK.md` 写明它的本地总分，计时从这之后开始；被接受的提交只有在本地比它高至少 0.02（`REPLACE_MARGIN`）时才替换它，被评分的是最后一次这样的提交，没有就是起始程序（`scored.start`，取代从未提交时的自动快照）。`submit`、`task_info`、续跑提示、评审证据和面板都写明现在评分用哪个程序；这样的回合不进 SFT，也不参与偏好对。起因：逐样本分析里，智能体在像样的模板上把本地分平均提高 0.028，隐藏期只提高 0.0005，36% 的回合比模板差；按原来的行为离线重算，这条规则在从朴素模板起步的回合上没有损失，在建模模板上把变差的比例降到 16%、最差从 −0.132 到 −0.051。生效后的实测（`evo:35ad338b60c3`）：接近智能体本地上限的新模板，8 个回合里 7 个直接按模板评分，同一任务两个回合的成绩相同；离上限还远的旧模板，智能体会把本地增益推过 0.02，规则拦得少。
- **默认每版本每任务 2 个回合**（`EvolveConfig.repeats`、`--repeats`）：只有 1 个回合时，夜间运行的两次通过在去掉任何一个任务后都不再成立。
- **实测记录**：`docs/evolution.md` 第 13 至 16 节，README 的实测一节：11-01 的两代运行在第 2 代采纳 b（+0.075 [+0.046, +0.103]），留出验证最终 − 起点 +0.062 [+0.039, +0.084]，封存 validation +0.057 [+0.028, +0.086]；修复后的两次短运行检查了重试和逐任务的模板检查。

## ecogym 0.2.0 — Harness 自进化外循环、DSH 插件与训练数据导出

**外循环**

- **进化循环**（`evolution/`）：第 0 代跑起点 Harness；之后每代由评审智能体（DSH 会话）读证据并编写候选 Harness，候选与在任版本同时在每个训练任务上运行，按多任务配对比较决定是否采纳。评审员能改指令、技能、`template/` 代码库、经验和 `[agent]` 中的 DSH 设置；宿主独立检查每个候选（不跟随链接复制、写入 name/parent/author、拒绝训练任务专有名称、逐文件 diff、模板代码在本地检验期上试运行；运行没有固定模型时，候选自己设定的模型要能调用）。全部状态可从账本重算，`ecogym evolve run --resume` 从最后一个完成的代继续；中断时取消并行回合；采纳在一代结束时才生效。候选按行为去重（不计 `harness.toml` 的名称、来源和摘要），与在任版本或以往比较过的候选相同就不运行。每一代开始时固定专家意见，回合按任务交替排队；在任版本以前的回合只有在同一份意见下跑的才计入比较。每一代记下运行它的进程，账本显示运行中而进程已不在时面板显示“已中断”，可以直接继续。
- **服务不可用时停下**：一代的全部回合（重试之后）或评审会话都没有正常运行（没有得到模型回复，或宿主出错）时，运行停下并记为失败，可以继续；不再空转完剩下的代。回合和评审会话记下提供方的错误回答，面板里直接显示。
- **评审证据**：各版本在各训练任务上的隐藏期成绩、在任版本的逐格技能、几个回合的预报平均后的成绩、上一代的比较、以往全部候选、回合笔记和专家意见；去掉隐藏期的逐格偏差，隐去隐藏期程序错误信息中的数值；训练任务专有名称的检查也覆盖 id 中字母数字混合的部分。
- **平均各回合的预报**（`evolution/ensemble.py`，`episodes/judge.py` 的 `average`）：面板的成绩表给出同一版本几个回合的隐藏期预报逐时刻平均后的总分和全部回合一起平均的总分，评审员的 `overview.md` 给出前者；只用每个起点都有预报的回合，读不到的预测文件单独跳过。只作参考，门槛仍比较单个回合。

**多任务比较与验证**

- **多任务比较**（`evaluation/suite.py`）：任务增益 = 候选回合均值 − 在任回合均值；3 个及以上任务时任务组区间是任务增益的 t 区间（少量任务上对任务做自助会把区间算窄，模拟中误采纳率达到名义值的 2–3 倍），更少时依次重抽任务、回合和天，同一数据集的任务共用天的抽样；门槛为平均增益、区间下限（单侧 2.5%）、单任务可信损失上限，多个候选时 Bonferroni 只调整任务组区间。在任版本只用它作为在任时跑的回合，避免被筛选过的回合抬高它。单任务否决要求两个版本在该任务上都至少有 2 个回合；只有一个回合时区间不含回合间的随机差异，记为 `unconfirmed_regression`。
- **独立验证**（`ecogym evolve verify`）：起点与最终版本在留出任务上各跑一个回合；它们提交过的预测程序在 validation、final_test 上各评一次。曝光在回合即将开始时登记，跨运行有效；服务故障或中断后再验证只补没有成绩的任务。封存结果逐任务记账（`sealed_task`），中断后在同一运行内补评未出结果的任务，另一运行评过的同一版本直接复用。预测文件带内容摘要，读取时核对。每个版本每个任务只有一个结果，验证不做单任务否决。
- **任务组与任务引用**：`<任务卡>:<时段>` 把一张任务卡用到数据集的其他站点或团队；任务组（`task/suite.py`）声明训练与留出任务和门槛。温室领域有 `greenhouse.climate@1`（训练 4 个隔间、留出 6 个，两种作物都有）和 `greenhouse.wide.climate@1`（训练 8 个、留出 2 个）：4 个训练任务时 t 区间只有 3 个自由度，任务间差异相同时 8 个任务的区间约窄一半，每代回合数加倍。`ecogym suites` 列出两者和各自的门槛。

**内循环**

- **会话**：会话启动逻辑在 `episodes/agent.py`（回合和评审会话共用），每个会话用自己的 DSH 主目录，会话记录存进轨迹后随回合目录删除，不进入用户 DSH 的会话列表。回合被中断时先记账再退出，轨迹总会保存；没有任何模型回复的回合标为 `infra_failed`（服务故障，不计为方法效果）；裁判的预测保存为 `scored.npz`。
- **回合续跑**：智能体在剩余时间超过四分之一时就结束的，宿主在同一工作区开新会话请它继续（最多 3 段），告诉它剩余时间、当前以哪次提交为准和上一段的最终回复；一段续跑既没有本地检验也没有提交就不再续跑。
- **网关**：记录拼装好的回复（内容、推理、工具调用、结束原因）而不是原始流，导出训练数据时不必再解析流（30 分钟回合的未压缩日志从 38.6 MB 降到 14.5 MB）；按成本计 token（命中缓存的输入按 1/10），到预算或截止时间就拒绝调用。
- **Harness 的 DSH 设置**：`[agent]` 增加 `reasoning_effort`（off/low/high/max）和 `parallel_tool_calls`；`subagent_depth = 0` 时关闭子智能体工具。`action` 角色的说明只在任务有该角色时出现；起点 Harness 的 `ecotk.backtest` 按数据步长切窗口，并像裁判一样把缺失预报计为 −1。

**模型与提供方**

- **任意提供方的模型**（`episodes/providers.py`，`ecogym models`）：内循环和评审智能体的模型写成 `<提供方>/<模型>`，可用 DeepSeek 官方接口和 DSH 设置里全部 `openai-completions` 提供方。网关按提供方转发，在本机换上真实密钥和请求头，沙箱里只有一次性令牌；会话只能调用它自己的那个提供方的 chat completions 和 DeepSeek 的网页搜索，其他路径一律拒绝。开始运行前检查提供方、模型和密钥，并对每个模型发一个很小的请求（`/api/models/check`，面板选中模型时即测试）：设置里列出但密钥无权调用的模型不能开始运行。

**DSH 插件与面板**

- **DSH 插件取代独立网页**（`web/plugin/`，`ecogym dsh install | status | uninstall`）：ecogym 成为 DSH profile 的一层，启动 `dsh web` 即以子进程启动 ecogym 服务（OS 分配端口、令牌只在 DSH 进程内、DSH 退出或管道断开时服务先停下智能体再退出、崩溃自动重启），浏览器经同源 `/api/ecogym/*` 访问并先过 DSH 自己的 Host／Origin 与登录检查。安装时移除早期 EcologyRSI 插件在 `cordis.patch.yml` 中的托管区块（先备份），只删除首尾标记都在的区块；卸载时只删除为该 profile 写的设置。
- **「生态进化」面板**：在 DSH 主栏中渲染，用 DSH 的组件与设计令牌（深浅色主题）。进化（运行列表；运行页有进度用量、正在运行的回合、成绩表、增益图、独立验证汇总、各代详情与 diff、在任 Harness、专家建议、配置；本代结束后停止、立即中止、继续运行、验证）、新建进化（模型按提供方分组，选中即测试）、回合、专家、训练数据（后台导出并预览第一条样本）、任务，以及「介绍」页：整体流程、一个训练任务的实际时间分段和谁能看到哪一段、三层评测与采纳门槛、一个回合里有什么、各页面的用途、前后端的分层和服务的全部接口、术语。

**服务与架构**

- **接口表**：服务的接口是一张表（`service.py` 的 `ROUTES`：方法、路径、处理方法、分组和说明），请求先过鉴权和请求体检查再查表；`GET /api/routes` 返回这张表，`GET /api/tasks/<任务>/stages` 返回一个任务各时间分段的日期。处理中出现意外错误时返回 500 和错误信息，不再断开连接。面板调用的全部接口集中在 `client.js` 的 `Api` 表。
- **运行控制**：`/api/evolutions/<id>/abort`（立即中止，回合标为中断）、`/resume`（继续；仍像在其他进程里运行时需 `force`）、`/api/exports`（后台导出与清单、预览）；`close()` 停下服务运行的一切（裁判和候选检查也可取消），进化运行以“已停止”结束、可继续，30 秒内仍未结束的运行由 `close()` 记为已停止后退出；SIGINT、SIGHUP 与 SIGTERM 同样处理；继续、验证和导出在同一把锁下检查与登记，验证一次只运行一个；结束的运行不再留在内存；`/api/episodes?evolution=…&status=…` 只折叠一个运行的回合；不在本服务运行、且早于服务启动的“运行中”回合标为 `orphaned`；`ecogym serve --port 0 --exit-with-stdin` 打印实际端口，令牌可从 `$ECOGYM_SERVICE_TOKEN` 读取。插件代理在 DSH 登录检查不可用时关闭接口，POST 请求体整体转发（超过 2 MB 返回 413），浏览器断开时一并断开；重启后端时等旧服务退出。

**训练数据与专家**

- **训练数据导出**（`ecogym export`）：多轮 SFT 线程（含推理和工具调用）、有统计依据的偏好对、经验库、回合索引和清单；SFT 只收被接受的提交且成绩高于朴素基线的回合；偏好对默认只配对提示相同的回合（`--cross-prompt` 附 `rejected_prompt`）；重发的请求不会重复成样本；路径归一为 `/workspace`（含 `$ECOGYM_SCRATCH`），会话令牌与形如密钥的字符串脱敏。
- **专家参与**（`ecogym expert`、面板“专家”页）：回答智能体的问题、主动给提示；以后匹配任务的回合在 `data/expert.md` 里读到，评审员的证据里也有。留出验证回合上的问题，其回答只用于那个留出任务；评审员只看到训练任务的意见。

**实测与文档**

- 2026-10-29 从面板用 `pjlab/deepseek-v4.1-flash` 跑完 `greenhouse.climate@1` 上的 1 代 × 2 个候选（32 个回合）：起点 +0.089，两个候选 +0.116、+0.118，区间跨 0，没有采纳；起点每任务 4 个回合的预报平均起来 +0.132（宿主内置 expert +0.144）。同一批程序表明，在可见数据末尾多开检验窗口不比现在的本地检验更准，所以没有加入。记录在 `docs/evolution.md` 第 11、12 节。
- 文档：README 重写；新增 [docs/evolution.md](docs/evolution.md)（设计、成本、限制、实测）和 [docs/architecture.md](docs/architecture.md)（前后端分层、请求路径、状态、页面与接口）；新增领域指南补充任务组。

## 0.1.x — 网页工作台重做

- 运行列表：中文状态（运行中、已完成、失败、已停止、已中断）、本地时间、用时、得分变化和封存进度，可筛选。当前页面记在地址栏（`#run=…`、`#new`），刷新、前进和后退都保留。
- 运行页：代际进展图（每代决赛候选在留出日上的提升与 95% 区间，对照晋级门槛）；逐格技能热图，可切换 model_selection、calibration_uq 和已评测的封存分区；各代可折叠，候选修改显示“在任 → 候选”，晋级判定和逐格非劣检验的原因用中文说明。
- 封存评测按方法判定：另一条运行若以同一方法结束，页面直接显示已有结果，不再出现会被服务拒绝的评测按钮。
- 新建运行改为独立页面：补充代理、评审、工具调用次数、DSH 路径、信赖域和其他 JSON 选项，提交前校验；常用 LLM 设置保存在浏览器本地。
- 运行中只在账本有新事件时重绘，保留展开状态和滚动位置；快速切换运行时，旧请求不会覆盖新页面。令牌从 `#token=…` 读取后只保存在当前标签页。
- 服务接口：`/api/catalog` 增加目标的标签与单位、时距、数据步长、门槛、账本路径和版本；`/api/runs/<id>` 对已完成的运行给出 `sealing`；`/api/runs` 改为精简摘要。运行在写入第一条事件前失败时显示为失败，不再一直显示“启动中”。

## ecogym 0.1.0 — 重构为领域无关的生态预测训练场

- 以新包 `ecogym` 取代 `ecologyrsi_dsh`、DSH 插件和旧网页（约 13 万行，保留在标签 `v0.10.33`）。分层为 kernel → data → task → protocol → solvers → evaluation → arena → agents → cli/service；上层只依赖下层，框架代码不出现任何领域名称，均由测试检查。
- 数据集规格和任务卡改为 TOML，放在领域包中；通用 `csv_tables` 加载器读取 AGC 2018 黄瓜和 2019 番茄，全部列与旧加载器逐位一致。
- 金标准对照（由 0.10.33 生成）：分区边界、逐格基线、计分起点（449／154／683）完全一致；专家模型 +0.1292／+0.1769、recipe 种子 +0.0878／+0.1179，逐格 RMSE 相差小于 1e-12。
- 竞技循环：提案 → 初筛 → 不重叠留出日上的配对比较 → 晋级，门槛沿用 0.10.33（逐格非劣改为对照在任方法）。宿主直接计算全部预测，取消逐样本 LLM 链；一次 3 代扫描约 0.2 秒，任何运行都可按记录的修改逐事件重放。
- 封存评测：先登记曝光再打开分区，每个方法在 validation 与 final_test 上各一次，final_test 须在 validation 之后。
- LLM 研究智能体：OpenAI 兼容 HTTP 与 DSH 无头两种传输（DSH 自身工具全部禁用），研究员／提案者／评审三个角色，研究工具只读 `calibration_fit` 和当代初筛日。
- 网页工作台（`ecogym serve`）与静态 HTML 报告；新增领域指南 `docs/new-domain.md`。

EcologyRSI-DSH 0.10.33 及更早版本的变更记录见标签 `v0.10.33` 中的 `CHANGELOG.md`。
