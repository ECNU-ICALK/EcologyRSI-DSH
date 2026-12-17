# EcologyRSI-DSH V16 四路实跑进化逐条法医审计与系统优化报告（2026-12-17）

## 1. 审计范围与四路实跑总览

本次对当前正在进化的 **4 路跨领域控制世界模型实跑**（套件均为 `ecology.control.cross_domain@1`：4 温室 v2 + 4 微宇宙 v2 训练任务，4 留出任务，10 代，2 接力阶段 × Top-2 束搜索，2 重复）进行逐代、逐阶段、逐回合、逐制品与逐调研轨迹的只读法医审计，覆盖两套旧版 V16（`500c97c` 前启动）与两套新版 V16-Final（`500c97c` / `94c3263` 启动）：

| 编号 | 进化 ID | 代码基线 | 模式与并发 | 已完成进度 | 回合统计（总 / 完成 / 超时 / `infra_failed` / 运行中） | 采纳次数 | 独立模型制品 | 动态获取资源 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Run 1** | `evo:922eb1cb9739` | 旧版 V16（pre-`500c97c`） | Mode A 纯 Harness · CPU C32 | G0–G6 完成，G7 进行中 | `316`（`312` / `4` / `0` / `0`） | **1**（G4a `69e1c645d7`，`0.3028`，`+0.0369`） | 0 | 0 |
| **Run 2** | `evo:f271b01f7232` | 旧版 V16（pre-`500c97c`） | Mode B 自主 GPU · L4 C16 | G0–G4 完成，G5 S2 进行中 | `256`（`240` / `4` / `0` / `12`） | **0**（G4a 最高 `0.3088`，`+0.0334`，7/8 胜） | 2（均未入模） | 0 |
| **Run 3** | `evo:5c57fd1ed636` | 新版 V16-Final（`500c97c`） | Mode A 纯 Harness · CPU C32 | G0–G1 完成，G2 S1 完成 | `24`（`18` / `2` / `4` / `0`） | **0**（G1 6/6 候选被拒） | 0 | 0 |
| **Run 4** | `evo:cb0ea813e194` | 新版 V16-Final（`500c97c`） | Mode B 自主 GPU · L4 C16 | G0–G1 完成，G2 已启动 | `72`（`53` / `2` / `16` / `1`） | **0**（G1a 探针 `98.8%`、6/8 胜，因单复本崩跌未采纳） | 1（未入模） | 0 |

---

## 2. 四路数据逐条分析

### 2.1 Run 1：`evo:922eb1cb9739`（旧版 V16 Mode A CPU C32）

- **逐代与终审轨迹**：
  - **G0 (`baseline`)**：16 回合，在任基线均分 `0.2799`，`episodes_finished` 中带 `probes` 字段的回合数为 **`0/16`**。
  - **G1 (`relay_no_viable_candidate`)**：S1 `r1c` 4/4（`+0.0508`），但 S2 全员负增益（`r2_lead -0.0619`）。
  - **G2 (`kept`)**：S1 `r1a` 4/4（`+0.0324`）、`r1c` 3/4（`+0.0292`）；终审候选 `a` `+0.0089`，CI `[-0.0160, +0.0368]` 未采纳。
  - **G3 (`relay_no_viable_candidate`)**：S1 `r1c` 4/4（`+0.0275`），S2 全负。
  - **G4 (`adopted`)**：S1 `r1c` 3/4（`+0.0068`），S2 `r2a`/`r2b`/`r2_lead` 全员 3/4 胜出；终审 `a`（`69e1c645d7`）以 `+0.0369`、CI `[+0.0011, +0.0851]`、探针 `86.99%` **采纳替换**（在任升至 `0.3028`）。
  - **G5 (`kept`)**：终审 `a`（`g5r2b`）`+0.0087`（7/8 胜），但在旧版 `k=2` Bonferroni（`conf=0.975`）下 CI `[-0.0043, +0.0226]` 被拦；用 `500c97c` 单侧 `k=1` 复算 CI 为 `[+0.0010, +0.0175]` 可通过（但探针由 `83.6%` 降至 `72.6%` 需警惕）。
  - **G6 (`kept`)**：终审 `b`（`g6r1c`）达 `0.3156`（`+0.0128`，6/8 胜，固定模板 `0.3067`），同样仅被旧版 `k=2` `conf=0.975`（CI `[-0.0030, +0.0301]`）拦下（单侧 `k=1` 复算 CI `[+0.0030, +0.0225]` 可采纳）。
- **暴露的核心缺陷**：
  1. **强起点工具死循环零进展未重试**：`ep:4c43bd172dee`（G6 `r1b`, `gh19:Digilog`）仅跑 **66.9s** 即触发 `tool_loop_aborted=True`（模型反复执行无意义 `echo`），`local_evaluations=0, submissions=0`，因回退强起始模板得正分 `0.145` 被 `loop.py` 的 `score_nonpositive` 条件跳过重试，直接拖累 `g6r1b` `-0.0257`；同类还有 `ep:08203c397e09`（G5 `r2_lead`, `gh18`，413s `echo` 死循环）。
  2. **无提交空转率高**：`48/312`（15.4%）完成回合 0 提交（平均耗时 `37.4m`）；同时 `template/predictor.py` 膨胀至 685 行（单任务 57–73s）。
  3. **全部轮次 `episodes_finished` 未持久化 `probes`**（`0/16`–`0/48`）：后置探针在记录 `episodes_finished` 之后才执行并仅改内存对象，导致账本丢失每轮探针记录。

### 2.2 Run 2：`evo:f271b01f7232`（旧版 V16 Mode B GPU L4 C16）

- **逐代与终审轨迹**：
  - **G0 (`baseline`)**：16 回合，均分 `0.2864`，带 `probes` 回合 `0/16`。
  - **G1 (`kept`)**：唯一产生 2 个独立制品的世代（`65d7eb63e2ac` `dlinear_revin` OOF `-0.0854` / 探针 `33.3%`；`2d6541172316` `custom:train_neural_multihorizon.py` OOF `-0.2543` / 探针 `21.9%`），均未接入候选模板；终审 `a` `+0.0135`、CI `[-0.0239, +0.0460]` 未采纳。
  - **G2 (`relay_no_viable_candidate`)**：S1 2 个 3/4 胜出，S2 回调。
  - **G3 (`kept`)**：S1/S2 表面均增 `+0.060`–`+0.095`，但 48 回合终审后 `a`/`b` 均因 `probe_gate_failed`（`67.3%`/`65.9% < 70%`）被否决。
  - **G4 (`kept`)**：`a`（`g4r1c`）达 `0.3088`（`+0.0334`，7/8 胜，固定模板 `0.3078`），被 `gh18:DeepGreens` 单任务 `-0.062` 拖宽区间（CI `[-0.0123, +0.0820]`）。
  - **G5 (`running`)**：S1 三候选均 3/4 胜出（`+0.0367`–`+0.0411`），S2 进行中。
- **暴露的核心缺陷**：
  1. **强起点工具死循环未重试**：`ep:1f9d2410a202`（G3 `a`, `gh18`）在 1255s 触发 `tool_loop_aborted=True`、`evals=0, subs=0`，因起始模板正分 `0.1094` 未获重试。
  2. **内循环探针告警信息令人困惑**：大量回合频繁出现 `失败项：dilution_event -> log_synwsp（期望 -1，实测 -1）`——未输出 `compliance_rate`、`median_delta` 与具体失败步 `failed_horizons`，模型无法定位为何符号一致仍判失败。
  3. **Mode B 能力利用率偏低**：`77/240`（32.1%）完成回合 0 提交（均耗 `37.2m`）；G2–G5 未调用 `train_standalone_model`，全运行 `0` 次动态获取（`install_model_package` / `download_model_weights`）。

### 2.3 Run 3：`evo:5c57fd1ed636`（新版 V16-Final `500c97c` Mode A CPU C32）

- **逐代与终审轨迹**：
  - **G0 (`baseline`)**：16 回合（14 完成、2 超时），均分 `0.2809`，`episodes_finished` 带 `probes` 回合仍为 **`0/16`**。
  - **G1 (`no_candidates`)**：S1（0/3 晋级，3 拒）与 S2（0/3 晋级，3 拒）**6/6 候选全部被 `check_candidate` 拒绝**，整代空跑约 90 分钟。
  - **G2 (`running`, S1 完成)**：S1 仅 1/3 晋级（`r1a`, 2/4, `+0.0080`；`r1b` 因探针 `56.2%` 与耗时 `98.3s` 被拒）；S1 全部 4 个候选回合在 `10:19–11:21 UTC` 上游超时风暴中首次触发 `infra_failed`，经 `service_reruns=1` 重试后全部完成。
- **暴露的新版 `500c97c` 关键缺陷**：
  1. **`screen_templates(scope="fast")` 对反事实探针完全致盲**：原代码 `screen_run_probes = (scope_norm == "full" and ...)` 导致外循环评审前 35 分钟在 `scope="fast"` 下反复微调却看不到任何探针失败，直到 `minutes_left=7.3` 调 `check_candidate` 时才突然撞上 `34.1% < 65%` / `47.6% < 65%` 硬拦截，直接导致 G1 6/6 全军覆没。
  2. **Gen 0 探针未写入 `episodes_finished`**：`loop.py` 在 `generation == 0` 处早返回，跳过 `_prefetch_round_v2_metadata`，导致 G1/G2 的 `_observed_incumbent_episode_probe_rate` 始终为 `None`。
  3. **Relay Stage 1 预算紧张**：`evolver_minutes=85m` 均分给 S1/S2 各 `42.5m`，但 S1 需同时承担 Web Discovery 与从零构建 3 套候选模板，G1 S1 在 44.5m 超时收尾导致无合格候选。

### 2.4 Run 4：`evo:cb0ea813e194`（新版 V16-Final `500c97c` Mode B GPU L4 C16）

- **逐代与终审轨迹**：
  - **G0 (`baseline`)**：16 回合，均分 `0.2629`，`episodes_finished` 带 `probes` 回合 **`0/16`**。
  - **G1 (`kept`)**：S1 3/3 通过（`r1a` 3/4 `+0.0281`、`r1b` 3/4 `+0.0236`），S2 `r2_lead`（即 `g1r1a`）4/4 胜出（`+0.0367`），产出自训 Track-2 制品 `785dc3d6ea3e`（`custom:train_resmlp.py`, CUDA L4 45s, OOF `-0.0746`, 探针 `46.9%`, 未入模）；终审候选 `a`（`g1r1a`）**探针高达 `98.83%`**（在任 `81.36%`）且赢下 **6/8 任务**（`+0.0127` 至 `+0.0745`），但因 `mcB2`（`-0.0485`）与 `mcB2:B2_OOD_A`（`-0.1210`）拖累，均增 `+0.0103`、CI `[-0.0423, +0.0520]` 惜败未采纳；全轮因 `10:18–11:40 UTC` 上游中断共发生 `16/72`（22.2%）次 `infra_failed`（均经重试补齐）。
  - **G2 (`running`)**：已启动。
- **暴露的新版 `500c97c` 重大缺陷（含 1 个直接导致 G1 错失采纳的实证 Bug）**：
  1. **`apply_probe_non_regression_guard` 对 `skipped_low_budget` 静默 fail-open 漏洞（实锤导致 G1 错失采纳）**：在 `ep:64cd3223154c`（G1 终审 `mcB2:B2_OOD_A` rep 0）中，`eval 1`（`score=0.1903`）因探针从起始模板 `100.0%` 暴跌至 `28.6%`（4/14）被正确拦截；但超时前 28 秒（剩余预算 `< 15s`）的 `eval 2`（同分 `0.1903`）触发 `status="skipped_low_budget"`（`pass_rate=None`），`apply_probe_non_regression_guard` 误将其放行（`passed=True`）并写入 `_best_passing_eval` 触发 `auto_ratchet`，覆盖了 `100%` 探针起始模板，在隐藏期崩跌至 `0.2752`（同任务 rep 1 为 `0.3943`、在任 `0.456`），直接拉垮整个 G1 采纳！
  2. **超强模板单任务本地塌陷无预警**：`g1r1a` 为过探针在模板中硬编码固定增益地板，导致 `gh19` 本地得分塌陷至 `-0.4898`，但 `screen_templates` 未给出单任务塌陷预警。
  3. **Track-2 自定义制品评测模板缺失 `time` 步坐标与短上下文截断**：`_render_custom_artifact_probe_template` 默认仅切 `history.iloc[-48:]` 且未传 `time` 与 `history_len`，导致 `resmlp_future_head` 推理端日周期相位永久钉死在 `47 % 24 = 23`，OOF 跌至 `-0.0746`。
  4. **搜索网关缺少 HuggingFace Hub 与 PyPI 后端导致 Mode B 零动态获取**：Mode B 调研主动检索开源时间序列基础模型与 Python 包，但 `HybridSearchEngine` 仅有学术/GitHub/DDG/Wiki 后端，无法直接返回精确的 `hf_repo_id`（`owner/repo`）与 PyPI 包元数据，导致全系列 Mode B 动态获取均为 0。
  5. **强起点 `evaluate_local` Ladder 告警与实际免费次数不同步**：`tools.py` 对 `start_score >= 0.15` 已放宽至 5 次免费（`LADDER_STRONG_FREE_EVALS=5`），但告警文本仍硬编码 `LADDER_FREE_EVALS=3`，在第 3–4 次评估时误报惩罚即将触发。
  6. **超时工作区自动棘轮未执行探针非退步校验**：`evaluate_ratchet_snapshot` 未在 `require_probes=True` 下运行本地探针门控，存在超时覆盖高探针起始模板风险。
  7. **（经实证否决的伪问题）`_provider_starved` 丢弃已提交回合的审慎核查**：逐条回查 `run3`/`run4` 4 个带提交的 `infra_failed` 回合（`ep:a72ce80d85a8`、`ep:107466bcfec0`、`ep:325b9caac5ea`、`ep:228127b9dd3f`）发现，它们均因上游停摆 2300–2417s（实际有效工作仅 18–24m）被判失效，经 `loop.py` 重试后全部在完整 45m 预算下干净完成且 `ep:a72ce80d85a8` 的重试回合 `ep:85d37526dc20` 得分从本地 `0.2865` 跃升至 **`0.3933`**。因此保留 `_provider_starved` 维持配对预算公平性完全正确；真正需要加固的是在 `_follow_up` 中禁止已锁通过提交的会话继续闯入正在报错/高停摆的上游。

---

## 3. 已实施的 9 项系统级修复方案

| 优先级 | 缺陷与根因 | 核心修改文件与实现 |
| :---: | :--- | :--- |
| **P0-1** | `skipped_low_budget` 绕过本地探针门控（`run4 ep:64cd3223154c` 实锤）及超时棘轮缺少探针门控 | `src/ecogym/episodes/tools.py`：`apply_probe_non_regression_guard` 在 `require_probes=True` 且起始模板探针 `> 0` 时对 `skipped_low_budget` **fail-closed**（`reason="probe_unverified_low_budget"`）；`_run_local_probes`/`_start_local_probes`/`_apply_local_probe_guard` 支持 `ignore_deadline`/`check_open`/`cancel` 透传，并在 `evaluate_ratchet_snapshot` 强制执行本地探针非退步校验。 |
| **P0-2** | `screen_templates(scope="fast")` 探针致盲（`run3` G1 6/6 被拒）及单任务严重塌陷无预警 | `src/ecogym/evolution/evolver.py`：`scope="fast"` 同步执行轻量级反事实探针（`FAST_SCREEN_PROBE_SAMPLE_SIZE=16`，`scope="full"`/`check_candidate` 为 `32`），`_judge_template_stage` 按 `sample_size` 升级缓存确保 `16` 样本不污染 `32` 样本；新增 `probe_warning`/`probe_note` 与单任务 `< -0.25` 塌陷 `collapse_warning`/`collapse_note`；抽取共享 `_naive_incumbent_probe_floor` 并将冷启动原始模板探针下限封顶于 `min_probe_pass_rate + 0.05`（防高 `obs_rate` 失控）；同步更新 `brief()` 引导。 |
| **P0-3** | Gen 0 及全代 `episodes_finished` 缺失 `probes` 持久化（4 路运行全部 `0` 条） | `src/ecogym/evolution/loop.py`：在记录 `episodes_finished` **之前**执行 `_prefetch_round_v2_metadata`（包含 `generation == 0` 的在任基线回合），将探针与诊断摘要持久化写入账本并复用 `shared_probe_cache`（消除重复调用），使 Gen 1 `_observed_incumbent_episode_probe_rate` 与在任复用真正生效。 |
| **P1-4** | 强起始模板下 `tool_loop_aborted` 零进展回合未重试（`run1 ep:4c43bd172dee`/`08203c397e09`、`run2 ep:1f9d2410a202`） | `src/ecogym/evolution/loop.py`：新增 `degenerate_tool_loop = tool_loop_aborted and no_local_evals and no_submissions and no_ratchet`，无论起始模板是否得正分均允许触发 1 次 `degenerate_reruns`（自动降档 `reasoning_effort`），同时保留已有评估/提交回合不做无效重试。 |
| **P1-5** | 已锁提交回合在续跑 `_follow_up` 时闯入故障上游风险 | `src/ecogym/episodes/runner.py`：新增 `CONTINUE_PROVIDER_STALL_SHARE = 0.25` 与 `provider_stalled_fn` 注入；当 `final_sub is not None` 且 `gateway.failing` 或 `gateway.stalled_seconds() >= 25% * budget` 时立即停止开启后续段会话，锁定已有通过提交。 |
| **P1-6** | Track-2 自定义制品评测模板缺少 `time` 步坐标与短上下文截断（`run4` `resmlp` 相位钉死） | `src/ecogym/evolution/evolver.py`：Track-2（`include_values_alias=True`）默认 `CUSTOM_TRACK2_DEFAULT_CONTEXT_LENGTH = 96`（保留至少 3 个 24h 日周期，Track-1 ONNX 保持 `48` 不变），按与 `judge.timestamps` 精确互逆的整数公式 `(_asi8 // 1_000_000_000 - _epoch_s) // _step_s` 传入与训练 `d['time']` 完全一致的 1D `int64` 步坐标 `arrays['time']` 及 `arrays['history_len']`；更新工具文档与示例。 |
| **P1-7** | 搜索网关缺乏零密钥 HuggingFace Hub 与 PyPI 后端导致 Mode B 调研难获精确仓库/包名 | `src/ecogym/episodes/search.py`：新增严格中立（零硬编码模型/仓库名、零领域词表）、零 API 密钥的 `_search_huggingface`（公开 `/api/models` 返回 `hf_repo_id`、下载量、许可与 `pipeline_tag`）与 `_search_pypi`（按需查 `/pypi/<pkg>/json`，纯生态文献查询 0 请求，429 自动触发冷却），并接入 `execute_hybrid_search` 与 `priority_order`。 |
| **P2-8** | 内循环本地探针失败告警语义不清（`期望 -1，实测 -1`）且强起点 Ladder 告警阈值未同步 | `src/ecogym/episodes/tools.py`：`summarize_local_probes` 保留 `reason` 与 `failed_horizons`；`evaluate_local` 告警明确展示 `合规率`、`中位Δ` 与 `失败步 h=...`；Ladder 告警改调 `self._ladder_free_evals()`（强起点 `>= 0.15` 显示并按前 5 次免费触发）。 |
| **P2-9** | Relay Stage 1 需同时完成 Discovery 与冷启动构建，均分预算易超时（`run3` G1 S1 44.5m 超时） | `src/ecogym/evolution/relay.py`、`src/ecogym/evolution/loop.py`：新增 `effective_stage_minutes(..., front_load=...)`（2 阶段按 `56%/44%` 倾斜如 `85m -> 47.6m / 37.4m`，3 阶段按 `42%/29%/29%`，严格守住总时长守恒与每阶段 `>= MIN_STAGE_MINUTES=15m`）。 |

---

## 4. 验证与最终交付产物

- **新增专项回归测试**：`tests/ecogym/test_v16_four_runs_audit_fixes.py`（10 项全链路单测与实跑故障回放，覆盖上述全部 9 项修复与边界条件）。
- **静态与构建校验**：`uvx ruff@0.16.7 check src tests`（0 错误）、`node --check src/ecogym/web/plugin/lib/{client,index}.js`（0 错误）、`uv lock --check --offline`（通过）、`tests/ecogym/test_layers.py`（层隔离与无领域污染全部通过）。
- **最终交付版本**：同步更新 `CHANGELOG.md`、`README.md`，重新构建精简源码交付包 `dist/ecogym-src-v16-final.tar.gz`（排除 `docs/images` 与 `benchmarks/external_baselines/results*`），并同步更新双 V16 Colab Notebook（`colab/EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb`、`colab/EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb`）的 `EXPECTED_SRC_SHA` 与基线版本标签。
