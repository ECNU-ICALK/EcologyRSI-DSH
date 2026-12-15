# EcologyRSI-DSH 最近 6 轮进化（V9–V14）逐日复盘、2026-12-15 隔夜实跑瓶颈闭环与全仓冗余代码清理报告

> 审计截止时间：`2026-12-15 14:41 +08:00`（`06:41 UTC`）
> 数据来源：双 Google Drive 持久化账户（`jiezhousmile@gmail.com` 与 `zhinsist@gmail.com`）最新 **8 个 SQLite 账本（V9–V14，覆盖 2026-12-10 至 2026-12-15 06:41 UTC，共 2,436 个已完成智能体回合 + 快通评测）** 以及 V14 全部 `harnesses.tar.gz`、`model_artifacts.tar.gz`、`meta.json`。

---

## 1. 最近 6 轮进化（V9–V14）总览（截至 2026-12-15 14:41 +08:00）

| 版本 / 目录 | 日期区间（UTC） | 运行 ID 与领域 | 配置与模式 | 已完结代数（快通代） | 采纳数 | 关键隐藏期均分曲线（8 训练任务） |
| --- | --- | --- | --- | ---: | ---: | --- |
| **V9** (`v9_auditfixes`, 19.2 MB) | `12-10 ~ 12-11` | `evo:b01313f21b48`（温室）<br>`evo:34c1dafba48d`（微宇宙） | Mode A, `high`, `45m`, `conc=16` | 9 (7)<br>8 (0) | 3<br>3 | 温室：`0.1569 → 0.1893` (G2) → `0.1985` (G3, ft) → **`0.2023`** (G6, ft；G9 候选 `0.2037`)<br>微宇宙：`0.3878 → 0.4285` (G5) → `0.4446` (G6) → **`0.4923`** (G7；G8 候选 **`0.4947`**，历史峰值) |
| **V10** (`v10_latest`, 16.2 MB) | `12-11 ~ 12-12` | `evo:f4a858223bb0`（温室）<br>`evo:c0ec820a2c6f`（微宇宙） | Mode A, `high`, `45m`, `conc=16` | 3 (0)<br>5 (0) | 1<br>2 | 温室：`0.1412 → 0.1828` (G1, 8/8)<br>微宇宙：`0.3799 → 0.4155` (G1) → **`0.4644`** (G4；G5 候选 `0.4665`) |
| **V11** (`v11_latest`, 30.8 MB) | `12-12 ~ 12-14` | `evo:d6a3345ab283`（温室，完结）<br>`evo:2cb9df2f34b5`（微宇宙，完结） | Mode A, `high`, `45m`, `conc=16` | **10** (2)<br>**10** (0) | 3<br>1 | 温室：`0.1469 → 0.1672` (G1) → `0.1882` (G3) → **`0.1949`** (G7；G5 候选 `0.1963`)<br>微宇宙：`0.3317 → 0.4479` (G3；G7 候选 `0.4652`) |
| **V12** (`v12_model_tools`, 8.6 MB) | `12-13 ~ 12-14` | `evo:8ce8a128f481`（温室）<br>`evo:ba3ea6f5ab0c`（微宇宙） | Mode B, `high`, `75m`, `conc=6` | 1 (0)<br>1 (0) | 0<br>1 | 温室：`0.1683 → 0.1844`（G1 `g1r2a` 被错排，已在 V14 P0-1 修复）<br>微宇宙：`0.3784 → 0.4578`（G1 采纳 8/8，候选 `a` 达 `0.4601`） |
| **V13** (`v13_final_l4`, 1.8 MB) | `12-14 AM` | `evo:109a3966c1c9`（温室）<br>`evo:fc7062996cca`（微宇宙） | Mode B, `high`, `75m`, `conc=6` | 0 (0)<br>0 (0) | 0<br>0 | 温室 Gen 0 `0.1599`；微宇宙 Gen 0 `0.3908`（暴露 TSFM 步 1 自杀熔断与无开源 TabPFN） |
| **V14 温室 L4** (`v14_greenhouse_l4_c16`, 7.6 MB) | `12-14 07:39 → 12-15 06:40` | `evo:96b307eb56ea`（温室 Mode B，进 G5） | Mode B, `low`, `45m/90m`, `conc=16` | 4 (0) | 1 | `0.1372` → **`0.2464`**（G1 `6a4f39b385` `chronos3+lgb`, +0.1092, 8/8）；**G3 `727251d175` 达 `0.2519` (+0.0064 模板 8/8 全胜)**、**G4 `8b78fd7707` 达 `0.2529` (+0.0074 模板 8/8 全胜，全史最高候选！)** 均被噪声错拒！ |
| **V14 微宇宙 L4** (`v14_microcosm_l4_c16`, 2.5 MB) | `12-14 07:39 → 12-15 06:28` | `evo:0139a044b0f2`（微宇宙 Mode B，进 G8） | Mode B, `low`, `35m/60m`, `conc=16` | 7 (5) | 2 | `0.3321` → `0.4288` (G1, 8/8) → **`0.4573`** (G2 `3a58b63f50` `tabpfn_v2+ET`, 8/8)；G5 候选 `0.4653` (+0.0081)、G6 候选 **`0.4662`** (+0.0112)；G6 退回全回合引发 **82.5% 超时** |
| **V14 CPU Mode A** (`v14_harness_cpu`, 8.1 MB) | `12-14 13:09 → 12-15 06:40` | `evo:94d45c01d94b`（温室 Mode A，进 G6）<br>`evo:e224560e1a56`（微宇宙 Mode A，进 G4） | Mode A, `low`, `40m/30m`, `conc=8`, `hybrid` | 5 (4)<br>3 (0) | **3**<br>**2** | 温室：`0.1419` → `0.2028` (G1, 8/8) → `0.2068` (G2, ft) → **`0.2094`**（G5 `6c6e775c11`, ft, 8/8，**刷新纯 Harness Mode A 历史最高记录！**）<br>微宇宙：`0.2668` → `0.3945` (G2, 8/8) → **`0.4233`** (G3 `c993e2194c`, 8/8) |

---

## 2. 逐日核心遥测演进（UTC `2026-12-10` → `2026-12-15`）

对全部 8 个账本中 **2,436 个已完成智能体回合**按 UTC 自然日汇总上游延迟、超时率、基础设施故障与采纳吞吐：

| UTC 日期 | 活跃批次 | 回合数 | 超时率 (`TO%`) | 0 分超时 (`TO0`) | 基础设施故障 (`Inf`) | 误熔断 (`Loop`) | 采纳数 | 评审跑次 (失败/超时) | 中位净耗时/call | 中位总耗时/call | 中位调用轮数 | 中位输出 tok/call | 中位排队 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **2026-12-10** | V9 | 241 | `1.2%` | 0 | 1 | 0 | 1 | 10 (0) | `23.1s` | `49.9s` | 56 | 1,051 | 940s |
| **2026-12-11** | V9, V10 | 372 | `1.6%` | 0 | 27 | 0 | 7 | 29 (0) | `30.9s` | `41.2s` | 58 | 1,036 | 28s |
| **2026-12-12** | V10, V11 | 559 | `7.0%` | 0 | 29 | 0 | 3 | 30 (0) | `41.0s` | `44.4s` | 52 | 1,019 | 1s |
| **2026-12-13** | V11, V12 | 599 | `9.7%` | 0 | 5 | 0 | 1 | 32 (4) | `43.4s` | `47.1s` | 55 | 989 | 11s |
| **2026-12-14** | V11–V14 | 451 | **`27.7%`** | **23** | 13 | 1 | 5 | 34 (**16**) | **`57.0s`** | `66.6s` | 36 | 951 | 0s |
| **2026-12-15** (00:00–06:41) | V14 3 机 | 214 | **`30.8%`** | **2** | **0** | 0 | 5 | 18 (**0**) | `56.3s` | `58.4s` | 36 | 918 | 0s |

**按版本×日期细分（2026-12-14 vs 2026-12-15 隔夜趋势）**：
- `V14_CPU_A`：`12-14` 超时 `34.0%`（52/153，14 个 `to0`，全系 `seed` 起点在 30m/40m 预算下未及评估）→ `12-15` 降至 **`20.0%`**（18/90，仅 2 个 `to0`），`net/call` 从 `64.0s` 回落至 `47.7s`，温室靠快通在 4 小时内完成 G2–G5 并两度采纳冲至 **`0.2094`**；
- `V14_GH_L4`：`12-14` `infra_failed=12`、超时 `26.2%` → `12-15` **`infra_failed=0`**、超时降至 **`17.9%`**（15/84），但 G2–G5 连续 4 代卡死在全回合模式；
- `V14_MC_L4`：`12-14` 超时 `55.8%`（29/52）→ `12-15` G6 退回全回合后超时飙升至 **`82.5%`（33/40）**，单回合最终评测耗时最高达 **`3,139.8s`（52.3 分钟）**！

---

## 3. 2026-12-15 隔夜实跑新暴露的 3 项 P0 根因与闭环修复

> 注：运行中的 Colab VM 尚未部署 `2026-12-15 01:43` 提交（`199865f`）中的 TabPFN KV-cache、双向内联 IPC、SSE 保活追踪与 `AUTO_FAST_TRACK_SATURATED_TEMPLATE_MIN=0.15`。本轮审计重点定位了**即使在 `199865f` 之上依然存在**的 3 项新增 P0 系统级缺陷并完成闭环修复：

### 3.1 【P0】`train_standalone_model` 内置表格训练管线数值爆炸、跨井污染与周期锚点缺失（双域首训均为大幅负分！）
- **隔夜实跑证据**：V14 隔夜首次在双域均触发了 `train_standalone_model(trainer="lightgbm")` 并产出真实 `.lgb` 制品，但**两者严格样本外评测均严重负分（远不如 0.0 朴素基线）**：
  - `V14_GH_L4` G2 `cross_task_residual_lgbm`（`d8c7a2e6`, `seq=525`）：`calibration_pre_mean = -0.1142`、`calibration_uq_mean = -0.0956`、`blend_wf_gain = -0.0054`；实查 `model.lgb` 树叶区间正常（`[-1.41, +2.10]`），并未发生数值爆炸，真正根因在于**多目标混池缺身份编码 + 缺少昼夜季节滞后/季节锚点（仅用短滞后对 `last` 回归，在 `h=6/24` 被季节朴素基线碾压）**；
  - `V14_MC_L4` G6 `pooled_delta_lgbm`（`c8ddb551`, `seq=358`）：`pre_mean = -0.2486`、`walk_forward_gain = -0.5243`（树叶值高达 `+5.82 × w_std`！）。
- **四重根因（已在真实 `microcosm.community@1` 与仿真昼夜三目标数据集复现证实）**：
  1. **跨井 NaN 边界拼接污染**：`evolver.py` `_prepare_standalone_train_data` 仅检查 `series[idx]` 与 `series[idx + h]` 有限，未校验区间内是否跨越 `>= 2` 步非有限分隔带，导致微宇宙 `128 / 5,306`（2.4%）个训练样本直接跨越不同培养孔（well）的 3 步 NaN 分隔带（`y_cross` 低至 **`-546.58`**、`std = 48.58`）；而若一刀切禁用单步孤立 NaN 则会误杀连续传感器序列 `h=24` 长时距样本（5% 单步缺失率下 400 步归零崩溃）；
  2. **24 步局部 `w_std` 地板过小且需保持严格仿射不变性**：`_channel_lag_features` 原始 `scale = w_std if w_std > 1e-6 else 1.0` 在平稳段跃变时于微宇宙爆炸至 **`[-546.6, +1338.5]`（`std = 24.74`）**；而引入 `0.05 * abs(w_mean)` 会破坏平移不变性（`y + 1000` 尺度被压缩 45×）；
  3. **多目标混池缺少目标身份编码，且周期任务缺少季节锚点与滞后**：温室（`season_steps=24`：温度/湿度/CO2）与微宇宙（4–5 物种）对同一外生变量响应方向相反，且温室 `h=6/24` 强依赖同相位季节锚点 `y(t+h-S)`；无季节特征时仿真昼夜三目标均分仅 **`-0.1678`**；
  4. **探针模板尾值缺失退化**：`_render_artifact_probe_template` 在 `series[-1]` 为 `NaN` 时直接回落 `last = 0.0`（导致 `1002.0` 序列预测跌至 `0.0`）。
- **已落地修复**（`src/ecogym/evolution/evolver.py`）：
  - 新增 `O(1)` 段边界前缀和 `_segment_gap_prefix`，严格要求端点有限且 `[idx, idx+h]` 内无 `>= 2` 步连续 NaN 分隔带（零跨井样本，同时完整保留连续序列与孔内孤立 1 步缺失样本）；
  - 严格仅基于 `calibration_fit_prefix` 计算逐目标尺度 `target_scales` 与 `global_target_scale`，`_channel_lag_features` 采用严格平移+单位仿射不变地板 `scale = max(w_std, 0.20 * target_scale, 1e-6)`（验证 `y` 与 `y+1000` 特征/目标最大误差 `< 1e-12`），并对特征裁剪至 `[-10, 10]`、训练目标 `y` 与探针预测 `dz` 裁剪至 `[-5, 5]`；
  - 当 `len(shared_targets) > 1` 时追加确定性目标 one-hot 编码；当协议 `season_steps > 1` 时仅基于前缀筛选 `seasonal_horizons`，追加 4 维因果季节滞后/锚点特征并按季节锚点预测残差；`_render_artifact_probe_template` 100% 对齐特征/锚点/截断契约并在尾值缺失时回溯最近有限值；
  - 同步在 `screen_templates` 的主筛与前折筛各波次中向 `_judge_template` / `_judge_template_pre` 透传尾段会话上限 `total_seconds_cap = max(30, left - SCREEN_RESERVE)`，避免慢变体越过 `SCREEN_RESERVE` 拖垮整次评审超时。
- **实测前后对比（`BuiltinRidgeMLPModel`，严格零泄露 `calibration_fit_prefix → 样本外`）**：
  - 真实 `microcosm.community@1`：修复前 `y ∈ [-546.6, +1338.5]`、`calibration_uq = -6.5795` → 修复后 `y ∈ [-5.00, +5.00]`（`std=1.10`，5,302 有效行）、`calibration_uq = +0.1451`（**净扭转 `+6.72` 技能分！**）；
  - 仿真昼夜三目标周期序列（`season_steps=24`, `h=[1, 6, 24]`，经真实 `_render_artifact_probe_template`）：修复前均分 **`-0.1678`** → 修复后 **`+0.0374`**（**净扭转 `+0.2052` 技能分！**）。

### 3.2 【P0】强模板饱和净增上限 `0.001` 过紧 + 复用在任偶然好运噪声，错杀温室 G3（`0.2519`）与 G4（`0.2529`）两次 8/8 全胜突破
- **隔夜实跑证据**：`V14_GH_L4` G1 采纳 `6a4f39b385`（模板固定分 `0.2455`）后，G3 与 G4 均产出大幅突破候选：
  - **G3 `727251d175`**：模板固定分 **`0.2519`（较在任模板 `0.2455` 净增 `+0.0064`，8/8 任务全部胜出！）**，智能体 16/16（100%）保留模板；
  - **G4 `8b78fd7707`**：模板固定分 **`0.2529`（较在任模板 `0.2455` 净增 `+0.0074`，8/8 任务全部胜出，创温室全史候选新高！）**，智能体 16/16（100%）保留模板。
  - **为何双双被拒？** G3 在任版本 `6a4f39b385` 有 11/16（69%）回合保留模板，仅 3 个任务靠内循环偶然微调拉高了 `mean_over = +0.0023`（`0.2455 → 0.2478`），且 G4 `incumbent_reused=True` 将这组偶然偏高的 `0.2478` 冻结为基线；而 `AUTO_FAST_TRACK_SATURATED_GAIN_CAP = 0.001` 拦住了 `+0.0023`（不足实用门槛 `0.005` 一半、相对 `0.2455` 仅 `0.94%`），导致系统一直滞留全回合模式，被 2 个任务的偶然内循环差值（`-0.0006` / `-0.0027`）把 8/8 模板净胜拉到区间跨 0 而连续拒杀 2 代、空耗 15 小时！
- **已落地修复**（`src/ecogym/evolution/loop.py`）：
  - 将 `AUTO_FAST_TRACK_SATURATED_GAIN_CAP` 由 `0.001` 校准为 **`0.0025`**（实用门槛 `0.005` 的一半：精准覆盖 V14 温室 G3/G4 `+0.0023` 饱和区，同时仍严格低于 V9 微宇宙 G6 有效内循环净增 `+0.0037`，不误切活跃内循环）。

### 3.3 【P0】`FAST_TRACK_STALL_RESET` 对慢模板强制退回全回合引发 82.5% 超时雪崩（微宇宙 G6 空耗 4 小时）
- **隔夜实跑证据**：`V14_MC_L4` G2 采纳未批量 `tabpfn_v2` 模板 `3a58b63f50`（单任务快通耗时 `~1,873s` = 31 分钟，占 `35m = 2,100s` 单回合预算的 **89%**）。G3–G5 连续 3 代快通未采纳后触发 `FAST_TRACK_STALL_RESET = 3`，强制将 G6 退回 40 个全智能体回合：
  - 结果 **33/40（82.5%）回合超时**，单回合最终隐藏评测耗时飙升至 **`3,139.8s`（52.3 分钟）**，整整耗时 4 小时（`00:30 → 04:25 UTC`）且 0 采纳（甚至因强行在超时边缘触发 `auto_workspace_ratchet`，在任版本 `ep:9ca9faa782df` 于 `B2_RD_N001` 跌至 `0.3853`）。
- **已落地修复**（`src/ecogym/evolution/loop.py`）：
  - 新增 `FAST_TRACK_STALL_RESET_MAX_RUNTIME_SHARE = 0.50`、`_recent_fast_track_median_seconds(view)` 与 `_fast_track_stall_reset_blocked(view, max_episode_seconds=...)`；
  - `_recent_fast_track_median_seconds` 严格按当前在任 `incumbent` 摘要匹配（绝不将旧版本或快候选耗时错配给当前在任），并同时纳入 `status == "timeout"` 超时快通记录（缺失 `seconds` 时回落 `budget_seconds`），防止 100% 超时慢模板反向绕过保护；
  - 当连续 3 代快通未采纳、但当前在任模板近期快通单任务中位耗时已占单回合预算 `>= 50%` 时，暂缓自杀式全回合探针，保持快通并在评审简报中明确提示优先优化模板推理速度或切换方向（快速模板完全不受影响，仍正常触发停滞重置探针）。

---

## 4. 全仓冗余与无用代码清理清单（本轮新增清理）

在 `e52e00d` / `199865f` 已清理 8 处死函数与 11 处重复块的基础上，经全仓类方法可达性扫描、AST 结构相似度聚类与字段使用审计，进一步删除与重构以下冗余/重复代码：

1. **`src/ecogym/episodes/models/broker.py`（消除 ~200 行重复逻辑）**：
   - 将完全一致的 `_gpu_slot` 与 `_cpu_model_slot` 合并为统一 `_governor_slot`；
   - 抽取 `_resolve_rpc_context`（同步复用于 `do_GET /v1/models`）与 `_dispatch_shared_rpc_method`，统一 `handle_judge_call`（266 行）与 `_dispatch_http_rpc`（187 行）中 8 个完全重复的 RPC 分发分支（`list_available`、`fit_tabular`、`predict_tabular`、`predict_tabular_batch`、`fit_sequence`、`predict_sequence`、`predict_artifact`、`load_artifact_tensors`）；
   - 抽取 `_read_npz_source` / `_validate_npz_arrays` 合并 `.npz` 编解码校验，抽取 `_prepare_tsfm_params` 消除 `forecast_tsfm` 与 `warmup_stage_tsfm` 重复参数归一化。
2. **`src/ecogym/episodes/tools.py`（净减 ~59 行）**：
   - 删除零外部引用的 1 行死包装函数 `horizon_objectives`（含 `__all__` 清理），直接调用 `evaluation.horizon_scores()`；
   - 将 `StartCache.get_or_judge` / `peek_local` / `get_pre` / `set_pre` 中 4 处重复的 9 行 `_resolve_key(...)` 参数透传合并为 `**key_opts`。
3. **`src/ecogym/episodes/models/catalog.py`（净减 ~51 行）**：
   - 删除重复定义的 `_ecogym_home()`，直接复用 `..sandbox.ecogym_home`；
   - 抽取 `_BASE_MODEL_PACKAGES` / `_GBDT_MODEL_PACKAGES` / `_TSFM_MODEL_PACKAGES` / `_TABFM_MODEL_PACKAGES` 组合定义 `MODEL_PROFILES`，消除 5 套 profile 间重复列举的 40 余行依赖清单。
4. **`src/ecogym/episodes/models/artifacts.py`（净减 ~18 行）**：
   - 合并 `ArtifactStore.save` 中 `identity_payload` 与 `manifest` 重复罗列的 15 个键与 4 处条件字段（改为 `manifest = {..., **identity_payload, ...}`，零漂移风险）。
5. **`src/ecogym/episodes/models/worker_main.py`（消除 4 处重复块）**：
   - 抽取 `_prepare_tabular_xy` 合并 `_fit_pytorch_tabm` 与 `_fit_tabular_estimator` 中重复的 16 行 `x`/`y` 校验与有限过滤；
   - 抽取 `_fit_gbdt_columns` 合并 `lightgbm` / `xgboost` / `catboost` 三段 95 行早停与逐列拟合循环；
   - 抽取 `_load_torch_state_dict` 合并 `pytorch_tabm` 与 `torch_seq` 制品权重加载；
   - 将 `_save_standalone_artifact` 中 `lightgbm` / `xgboost` / `catboost` 三段重复单目标保存分支合并为表驱动实现。
6. **`src/ecogym/episodes/search.py`**：
   - 抽取 `_collect_web_results` 与 `_fetch_json`，合并 `_search_tavily` / `_search_brave` / `_search_serper` / `_search_searxng` 等 9 处 JSON 拉取与结果解析；
   - 抽取 `_is_cooled_down` / `_set_cooldown` 合并重复冷却状态读写，并在 `execute_hybrid_search` 中抽取 `_make_outcome` 消除 4 处 12 行重复的 `HybridSearchOutcome(...)` 构造。
7. **`src/ecogym/evolution/loop.py`**：
   - 抽取 `_round_agent_episodes` 消除 `_round_target_agent_episodes` 与 `_recent_template_attribution_saturated` 的重复智能体回合提取，并合并 `inc_eps` / `round_inc_eps` 重复分支。
8. **`src/ecogym/episodes/models/config.py`**：
   - 删除零引用的死字段 `ModelToolsContext.owns_broker: bool = False`。
9. **`src/ecogym/episodes/classical.py`**：
   - 删除与 `evaluation/harness.py` 重复的 `reference_scores` 包装函数与多余 `SealedAccess` 导入，直接重导出 `evaluation.harness.reference_scores`。
10. **`src/ecogym/domains/microcosm/expert.py`（净减 12 行）**：
    - 以 `dataclasses.replace(template, rows=count)` 消除重复构造的 13 行 `baseline_only` `_CellGrowthModel`。

---

## 5. 全量验证记录

- 新增回归测试（`tests/ecogym/test_v14_evolution_fixes.py::TestV14OvernightAuditFixes`，共 8 项回归用例）：覆盖真实微宇宙独立训练零跨井/仿射不变/正向技能（`+0.1451`）、连续 `h=24` 单步 NaN 保留、探针尾值 NaN 回退、昼夜三目标周期序列正向技能（`-0.1678 → +0.0374`）、`screen_templates` 尾段会话 `total_seconds_cap` 限流、V14 温室 G3/G4 饱和阈值与 V9 微宇宙 G6 边界、V14 微宇宙 G6 慢模板停滞重置防护（含 100% 超时快通与换任无旧耗时泄漏）、`worker_main` 三大 GBDT 保存/加载/预测闭环与 2D 拒绝、`search` SearXNG/冷却统一助手，以及 `ModelBroker` 统一 Judge/HTTP RPC 契约一致性（含错误码与取消态）。
- 同步重打包 `dist/ecogym-src-v14-final.tar.gz` 并更新两份 Colab V14 Notebook（`colab/EcologyRSI_Colab_V14_Final_L4.ipynb`、`colab/EcologyRSI_Colab_V14_HarnessOnly_CPU.ipynb`）的 `EXPECTED_SRC_SHA` 与测试统计（**872 tests**）。
