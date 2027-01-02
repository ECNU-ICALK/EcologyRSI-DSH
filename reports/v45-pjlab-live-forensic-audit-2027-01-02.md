# EcologyRSI-DSH Round-4 双账号 7 路 V45 实跑法医审计与 V46 18 项根因闭环报告（2027-01-02）

> **审计口径与数据来源**：全部指标直接提取自只读 SQLite 进化账本（`sqlite3 mode=ro&immutable=1`，零插值；全部 7 份新 V45 账本及历史对照账本均通过 `PRAGMA quick_check = [('ok',)]`），覆盖跨双 Google Drive 账号（`jiezhousmile@gmail.com` 持久化根 `12wDUZq_hbRD1q6ddyPDzK8C2OuVrMAEo` [54 目录：4 路新 `v45_d06a941_*`]；`zhinsist@gmail.com` 持久化根 `1FraeJKAsdKitw3g3ml6rZFnlvXpzDpC2` [49 目录：3 路新 `v45_d06a941_*`]）自 **`2027-01-01 04:22 UTC` 至 `2027-01-02 ~02:39 UTC`** 的**全量 7 路 V45 `d06a941` 实跑**（经 `2027-01-01 16:14Z` 首轮全量拉取、`2027-01-02 00:52–00:54Z` 二次增量拉取、`01:46Z` 与 `02:35–02:39Z` 两轮在跑留出只读追踪），并逐项核查 `meta.json`、`.mount_check`、`harnesses.tar.gz`、`acquired_registry.json`、`model_artifacts.tar.gz`、`verifications.tar.gz`、Live Colab 笔记本与诊断工作区。版本感知归因严格按两阶段对照：`16:14Z` 问题对照 V45 部署基线 **`d06a941` / `7f81fc2`（`src_sha256 = a6a23b5aa9a9`）**，`00:54Z` 新暴露问题严格对照 Wave-1 合并态 **`main @ 3b2e300`** 去重，最终汇总至 V46 七条文件隔离工作流（`WS-1..WS-7`）、跨工作流接缝（`c3030a8`、`18f25c3`）与独立对抗验真闭环（`a302101`，0 P0 / 0 P1 / 0 P2）。  
> **配套文档**：[主 README](../README.md) · [技术附录 D0-V46](../docs/technical-appendix.md#d0-v46-2027-01-02-round-4-双账号-7-路-v45-实跑法医账本gh1-mode-a-跨模型商留出通过neon-首次全站完结与-v46-18-项根因闭环) · [前序 Round-3 跨夜 11 路审计（2027-01-01）](v44-v42-overnight-forensic-audit-2027-01-01.md) · [Round-1/2 7 路审计（2026-12-31）](v42-v40-7runs-forensic-audit-2026-12-31.md) · [外部基线 `v2_disjoint` 总榜](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)

---

## 1. 核心结论速览、部署版本映射与历史目录 0-Delta 核验

### 1.1 五大核心结论（严守科学完整性口径）

1. **1 路无条件独立 `R=4` 留出 PASS ✅（跨模型商复现，晋升 `README.md` 与 `D0-V46`）**：
   - **`v45_d06a941_gh1_mode_a_cpu_c16`（`evo:5b26627b9a97`，`zhinsist`，PJLab `pjlab/deepseek-v4.1-flash`，CPU 8 vCPU `c=16`）**：**10/10 代完结**（`15.19h`，`ad=6`，`85/85` 训回合 & `21/21` 进化器 100% 洁净）并**无条件通过 `R=4` 独立未见留出（`#1389`，`16` 曝光，`1.40h`，总 `16.58h`，`vm_age 16.95h/23.0h`）**。终版 `G9a 209f26ed5918`（含活跃 `289L` 模块 `causal_phase_features`）以纯模板训 **`0.27173` 刷新 Mode A 温室训练集历史峰值**（超 V39 `0.2654` `+0.0063`、超 V42 `0.25752` `+0.0142`），独立留出 **`0.17165 → 0.30080`**（**`Δ = +0.12914`**，95% CI **`[+0.09184, +0.16258]`**，**`9/9` 格全正**，**`100.0%` Pr / `100.0%` AC / `100.0%` 不变性 / `0.0%` 违约**；`Sonoma 0.31556 [+0.18215]`、`Automatoes 0.28604 [+0.07613]`），在跨模型商接口下稳定复现双侧门控超越人工专家（`0.2510`，净胜 `+0.050`）。
2. **1 路 `aquatics.neon.daily@1` 历史首次全站 10/10 完结 + `R=4` 留出完结（诚实归档 `adopted=False`，不计 PASS ❌）**：
   - **`v45_d06a941_lake1_mode_a_cpu_c16_pjlab`（`evo:e3fdd6426d36`，`jiezhousmile`，PJLab CPU `c=16`）**：现场验证 V45 WS-3 `NEON_TOOK` 零泄漏解锁后**首次完成全站 10/10 代进化**（`15.10h`，`ad=4`，`21/21` 进化器零超时），终版 `G8a 4134dae51398`（含 2 个零硬编码纯 AST 模块 `422L`，`predictor.py 707L→431L [-39.0%]`）达纯模板训 **`+0.16012`**（`100%/100%/0%`）；独立 `R=4` 留出（`#1145`，`16` 曝光，`2.76h`）达 **`0.10418 → 0.14220`**（**`Δ = +0.03801`**，95% CI **`[-0.00983, +0.08027]`**，**`100%/100%/0%`**，`3/3` 时距全正，`7/9` 格正），其中 **`NEON_PRLA` 单站 `0.06591 → 0.12235`（`Δ = +0.05643*`，CI `[+0.03162, +0.08228]`）通过 ✅**；但整体因北极超稀疏站点 `NEON_TOOK` 高方差（纯模板 `rep2 0.17427` / `rep3 0.20892` vs `rep1` 局部过拟合 `0.10539` 与 `seed 0.0916..0.2042`）导致 2 站分层自助法下界微跨零，按 INV-8 严门控记 **`adopted=False (interval_crosses_zero)`**，诚实归档。
3. **2 路 Mode B L4 GPU 运行创训练集新高并正收尾 `R=4` 独立留出（截至 `02:35–02:39Z` 均已认领 `16/16` 曝光但 `verifications_in_ledger=0`，仍严格标注为 `留出终验收尾中 / UNVERIFIED`，暂不晋升主图/PASS 榜 ⏳）**：
   - **`v45_d06a941_gh1_mode_b_gpu_c8_pjlab`（`evo:5bb999138c8c`，`jiezhousmile`）**：G0–G9 干净收官（`#789 @ 00:17:21Z`，`19.07h`），终版 `G5b 752291e196b0`（`chronos3_cov w=0.78` + `301L` 活跃模块 `causal_series_ops`）纯模板训达 **`0.414886`**（超 V39 Mode B 训峰值 `+0.0917`）。截至 `02:35:10Z`（`#seq 947`，`16/16` 认领，**`15/16` 有效回合完结**，仅 `final Automatoes r3` 在跑，ETA `~02:40–02:48Z`），暂态均分 `seed 0.1865 → final 0.4581`（`Δ=+0.2716`，`18/18` 格全胜；`Automatoes 3/4 0.3918` **`100%/100%/100%/0%`**；`Sonoma 4/4` 完结 `0.5243 [+0.3566]`）——**但 ALL `4/4` `final Sonoma` 回合均触发严重探针/不变性失败（`Pr=0.600 [3/5], AC=0.750 [3/4], Inv=0.000 [0/1, co2_to_temp_neutral median_delta=+0.1336], viol=4`）**，高概率在 `holdout_verified` 被探针/不变性门控拒绝，**直接现场实证为何 V46 `RC-4` 逐目标 `mask_future_columns` 不可或缺！**
   - **`v45_d06a941_mc2_mode_b_gpu_c8_pjlab`（`evo:1d5ca7a8452f`，`zhinsist`）**：G4–G5 训练 **3 项 Mode B 工件（`1.17 MB`）**，`G5b 8f905ed98b1e`（GAM-ARX + LightGBM `86e00910` + `adapt_artifact_on_history()`）在 `#1145` 采纳达 **`0.295573`**（`Δ=+0.016625*`，`4/4` 正，**`100%/100%/0%`**）。截至 `02:37:16Z`（`#seq 1283`，`16/16` 认领，**`13/16` 完结**，剩余 3 个 `final B1_OOD_B` 已跑 50–55m 且 `r0/r2` 已提交接受替换，ETA `~02:38–02:45Z`），暂态均分 `seed 0.2618 → final 0.2858`（`Δ=+0.0240`，全部 5 个完结 `final` 回合均 **`100%/100%/100%/0%`**）：**`B2_OOD_B 4/4` 完整完结 `0.2342 → 0.2856`（`Δ=+0.0513`，`sd=0.0052`，`11/12` 格胜，`14/14` 探针全过）**；`B1_OOD_B` `1/4` 完结 `0.2860`（vs `seed 0.2894`），待末 3 回合落地。
4. **3 路早期 Ink-Point 运行在 G0 撞上 V45 P0 配额探针振荡风暴（`RC-1`）后切换至 PJLab**：
   - `v45_lake1_a`、`v45_gh1_b`、`v45_mc2_b` 于 `04:42–04:58Z` 在残余微额 Ink-Point 下合计触发 **`22` 次 `outage_started` / `19` 次每 `131–135s` 虚假 `recovered=True` 振荡**与 **`103` 次首轮 `infra_failed`**，实锤 `QUOTA_RECOVERY_MAX_TOKENS=256` 较真实路由 `32,768` 小 `128×` 的预授权失配；待约 `39` 次探针耗尽残余微额后三路同步静默休眠，用户于 `05:11Z` 在原 VM 切跑 PJLab。
5. **V46 七条文件隔离工作流全面闭合全量 18 项实存根因（`RC-1..RC-18`，`WS-1..WS-7` + Wave-2/Wave-3 跨工作流接缝）**：
   - Wave-1（`WS-1..WS-4`，`fe24644..3b2e300`）+ 跨工作流接缝 A–D（`c3030a8`）闭合 `16:14Z` 定位的 `RC-1..RC-12`；
   - Wave-3（`WS-5..WS-7`，`4a6b2f3..1c012db`）+ 跨工作流齐平（`18f25c3`）闭合 `00:54Z` 对照 `3b2e300` 新定位的 `RC-13..RC-18`（含在真实 LightGBM/XGBoost 上直接击穿 `RC-8` 的 P0 `VAR_KEYWORD` 元数据泄漏 `RC-13`）。

### 1.2 精确部署版本 (`src_sha256` / Commit) 映射矩阵

| 代码队列 | Git Commit | 精确 `EXPECTED_SRC_SHA`（短/全长） | 对应实跑队列 | 核心定位与状态 |
| --- | --- | --- | --- | --- |
| **V42** | `25ff9a3` | `29ef681eb20a` | 4 路历史 V42 目录（0-delta） | Round-3 已归档（2 路 MC2 PASS + GH1-A 7 模块）。 |
| **V44** | `8d41d50` / `2e8cfcd` | `cece072cdd1d` | 4 路历史 V44 目录（0-delta） | Round-3 已归档。 |
| **V45（全部 7 路实跑部署态）** | **`d06a941`** / `7f81fc2` | **`a6a23b5aa9a9`**（`a6a23b5aa9a9cebf4cf94679601c0605575effbf2203c703aee52e151f55528e`，`ecogym-src-v16-final.tar.gz = 2,631,441 B`） | **本次全部 7 路 `v45_d06a941_*` 运行**（`rollover_index = 0`，`3,204` 项单测） | 现场验证 `NEON_TOOK`、`vm_born+23h`、`pareto_modularize` 保护、宽 `except` 守卫；暴露 `RC-1..RC-18`。 |
| **V45 文档精简同步** | `88aa456` | `bf1de0878ec5` | *(无独立运行；仅 `README.md` 精简 + Colab SHA 同步，`src/` 与 `d06a941` 零差异)* | 本轮 V46 分支的干净基底提交。 |
| **V46（本次全闭环）** | **`a302101`**（`fe24644..a302101`；发行打标 **`b481d76`**） | **`30850ffb1cfd`**（`30850ffb1cfdfa7c5b65b2b203771c39babbc767deda6569d5d21b69f8d718c6`）· **`3,290` 项单测全绿** | *(待 V46 Colab 发行上线验证)* | 闭合全部 **18 项根因（`RC-1..RC-18`）**（`WS-1..WS-7` + Seam A–D + Wave-3 接缝 + 对抗验真 `a302101` 0 P0/P1/P2）。 |

### 1.3 历史 `v44_*` 与 `v42_*` 目录 0-Delta 核验（自 Round-3 截止点 `2027-01-01T00:55:00Z`）

遍历双账号持久化根目录全部 **103 个目录**（`jiezhousmile` 54 目录 + `zhinsist` 49 目录）并执行文件级 `modifiedTime` 扫描，确认除上述 7 路新 `v45_d06a941_*` 目录外**零新建目录、零滚动子运行（`rollover_index=0`）**，且全部 **8 个历史 `v44_*` / `v42_*` 目录均无任何新进化或留出事件**：

| 账号 · 历史目录 | Drive ID | 最新文件 `modifiedTime` (UTC) | `00:55:00Z` 后新事件 | 核验结论 |
| --- | --- | --- | :---: | --- |
| `jie` · `v44_8d41d50_mc2_mode_a_cpu_c16` | `1ziT9pTtwsqz4ekTqLKvmsmXOwXbbIi3A` | `2026-12-31T18:33:28.830Z` | **0** | 100% 未变更 |
| `jie` · `v44_8d41d50_lake1_mode_a_cpu_c16` | `15QrRC7X6yoUooDzm4AHzPQQmeBqy8oA8` | `2026-12-31T12:23:49.427Z` | **0** | 100% 未变更 |
| `jie` · `v44_8d41d50_mc2_mode_b_gpu_c8` | `1Pd7oY2xcNSx4tf9JRdo5cMiPONYnysNs` | `2026-12-31T18:46:09.692Z` | **0** | 100% 未变更 |
| `jie` · `v42_25ff9a3_mc2_mode_a_cpu_c12` | `1iGI2t3Hw4z4D_jjTrFh-EPy891JnEbtq` | `2026-12-31T11:52:36.438Z` | **0** | 100% 未变更 |
| `jie` · `v42_25ff9a3_mc2_mode_b_gpu_c8` | `1-ECOnonBaq_Z7QY0q1hGMYZW-l3yBOg7` | `2026-12-31T11:57:22.930Z` | **0** | 100% 未变更 |
| `zhi` · `v44_8d41d50_gh1_mode_b_gpu_c8` | `13cNbEZrkTVgxMmC9WEoS4kNl25ROhpOg` | `2026-12-31T18:49:47Z` | **0** | 100% 未变更 |
| `zhi` · `v42_25ff9a3_gh1_mode_b_gpu_c8` | `1Od-uhX4LBpXV-UEV6yXN0ia8g-TZQRzA` | `2026-12-31T11:54:41Z` | **0** | 100% 未变更 |
| `zhi` · `v42_25ff9a3_gh1_mode_a_cpu_c12` | `1x2R77m13uI4ycSNj1NkrMqkYTdJY9FNu` | `2027-01-01T02:15:24Z` *(仅时间戳)* | **0** | 仍为 `2,022` 事件（末事件 `#2022` 为 `2026-12-31T20:49:36Z`）；`02:15:24Z` 仅为 V42 Cell 4 在 `vm_born+23.99h` 回收前的末次静态同步 |

---

## 2. 现场实跑已验证生效的 V45 (`d06a941`) 修复清单（绝不误归因或回归）

| V45/V44/V43 修复项 | 本轮 7 路实跑现场验证证据 | 现场 verdict |
| --- | --- | :---: |
| **V45 WS-3 `NEON_TOOK` 零泄漏稀疏分区**（`partitions.py`） | 两份 V45 笔记本均通过 `ALL_SUITES_READINESS: train_ready=19/19, full_ready=19/19`；`v45_lake1_a_pjlab` 历史首次端到端跑满 `aquatics.neon.daily@1` 10/10 代 + `R=4` 独立留出（含 `NEON_TOOK`）。 | **VERIFIED ✅** |
| **V45 WS-1/3 `LC-3` `vm_born_ts + 23.00h` 死线钳位** | 全部 7 路实跑（含原 VM `+51m` 重启切跑 PJLab 的 3 路）均精确钳位 `deadline_unix = vm_born_ts + 82,800s (23.00h)`；`gh1_b_pjlab`（G9 `#789`）与 `mc2_b_pjlab`（G5 `#1149`）均准确在最后 2.4–3.1h 干净 `wall_clock_deadline` 收官保护留出预留。 | **VERIFIED ✅** |
| **V45 WS-1 `LC-1` Step-1 账单 429 直接入熔断窗** | 3 路 Ink-Point 均在首波 `429 quota_exceeded` 立即记 `quota_exhausted=true` 进入 `outage_started(limit_minutes=180.0)`（不再像 V44 被 16-token `ping` 秒杀）；仅 Step-2 恢复探针因 `256` 预授权过小振荡（见 `RC-1`）。 | **PARTIAL ⚠️ (`RC-1`)** |
| **V45 WS-1 `LC-5` 活跃 `round_finished.wall_seconds`** | 全部 4 路 PJLab 活跃运行每一代 `round_finished` 均精准持久化 `wall_seconds`（如 `lake1` `9175.3s/10267.6s/3305.5s`，`gh1_a` `5919.3s..3549.6s`）。 | **VERIFIED ✅** |
| **V45 WS-2 `#65 B4` `pareto_modularize` 经验手册保护** | `gh1_b_pjlab #630` 中 G3a（`pareto_modularize`）记 `CONFIRMED_WIN`，惜败模块化兄弟 G3b（`adf65421`, `311L` 模块）记 `INCONCLUSIVE_NOISE`，零虚假 `INEFFECTIVE_NOOP`/`REFUTE`。 | **VERIFIED ✅** |
| **V45 WS-2 `#65 B5` 宽 `except` 与符号 AST 守卫** | `lake1_a_pjlab` 与 `gh1_b_pjlab` 全部模块化模板均满足 `broad_except_hm = False`；`lake1 #782` 提案显式按 `check_candidate` 告警移除宽泛 `except`。 | **VERIFIED ✅** |
| **V44 `PF2-1`/`NR-1` & V43 `PF-1`/WS-2** | `acquired_registry.json` 零 0B 桩（`chronos-3-small 296.91MB`、`chronos-2 455.79MB`、`chronos-bolt-*` 全部 `invocable_now=True`）；`chronos3_cov` 推升 `gh1_b_pjlab` 至 `0.415`；WS-2 60 步 Shell 熔断精准拦截 `mc2_b_pjlab #318`（保住 `0.28178`）；`.mount_check` 与 `meta.json` 并发标签 100% 对齐。 | **VERIFIED ✅** |

---

## 3. 双账号全量 7 路 V45 `d06a941` 实跑逐条账本总表（截至 `2027-01-02 ~02:39Z`）

> 所有 7 路均部署精确 V45 `d06a941`（`src_sha256 = a6a23b5aa9a9...`，`rollover_index = 0`，`auto_rollover = True`，`auto_verify_on_finish = True`），7/7 SQLite `PRAGMA quick_check = [('ok',)]`。

| # | 账号 · 目录 / `run_id` | 接口 / 模型 | 套件 · 模式 · 硬件（有效 `c`） | `vm_born` → `start` → 末事件（`deadline_unix`） | SQLite 事件 / 进展（代/采纳/回合/FT/进化器） | 总 / 计费 Tokens | 训练集终版成绩（纯模板 / 回合） | 独立 `R=4` 留出状态（`exposures` / `#seq`） | 严格口径终态 |
| :-: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | `jie` · `v45_d06a941_lake1_mode_a_cpu_c16`<br>`evo:fb87b7711dd6` | Ink-Point<br>`Sage-S2.1-Flash-Data` | `lake@1` · Mode A · 8 vCPU 51G (`c=16`, `8cd17fbec416`) | `04:21:59Z` → `04:42:08Z` → `#136 04:57:52Z` (`01-02 03:21:59Z` `+23.00h`) | `136` evs · `G0` (`ad=0`) · `65` 启 / `53` `infra_failed` · `8` 宕 / `7` 假复 | `0` / `0` | `seed fc74fc10`（0 计分） | `0` exp | **ABORTED / 切 PJLab**（`RC-1` 132s 振荡 ×7） |
| **2** | `jie` · `v45_d06a941_gh1_mode_b_gpu_c8`<br>`evo:7d38870142ae` | Ink-Point<br>`Sage-S2.1-Flash-Data` | `gh@1` · Mode B · L4 22.5G 12 vCPU (`c=8`, `15e64e1215fe`) | `04:22:10Z` → `04:42:54Z` → `#70 04:56:25Z` (`01-02 03:22:10Z` `+23.00h`) | `70` evs · `G0` (`ad=0`) · `29` 启 / `25` `infra_failed` · `7` 宕 / `6` 假复 | `0` / `0` | `seed fc74fc10`（0 计分） | `0` exp | **ABORTED / 切 PJLab**（`RC-1` 132s 振荡 ×6） |
| **3** | `zhi` · `v45_d06a941_mc2_mode_b_gpu_c8`<br>`evo:815ce7311b24` | Ink-Point<br>`Sage-S2.1-Flash-Data` | `mc@2` · Mode B · L4 22.5G 12 vCPU (`c=8`, `8220a8cd2206`) | `04:22:28Z` → `04:44:55Z` → `#70 04:58:17Z` (`01-02 03:22:28Z` `+23.00h`) | `70` evs · `G0` (`ad=0`) · `29` 启 / `25` `infra_failed` · `7` 宕 / `6` 假复 | `0` / `0` | `seed fc74fc10`（0 计分） | `0` exp | **ABORTED / 切 PJLab**（`RC-1` 131s 振荡 ×6） |
| **4** | **`zhi` · `v45_d06a941_gh1_mode_a_cpu_c16`**<br>`evo:5b26627b9a97` | **PJLab**<br>`deepseek-v4.1-flash` (`low`) | `gh@1` · Mode A · 8 vCPU 51G (`c=16`, `195b1e1410ae`) | `04:22:04Z` → `04:43:58Z` → `#1389 21:18:48Z` (`01-02 03:22:04Z` `+23.00h`) | `1,389` evs · **10/10 完 (`15.19h`) + HO (`1.40h`)** · `ad=6` · **`85/85` 训 + `16/17` HO** · `224` FT · **`21/21` evo ok** | **`504.23M`** / **`153.25M`** (`77.5%` cache) | **`0.271725`** 纯模板（`G9a 209f26ed5918`，Mode A 训新高，活跃模块 `289L`，`100%/100%/0%`） | **HOLDOUT PASS ✅ (`16` exp / `#1389`)**：`0.17165 →` **`0.30080`**（`Δ=+0.12914`, CI `[+0.09184,+0.16258]`, **`9/9` 正**, **`100%/100%/100%/0%`**） | **无条件 PASS ✅**（**晋升 `README` & `D0-V46`**；Cell 4 15m 优雅退出） |
| **5** | **`jie` · `v45_d06a941_lake1_mode_a_cpu_c16_pjlab`**<br>`evo:e3fdd6426d36` | **PJLab**<br>`deepseek-v4.1-flash` | `lake@1` · Mode A · 同 VM `8cd17fbec416` 8 vCPU (`c=16`) | `04:21:59Z` → `05:13:07Z` → `#1145 23:04:55Z` (`01-02 03:21:59Z` `+23.00h`) | `1,145` evs · **10/10 完 (`15.10h`) + HO (`2.76h`)** · `ad=4` · `65` 训/VOI + `40` HO (`18` `infra_starved`) · `208` FT · **`21/21` evo ok** | **`395.90M`** / **`129.41M`** (HO 耗 `82.81M`) | **`+0.160124`** 纯模板（`G8a 4134dae51398`，**2 纯 AST 模块 `422L`**，`pred 431L`，`100%/100%/0%`） | **COMPLETE · NOT ADOPTED (`16` exp / `#1145`)**：`0.10418 →` **`0.14220`**（`Δ=+0.03801`, CI `[-0.00983,+0.08027]`, **`100%/100%/0%`**, `NEON_PRLA +0.05643*` PASS） | **诚实归档 `adopted=False`**（`interval_crosses_zero`，不计 PASS ❌） |
| **6** | **`jie` · `v45_d06a941_gh1_mode_b_gpu_c8_pjlab`**<br>`evo:5bb999138c8c` | **PJLab**<br>`deepseek-v4.1-flash` | `gh@1` · Mode B · 同 VM `15e64e1215fe` L4 22.5G (`c=8`) | `04:22:10Z` → `05:13:08Z` → `#947 02:35:10Z+` (`01-02 03:22:10Z` `+23.00h`) | `947` evs · **G0–G9 完 (`19.07h`) + HO 收尾** · `ad=3` · `53` 训 + `15/16` HO 完 · `192` FT · `15/19` evo (`4` TO) | `271.43M` / `86.32M` *(留出前)* | **`0.414886`** 纯模板（`G5b 752291e196b0`，`chronos3_cov w=0.78` + `301L` 模块，`+0.0917` > V39 训，`75.8% Pr/90.6% AC/0% viol`） | **LIVE HOLDOUT (`16/16` 认领、`15/16` 完结、`0` verified @ `02:35Z`)**：暂态 `0.1865 → 0.4581`（`18/18` 格；`Automatoes 3/4 0.3918` `100%/100%/100%/0%`；`Sonoma 4/4 0.5243` 但 **4/4 `Pr=0.600, Inv=0.000 [co2_to_temp_neutral]`**） | **留出终验收尾中 / UNVERIFIED ⏳**（`RC-4` 现场铁证；余 1 槽） |
| **7** | **`zhi` · `v45_d06a941_mc2_mode_b_gpu_c8_pjlab`**<br>`evo:1d5ca7a8452f` | **PJLab**<br>`deepseek-v4.1-flash` (`low`) | `mc@2` · Mode B · 同 VM `8220a8cd2206` L4 22.5G (`c=8`) | `04:22:28Z` → `05:13:00Z` → `#1283 02:37:16Z+` (`01-02 03:22:28Z` `+23.00h`) | `1,283` evs · **G0–G5 完 (`19.75h`) + HO 收尾** · `ad=2` · `100` 训 + `13/16` HO 完 · `36` FT · `6/7` evo (`1` TO) · **3 工件 (`1.17MB`)** | `416.81M` / `121.46M` *(至 `#1126`)* | **`0.295573`** (`G5b 8f905ed98b1e`, `#1145` 采纳 `Δ=+0.016625*`, `4/4` 正, **`100%/100%/0%`**, GAM-ARX + LightGBM `86e00910`) | **LIVE HOLDOUT (`16/16` 认领、`13/16` 完结、`0` verified @ `02:37Z`)**：暂态 `0.2618 → 0.2858`（5/5 完结 final 均 `100%/100%/100%/0%`；**`B2_OOD_B 4/4 0.2342 → 0.2856 [+0.0513]`**, `11/12` 格；余 3 `B1_OOD_B`） | **留出终验收尾中 / UNVERIFIED ⏳**（0 新超时/崩；余 3 槽） |

---

## 4. 全量 7 路运行逐条（Item-by-Item）法医深度拆解

### 4.1 三路早期 Ink-Point 运行（`v45_lake1_a`、`v45_gh1_b`、`v45_mc2_b`）— G0 131–135s 配额探针振荡风暴实锤（`RC-1`）

- **统一时间线与实证**：3 路于 `04:42:08Z`、`04:42:54Z`、`04:44:55Z` 在干净的 V45 `d06a941` 环境下启动（`lake1` 顺利通过 V45 `NEON_TOOK` 预检，3 路均精确钳位 `deadline_unix = vm_born + 23.00h`），首波即撞共享 Ink-Point 余额不足 `429 quota_exceeded`，立即正确进入 `outage_started(quota_exhausted=true, limit_minutes=180.0)`。
- **131–135s 机械振荡铁证**：此后 `ServiceGate` 每隔精确 `131–135s`（`initial_delay 120s + RECOVERY_CONFIRM_DELAY 10s + RTT 1–5s`）即发出 `outage_ended(recovered=true, probes=3)`——`v45_lake1_a` 振荡 **7 次**（`#11/#12..#119/#120`，`65` 启 / `53` `infra_failed`）、`v45_gh1_b` 振荡 **6 次**（`#11/#12..#61/#62`，`29` 启 / `25` `infra_failed`）、`v45_mc2_b` 振荡 **6 次**（`#11/#12..#61/#62`，`29` 启 / `25` `infra_failed`），合计 **`22` 次宕机启动、`19` 次虚假恢复、`103` 次首轮 `infra_failed`**！每次假活 `0.3–1.3s` 后真实回合立刻再撞 `429`，并反复重置 `180m` 熔断计时器。
- **CSI 决定性证据**：在约 `39` 次 `8,000` 字符探针耗尽残余微额后，三路同步于 `04:56–04:58Z` **停止振荡并平稳休眠 14–15 分钟**直至 `05:11Z` 用户切跑 PJLab，100% 坐实根因 **`RC-1`**（`providers.py:271-272` `QUOTA_RECOVERY_MAX_TOKENS = 256` 较真实会话预授权 `DEFAULT_ROUTE_MAX_TOKENS = 32,768` 小 `128×` + `lifecycle.py` 缺乏跨宕机振荡退避与累计时长保持）。

### 4.2 独立留出 PASS ✅：`v45_d06a941_gh1_mode_a_cpu_c16`（`evo:5b26627b9a97`，`zhinsist`）

- **10/10 进化全程（`#1..#1216`，`15.19h`，`ad=6`，`85/85` 训回合 & `21/21` 进化器 100% 洁净）**：
  - `G0` (`0.17455` ep) → `Boot S1` 一步毕业 (`904c69ee` `0.21246` FT) → `G1a` 采纳 (`0.23162`, `+0.05707`, `7/8` 正) → **`G2a` (`d59663e9`) 采纳 (`0.25182` ep / `0.25267` tpl > ep，解锁 `auto_fast_track` 并抽取零硬编码活跃模块 `modules/causal_phase_features` `289L + 60L` 测试，`8/8` 正)** → `G3a` (`4ec6f6fa`) 采纳 (`0.26062`, `+0.00795`) → `G5 #1008` 4 变体命中 `_stage_variant_modules` 破坏性 `rmtree` 删毁 `module.toml` 导致 `ModuleNotFoundError`（**`RC-6`**）→ `G7a` (`e22bffe0`) 借 `sign=0` 二次多项式成员采纳 (`0.265792`, `+0.00517`, `7/8` 正) → `G8b` (`505091f5`) 采纳 (`0.269280`, `+0.00349`, `7/8` 正) → VOI 复探 `#1163`（4/4 回合 `mean_over=-0.000288`，保持快通）→ **`G9a` (`209f26ed5918`) 采纳（纯模板 `0.271725`，`Δ=+0.00245`, CI `[+0.000008, +0.00764]`, `6/8` 正，刷新 Mode A 温室训峰值，`100%/100%/0%`）** → `G10` 干净收官（`#1216`, `19:55:06Z`）。
- **独立 `R=4` 未见留出明细（`#1389 @ 21:18:48Z`，`1.40h`，`16` 曝光，`complete=True, adopted=True, reason="improved"`，`verifications.tar.gz = 3,815B`）**：

| 维度 / 留出任务 | `seed` (`fc74fc10`) | `final` (`209f26ed5918`) | `Δ` | 95% CI | `final` `R=4` 复本明细 | 探针 / AC / 不变性 / 违约 |
| --- | ---: | ---: | ---: | --- | --- | :---: |
| **`Sonoma`** (AGC 2018 黄瓜) | `0.13340` | **`0.31556`** | **`+0.18215`** | `[+0.11196, +0.24280]` | `[0.31892, 0.30660, 0.31558, 0.32112]` | `5/5 (100%)` · `4/4` · `1/1` · `0.0%` |
| **`Automatoes`** (AGC 2019 番茄) | `0.20990` | **`0.28604`** | **`+0.07613`** | `[+0.05616, +0.09471]` | `[0.27627, 0.29001*, 0.29001*, 0.28785]` *(纯模板 `0.29001`)* | `4/4 (100%)` · `3/3` · `1/1` · `0.0%` |
| **总体均值（`9/9` 格全正）** | **`0.17165`** | **`0.30080`** | **`+0.12914`** | **`[+0.09184, +0.16258]`** | 时距 `h1 +0.13226, h6 +0.13810, h24 +0.11707`；`vpd_kpa` 三时距 `+0.192..+0.207` | **`100.0%` (`9/9`) / `100.0%` / `100.0%` / `0.0%`** *(vs `seed` `90%`)* |

- **生命周期与工程遥测**：留出中 1 个 `seed` 回合（`#1257 ep:4798593db9a9`, `exit_code=1, err=""` — **`RC-3`**）被 `#1258 ep:5c907d28650d`（`0.22781`）自动无损重试；全流程耗资 `504.23M` 总 / `153.25M` 计费 tokens（`77.5%` 缓存），`16.58h` 收官（`vm_age 16.95h/23.0h`，余 `6.05h`），Cell 4 于 15 分钟保活后优雅退出（`21:33:57Z`）。

### 4.3 历史首次 NEON 10/10 + 留出完结（`adopted=False` 诚实归档）：`v45_d06a941_lake1_mode_a_cpu_c16_pjlab`（`evo:e3fdd6426d36`，`jiezhousmile`）

- **10/10 进化全程（`#1..#909`，`15.10h`，`ad=4`，`21/21` 进化器零超时）**：
  - `G0` (`0.04057` ep / `0.0` tpl) → `G1a` (`aafbc93f`) 采纳（`0.09595` ep / **`0.14442` tpl**，解锁快通，`7/8` 正）→ `G4a` (`+0.01196`, `91.7%→100%`) 与 `G5b` (`+0.01587`, `91.7%→100%`) 均因 `NEON_PRPO` `-0.0025..-0.0030` 微幅噪点被 `pareto_probe_repair` 严门槛阻断（**`RC-12`**）→ **`G6b` (`0cf2d476`, 3-view OOF 凸堆叠) 采纳（纯模板 `+0.160124`，`Δ=+0.01571`, CI `[+0.00052, +0.03854]`, `6/8` 正，`NEON_TOMB -0.0150→+0.0482 [+0.0632]`，`100%/100%/0%`）** → `G7 #782` 跨分支判重误杀更优双模块重构 `2b870b65`（`436L` 模块，`-43.7%` LOC）为 `duplicate`（**`RC-10`**），分支 1 `G7a` (`398bb918`, `causal_feature_core 239L`) 采纳 → VOI 复探 `#834` 保持快通（`mean_over=-0.01015`）→ **`G8a` (`4134dae51398`) 经 `pareto_modularize` 采纳为终版（新增 `oof_view_stack 183L`，合计 2 纯 AST 模块 `422L + 123L` 测试，`predictor.py 707L→431L [-39.0%]`，`0` 领域硬编码，`broad_except_hm=False`）** → `G9–G10` 干净完结（`#909 @ 20:19:03Z`）。
- **独立 `R=4` 留出明细（`#1145 @ 23:04:55Z`，`2.76h`，`16` 曝光，`complete=True, adopted=False, reason="interval_crosses_zero"`，`verifications.tar.gz = 3,865B`）**：

| 留出站点 / 汇总 | `seed` (`fc74fc10`) | `final` (`4134dae51398`) | `Δ` | 95% CI | `final` `R=4` 复本明细 | 探针 / 裁决 |
| --- | ---: | ---: | ---: | --- | --- | :---: |
| **`NEON_PRLA`** | `0.06591` | **`0.12235`** | **`+0.05643`** | **`[+0.03162, +0.08228]`** | `[0.12753, 0.13569, 0.11159, 0.11457]`（WT `~0.19→~0.38`） | `100%/100%/0%` · **`passed=True` ✅** |
| **`NEON_TOOK`** *(极稀疏)* | `0.14245` | **`0.16204`** | `+0.01960` | `[-0.07151, +0.10519]` | `[0.15959, 0.10539†, 0.17427 (纯模板), 0.20892]` | `skipped_inactive` · `0%` viol |
| **总体均值** | **`0.10418`** | **`0.14220`** | **`+0.03801`** | **`[-0.00983, +0.08027]`** | `3/3` 时距全正（`+0.0307/+0.0364/+0.0469`），`7/9` 格正 | **`100%/100%/0%` · `adopted=False`** |

- **统计学诚实归因 & 留出并发风暴（`RC-15` + `RC-2`）**：`†` `NEON_TOOK` 仅 `119` 天有限数据，局部 `calibration_uq` 仅 `n=20..26` 起点，致使 `rep1`（`ep:49b357280b21`）改写线性斜率外推在隐藏期把 WT 拖垮至 `0.10539`（而纯进化模板 `rep2` 达 `0.17427`、`rep3` 达 `0.20892`），叠加 `seed` 高方差（`0.0916..0.2042`）令 2 站 CI 下界微跨零——属 **INV-8 诚实统计拦截，绝不放宽留出门控**。运维层面，`verify_holdout` 未经 `effective_dispatch_concurrency()` 直接以 `c=16` 全压慢速 PJLab（`21.1 tok/s`），导致 **Wave-1 16/16（100%）全部 `infra_starved`**（`q_s = 1,625.8–2,142.7s`），共耗 `40` 次回合尝试（`17 infra_starved`, `1 TO`, `22 finished`）与 `82.81M` 总 / `28.93M` 计费 tokens（占全 run `395.90M / 129.41M` 的 `20.9%`），直接催生 **`RC-15`**。

### 4.4 在跑 `R=4` 独立留出（`16/16` 认领、`15/16` 完结 @ `02:35Z`）：`v45_d06a941_gh1_mode_b_gpu_c8_pjlab`（`evo:5bb999138c8c`，`jiezhousmile`）

- **G0–G9 进化轨迹与历史级训练集突破（`#1..#789`，`19.07h`，`ad=3`，`271.43M` 总 / `86.32M` 计费 tokens）**：
  - `G0` (`0.15924` ep) → `Boot S1` 一步毕业 (`951e4ea5`, `0.20313` det；进化器 `#176` 撞 `wall_timeout` — **`RC-11`**) → **`G2a` (`8a61c11d`, `chronos3_cov w=0.75` + 符号约束残差岭) 采纳跃升至 `0.41320` ep / `0.41193` tpl（`Δ=+0.26692`, CI `[+0.18582,+0.36704]`, `8/8` 正；中继阶段发生 5 次 `_ComputeSlotWaitTimeoutError` — `RC-5`）** → **`G3a` (`9349e84c`) 经 `pareto_modularize` 采纳（`0.41263`, 新增 `301L` 活跃模块 `causal_series_ops`）** → **`G5b` (`752291e196b0`, `_TSFM_W 0.75→0.78` + 相位衰减) 采纳为终版（纯模板 `0.414886`，`Δ=+0.00225`, CI `[+0.00083,+0.00380]`, `8/8` 全正；`TheAutomators 0.5726, Digilog 0.4786, DeepGreens 0.4457, IUACAAS 0.4164, Croperators 0.3890, tomato@1 0.3881, cucumber@1 0.3685, iGrow 0.2602`）**。
  - **集中暴露 7 项 Mode B 核心根因**：① 未掩码 `chronos3_cov` 致 `co2_to_temp_neutral` 在 6/8 任务失败（`Pr=75.8%, min_grp=61.7%` → **`RC-4`**）；② 全部 **6/6** 独立训练模型（`lightgbm`/`realmlp`/`patchtst_revin`/`nsm_ude_pulse`/`tabm`/`xgboost`）走 `control_blind=True` 逃生门致 `blend_uq` 为负（→ **`RC-8`**）；③ G4–G9 中 **6/8 外循环提案（含 5 个 `CI_lo>0` 最高达 `0.4181`）遭 `probe_gate_failed` 驳回**，其中 4 个本地已退化却被 `0.10` 抖动松弛放行（→ **`RC-16`**）；④ G6 双进化器超时（`5,151s`/`5,117s`，GPU 耗时 `2,163s`/`2,016s` → **`RC-11`**）、分支 1 遭 `360s` `collect()` 硬杀（`#694` → **`RC-18`**）、分支 2 因 `c=8` 并发冷 GPU 任务在 `capacity=2` L4 撞 **8/8 `_ComputeSlotWaitTimeoutError`**（`11,254.2s` 墙钟 + 虚假 `spd=0.0329` → **`RC-17`**）。
- **截至 `2027-01-02T02:35:10Z` 在跑 `R=4` 独立留出快照（`#seq 947`，`16/16` 认领、`15/16` 有效回合完结，`verifications_in_ledger=0`，`留出终验收尾中 / UNVERIFIED`）**：
  - `#789`（`00:17:21Z`）按 `wall_clock_deadline` 跳过 G10 保护 `8,502.8s` 留出预留后立即开启留出：`seed` 组 **`8/8` 已全部完结**（`Sonoma` 均值 `0.167671` [`r0` 重试 `#942` 完结 `0.1748`]、`Automatoes` 均值 `0.205235`，全部 `Pr/AC/Inv=1.0, viol=0`）；`final` 组 **`7/8` 已完结**（仅 `final Automatoes r3` `ep:c5b9aee129f3` 自 `01:54:42Z` 运行中，ETA `~02:40–02:48Z`），暂态总均值 **`0.186453 → 0.458061`（`Δ=+0.271608`，`18/18` 格全胜）**：`Automatoes` `3/4` 均值 **`0.391838`**（`+0.186603`，`9/9` 格，**`Pr=1.0/AC=1.0/Inv=1.0/viol=0`**）；`Sonoma` `4/4` 完结均值 **`0.524285`**（`+0.356614`，`9/9` 格），**但 ALL `4/4` `final Sonoma` 回合均触发严重探针/不变性失败（`Pr=0.600 [3/5], AC=0.750 [3/4], Inv=0.000 [0/1], viol=4`：`heating_to_temp` `h6/h24` 与不变性探针 `co2_to_temp_neutral` `median_delta=+0.1336`）**——不仅高概率在 `holdout_verified` 触发探针/不变性门控拒收，更**在真实未见留出上直接实证为何 V46 `RC-4` 逐目标 `mask_future_columns` 是解锁 Mode B 温室因果合规的关键！**

### 4.5 在跑 `R=4` 独立留出（`16/16` 认领、`13/16` 完结 @ `02:37Z`）：`v45_d06a941_mc2_mode_b_gpu_c8_pjlab`（`evo:1d5ca7a8452f`，`zhinsist`）

- **G0–G5 进化轨迹与 G5 Mode B 突破（`#1..#1149`，`19.75h`，`ad=2`，至 `#1126` 耗资 `416.81M` 总 / `121.46M` 计费 tokens）**：
  - `G0` (`0.25737`) → `Boot S1–S3` → `G1a` (`ac03f5e9`) 采纳 (`0.27572` ep / `0.27416` tpl，因差 `0.00156` 未解锁快通) → G0–G3 连续 11h 因误读 `short_panel_advisory` 跳过内置表格训练器致 **`0%` L4 GPU / `0` 工件**（**`RC-7`**），G3 手写 22KB 自定义训练器超时 `4,174.5s` 后退回 2L/15L 近克隆岭回归并伪报 `base: seed`（**`RC-9`**）；另有 2 次静默 `exit_code=1` 崩溃缺 `stderr_tail`（`#196`/`#932` → **`RC-3`**）。
  - **G4–G5 Mode B 实质突破与 2 项关键新根因**：训练 **3 项工件（`1.17 MB`）**——G4 自定义 `monotone_spline_arx_v1`（`2098164a`）、G5 `#971` 调用 `lightgbm + action_policy` 直接触发 **`TypeError: Unknown type of parameter:action_policy, got:dict`**（**`RC-13` [P0]**，迫使进化器改用 `control_blind=True`）、G5 `#972` LightGBM `cov_residual_gbdt_v1`（`86e00910`, `blend_uq=+0.0081`, `100%` 探针）与 G5 `#977` L4 CUDA RealMLP `cov_residual_mlp_v1`（`ba97feb1`, `1.17 MB`, **`blend_uq=+0.0314` / 局部 `Δ=+0.0413`**，因 `temp_to_chlre` [`role="environment"`] 微滑至 `93.75%` 且未落盘 `blend_failed_probes` 被雪藏 → **`RC-14`**）。
  - **G5 正式采纳（`#1145 @ 00:57:53Z`）**：集成 `86e00910` LightGBM + `adapt_artifact_on_history()` 的 **`G5b`（`8f905ed98b1e`）** 双候选均过门控并胜出采纳：**`0.278948 → 0.295573`**（**`Δ = +0.016625`**，97.5% CI **`[+0.005132, +0.035292]`**，`4/4` 任务全正：`b1 0.28968 [+0.00954]`, `B1_OOD_A 0.25288 [+0.01076]`, `b2 0.29736 [+0.02491]`, `B2_OOD_A 0.34238 [+0.02129]`；**`Pr=1.000 / AC=1.000 / viol=0 / errors=0`**，`CONFIRMED_WIN`）。
- **截至 `2027-01-02T02:37:16Z` 在跑 `R=4` 独立留出快照（`#seq 1283`，`16/16` 认领、`13/16` 完结，`verifications_in_ledger=0`，`留出终验收尾中 / UNVERIFIED`）**：
  - `#1149`（`00:58:14Z`）按 `wall_clock_deadline`（`rem=8,653.6s < reserve=9,000s`）跳过 G6 立即启动留出：`seed` 组 **`8/8` 已全部完结**（`B2_OOD_B` `0.234227` [`sd=0.0229`, `Pr/AC/Inv=1.0`]、`B1_OOD_B` `0.289351` [`Pr=0.9531, AC=0.9318, Inv=1.0`]，其中 `seed B2 r3` 遇瞬态 `258B/60s` 后干净恢复）；`final` 组 **`5/8` 已完结且全部 `Pr=1.000/AC=1.000/Inv=1.000/viol=0`**，暂态总均值 **`0.261789 → 0.285792`（`Δ=+0.024004`）**：**`B2_OOD_B 4/4` 完整完结 `0.234227 → 0.285565`（`Δ=+0.051338`，`sd=0.0052`，`11/12` 格胜，`14/14` 探针全过）**；`B1_OOD_B` `1/4` 完结 `0.286019`（`r1`），余 3 槽（`r0/r2/r3`）已跑 50–55m 且 `r0`/`r2` 已于 `02:36:29Z`/`02:36:58Z` 提交接受替换，零超时/崩溃，预计 **`~02:38–02:45Z`** 完结（距 `03:22:28Z` 23h 上限余 `37–44m`）。

---

## 5. 全量 18 项 V45 实存根因与 V46 七工作流架构闭环矩阵（`RC-1..RC-18`）

> 全部 18 项均在源码逐行坐实、零对历史 V40–V45 已修项误归因，并通过 7 条文件隔离工作流（`WS-1..WS-7`）与两轮跨工作流集成接缝（`c3030a8`、`18f25c3`）彻底根治，严格守恒 `INV-1/2/3/8/10`、`600/900/1200` 补偿不变式、`brief() <= 10,000` 字符上限与核心零领域/外部库硬编码纯度。

### 5.1 完整 `RC-1..RC-18` 逐项根因与架构修复对照表

| 编号 | 原始定位 ID | 级别 | 实跑命中证据（Run / `#seq`） | V46 归属工作流 / 提交 | 核心源码文件 | 第一性原理架构闭环与守恒不变量 |
| :---: | --- | :-: | --- | --- | --- | --- |
| **`RC-1`** | `V45-ZHI-1` ≡ `JIE-P0-1` | **P0** | 3/3 Ink-Point：`22` 宕 / `19` 假复（131–135s）/ `103` `infra_failed` | **WS-1** (`fe24644`) | `episodes/{providers,gateway}.py`, `evolution/lifecycle.py` | 探活 `QUOTA_RECOVERY_MAX_TOKENS` 提升至真实路由 `DEFAULT_ROUTE_MAX_TOKENS (32_768)`（+ `16_000` 上下文，保持 `"Reply with OK."` 首包即断零额外输出费）；`ModelHealth`/`ServiceGate` 引入跨宕机振荡记忆与指数退避（`120→240→480→900s`），保留累计 `_since`（不双计 `total_outage_seconds`）直至真实非探针调用成功。 |
| **`RC-2`** | `V45-ZHI-3` + `JIE-P1-2` | **P1** | 4/4 PJLab：18+ 队忙（`q_s` 达 `1,470s`）、8+ `258B/60s` 误断、`sat=41–80%` | **WS-1** (`fe24644`) | `episodes/{gateway,runner}.py` | 将本地 `queue_timeout` 与上游 `failed_calls`/`provider_starved` 彻底隔离（保留 `queued_seconds` 补偿）并随活跃慢调用有界缩放队列等待（`210s→420s`）；`_SseProgressTracker` 区分语义 SSE delta 与保活/空帧并加停顿后补充宽限消除健康慢推理流误断；加固 `_ThroughputTracker._high_water_tps` 防冷启动尖峰，严守 `600/900/1200` 补偿不变式。 |
| **`RC-3`** | `V45-ZHI-6` | **P2** | `mc2_b #196/#932`、`gh1_a #1257` 静默 `exit_code=1` 无诊断 | **WS-1** (`fe24644`) + **Seam D** (`c3030a8`) | `episodes/{agent,runner}.py`, `evolution/loop.py` | 新增脱敏 `_scrub_stderr`/`_read_stderr_tail`（`1024B` 上限，脱敏路径/UUID/地址/密钥），在非零异常退出时持久化 `Session.stderr_tail` 至 `episode_finished` 与崩溃 `evolver_finished`（洁净退出保持空串）。 |
| **`RC-4`** | `JIE-P1-3` | **P1** | `gh1_b #606/#626`：`co2_to_temp_neutral` 6/8 失败（`Pr 75.8%`, `min_grp 61.7%`） | **WS-2** (`3c9ccb1`) + **Seam C** (`c3030a8`) | `episodes/models/{client_shim,broker,worker_main}.py`, `episodes/{module_runner,workspace}.py`, `evolution/evolver.py` | 全链路支持一等逐目标 `mask_future_columns: Mapping[str, Sequence[str]]`（并集 `"*"` 与 `mask_future_roles`、提取全局交集共享缓存键、规范化写入 `stage_key`/`probe_key`/`batch_key`/`_TSFM_STAGE_DENSE_CACHE`，`INV-1` 零跨起点耦合 `max_diff=0.0`），单次 GPU 预热即可隔离非因果跨目标动作；同步修复 `module_runner.py` Mode B 不变性探针桩并写入文档。 |
| **`RC-5`** | `JIE-P1-4` | **P1** | `gh1_b #394/#410`：5 次 `_ComputeSlotWaitTimeoutError`，`mt_s=12,689.6s` 3× 虚高 | **WS-2** (`3c9ccb1`) + **Seam B** (`c3030a8`) | `episodes/models/broker.py`, `episodes/{judge,tools,runner}.py`, `evolution/loop.py` | `_FairSlotQueue` 升级为 `fast`/`normal`/`bulk` 三级优先级 + 独立虚拟时钟 + `capacity>=2` 快通保留槽 + 2s 执行底线守卫（保护常驻 GPU worker 不被强杀）；修复 `_session_scope` 线程本地嵌套泄漏；全链路分离 `warmup_wait_seconds` 与活跃 `gpu_compute_seconds`/`model_tool_seconds`。 |
| **`RC-6`** | `V45-ZHI-4` | **P1** | `gh1_a #1008`：4 变体因部分模块覆写 crash `No module named 'harness_modules'` | **WS-3** (`d0472ef`) + **Seam A** (`c3030a8`) | `evolution/{evolver,loop}.py` | `_stage_variant_modules` 由破坏性 `shutil.rmtree` 改为递归文件级增量覆写（保留继承的 `module.toml`/`contract_test.py`），并将 `module_load_errors` 显式透传至 `screen_templates`、`check_candidate` 与 `_candidate_record`。 |
| **`RC-7`** | `V45-ZHI-2` | **P0/P1** | `mc2_b` 前 11h `0%` GPU / `0` 工件 + G3 自定义脚本 `4,174.5s` 超时 | **WS-3** (`d0472ef`) | `evolution/evolver.py` | 以严格领域/库无关表述重写 `short_panel_advisory`，明确区分长回看序列架构与优先调用的内置低上下文表格训练器（`train_standalone_model + action_policy`），并在 `evidence/model_artifacts.md` 增加 `generation>=2 & artifacts==0` 提醒（不膨胀 `brief() <= 10k`）。 |
| **`RC-8`** | `JIE-P1-5` | **P1** | `gh1_b` **6/6** 独立训练模型全走 `control_blind=True` 逃生门导致 `blend_uq` 全负 | **WS-3** (`d0472ef`) | `evolution/evolver.py` | 重排 `train_standalone_model` 报错与工具规范，优先引导 `action_policy` 与 `config={'auto_action_monotonicity': True}` 并明确警示 `control_blind=True` 会清零全部未来控制列（仍保留用于解耦 `f_obs+g_ctrl`）；新增严格因果仿射不变 `_estimate_prefix_action_policy`。 |
| **`RC-9`** | `V45-ZHI-5` | **P1** | `mc2_b` G3 `#574/#575`：2L `err_corr=0.9997` + 伪 `base: seed` 空烧 `3.71h` | **WS-3** (`d0472ef`) + **Seam A** (`c3030a8`) | `evolution/evolver.py` | 新增 `_stale_base_seed_problem`（拦截 `base: seed` 伪装在任/被拒近克隆）、`_incumbent_near_clone_problem`（`err_corr>=0.999, pred_rms_dist<=0.015`）并收紧 `_rejected_prediction_twin_problem` 近孪生层（`err_corr>=0.995, pred_rms_dist<=0.03`）；完整保留帕累托/非模板/探针修复豁免，保持 `overlap_problems` 退役。 |
| **`RC-10`** | `JIE-P1-1` | **P1** | `lake1_a #782`：更优双模块重构 `2b870b65`（`436L`, `-43.7%`）遭 `duplicate` 误杀 | **WS-4** (`3b2e300`) + **Seam A** (`c3030a8`) | `harness/modules.py`, `evolution/{loop,evolver}.py` | 统一 `modules_tree_digest()`，令 `_candidate_fp_keys` 按 `("tpl_mod", modules_digest, tpl_sig)` 区分不同模块化架构并跨接力/冷启动持久化，杜绝 `pareto_modularize` 跨分支误杀同时守恒非模块化判重。 |
| **`RC-11`** | `JIE-P2-2` | **P2** | `gh1_b #176/#391/#696/#697`：GPU 工具耗时 `1,005–2,163s` 致超时；`budget_seconds=null` | **WS-3** (`d0472ef`) + **WS-4** (`3b2e300`) + **Seam A** (`c3030a8`) | `evolution/{evolver,loop,relay}.py` | `RC-11a`：全退出路径写入数值 `budget_seconds` 与 GPU 工具遥测，且 `effective_stage_minutes` 对 Mode B Stage-1 前置配额（`0.60`/`0.45`，守恒总预算与下限）；`RC-11b`：在 `EvolverTools` 独立补偿有界宿主机 GPU 工具耗时 `min(gpu_s, 0.35*base, 900s)`（与 `600s` LLM 停顿补偿严格解耦）。 |
| **`RC-12`** | `JIE-P2-1` | **P2** | `lake1_a #708/#735`：G4a/G5b（`+0.0120/+0.0159`, `91.7%→100%`）被 `-0.0025` 单站噪点阻断 | **WS-4** (`3b2e300`) | `evaluation/suite.py` | 为 `evaluate_pareto_probe_repair` 增加严格有界、尺度不变（`INV-3`）的 Path (b)（仅当 `reaches_full=True` `100%/100%` 且 `mean_delta>=min_delta`、`ci_lo>=-eff_noninf_eps`、零违约、严格多数站为正且最大单站微跌 `>= -min(0.65*min_delta, 0.50*mean_delta, 0.25*task_cap)`）；2,000 次/格对抗蒙特卡洛验真 `INV-8` 假阳率 `<= 0.0185 << 0.05`。 |
| **`RC-13`** | **`NEW-ZHI-1`** | **P0** | **`mc2_b #971`**：`lightgbm + action_policy` 崩溃 `TypeError: Unknown type of parameter:action_policy, got:dict`（直接击穿 `RC-8`！） | **WS-5** (`4a6b2f3`) | `episodes/models/worker_main.py` | 定义全仓唯一真源 `_ECOGYM_TABULAR_META_KEYS`（133 键）/`_PYTABKIT_STRIP_KEYS`（138 键）/`_ECOGYM_NON_PYTABKIT_STRIP_KEYS`（144 键），经 `_strip_ecogym_estimator_kwargs` 与 MRO 感知 `_filter_init_kwargs` / `_ALLOWED_VAR_KW_NON_SCALAR_KEYS` 彻底拦截 `VAR_KEYWORD` (`**kwargs`) 透传非标量元数据至 `LGBMRegressor`/`XGBRegressor`/`CatBoost`/`TabICL`/`TabPFN`/`PyTabKit`，并加 `**kwargs` 桩测试与 AST 防漂移守卫。 |
| **`RC-14`** | `NEW-ZHI-2` | **P1** | `mc2_b #977–#980`：`+0.0413` L4 CUDA RealMLP 因 `temp_to_chlre`（`role="environment"`）微滑 `93.75%` 被雪藏且缺失败探针名 | **WS-6** (`dddbb3c`) | `evolution/evolver.py` | 持久化并向 `manifest["metrics"]`、`train_standalone_model` 返回与 `evidence/model_artifacts.md` 展示精确 `blend_failed_probes` 与修复提示；领域无关地将 `_estimate_prefix_action_policy` 扩展至已知未来 `role="environment"`（含 `forecast`）列，保留严格前缀因果性。 |
| **`RC-15`** | `NEW-JIE-1` | **P1** | `lake1_a` 留出 `#910..#1144`：`verify_holdout` 绕过降并发以 `c=16` 压慢速 PJLab 致 **16/16 Wave-1 `infra_starved`**、空烧 `82.81M` tokens | **WS-7** (`1c012db`) | `evolution/{loop,verify}.py` | 在 `loop.py` 建立共享调度并发真源 `resolve_dispatch_concurrency()`（融合硬件上限、账本历史慢等待与实时网关 AIMD 速率）并接入 `verify_holdout`，改为有界自适应滑窗提交 + Wave-1 错峰（`HOLDOUT_STAGGER_SECONDS`），完整守恒 V45 配额熔断与已锁分保护。 |
| **`RC-16`** | `NEW-JIE-2` | **P1** | `gh1_b` G4–G9：`6/8` 提案遭外循环 `probe_gate_failed` 驳回（4 个本地已退化却被 `0.10` 松弛放行，空耗 ~5.5h） | **WS-6** (`dddbb3c`) | `evaluation/gates.py`, `evolution/evolver.py` | 新增 `deterministic_full_suite=True` 判定：面对非朴素在任的全套件确定性 `check_candidate`/`collect`/`screen_templates(scope="full")` 消除虚假 `0.10` 抖动松弛，将 `probe_outer_target_regression` 与 `probe_group_floor_failed` 升格为可行动硬阻断（保留 `scope="fast"`、朴素逃逸与 `pareto_probe_repair` 容差）。 |
| **`RC-17`** | `NEW-JIE-3` | **P1** | `gh1_b` G6 `#699`：单参数改动致 **8/8 GPU 槽超时**（`11,254.2s` 墙钟）与虚假 `spd=0.0329` | **WS-7** (`1c012db`) + **Wave-3 Seam** (`18f25c3`) | `evolution/{loop,evolver}.py` | ① `_fast_track_worker_limit` 将 Mode B 快通并发钳位至宿主机 GPU 槽位容量（不碰 Mode A CPU）；② `_effective_runtime_seconds` 剔除 `warmup_wait_seconds` 并经 `_entries_have_cache_miss_asymmetry` 拒绝对冷/热不对称缓存计算 `speedup_ratio`，同步齐平 `evolver._verified_runtime_speedup()` 与 `_build_runtime_speedup_meta()` 消除双扣与误判。 |
| **`RC-18`** | `NEW-JIE-4` | **P2** | `gh1_b` G6 `#694`：12-vCPU L4 因 `cpu_count>4` 跳过缩放，85 分钟候选在 `collect()` `360s` 被硬杀 | **WS-6** (`dddbb3c`) + **Wave-3 Seam** (`18f25c3`) | `evolution/evolver.py` | 解耦 `resolve_collect_inspect_timeout_seconds` 对 `cpu_count<=4` 的绑定，按多任务 GPU 冷预热波次扩展 Mode B `collect()` 上限至 `540–720s`（如 12-vCPU L4 8 任务 / 2 槽 → `720s`），并对齐 GPU 池容量解析链（`ECOGYM_MAX_GPU_JOBS → broker._gpu_pool.max_workers → broker.gpu_capacity → cfg.model_max_gpu_jobs`）。 |

### 5.2 V46 七条文件隔离工作流与跨工作流集成接缝汇总

| 阶段 / 工作流 | 合并提交 | 闭合根因 | 核心交付文件与新增回归测试 |
| --- | :---: | --- | --- |
| **WS-1 · 配额/网关/崩溃日志** | `fe24644` | `RC-1`, `RC-2`, `RC-3` | `episodes/{providers,gateway,agent,runner}.py`, `evolution/lifecycle.py`, `tests/test_v46_ws1_quota_gateway_crash.py` (11 项) |
| **WS-2 · Mode B 逐目标掩码与 GPU 公平** | `3c9ccb1` | `RC-4`, `RC-5` | `episodes/models/{client_shim,broker,worker_main}.py`, `tests/test_v46_ws2_modeb_tsfm_fairness.py` (10 项) |
| **WS-3 · 进化器模块/Mode B/克隆/GPU 预算** | `d0472ef` | `RC-6..RC-9`, `RC-11b` | `evolution/evolver.py`, `tests/test_v46_ws3_evolver_modules_modeb_clones.py` (13 项) |
| **WS-4 · 模块判重/遥测/帕累托探针修复** | `3b2e300` | `RC-10`, `RC-11a`, `RC-12` | `evolution/{loop,relay}.py`, `evaluation/suite.py`, `tests/test_v46_ws4_loop_dedup_budget_pareto.py` (10 项) |
| **Wave-2 跨工作流集成接缝 A–D** | `c3030a8` | Seam A/B/C/D + `_session_scope` 泄漏 | 11 文件跨层齐平 + `tests/test_v46_integration_seams.py` (8 项) |
| **WS-5 · GBDT/表格元数据隔离** | `4a6b2f3` | `RC-13` [P0] | `episodes/models/worker_main.py`, `tests/test_v46_ws5_gbdt_kwargs.py` (6 项) |
| **WS-6 · 失败探针/环境策略/全套件门控/终检超时** | `dddbb3c` | `RC-14`, `RC-16`, `RC-18` | `evaluation/gates.py`, `evolution/evolver.py`, `tests/test_v46_ws6_evolver_probes_collect.py` (10 项) |
| **WS-7 · 留出统一并发与 GPU 快通/加速比齐平** | `1c012db` | `RC-15`, `RC-17` | `evolution/{loop,verify}.py`, `tests/test_v46_ws7_holdout_concurrency_gpu_ft.py` (13 项) |
| **Wave-3 跨工作流集成接缝** | `18f25c3` | `WS-5↔6` 与 `WS-6↔7` 齐平 | `evolution/evolver.py`, `tests/test_v46_integration_seams.py` (+3 项，共 11 项) |
| **独立对抗验真 P1/P2 闭环** | **`a302101`** | `verifier-v46` Round-1 6 项发现（0 P0/P1/P2 PASS） | `lifecycle.py`（原子多门配额状态 + `QUOTA_FLAP_WINDOW_SECONDS`）, `gates.py`（`screen==outer` 1:1 对等）, `gateway.py`（Responses 字符串 delta）, `suite.py`（`bool` 失闭守卫）, 10 份测试隔离 |
| **文档与 V46 发行封签** | **`b481d76`** + 同步提交 | 主线文档 + Round-4 报告 + Colab V46 同步 | `README.md`, `CHANGELOG.md`, `docs/technical-appendix.md`, 本报告, `colab/*.ipynb`, `scripts/build_colab_release.py`（全仓 **`3,290` 项**单测全绿，`EXPECTED_SRC_SHA = 30850ffb1cfd`［`30850ffb1cfdfa7c5b65b2b203771c39babbc767deda6569d5d21b69f8d718c6`］） |

---

## 6. `README.md` 晋升口径与下一步追踪清单

| 运行 | 严格口径裁决 | 主 `README.md` 处理方式 | 后续操作 |
| --- | :---: | --- | --- |
| **`v45_d06a941_gh1_mode_a_cpu_c16`** (`evo:5b26627b9a97`) | **无条件 `HOLDOUT PASS ✅`**（`complete=True, adopted=True`） | **已晋升**：补充至温室气候控制要点（训 `0.272` 刷新 Mode A 训峰值 / 独立 `R=4` 留出 `0.301`，`Δ=+0.129*`，`100%/100%/100%/0%`，`9/9` 格全正，跨模型商稳定复现超越人工专家 `0.251`），同时保留 V39 `0.308` 最高单点留出纪录。 | 完结归档。 |
| **`v45_d06a941_lake1_mode_a_cpu_c16_pjlab`** (`evo:e3fdd6426d36`) | **完结 · `adopted=False`**（`interval_crosses_zero`） | **诚实透明标注（不计 PASS）**：在 NEON 要点如实记录解锁 `NEON_TOOK` 后首次全站 10/10 实跑达训 `+0.160` / 留出 `+0.142`（`NEON_PRLA +0.056*` 通过，整体因 `NEON_TOOK` 方差 CI 跨零记 `adopted=False`）。 | 以 V46 复测稳定全站通过。 |
| **`v45_d06a941_gh1_mode_b_gpu_c8_pjlab`** (`evo:5bb999138c8c`)<br>**`v45_d06a941_mc2_mode_b_gpu_c8_pjlab`** (`evo:1d5ca7a8452f`) | **留出终验收尾中 / UNVERIFIED ⏳**（`15/16` 与 `13/16` 完结，`verifications_in_ledger=0` @ `02:35–02:37Z`） | **仅作单句进度提示，不入主图/PASS 榜**：明确标明“留出终验收尾中（`gh@1` 训 `0.415`、`mc@2` 训 `0.296`），待 `complete=True & adopted=True` 后再更新主图”。 | 待 `~02:50Z` 后只读拉取 `verifications.tar.gz`，仅当 `complete=True & adopted=True` 时更新 `fig7`/`fig8` 与主榜；`gh@1` `Sonoma 4/4` 失守 `co2_to_temp_neutral` 已现场验证 V46 `RC-4` 必要性，将在新 VM 以 V46 全量复验。 |
| **3 路 Ink-Point 中止运行** | **ABORTED (`0` tok)** | 仅归档于附录 `D0-V46` 与本报告。 | 已由 V46 `RC-1` 彻底根治。 |
