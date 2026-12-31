# EcologyRSI-DSH 双账号 7 路 V40/V42 实跑法医审计与 V43 根因闭环报告（2026-12-31）

> **审计口径与数据来源**：全部指标均直接提取自只读 SQLite 进化账本（`mode=ro&immutable=1`，零插值，全 7 份账本均通过 `PRAGMA quick_check = [('ok',)]`），快照时间 `2026-12-31 06:51–06:56 UTC`（覆盖前序审计截点 `2026-12-30 16:19 UTC` 之后双 Google Drive 账号 `jiezhousmile@gmail.com` [4 路] 与 `zhinsist@gmail.com` [3 路] 的全部新增/变更实跑；两账号下 `v39_*` 均在 `16:19Z` 后无新增写入，`v40_lake1_mode_b` 仅预置 `_bundles` 未启动），并逐项核对同目录 `meta.json`、`harnesses.tar.gz`、`model_artifacts.tar.gz`、`acquired_registry.json` 与 Colab `.ipynb` 遥测日志。  
> **配套文档**：[主 README](../README.md) · [技术附录 D0-V42](../docs/technical-appendix.md#d0-v42-2026-12-31-双账号-7-路-v40v42-实跑法医账本v40-mc2-mode-a-留出通过与-v43-根因闭环) · [前序 V39/V40 跨夜审计](v40-overnight-forensic-audit-2026-12-31.md) · [外部基线 `v2_disjoint` 总榜](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)

---

## 1. 代码版本归属与部署边界矩阵（严禁混同队列）

> **关键部署事实**：截至 `2026-12-31 06:56 UTC`，**7 路云端实跑中没有任何一路部署 `HEAD`（`faa40e3`，`src_sha256 = f0d8014cf2ba`）**——因为 `colab/*.ipynb` 与 `dist/v42_notebooks/` 仍停留在 **V42（`25ff9a3`，`29ef681eb20a`）**。7 路实跑严格分属两个已部署队列：**3 路运行 V40（`868a1f9`）**（缺失全部 V41、V42 与 `faa40e3` 修复），**4 路运行 V42（`25ff9a3`）**（含 V41+V42 修复，缺失 `faa40e3` 与 V43 修复）。

| 代码队列 | 对应提交 | `EXPECTED_SRC_SHA`（短/全前缀） | 对应实跑队列 | 核心能力增量与已知边界 |
| --- | --- | --- | --- | --- |
| **V40（已部署）** | `ff85a72`..`868a1f9` / `33fd208` | `390cfa157760` | `v40_mc2_mode_a`, `v40_mc2_mode_b`, `v40_gh1_mode_b` | 24h `auto_rollover`、`K=2` `R=4` 留出、偏态枢轴-`t` + WY max-T FWER、`600s+600s` 补偿、安全真源 SSoT；缺失 V41–V43 全部 GPU/模块化/经验手册修复。 |
| **V41（中间基线）** | `63a6082`..`58495fb` / `314b5f9` | `9700db98ad04` / `ac1c56a877bb` | *(已并入 V42)* | 批量 OOF TSFM `forecast_tsfm_batch`、公平轮转调度、队列等待豁免熔断、`pareto_modularize` 增量激活（`15%/100L`）、1-SE 接力收缩、`45–60s` 缩放不变性超时。 |
| **V42（已部署）** | `f1ea3a6`..`f9aaa16` → `25ff9a3` | **`29ef681eb20a`** | `v42_mc2_mode_a`, `v42_mc2_mode_b`, `v42_gh1_mode_a`, `v42_gh1_mode_b` | T4 FP16 推理 + 分块可恢复预热 + 递增熔断 TTL、裁判 TSFM 污染门控、无致盲经验手册反驳、`seed==final` 留出结算 + `.npz` 完整性校验、`pareto_probe_repair`、`meta.json` 硬件溯源；尚无 `faa40e3` 与 V43 修复。 |
| **`HEAD` (`faa40e3`)** | `b1ba8c8` → `faa40e3` | **`f0d8014cf2ba`** | *(尚未同步至 `colab/` / 实跑)* | 解除 Mode B TSFM 代理层 6 项基础设施限幅（协变量上限 `10→32` + 活跃同行目标优先、9 分位均值 `0.1..0.9`、宽稳健毛刺守卫 + 独立 `fit_min`、逐起点因果插补与 100%-NaN 省略、分段屏障感知漂移滤波、T4 `including_emulation=False` + TiRex-2 对齐，缓存升至 `7/8/9`）。 |
| **V43（本次闭环）** | WS-1..WS-5 合并 | **`d3c2595cc91e`** (`d3c2595cc91ee4bb18cb06dcb2542beb8f14ac102abbcb05a204199b8d607bc7`) | *(待 Colab V43 复测)* | 彻底闭合本次 7 路审计确认的全部 5 项残余边界（`PF-1..PF-5`）与 7 项未解架构根因（`RC-A..RC-G`），全仓单测 **`3,100` 项**全绿，详见第 4、6 节。 |

---

## 2. 双账号 7 路 Post-16:19Z 实跑全景总表（SQLite 逐行验真）

| # | 账号 | 运行别名 / `run_id` | 队列 · 套件 · 模式 · 硬件（`c`, `ri`） | 状态与活跃/空转时长（UTC） | 实跑回合（完/TO/TLA/总）+ FT | 训练集轨迹（基线 → 最佳） | 独立未见留出验收（`exposures`） | `modules/` 与模板 LOC | 核心法医结论 |
| :-: | --- | --- | --- | --- | --- | --- | --- | :---: | --- |
| **1** | `jiezhousmile` | **`v40_868a1f9_mc2_mode_a_cpu_c12`**<br>`evo:6acc1bd3205b` | V40 `868a1f9` · `mc@2` · Mode A · 8 vCPU 51G (`c=12`, `ri=0`) | **FINISHED 10/10 + HOLDOUT PASS ✅**<br>`09:21:29→19:06:25Z` (`9.75h` 活跃 + **`6.01h` 空转**) | `44` 训 + `4` VOI + `17` 留（`3` TO, `1` TLA）+ `96` FT；**`7` 采纳** | `0.2243 →` **`0.3124`** (FT det, `96.88%/95.46%/0%`) | **PASS ✅ (`#904`, `R=[4,4]`, `16` exp)**：`0.2806 →` **`0.3172`** (`Δ=+0.0366`, CI `[+0.0093,+0.0571]`, **`100%/100%/0%`**, `15/15` 格正, **`B1_OOD_B 0.3689`**) | **1 真实活跃** (`segment_layout 319L`) / `510L` | 首个实跑 `pareto_modularize` (`-33.9%` 原始行 / `-35.3%` 非空行) + **`loaders/6` `B1_OOD_B` 新高 `0.3689`**；潜伏 `_design_row` 广播错在 G9 VOI + 3/4 留出 `B2_OOD_B` 触发。 |
| **2** | `jiezhousmile` | **`v40_868a1f9_mc2_mode_b_gpu_c8`**<br>`evo:149d0663af20` (`←7316f8fa`) | V40 `868a1f9` · `mc@2` · Mode B · L4 22G (`c=8`, `ri=1`) | **FINISHED 4/4**<br>`09:01:41→15:06:07Z` (`6.07h` 活跃 + **`2.53h` 空转 L4**；`15:06Z` 后 `0` 新事件) | `24` 训 + `4` 留（`0` TO, `0` TLA）+ `36` FT；**`0` 采纳** | `0.3139 → 0.3139` (`Δ=0`, `0/4` playbook) | **INCOMPLETE (`#1107`)**：`4× predictions_unavailable`, `decision=null`；`R=4` 种子均值 **`0.3314`** (`B1 0.3578`, `B2 0.3049`) | `0` / `806→983L` | 空烧 `2.53h` L4（`838 MiB` VRAM 空挂）；`#881` 揭露 TSFM 预热缓存非确定性（`0.6187` vs `0.5683`）。 |
| **3** | `zhinsist` | **`v40_868a1f9_gh1_mode_b_gpu_c8`**<br>`evo:380195cc630d` (`←f36b0d8f`) | V40 `868a1f9` · `gh@1` · Mode B · 8 vCPU T4 15G (`c=8`, `ri=1`) | **STOPPED** (G1 中途)<br>`07:28:04→17:46:19Z` (`10.30h`, ~`17:51Z` 停；`16:19Z` 后仅 `#922..#926`) | `12` (`6` 完 / `5` TO / `1` TLA) + `0` FT；**`0` 采纳** | G0 崩塌 `0.3285 → 0.1913`（tpl `0.2237`）；G1 局部快筛健康 `0.3101→0.3139` | 无新留出（父 `f36b0d8f` 已 PASS `0.2926`） | `0` / `769L` | `86,595` 次 `mt_err`、`42,309s` `mt_s`、13 次熔断、`8/8` G0 探针失败（含 3 次探针超时）；G1 局部快筛健康反证崩塌源于全长预热超时。 |
| **4** | `jiezhousmile` | **`v42_25ff9a3_mc2_mode_a_cpu_c12`**<br>`evo:80aa4779a21f` | V42 `25ff9a3` · `mc@2` · Mode A · 8 vCPU 51G (`c=12`, `ri=0`) | **RUNNING (G6)**<br>`12-31 02:21:00→06:49:29Z` (`4.48h`, `650` 事件) | `45` 训（`0` TO, `1` TLA 重试）+ `36` FT；**`2` 采纳** (G1a, G5b) | `0.2522 →` **`0.2993`** (G5b FT `Δ=+0.02132`, `4/4` 正, `98.44%/97.73%`) | 待完结 (`exposures=0`) | **3 真实活跃** (`283L`) / `715L` | **首个 3 模块活跃组合** + V42 无致盲 `REFUTE` 实证 (`#626`)；实锤 `scaffold_module` root 权限缺陷（`#292,#598,#632`）与 `schema_token_hardcoding` 误报。 |
| **5** | `jiezhousmile` | **`v42_25ff9a3_mc2_mode_b_gpu_c8`**<br>`evo:057f3c410ae0` | V42 `25ff9a3` · `mc@2` · Mode B · L4 22G (`c=8`, `ri=0`) | **RUNNING (G5)**<br>`12-30 22:10:16→12-31 06:41:53Z` (`8.53h`, `1,042` 事件) | `84` 训（`0` TO, `0` TLA）+ **`0` FT**；**`2` 采纳** (G3a, G4b) | `0.2602 →` **`0.3038`** (G4b `Δ=+0.01366`, tpl `0.3015`, **`100%/100%`**, TabM `0.20`) | 待完结 (`exposures=0`) | **1 样板桩** (`14L`, `shrink=1.0`) / `743L` | G1–G2 `seed` 冷启动卡顿 `3.7h`（`0` FT）；**P0 `forecast_tsfm_batch` HTTP 500（10 回合）** + **`use_raw_history=True` 稀释探针倒挂** + 样板模块误获计分。 |
| **6** | `zhinsist` | **`v42_25ff9a3_gh1_mode_a_cpu_c12`**<br>`evo:e426b4e58e8b` | V42 `25ff9a3` · `gh@1` · Mode A · 8 vCPU 51G (`c=12`, `ri=0`) | **RUNNING (G2 S2)**<br>`12-31 02:21:05→06:51:45Z` (`4.51h`, `529` 事件) | `35` (`34` 完 / `1` token 耗尽 / `0` TLA)；**`0` 采纳** | G0 `0.1832` → G1 `0.2266` (tpl **`0.2084`**, `7/8` 正, `100%/100%`, 被单任务否决)；G2 `r1c` `0.2129` (`2.7×` 加速) | 待完结 (`exposures=0`) | `0` / `662L` | G1 强模板被含 `0.76%` 违约的复用 G0 `seed` 否决 (`#507`)；**659 次 bash / 58.56M token 未中止死循环 (`#495`)**；死代码 `exp-gbdt` 标签与单位串误报。 |
| **7** | `zhinsist` | **`v42_25ff9a3_gh1_mode_b_gpu_c8`**<br>`evo:b31b92bcc704` | V42 `25ff9a3` · `gh@1` · Mode B · **2 vCPU 12.7G T4** (`c=8`, `ri=0`) | **RUNNING (G2 40/40)**<br>`12-30 18:02:06→12-31 06:51:07Z` (`12.82h`, `702` 事件) | `86` (`55` 完 / **`29` TO / `2` TLA**, `18` 重试)；**`1` 采纳** (G1) | G0 `0.1430` → G1 **`0.2217`** (`+0.0984`, `100%/100%`)；G2 实时 `40/40` 均分 **`0.2288`** (`8/8` > `0.2145`) | 待完结 (`exposures=0`) | **3 样板桩** (`14L`, `0/19` 调用) / `597L` | **实证 V42 T4 FP16 `0` 报错/`0` 熔断**；但 2-vCPU + `c=8` 致 `36.0%` 失败与 `89%` GPU 闲置 + Track-2 制品硬编码全列名 + TabPFN 离线许可报错。 |

---

## 3. 逐运行逐代轨迹与异常法医明细（7 路全覆盖）

### 3.1 `v40_868a1f9_mc2_mode_a_cpu_c12`（`evo:6acc1bd3205b`）— 10/10 完结 + `R=[4,4]` 留出 PASS ✅

- **部署与运行概况**：V40 `868a1f9`（`390cfa157760`），`8 vCPU / 51.0 GiB / c=12 / ri=0`；`2026-12-30T09:21:29Z` 启动，`18:22:15Z` 进化完结（`#695`，`9.013h`，`10/10` 代，`40.33M` 计费 tokens，7 次采纳），`19:06:25Z` 留出验证通过（`#904`，`44.17m`，总活跃 `9.749h`），随后 Cell 4 保活循环空转至 `12-31T01:07:45Z`（**`6.01h` 空转**，`procs=0`）。全程 `infra_failed=0`、`provider_starved=0`、`429=0`。
- **10 代进化主链（`0.2243 → 0.3124`，7 次采纳）**：
  - `G0` (`fc74fc10`, `0.2243`) → `Boot Step 1` (`5de4132d`, `wall_timeout 2341.1s` + 黑盒 `schema_renaming_divergence 3.447e-02`, `#120/#121`) → `Boot Step 2` (`12fd5e1c`, 毕业 `0.2746`)。
  - `G1a ★` (`12fd5e1c`, `#217`): `0.2795`（`Δ=+0.05515`, CI `[+0.01112,+0.09574]`, `4/4` 正, `97.66%/96.59%/0%`）。
  - `G2b ★` (`2ed1eef7`, `#506`): `0.2854` / 纯模板 **`0.2871`**（`deterministic_template_superior_nondegrading`, det `Δ=+0.01252`, CI `[+0.00446,+0.02560]`，解锁快通）。
  - `G3` (`7ee78830` `0.2910`, `CONFIRMED_MICRO_STEP +0.00382`) → `G4a ★` (`6e21bf36`, `#541`, FT): **`0.2927`** (`+0.00559`, CI `[+0.00127,+0.01014]`, `484L`)。
  - `G5b ★` (`d52845d9`, `#561`, FT): **`0.3026`** (`+0.00985`, CI `[+0.00536,+0.01663]`, `4/4` 正, `594L`) → `G6` 拒绝 → `G7b ★` (`4bd99c6c`, `#600`, FT `pareto_improvement`): **`0.3065`** (`+0.00391`, CI `[+0.00017,+0.00804]`, `4/4` 正, `640L`)。
  - `G8` 双候选在 `B1` 失败 4 项稀释探针被拒 (`#617/#618`) → `G9 VOI` 重探 (`#659`, 保留快通，`4` 回合遇 SSL/流空闲停顿 `214–250s` 均 100% 补偿，2 回合首现 `(29,)(30,)` 广播崩溃)。
  - **`G9b ★` (`e73ef3bf`, `#675`, FT `pareto_modularize`)**：**`0.3069`** (`+0.00044`, CI `[+0.00023,+0.00076]`, `4/4` 正），**首次在实跑中通过 `pareto_modularize` 抽取 `319L` 真实活跃模块 `modules/segment_layout/impl.py`（含 `123L` 契约测试），将 `predictor.py` 由 `640L` 压至 `423L`（`-33.9%` 原始行 / `-35.3%` 非空行）**。
  - **`G10b ★` (`1c6b0d12`, `#692`, FT `improved`)**：**`0.3124`** (`+0.00545`, CI `[+0.00260,+0.00745]`, `4/4` 正, `96.88%/95.46%/0%`, `510L + 319L` 活跃模块)。
- **独立留出验收详表（`seq=904`, `R=[4,4]`, `1c6b0d12` vs `fc74fc10`, `16` 曝光 + 1 TLA 重试 `#752`）**：

| 维度 / 任务 | `seed` (`fc74fc10`) | `final` (`1c6b0d12`) | `Δ` | 95% CI | Probes / AC / Invar / Viol | 备注 |
| --- | ---: | ---: | ---: | --- | :---: | --- |
| **`B1_OOD_B`** | `0.31914` | **`0.36888`** | **`+0.04974`** | `[+0.02660, +0.08112]` | `16/16` · `11/11` · `5/5` · `0.0%` | 复本 `[0.3735, 0.3830, 0.3606, 0.3585]`；**`loaders/6` (`V35–V40`) `B1_OOD_B` 新高** |
| **`B2_OOD_B`** | `0.24208` | **`0.26554`** | **`+0.02346`** | `[-0.03134, +0.05603]` | `14/14` · `10/10` · `4/4` · `0.0%` | 复本 `[0.2635, 0.2635, 0.2635, 0.2716]`；3/4 `kept_start` 触发 `(32,)(33,)` 广播崩溃 |
| **总体均值** | **`0.28061`** | **`0.31721`** | **`+0.03660`** | **`[+0.00932, +0.05713]`** | **`100.0%` (`30/30`) / `100.0%` (`21/21`) / `100.0%` (`9/9`) / `0.0%`** | **`15/15` 目标×时距格全正**（`h=1 +0.03279, h=2 +0.03084, h=3 +0.04617`） |

- **暴露异常**：① `_design_row` 条件追加 `log_total_density` 导致首行 NaN 孔缺列广播崩溃（`5` 回合 / `12` 事件：`#625,#649,#657` 与 `#879,#881,#893`），4 名智能体已定位修复（`note[648,654,871,883]`）却因纯稳健修复本地 `Δ=0 < 0.003` 被放弃（→ **RC-G**）；② `scaffold_module` root 权限只读与纯重构判重拦截（`#666` → **RC-B**）；③ `3` 次墙钟超时（`#104,#120,#500`）与 `6.01h` 空转（→ **PF-5**）。

### 3.2 `v40_868a1f9_mc2_mode_b_gpu_c8`（`evo:149d0663af20`, `ri=1 ← evo:7316f8fa1685`）— `15:06Z` 后无新事件 + `2.53h` 空烧 L4

- **核验结论**：`ledger.sqlite3` 最大序号仍为 `#1107`（`2026-12-30T15:06:07Z`），`15:06Z → 17:38:24Z`（`2.53h`）仅是 Colab L4 虚拟机 `procs=0` 空转同步（空闲代理占用 `838 MiB` VRAM，→ **PF-5**）。
- **核心账目复核**：R1 4/4 代 `0` 采纳（`0.3139` 持平，`predictor.py` 由 `806L` 膨胀至 `983L`、`0` 模块，`0/4` `playbook_updated` → 已在 V42 **AF-4** 修复）；G1 Evolver `#749` 遇 5 次 180s 流空闲拉伸至 `4375.3s` 判 `infra_failed`（→ **AF-3**）；留出 `#1107` 因 `seed==final` 与 4 条缺失 `.npz` 报 `predictions_unavailable / complete=False`（`R=4` 种子均值 `0.33135`：`B1 0.35778`, `B2 0.30492` → **AF-2**）；`note[881]` 记录 `chronos3_cov` 稠密预热重算非确定性（`0.6187` vs `0.5683` → **RC-A**）。

### 3.3 `v40_868a1f9_gh1_mode_b_gpu_c8`（`evo:380195cc630d`, `ri=1 ← evo:f36b0d8fabc4`）— `16:19Z` 后增量 `#922..#926`

- **G0 崩塌复核（`#861..#921`, `8.74h`）**：V39 A100 冠军 `e1ac9799` 滚上 T4 后由 `0.3285` 崩塌至 `0.1913`（纯模板 `0.2237`，`86,595` 次 `mt_err`，`42,309.2s` 计分 `mt_s`，`13` 次 `WarmupCircuitBreakerOpen`，`TAC #921` 耗 `2022.8s` 超 `1200s` 上限）。新增法医细节：`#919` 显示 **8/8 G0 任务全部探针失败（`pr=65.4%`, `ac=75.0%`, `invar=62.5%`）**，含 3 次 `probe_run_timeout`（`ep:5c89f993`, `ep:4162c0ee`, `ep:fd7ee877`）与 6 次 `heating_to_vpd` 失败（→ **AF-1**）。
- **`16:19Z` 后新增事件（`#922..#926`, `16:12→17:46Z`, ~`17:51Z` 手动停机换跑 V42）**：`#923→#924` SSL 握手中断 `78s` 自动恢复；`#925`/`#926` G1 局部快筛（2 任务 `iGrow, Digilog`）中，在任 `e1ac9799` 录得健康的 **`incumbent_mean = 0.3101`**（`v_orig192` 达 `0.3139`, `+0.0037`, `2/2` 正），从反面坐实 G0 崩塌纯粹是全长度 `model_selection` 900s FP32 预热超时所致。

### 3.4 `v42_25ff9a3_mc2_mode_a_cpu_c12`（`evo:80aa4779a21f`）— RUNNING G6，首个 3 活跃模块大跨步

- **运行概况**：V42 `25ff9a3`（`29ef681eb20a`），`8 vCPU / 51.0 GiB / c=12 / ri=0`，`4.48h`（`650` 事件，`45` 智能体回合 + `36` FT，`0` TO / `1` TLA 重试 `#175` / `0` infra / `0` starved，`exposures=0`）。
- **逐代轨迹**：`G0` (`0.2522`, `0` TO) → `Boot 1` (`260b9699`, 1 步毕业 `0.2780`) → **`G1a ★`** (`260b9699`, `#279`: `0.2837`, `Δ=+0.03147`, CI `[+0.00819,+0.06181]`, `4/4` 正, `98.21%/97.50%/0%`) → `G2` 双候选未过 CI（G2a `ep:c71bc770` 命中 1/3,360 次 `pre_clip_bounds` 违约 `#583`；G2b 解锁快通） → `G3` (`9468db40` `0.2829`；`2f8cb760` 留存 root 只读僵尸桩 `modules/residual_booster`) → `G4`（**`#626` 首次实证实跑 V42 无致盲 `REFUTE exp-evidence_gate` [`LOCAL_TO_HIDDEN_ILLUSION: 2`]**） → **`G5b ★` (`7e40fe23`, `#646/#647`, FT `35.0s`)**：单代跃升 `0.2780 →` **`0.2993`**（`Δ=+0.02132`, 97.5% CI `[+0.01336,+0.03978]`, `98.44%/97.73%/0%`, **`4/4` 全正**：`b1 +0.0356, B1A +0.0179, b2 +0.0151, B2A +0.0167`），并成功组合 **3 个真实活跃且通过契约测试的模块（合计 `283L`）**：`panel_discovery (183L)` + `resid_boost (64L)` + `act_path (36L)`。
- **实锤 V42 缺陷**：`scaffold_module` root 权限只读（`#292,#598,#632` → **RC-B**）；`schema_token_hardcoding` 误报内部字典键/属性 `"inoc"`（`#295,#296,#600,#619,#641` → **RC-F**）；Cell 4 横幅仍印 `V41`（→ **PF-5**）。

### 3.5 `v42_25ff9a3_mc2_mode_b_gpu_c8`（`evo:057f3c410ae0`）— RUNNING G5，TabM 稳定增益与 3 项 Mode B P0 缺陷

- **运行概况**：V42 `25ff9a3`（`29ef681eb20a`），`NVIDIA L4 22.03 GiB (sm_89, bf16=True) / c=8 / ri=0`，`8.53h`（`1,042` 事件，`84` 智能体回合、**`0` 次 FT**，`0` TO / `0` TLA / `0` infra / `0` starved，`mt_s=1,191.9s`, `mt_err=0`, `exposures=0`）。
- **逐代轨迹**：`G0` (`0.2602`) → `Boot` 训练 `pooled_tabm` (`a76f0261`, 有益) 与 `pooled_dlinear` (`1b9e0c2e`, 实测退化) → `G1a` (`0.2741`, 拒) 与 `G2a` (`2e9d5e78`, `Δ=+0.02696`, CI `[-0.00269,+0.06400]`, **纯模板 `0.2794` > `seed` `0.2602`**, `100%/100%`, 未触发确定性检验而被拒，**在 `seed` 停滞 `3.7h`** → **RC-E**) → **`G3a ★`** (`8f2d3817`, `#784`, `0.2947`, `+0.03051`, `4/4` 正) → **`G4b ★`** (`31908041`, `#1037/#1038`: `0.2901 →` **`0.3038`**, `Δ=+0.01366`, 97.5% CI `[+0.00791,+0.01985]`, 纯模板 `0.3015`, **`100%/100%/0%`**, `4/4` 正：`b1 +0.0131, B1A +0.0123, b2 +0.0100, B2A +0.0192`, TabM `w=0.20`)。
- **实锤 P0/P1 缺陷**：
  1. **`forecast_tsfm_batch` HTTP 500（`All past_covariates must have same keys`）**：波及 **10 回合 / 16+ 事件**（`#575,631,647,687,707,708,733,736,742,762,813,822,865,912,993,1001,1007,1028`），每回合空耗 `154–375s` GPU，`ep:4cbec3ce #762` 递归切分触发 91 次工具报错并将分数拉低 `0.2584 → 0.2414`（→ **PF-1**）。
  2. **`use_raw_history=True` 分段面板平台塌陷与稀释探针倒挂**：`ep:798b23a8 #686` 中 `use_raw_history=True` 将 `chronos3_cov` 拉崩至 **`-0.0369` 且稀释探针符号倒挂（`+`）**，改用 `use_raw_history=False` 立即恢复 **`+0.2728` 独立 / `+0.3202` 融合（`+0.0416`, `14/14` 探针）**；`ep:1586866b #995` 跨两版代码命中陈旧预热缓存返回完全相同的 `0.1625`（切换后恢复 `0.2744`）（→ **RC-A**）。
  3. **样板模块误获计分**：G4b `modules/transfer_transform/impl.py` 因 root 只读保持未改动的 14 行 `scaffold_module` 样板，仅被以 `shrink=1.0` 当 `np.mean` 调用，却获 `#1037` `verified_predictor_modules_added=1` 与 `#1041` `MARK_ABSORBED`（→ **RC-B**）。

### 3.6 `v42_25ff9a3_gh1_mode_a_cpu_c12`（`evo:e426b4e58e8b`）— RUNNING G2 S2，强冷启动与 659 步死循环

- **运行概况**：V42 `25ff9a3`（`29ef681eb20a`），`8 vCPU / 51.0 GiB / c=12 / ri=0`，`4.51h`（`529` 事件，`35` 回合：`34` 完 / `1` token 耗尽 / `0` TLA / `0` infra / `0` starved，`0` 采纳，`exposures=0`）。
- **逐代轨迹**：`G0` (`0.1832`, `pr 97.5%`, `ep:d7549035` 含 `0.76%` 湿空气诊断违约) → `Boot 1→3` 毕业 (`615be7623aa3`, 纯模板 **`0.2084`**, `8/8` 正, `100%/100%/0%`) → `G1` 全评：`0.2266` vs 池化 `seed` `0.1756`（`Δ=+0.0511`, CI `[+0.0207,+0.0884]`, **`7/8` 任务正**, **`100%/100%/0%`** vs `seed` `95.7%/94.6%/0.76%`），却在 `#507` 仅因单任务 `TheAutomators`（`0.3312` vs `0.3631`, `Δ=-0.03194` 超 `task_cap=0.03` 仅 `0.0019`，且复用 `seed` 含 `0.76%` 违约回合）遭否决（→ **RC-E**）→ `G2 S1` (`#525`) `r1c` (`a0cac186`, `2.7×` 推理加速 `24.3ms→9.1ms`) 达 4 任务 FT **`0.2129`** (`4/4` 正)，S2 `synth` 局部 `0.2896`。
- **实锤缺陷**：`ep:9df3cc764901` (`#410..#495`) 执行 **`659` 次 `bash` / `655` 次 LLM 调用**、烧毁 **`58.56M` 总 / `6.01M` 计费 tokens**（占 G1 43%）与 `33.6m`、`0` 次评估仍未触发 `tool_loop_aborted`（→ **RC-D**）；`g1a` (`NONLINEAR=False`) 死代码在 `#511` 污染 `exp-gbdt` 标签，且 `_unit_class(unit)` 虽通过列名置换不变性（`diff=0.0`）仍每候选刷出 26–32 条 `schema_token_hardcoding` 误报（→ **RC-F**）；`0` 模块并直接改写 `template/ecotk/models.py +9/-1`（`#524`）。

### 3.7 `v42_25ff9a3_gh1_mode_b_gpu_c8`（`evo:b31b92bcc704`）— RUNNING G2 40/40，V42 T4 FP16 验真与 2-vCPU 抖动

- **运行概况**：V42 `25ff9a3`（`29ef681eb20a`），**`2 vCPU / 12.7 GiB / Tesla T4 (14.56 GiB, sm_75, bf16=false)` / `c=8` / `ri=0`**，`12.82h`（`702` 事件，`86` 回合：**`55` 完 / `29` `wall_timeout` / `2` TLA**，`18` 重试，`0` infra / `0` starved / `0` 真实 OOM [`#337` 仅匹配 `"headroom"`]，`exposures=0`）。
- **正面突破**：① **V42 T4 FP16 修复获实跑验证**——全部 `805` 计分 + `1,000+` 本地 CUDA TSFM 调用录得 **`0` `model_tool_errors`、`0` `WarmupCircuitBreakerOpen`**（对照 V40 同卡 `86,595` 报错 / 13 次熔断）；`ep:bd29a253` 缓存命中后 225 步 Chronos-3-small 仅用 `23.6s` 即录得 `+0.0870` WF 增益（`0.3795` uq），`ep:ee731cd8` 计分 `0.1809`（`175.5s` `mt_s`）；② `G1 ★` (`0ed1f330`, `#396`) 采纳 **`0.2217`**（纯模板 `0.2095`, `Δ=+0.0984`, CI `[+0.0170,+0.2555]`, `100%/100%/0%`）；③ `G2` 决赛 `f2c3f70f`（S2 FT `0.2519`, `+0.0136`, `4/4` 正）40/40 回合已完结，实时 8 任务均分 **`0.2288`** vs 在任 `0.2145`（**`Δ=+0.0143`, `8/8` 全正**），待 `candidate_compared`。
- **实锤系统性缺陷**：① **2-vCPU 配 `c=8` 严重过载**：`load1` 中位 `3.52`/峰值 `11.40`（5.7× 过载），`31/86` 回合失败（`36.0%`），浪费 `18.26/45.97` 智能体小时（`39.7%`）与 `69.5M/236.8M` tokens（`29.3%`），`GPU>0%` 仅 `11.0%`（均值 `5.1%`），`3/5` Evolver 超时（`#201,#405,#413`），单次快筛 `507.6–973.1s`，`b1b` 死于 `360s` 终检上限（→ **PF-4**）；② **3/3 `modules/` 均为未改动 14L 样板桩**（`#406,#414,#416`），决赛 `f2c3f70f` `0/19` 调用（→ **RC-B**）；③ **Track-2 制品 `675343415a3f` 硬编码全部温室列名**（`STATE_SLOTS/FUTURE_SLOTS/TARGET_SLOTS`）仍通过 `safe_for_inference=True`（`#411`），S2 退化 `-0.0146`（→ **RC-C**）；④ **`tabpfn==10.5.0` 离线 `TabPFNLicenseError` (`#404`)** + `#190` `weights_sandbox_only` 自相矛盾 + `host_catalog_hf_fallback` 符号链接统计 `size_bytes=0, files_count=0`（→ **PF-2**）；⑤ Chronos 冷预热局部超时 `438.8s`（`#456`）、`ep:1a02b525` 通过快评后静默丢弃棘轮（`#629/#655`）与 3/3 Chronos 回合触发 `quadratic_probe fit_timeout`（`#518,#616,#629`）（→ **PF-3**）。

---

## 4. 三分法去重与根因归类矩阵（对照 `HEAD faa40e3`）

### 4.1 桶 1：`ALREADY_FIXED_IN_HEAD`（`AF-1..AF-5`，已验证闭环，严禁重复修复）

| 编号 | 实跑现象与证据（Run / Seq） | 发生队列 | 闭合提交与 `HEAD` (`faa40e3`) 验证位置 | 复核状态 |
| :---: | --- | :---: | --- | --- |
| **AF-1** | V40 T4 FP32 崩塌、未分块 900s 预热 + 120s 熔断死循环、静默 `sc_st="ok"` 污染、`TAC 2022.8s` 越界（`v40_gh1_b #861..#921`：`86,595` `mt_err`, 13 熔断, 8/8 探针失败） | V40 (`868a1f9`) | V42 `f1ea3a6`/`2829483` + `faa40e3`: `worker_main.py:1815-1856`, `broker.py:85-86,6256,6782-7100`, `judge.py:1539-1570,1848`, `loop.py:455,11241` | `v42_gh1_b` 同卡实证 `0` `mt_err` / `0` 熔断（残余局部探针/棘轮归入 PF-3）。 |
| **AF-2** | V40 `seed==final` 破损留出与缺失父 `.npz` 死锁（`v40_mc2_b #1107`：`4× predictions_unavailable`） | V40 (`868a1f9`) | V42 `2829483`/`f9aaa16`: `verify.py:579,1941-1990`, `service.py:2274` | 已由 `test_v42_rollover_holdout.py` 闭环验证。 |
| **AF-3** | V40 Evolver `infra_failed` 73 分钟停顿拉伸（`v40_mc2_b #749`：`4375.3s`） | V40 (`868a1f9`) | V42 `2829483`/`f9aaa16`: `gateway.py:111`, `loop.py:294,12587-12615` | 已闭环且守恒 `INV-10` 回合补偿上限。 |
| **AF-4** | V40 经验手册致盲（`v40_mc2_b` `0/4` `playbook_updated`） | V40 (`868a1f9`) | V42 `27f62d4`: `experience.py:2919`, `playbook.py:238,265,655,1845` | 全部 3 路完结轮次的 V42 实跑均已验证触发（`#626 REFUTE`, `#511`, `#399`）。 |
| **AF-5** | 按设计生效的防御与上游瞬断自愈（`v40_mc2_a #121` 不变性拦截、TLA 重试、`moirai`/`granite-tsfm` ABI 拦截、符号干跑拒收、`v42_mc2_a #583` 单次越界捕捉、SSL/180s 空闲 100% 补偿） | V40 / V42 | V35–V42 既有守卫（`gateway.py`, `acquire.py`, `module_runner.py`, `policy_contract.py`） | 零缺陷，均准确触发并干净恢复。 |

### 4.2 桶 2：`PARTIALLY_FIXED_OR_REGRESSED_IN_HEAD`（`PF-1..PF-5`，`faa40e3` 漏口 / 同步缺口 → V43 闭合）

| 编号 | 级别 | 实跑证据（Run / Seq） | `HEAD` (`faa40e3`) 残余根因 | V43 第一性原理闭合方案（工作流） |
| :---: | :---: | --- | --- | --- |
| **PF-1** | **P0** | `v42_mc2_b` **10 回合 / 16+ 事件** HTTP 500 `All past_covariates must have same keys`（`#575..#1028`, `ep:4cbec3ce #762` 91 错） | `faa40e3` 将上限升至 32，但 `worker_main.py:2983-3156` 逐起点协变量筛选 + 100%-NaN 省略仍向 Chronos `predict_quantiles` 传入异构键批 | **WS-1**：Chronos 分支按 `(past_keys, fut_keys)` 精确签名分组推理后散射回原索引（对齐 TiRex-2 模式，守恒 `INV-1` 零跨起点耦合）。 |
| **PF-2** | **P0** | `v42_gh1_b #190` `weights_sandbox_only` 矛盾、`#404` `TabPFNLicenseError`、`host_catalog_hf_fallback` `size_bytes=0, files_count=0` | `catalog.py:291` 缺 `repo_id`、`worker_main.py:5358,5388` 跳过符号链接且后置 `model_path`、`sandbox_py.py` 缺离线环境变量、`broker.py:5475` `lstat+S_ISREG` 跳过 HF 符号链接 | **WS-1 + WS-3**：补齐 `tabpfn_v2` `repo_id` 与 `evolver.py` SSoT 查询；离线优先本地 `.ckpt`（兼容受限符号链接）并向 `sandbox_py`/`ecogym_train_sdk` 导出路径；HF 快照按去重 `(st_dev, st_ino)` 统计真实体积。 |
| **PF-3** | **P0/P1** | `v42_gh1_b #456,#518,#591,#616,#629,#655`（Chronos 冷预热 `438.8s`、3/3 `quadratic_probe fit_timeout`、`ep:1a02b525` 静默丢棘轮） | `faa40e3` 已修 T4 `including_emulation=False`（未部署），但 `judge.py:2390` 30s `fit_seconds` 计入 `model_tool_seconds`，且 `tools.py`/`runner.py` 棘轮升级宽限过紧且无日志 | **WS-2**：`quadratic_probe` 仅对纯 Python 拟合施加 `30s` 上限（Mode B 总墙钟封顶 `90s`）；Mode B `upgrade_ratchet_eval` 宽限提至 `180s` 并在 `episode_finished` 记录 `ratchet_upgrade_outcome`。 |
| **PF-4** | **P1** | `v42_gh1_b` 2 vCPU + `c=8` 致 `36.0%` 回合失败、`89%` GPU 闲置、`3/5` Evolver 超时、`b1b` 死于 `360s` 终检 | `loop.py:302` 仅看 GPU 档位且仅在滚动 `ri>=1` 降级生效，忽视 `cpu_count`/`ram_gb` 与新跑 `ri=0`；Colab Cell 3 硬编码 `c=8` | **WS-4 + WS-3 + WS-5**：新增 `recommend_hardware_concurrency` 综合 `cpu_count`/`ram_gb`/`gpu_tier` 约束新跑与滚动并发（可由 `ECOGYM_FORCE_CONCURRENCY=1` 覆写）；低核主机平滑扩展终检超时（`360s→540s`）并同步 Colab Cell 3/4。 |
| **PF-5** | **P1** | `v40_mc2_a` 空转 `6.01h` CPU、`v40_mc2_b` 空转 `2.53h` L4；全部 4 路 V42 Cell 4 横幅仍印 `V41`；`colab/` 滞后 `faa40e3` | `POST_FINISH_HOLD_HOURS = 6.0` 且 Cell 4 硬编码 `"V41"` 字符串，未同步 `faa40e3` + V43 | **WS-5**：默认收官宽限降至 `0.25h`（15m，环境变量可配）并释放空闲 GPU 模型；`build_colab_release.py` 动态同步版本号并打包发行 `v43`。 |

### 4.3 桶 3：`GENUINE_UNRESOLVED_ROOT_CAUSE_IN_HEAD`（`RC-A..RC-G`，首次定位的架构根因 → V43 闭合）

| 编号 | 级别 | 实跑证据（Run / Seq） | 精确源码根因（`HEAD faa40e3`） | V43 第一性原理闭合方案（工作流） |
| :---: | :---: | --- | --- | --- |
| **RC-A** | **P0** | `v42_mc2_b #686` (`-0.0369` 稀释符号倒挂 vs `+0.2728`), `#995` (`0.1625` 僵死缓存 vs `0.2744`), `v40_mc2_b #881` | `broker.py:2001-2065` 稠密/稀疏窗口对 15 天分段面板填补 ~497 行前置 `NaN` 却**从不输出 `valid_lengths`**，导致 `worker_main.py:3021-3115` 将 497 行填成常数中位数平台污染注意力并反转反事实梯度 | **WS-1**：输出精确活跃段 `valid_lengths` 并透传至 `warmup_stage_tsfm`/`warmup_probe_tsfm`/批量推理，同时隔离自定义 `future` 缓存键并将 `tsfm_prep_version` 升至 `10/11/12` 淘汰旧缓存。 |
| **RC-B** | **P0** | **4/7 路实跑**：`v40_mc2_a #666`, `v42_mc2_a #292,#598,#632`, `v42_mc2_b 31908041 #1037`, `v42_gh1_b #406,#414,#416` | 宿主 `root` 调用 `scaffold_module`/`reset_candidate` 写入 root 只读文件致沙箱 `Permission denied`；`modules.py`/`evolver.py`/`loop.py` 放行并计分未改动 14L 样板与零调用死模块；`evolver.py:16105` 将纯 `pareto_modularize` 判重拦截 | **WS-3 + WS-4**：新增 `_sync_workspace_ownership` 对齐宿主写入归属；导出 AST 归一化 `is_scaffold_boilerplate_impl`，在 `_inspect` 硬拒样板与未导入预测模块并在 `loop.py` 封堵计分；豁免已验真 `pareto_modularize` 的 `sig==ref_sig` 判重。 |
| **RC-C** | **P0** | `v42_gh1_b #411`（Track-2 制品 `675343415a3f` 硬编码全套温室列名，S2 退化 `-0.0146`） | `evolver.py:26833,27303` 仅对 `clean_name` 检查禁用词，未对 `trainer_source.py` / `model_def.py` 做静态纯净度与黑盒列名置换不变性检验 | **WS-3**：在 `dry_run_custom_trainer` 与 `train_standalone_model` 强制执行双文件纯净度检查 + 双射列名置换黑盒检验（`max_abs_diff <= 1e-6`），不通过即闭环拒收（`safe_for_inference=False`）。 |
| **RC-D** | **P0** | `v42_gh1_a #410..#495`（`ep:9df3cc76` 659 次 bash、58.56M tokens、`0` 评估未熔断） | `gateway.py:1938-2085` `_ToolLoopBreaker` 仅抓完全相同的重复签名，微调 shell 命令即可无限绕过 | **WS-2**：新增严格外生零进展 shell 轮次熔断（`30/45` 轮升级警告，无评估回合满 `60` 轮硬中止 `zero_progress_shell_loop`，已评估/进化器放宽至 `120` 轮，守恒 `INV-10`）。 |
| **RC-E** | **P1** | `v42_mc2_b #365,#547`（G2a `tpl 0.2794` 仍卡 `seed` `3.7h`、`0` FT）；`v42_gh1_a #507`（`7/8` 正、`100%/0%` 被含 `0.76%` 违约的复用 `seed` 否决） | `loop.py:8491` 对 `seed` 无条件禁用确定性逃逸；`suite.py:1318+` `task_cap` 未排除含诊断违约的复用 `seed` 回合 | **WS-4**：① 确定性候选模板与 `seed` 随机智能体回合做 80/20 Bonferroni 拆分官方配对检验（`deterministic_template_beats_seed_agent`，经 300 次 MC 验证 `INV-8` FWER `≤ 0.05` & `INV-3` 尺度不变）；② 零违约候选仅在 `task_cap` 检验中排除含诊断违约的在任回合（主套件 `Δ`/CI 完全不变）。 |
| **RC-F** | **P1** | `v42_gh1_a #272..#524`（单位串 26–32× 误报）、`#511`（`NONLINEAR=False` 误标 `exp-gbdt`）；`v42_mc2_a/b`（`"inoc"`/`"rich"` 误报） | `antipatch.py:800-865` 对内部字典/属性/单位函数误用 4 字符词干匹配且未结合不变性探针结果；`experience.py` 未裁剪常量关闭死分支 | **WS-3**：收窄 `antipatch.py` 上下文并在列名置换严格通过（`diff <= 1e-7`）时抑制 `schema_token_hardcoding`；`experience.py` 解析模块级布尔常量裁剪死分支与未引用导入。 |
| **RC-G** | **P1** | `v40_mc2_a` **5 回合 / 12 事件**（G9 VOI + 3/4 留出 `B2_OOD_B` 广播崩溃） | `tools.py` 本地门槛 `0.003` 拒收 `Δ=0` 纯崩溃修复，且 `evidence.py` `triage.md` 未汇总在任运行异常 | **WS-2 + WS-3**：`tools.py` 新增 `error_elimination_tiebreak`（`start_errors > 0` 且错误严格减少、非退化 `Δ >= -1e-4`、全覆盖/探针不降时采纳）；`evidence.py` 在 `triage.md` 汇总白名单在任异常类别。 |

---

## 5. SQLite 验真正面突破与科学可比性守则

1. **已完结 + 独立留出 PASS ✅（可直接晋升至 `README.md` 主表）**：
   - **`v40_868a1f9_mc2_mode_a_cpu_c12`（`evo:6acc1bd3205b` / `1c6b0d12`）**：完整跑满 `10/10` 代（`7` 采纳，训 `0.2243 → 0.3124`），首次实跑完成 `pareto_modularize`（抽取 `319L` 真实活跃 `modules/segment_layout/impl.py`，主模板 `640L → 423L` `-33.9%` 原始行 / `-35.3%` 非空行），并在 **`R=[4,4]` 独立未见留出验收全线通过 ✅**（`#904`：`0.2806 → 0.3172`，`Δ = +0.0366`，95% CI `[+0.0093, +0.0571]`，**`100.0%` 探针 `30/30`、`100.0%` AC `21/21`、`0.0%` 违约、`15/15` 格全正**），创最新 `ecogym.loaders/6`（`V35–V40`）**`B1_OOD_B` 新纪录 `0.3689`**（`Δ = +0.0497`，CI `[+0.0266, +0.0811]`，超越 V39 Mode B L4 `0.3534`、V40 Mode B `R=4` `0.3578` 与 V39 Mode A `0.3485`）。
   - *严格可比性透明声明*：V34 Mode A（`8142e490`）在同划分 OOD 留出上仍保持总体均值 `0.3355` 与 `B1_OOD_B 0.3820` 历史峰值；V40 Mode A 为最新 `loaders/6` 下首个 `R=[4,4]` `100%/100%` 含真实 `modules/` 的留出通过版本，其 `B2_OOD_B 0.2655` 受 3/4 复本潜伏 `(32,)(33,)` 广播异常拖累（已在 V43 RC-G 闭合）。
2. **V42 在跑里程碑（明确标注 `RUNNING` · `exposures=0`，严禁替代已完结 V39 留出冠军）**：
   - `v42_mc2_mode_a` G5b（`7e40fe23`）：单代 FT `+0.02132` 跃升至 `0.2993`（`4/4` 正，`98.44%/97.73%/0%`），实现**首个 3 活跃模块组合（`283L`）**并实证 V42 经验手册无致盲 `REFUTE`（`#626`）。
   - `v42_mc2_mode_b` G4b（`31908041`）：全智能体 `0.3038`（`+0.01366`，纯模板 `0.3015`，`100%/100%/0%`，`4/4` 正，TabM `w=0.20` 稳定提分）。
   - `v42_gh1_mode_b`（`evo:b31b92bcc704`）：同款 Tesla T4 实跑证明 V42 FP16 修复达成 **`0` `model_tool_errors` / `0` 熔断**；G1 采纳 `0.2217`（`+0.0984`, `100%/100%`），G2 40/40 回合实时均分 `0.2288`（`8/8` 正）。
   - `v42_gh1_mode_a`（`evo:e426b4e58e8b`）：单代冷启动达 `0.2084` 纯模板 / `0.2266` 智能体（`7/8` 正，`100%/100%`），G2 `r1c` 实现无损 `2.7×` 流式加速（`0.2129`）。

---

## 6. V43 五条文件隔离工作流闭环总表（严守 `INV-1..INV-10`）

| 工作流 | 闭合根因 | 核心修改文件 | 关键不变量守恒 |
| --- | --- | --- | --- |
| **WS-1 · Mode B TSFM 与获取** | `PF-1`, `RC-A`, `PF-2` | `episodes/models/{worker_main,broker,catalog,sandbox_py,client_shim}.py`, `tests/ecogym/test_v43_ws1_tsfm_batch_segment_tabpfn.py` | `INV-1` 零跨起点泄漏、`INV-2` 零领域硬编码、缓存 `10/11/12` 隔离、离线零外网。 |
| **WS-2 · 运行时循环、探针与棘轮** | `RC-D`, `PF-3`, `RC-G` | `episodes/{gateway,judge,tools,runner}.py`, `tests/ecogym/test_v43_ws2_runtime_loop_ratchet_probe.py` | `INV-10` 纯外生循环熔断（不读隐藏分）、`0.003` 常规反噪门槛零放松。 |
| **WS-3 · 模块所有权、Track-2 与反补丁** | `RC-B`, `RC-C`, `PF-2`, `RC-F`, `RC-G`, `PF-4` | `harness/modules.py`, `evolution/{evolver,antipatch,experience,evidence}.py`, `tests/ecogym/test_v43_ws3_modules_antipatch_custom_invariance.py` | 12 层单向依赖（L7→L9）、`INV-2` 封堵自定义模型硬编码、零隐藏文本泄漏。 |
| **WS-4 · 硬件并发、`seed` 逃逸与计分守卫** | `PF-4`, `RC-E`, `RC-B` | `evolution/loop.py`, `service.py`, `evaluation/{suite,gates}.py`, `tests/ecogym/test_v43_ws4_hw_concurrency_seed_escape.py` | `INV-8` 蒙特卡洛零假设 FWER `≤ 0.05`、`INV-3` 尺度不变、`INV-9` 赢家诅咒守卫。 |
| **WS-5 · Colab V43 发行与主线文档** | `PF-5` + 文档同步 | `colab/*.ipynb`, `scripts/build_colab_release.py`, `README.md`, `docs/technical-appendix.md`, `CHANGELOG.md`, 本报告 | 确定性 `EXPECTED_SRC_SHA`（`d3c2595cc91e`）同步、`0.25h` 保活宽限、空闲 GPU 回收、`3,100` 项实测全绿与严格同口径声明。 |
