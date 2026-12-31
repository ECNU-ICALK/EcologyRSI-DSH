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

---

## 7. Round-2 `10:12Z`（`+3.34h`）增量法医审计与 V44 根因闭环

> **增量审计口径与快照时间**：本节覆盖 Round-1 快照（`2026-12-31 06:51Z`）之后 **`+3.34h`** 至 **`2026-12-31 10:12:10Z`（`jiezhousmile`）/ `10:12:19Z`（`zhinsist`）** 的双 Google Drive 账号全量增量扫描，全部只读读取（`sqlite3 mode=ro&immutable=1`），4 份新增写入的 `ledger.sqlite3` 均通过 `PRAGMA quick_check = [('ok',)]`。
> **部署边界核实（严禁混同队列）**：截至 `10:12Z`，两账号下均存在 **0 路 V43（`0e8a2ad`, `d3c2595cc91e`）运行、0 路新续滚（`ri>=1`）、0 路 Lake1 活跃运行、0 次新 `holdout_verified` 通过**；3 路 V40（`v40_mc2_a/b`, `v40_gh1_b`）及全部 V39 运行在 `06:51Z` 后零写入；**仅 4 路 V42（`25ff9a3`, `EXPECTED_SRC_SHA = 29ef681eb20a`）持续产生新事件**。因此主 `README.md` 已完结独立留出冠军表严格保持零变动，所有 V42 进展严格标注 `RUNNING` / `LIVE HOLDOUT (pending)`。

### 7.1 `06:51Z → 10:12Z` 4 路更新 V42 实跑增量总览表

| # | 账号 | 运行别名 / `run_id` | 套件 · 模式 · 硬件（`c`） | 进度演进（`06:51Z → 10:12Z`） | 训练集分数增量（`06:51Z → 10:12Z`） | 留出状态（`exposures`） | Round-2 核心里程碑与新暴露根因 |
| :-: | --- | --- | --- | --- | --- | --- | --- |
| **1** | `jiezhousmile` | **`v42_25ff9a3_mc2_mode_a_cpu_c12`**<br>`evo:80aa4779a21f` | `mc@2` · Mode A · 8 vCPU 51G (`c=12`) | `G6 (#650)` → **`G10 在跑 (#784, +134)`**（`7.82h`, `ad 2→3`, `ft 36→84`, `51.22M` 计费 tok, `0` TO/infra） | `0.2993 →` **`0.3056`**（**G6b `eab57556` 经 `pareto_modularize` 采纳，`Δ=+0.00625`，CI `[-0.00071,+0.01161]`，`4/4` 正，`98.44%/97.73%/0%`**） | `RUNNING` (`0`) | **5 真实活跃 `modules/`（`570L`, `pred 715→614L`）**经 G9 VOI `#758` 验真 `5/5` 活跃；`pareto_modularize` 判重拦截连撞 3 代（`#654..#692`）+ 跨层门控失配 + `scikit-learn` 拒收（`PF2-3`）；G9 VOI 暴露 3 项潜伏缺陷（`#732,#733,#750`, `NR-7b`）。 |
| **2** | `jiezhousmile` | **`v42_25ff9a3_mc2_mode_b_gpu_c8`**<br>`evo:057f3c410ae0` | `mc@2` · Mode B · L4 22.49G (`c=8`) | `G5 (#1042)` → **`G9 在跑 (#1106, +64)`**（`12.01h`, `ad 2→2`, **`ft 0→48`**, `arts 2→7`, `62.61M` 计费 tok, `0` TO） | 持平 **`0.3015`** FT / `0.3038` 回合（`31908041`；G5–G8 `0` 采纳；G8a/b 消融证实 TabM 对 `B2A` 仍有益） | `RUNNING` (`0`) | **P0** 宿主机未挂载 HF 缓存 0 字节桩导致离线 Chronos-2 `OSError`（`#1088`, `PF2-1`）+ 自定义训练器错序导致 `zeroshot_finite_rate=0.0` 与假 `dead_end`（`#1090,#1094`, `NR-7a`）；**P0** 3 个短面板序列网（`pre→uq` 掉 `+0.118..+0.125`）获 `safe=True` 却 **12/12 隐藏任务全退化**（`PF2-2`）；误反驳 `exp-control_monotonicity`（`NR-3`）；`2.43 IPC/origin`（`NR-4`）；`"event"` 误报（`PF2-4`）；`98%/0.9928` 克隆绕过（`PF2-5`）。 |
| **3** | `zhinsist` | **`v42_25ff9a3_gh1_mode_a_cpu_c12`**<br>`evo:e426b4e58e8b` | `gh@1` · Mode A · 8 vCPU 51G (`c=12`) | `G2 S2 (#529)` → **`G3 全评在跑 (#1072, +543)`**（`7.85h`, `ad 0→1`, `65.09M` 计费 tok, **`38/38` 新完回合 & `6/6` 进化器 100% 洁净**） | `0.1679 →` **`0.22561`**（**G2 `d6647221` 采纳，`Δ=+0.05775`，CI `[+0.02102,+0.10448]`，`9/9` 格正，纯模板 `0.2126`，`100%/100%/0%`**） | `RUNNING` (`0`) | **温室首批零硬编码真实 `modules/`**（`vpd_physical_closure 71L`, `feature_semantics 373L`, `pred 687→422L` `-38.6%`）；`beam_parent=g1a` 将在任 `13L` `lessons.md` 抹回 `3L` 空占位且判 `trivial_doc_edit=True`（`#1032`, `NR-2`）；`hooks/audit_submission.py` 双契约致 5 连败（`#767`, `NR-5`）；`variants/modules/*/contract_test.py` 误报临时脚本（`#765`, `NR-6`）。 |
| **4** | `zhinsist` | **`v42_25ff9a3_gh1_mode_b_gpu_c8`**<br>`evo:b31b92bcc704` | `gh@1` · Mode B · **2 vCPU 12.7G T4** (`c=8`) | `G2 40/40 (#702)` → **`evolve_finished (#728, ad=2)` → 在线留出 (`#768, +66`)**（`16.14h`, `39.68M` 计费 tok, **`0` `mt_err`/熔断/OOM**） | `0.21445 →` **`0.23084`**（**G2 `f2c3f70f` 采纳，`Δ=+0.01639`，CI `[+0.00558,+0.02605]`，`8/8` 任务正，纯模板 `0.2227`，`100%/100%/0%`**） | **LIVE (`10` exp)**：`2/8` `seed` 完（`Sonoma 0.2564`, `Automatoes 0.2783`），`0/8` 决赛得分，`0` `holdout_verified` | **P0 全新 V43 实存漏洞（`NR-1`）**：`#720` 因 `evolver.py:10552` 读取不存在的 `model_context.capabilities` 误报 `ecogym_models_missing_package`，在 G3 锁死全部预装 Chronos TSFM；G3 `4/5` 进化器超时（总 `7/10`）、`GPU>0%` 仅 `2.1%`、`#728` 剩 `8.34h` 过早收官、`#708` 样板桩误授 `exp-code_capability_module`（`AF2-1/AF2-2`）。 |

### 7.2 4 路更新 V42 实跑逐路增量法医明细

#### 7.2.1 `v42_25ff9a3_mc2_mode_a_cpu_c12`（`evo:80aa4779a21f`，`seq 650 → 784`）
- **G6–G10 逐代进展（`0` TO / `0` infra / `0` TLA / `0` viol）**：
  - **G6b ★（`eab57556641b`, `#657,#662,#663`）经 `pareto_modularize`（`vmod=2`）正式采纳**：FT 确定性分数由 `0.29930 →` **`0.30556`**（**`Δ = +0.00625`**, 97.5% CI `[-0.00071, +0.01161]`, **`4/4` 全正**：`b1 0.2959 [+0.0025]`, `B1A 0.2503 [+0.0073]`, `b2 0.3117 [+0.0071]`, `B2A 0.3643 [+0.0081]`; `h=1 +0.00322, h=2 +0.00659, h=3 +0.00896`; **`98.44%` Pr / `97.73%` AC / `0%` viol**），尽管本地冒烟曾录得 `-0.0059`。构建出当前全仓最强的 **5 个真实活跃且经契约测试的 `scope="predictor"` 模块（`570L` 实现 + `174L` 测试）**：`well_state (207L)`、`panel_discovery (183L)`、`knn_resid (80L)`、`resid_boost (64L)`、`act_path (36L)`，将 `predictor.py` 由 `715L` 压至 `614L`（`-101L`）。
  - **G7–G9 演进与 VOI 复探**：G7a（`fa8262d9`, `+0.00017`, `spd=0.4059`, `614→522L -92L [-14.98%]`, 抽取 `+258L` 模块却以 `0.02%` 差错失 `gates.py` 门槛）与 G7b（`67ddc3ae`, `-0.00067`, `spd=0.3584`）被拒；G8a（`0e806e01`, `+0.00018`, `INEFFECTIVE_NOOP`）与 G8b（`7534e658`, `+0.00023`, `#701 REFUTE exp-residual_dynamics`）被拒；**G9 VOI 复探（`#702..#758`, 4 回合）**得分 `0.30542`（`mean_over=-0.000135`，保持快通），实证 **`5/5` 模块在 4/4 回合全部活跃（`predictor_modules_used=1, errors={}`）**；G9a（`6ba02218`, `0.0` CV 归零）与 G9b（`56ceca71`, `mlp_resid 88L`, `+0.00071`, 严正 CI `[+0.00001,+0.00134]`, `spd=0.594`）因 `below_practical_delta` 被拒；G10（`#778..#784`）正在快筛中。
- **新暴露摩擦与潜伏缺陷**：① **连撞 3 代 `pareto_modularize` vs `duplicate` 硬拦截（`#654,#655,#671,#692`）**迫使 G6b 在 `knn_resid` 人为硬编码 `best_w >= 0.2` 逃逸判重，且暴露 `evolver.py` vs `gates.py` `new_module_lines` 跨层失配与 `module.toml` `requires` 拒收 `scikit-learn`（`#655` → **PF2-3**）；② **G9 VOI 暴露在任 `eab57556` 3 项潜伏缺陷**：`#732` `max_gap=0` 单日全 NaN 成像空隙切断流式孔（`ep:02f790bf8d8b` 修复至 `gap<=2` 本地 `+0.0337` / 隐藏 `+0.0024` 达 `0.3141`）、`#750` `panel_discovery.detect_inoc` 并列值错配忽视 `spec['target_covariate_pairings']`、`#733` CV 与 `forecast()` 公式不一致（→ **NR-7b**）；③ `calibration_pre` `-0.0865` 拦下干净岛 KNN（`#769` — 属必要防过拟合守卫，**NR-7c** 严禁放松）及 3 次快筛代码报错（`#685,#780,#782`, `2.6–6.0s` 捕获）。

#### 7.2.2 `v42_25ff9a3_mc2_mode_b_gpu_c8`（`evo:057f3c410ae0`，`seq 1042 → 1106`）
- **G5–G9 进展（快通解锁 `ft 0→48`，`0` 采纳，新增 5 项 Mode B 制品 `arts 2→7`）**：
  - G5–G8 全部走快通（每代耗时由 G4 `162m` 降至 `36–49m`，`100%/100%/0%`，`0` TO / `0` CUDA 错误，仅 G5 1 次补偿 SSL `31.4s` `#1049`），但在任维持 G4b `31908041`（`0.3015` FT / `0.3038` 回合）；G8a（`4ce120fe`, `-0.00366`）与 G8b（`4c2bd2e0`, 去 TabM `-0.00391`）消融证实 TabM `a76f0261`（`w=0.20`）对 `B2_OOD_A` 仍有真实正向贡献（`0.3517` vs `0.3483`）。G9（`#1105,#1106`）正在探索分段数渐进 ExtraTrees。
- **新暴露系统性 P0/P1 根因**：
  1. **P0 短面板序列神经模型 100% 本地→隐藏期反转（`#1056..#1083` → `PF2-2`）**：3 个新训练短面板序列制品（`glv_ude_cid 9d88a823` `#1056` `pre→uq` 掉 `+0.1175`、`sciml_mirnn ce248591` `#1069` 掉 `+0.1232`、`sciml_nsmude 571840cb` `#1072` 掉 `+0.1248`，均为 `p90_segment_len=12.0, usable_windows=138, lookback 24→7`）凭借微小本地正收益（`blend_uq +0.0036..+0.0134`）全部获批 `safe_for_inference=True`（内置训练器还跳过了 `eval_with_online_adaptation`），空烧 **2 代（`75.4m`, `1.53M` tok, `678s` GPU）**并在 **12/12 隐藏任务评测全部退化**（`G6a -0.00481`, `G6b -0.00204`, `G7a -0.00567*` CI `[-0.00886,-0.00392]`, `G7b -0.00772*` CI `[-0.01417,-0.00350]`）。
  2. **P0 宿主机 HF 缓存 0 字节桩 + Chronos-2 训练器错序双故障（`#1088..#1090,#1094`, 浪费 `477.9s` GPU → `PF2-1` + `NR-7a`）**：`acquired_registry.json` 将 `host_catalog_hf_fallback` 指向未挂载进离线训练容器的 `/root/.cache/huggingface/hub/...`（`files_count=0, size_bytes=0`），首试 `679211cd`（`#1088`, `241.1s`）离线 `OSError`；重新落盘 `455.79 MB`（`#1089`）后二试 `6bb205af`（`#1090`, `236.8s`）成功加载 Chronos-2 却因 `trainer_source.py:208` 在 L220 `pipe.predict()` 前拷贝 `zs_u` + 混批多任务键 + `model_def.py:24` 路径硬编码录得 `zeroshot_finite_rate=0.0`（`uq=-0.5830`），诱发 `#1094` 误记 `dead_end`。
  3. **P1 集群**：`#1067,#1085` 误将 `exp-control_monotonicity` 反驳为 `overfit_trap`（→ **NR-3**）；`#1096,#1097` `predictor.py:705` 循环标签 `"event"` 触发 `schema_token_hardcoding`（→ **PF2-4**）；`#1077,#1078` 2 制品模板触发 `2.43 IPC/origin > 1` 假警报（→ **NR-4**）；G5 `77%`（`#1047,#1048`）与 G8 `98%` / `err_corr=0.9928`（`#1096,#1097`）近克隆兄弟绕过拦截（→ **PF2-5**）；在任慢模板 `187.8–203.8s` FT（慢于 Mode A `4.8×`）与 `798L` 单文件仍挂 14L 样板桩 `transfer_transform`。

#### 7.2.3 `v42_25ff9a3_gh1_mode_a_cpu_c12`（`evo:e426b4e58e8b`，`seq 529 → 1072`）
- **G2 突破采纳与 G3 真实模块化（后半段 `38/38` 回合 & `6/6` 进化器 100% 洁净，`0` TO / `0` TLA / `0` 违约）**：
  - **G2 ★（`d6647221f29c`, `#756/#757/#759`）正式采纳打破 `seed` 僵局**：`0.16786 →` **`0.22561`**（**`Δ = +0.05775`**, 95% CI **`[+0.02102, +0.10448]`**, `within_round=+0.0803`, **`9/9` 格全正**, `7/8` 任务显著胜 + `TheAutomators -0.0164` 落入不确定度内；纯模板 `0.0000 → 0.2126`; **`100%/100%/100%` Pr/AC/invar, `0.00%` viol**）。
  - **温室首批零硬编码真实 `modules/`（G3）**：进化器经 `mv` 绕过 V42 root 权限后产出 `42824b6d`（`vpd_physical_closure 71L` 真实 Clausius-Clapeyron 局部斜率，4/4 FT 活跃）与 **`c11c023d`（`feature_semantics 373L` 真实代码，主模板 `predictor.py` `687L → 422L` `-38.6%`，4/4 智能体回合实调 `1..2` 次 `#1031`）**。
- **新暴露根因**：① **G3 决赛 `224546cdb3f8`（`beam_parent=g1a`）将 `g2a` 积累的 `13L` `memory/lessons.md` 覆写回 `3L` 空占位符且被判 `trivial_doc_edit=True`（`#1032,#1033` → `NR-2`）**，并携带 3 个 root 只读 14L 样板桩（`#765,#869,#874` → `AF2-1`）；② `hooks/audit_submission.py`（`9f4da91a`, `103L`）未文档化进程内三参无 `stdout` 契约致进化器连续 5 轮 `check_candidate` 失败（`#767` → **NR-5**）；③ `screen_templates` 误将扁平变体 `variants/<v>/modules/<id>/contract_test.py` 判为未导入临时脚本（`#765` → **NR-6**）；④ `#760` 对死代码 `NONLINEAR=False` 仍误标 `exp-gbdt`（`AF2-3`）；⑤ 混合车道接力（`#867,#1031`：`fast_track` `224546cd +0.00817` 胜 `agent n=1` `c11c023d -0.00120` → `NR-7c`）；3 次上游空闲/SSL 瞬断（`#534/#535,#632,#769`）与 `#899` `ModuleNotFoundError` 均自愈。

#### 7.2.4 `v42_25ff9a3_gh1_mode_b_gpu_c8`（`evo:b31b92bcc704`，`seq 702 → 768`）
- **G2 全票采纳、进化完结与在线独立留出启动（16.14h T4 全程 `0` `mt_err` / `0` 熔断 / `0` OOM / `0` infra）**：
  - **G2 ★（`f2c3f70f20d4`, `#704/#705/#707`）正式采纳**：`0.21445 →` **`0.23084`**（**`Δ = +0.01639`**, 95% CI **`[+0.00558, +0.02605]`**, **`8/8` 任务全正** [`Croperators 0.2883 (+0.0320)`, `tomato@1 0.2118 (+0.0441)`, `TheAutomators 0.3461`, `DeepGreens 0.2579`, `cucumber@1 0.2306`], 纯模板 `0.2095 → 0.2227`, **`100%/100%/100%` Pr/AC/invar, `0.00%` viol**）。
  - **G3 终结与在线留出验证（`#709..#768`）**：G3 以 `relay_no_viable_candidate`（`#726,#727`，S1 `6b48ce9d +0.00455` 在 S2 塌至 `-0.01272`）结束，`#728`（`09:41:12Z`）因 `wall_clock_deadline` 收官（剩余 `30,032s = 8.34h < est_round 24,633s + verify_reserve 6,903s`）并自动启动 `R=4` 独立留出验证（`Sonoma` + `Automatoes`）；截至 `10:12Z` 累计 **`exposures = 10`**（`2/8` `seed` 完结：`Sonoma r3` **`0.2564`**、`Automatoes r2` **`0.2783`**；`6` `seed` 在跑；`2` 决赛 `f2c3f70f` `Sonoma` 于 `10:10:31Z/41Z` 刚入队，`0` `holdout_verified`）。
- **新暴露致命 P0 漏洞与历史根因印证**：
  1. **P0 全新 V43 实存漏洞（`#720` → `NR-1`）**：G3 进化器明确记录跳过全部 Chronos2/Chronos3/Chronos-Bolt（`bridge_status=ecogym_models_missing_package`），尽管 Colab Cell 2 已预装 `chronos-forecasting>=2.2` 且 G2 执行过 805 次零错 CUDA 调用。逐行代码核验坐实 V43 `HEAD`（`0e8a2ad`）中 `evolver.py:10552` 读取**全仓未定义的 `getattr(model_context, "capabilities", None)`** 且检查错误键名 `"available"`（实为 `"status" in ("ready","uncached")`），而 `list_model_tools()`（`L27129`）未传入 `caps_models`，致使所有预装伴生包 + `host_catalog_hf_fallback` 权重恒判缺包！
  2. **已在 V43 闭合项复现**：`#708` 对 `0/19` G2 + `0/32` G3 调用的 14L 死桩 `anchor_profile` 误授 `exp-code_capability_module`（`AF2-1`）；2-vCPU + `c=8` 致 G3 **`4/5` 进化器 `wall_timeout`（全运行 `7/10 = 70%`）**、`#712` 快筛 `1136.3s`、拉高 `estimated_agent_round_seconds` 至 `24,633s` 致剩 `8.34h` 过早收官，且后半段 `GPU>0%` 仅 `2.1%`（全程 `9.0%`）（`AF2-2`）。

### 7.3 Round-2 三分法去重与根因归类矩阵（对照 V43 `HEAD 0e8a2ad`）

#### 7.3.1 桶 1：`ALREADY_FIXED_IN_V43_HEAD`（`AF2-1..AF2-5`，已在 `0e8a2ad` 闭环）

| 编号 | `10:12Z` 观测现象与证据（Run / Seq） | V43 `0e8a2ad` 闭合验证 |
| :---: | --- | --- |
| **AF2-1** | `scaffold_module` root 只读权限 + 14L 样板/死模块获批与误获手册信用（`v42_gh1_a #765,#869,#874`, `224546cd`; `v42_gh1_b #708` `anchor_profile`; `v42_mc2_b` `transfer_transform`） | V43 WS-3/WS-4：`evolver.py:13866,14207,15257-15295`、`harness/modules.py`、`loop.py`（残余跨层门控失配分入 `PF2-3`）。 |
| **AF2-2** | 2-vCPU + `c=8` 超订致 G3 `4/5` 进化器超时、`1136.3s` 快筛、`2.1%` GPU 利用率与剩 `8.34h` 过早止步（`v42_gh1_b #712..#728`） | V43 WS-3/WS-4/WS-5：`recommend_hardware_concurrency`（新跑与滚动 `c<=4`）、低核终检 `540s`、Colab 硬件感知并发与空闲释放。 |
| **AF2-3** | 死代码 `exp-gbdt`（`NONLINEAR=False`）在 G2 手册误判 `CONFIRMED_WIN`（`v42_gh1_a #760`） | V43 WS-3：`experience.py` 模块级布尔常量死分支裁剪与未引用导入过滤。 |
| **AF2-4** | 不变性严格通过时 `check_candidate` 刷屏 `schema_token_hardcoding`（`v42_gh1_a #536,#876`; `v42_mc2_b #1096,#1097`） | V43 WS-3：`evolver.py:15566` 严格不变性通过抑制（独立 `antipatch.py` 循环元组漏口分入 `PF2-4`）。 |
| **AF2-5** | 按设计生效的守卫与上游瞬断恢复（G7 降速、G8 `REFUTE residual_dynamics`、G9 `below_practical_delta`、G9 VOI 保快通、3 次快筛语法拦截、4 次补偿 SSL/空闲与 G3 `relay_no_viable_candidate`） | V35–V43 既有守卫准确生效，零缺陷。 |

#### 7.3.2 桶 2 & 桶 3：V43 残余边界（`PF2-1..PF2-5`）与新增未解根因（`NR-1..NR-7`）→ V44 闭合

| 编号 | 桶 / 级别 | `10:12Z` 证据（Run / Seq） | V43 `0e8a2ad` 精确源码根因 | V44 第一性原理闭合方案（工作流） |
| :---: | :---: | --- | --- | --- |
| **NR-1** | **NEW · P0** | `v42_gh1_b #720`（跳过全部预装 Chronos TSFM） | `evolver.py:10552` 读不存在的 `model_context.capabilities` 且判错误键 `"available"`；`L27129` 未传 `caps_models` | **WS-B**：`_classify_acquired_resource_bridges` 接入 `probe_capabilities` 真实状态（`status in ("ready","uncached")` / `missing_packages==[]`），透传 `caps_models`。 |
| **PF2-1** | **PARTIAL · P0** | `v42_mc2_b #1088,#1089`（`241.1s` 浪费 + 2 桩仍存）；`v42_gh1_b #720` | `broker.py:5548-5615` 虽修符号链接体积，仍将未挂载宿主机 `/root/.cache/huggingface/...` 写入注册表且缺 `sandbox_accessible` 与 `capability_probe` | **WS-A + WS-B**：持久化并惰性推断 `sandbox_accessible` / `storage_scope`，安全遍历 HF 符号链接并离线填充 `capability_probe`、自愈旧桩，并在桥接提示中明晰宿主机代理 vs `download_model_weights` 边界。 |
| **PF2-2** | **PARTIAL · P0** | `v42_mc2_b #1056..#1083`（3 序列制品 `pre→uq` 掉 `+0.118..+0.125`，**12/12 隐藏任务退化**） | `policy_contract.py:1085-1140` 对严重 OOD 仅凭微弱本地正增益即判 `safe=True`；`evolver.py:29327` 对内置训练器跳过在线适配；`L4735,4782` 短面板引导忽视隐藏期退化 | **WS-A + WS-B**：`policy_contract.py` 增加尺度不变严重 OOD 门控（`severe_ood_overfit_marginal_gain`）；`evolver.py` 将隐藏期退化纳入短面板引导，并对所有触发 `ood_overfit_warning` 的序列模型运行 `eval_with_online_adaptation`。 |
| **NR-2** | **NEW · P1** | `v42_gh1_a #1032,#1033`（`224546cd` 抹空 `13L→3L` `lessons.md` 且标 `trivial_doc_edit=True`） | `evolver.py:35013` 非在任 `beam_parent` 派生直接覆写在任 `memory/lessons.md`；`diff_policy.py:467` 对称计数未区分大规模删除 | **WS-B**：非在任派生保留/合并在任 `memory/lessons.md`；`diff_policy.py` 与 `_inspect` 检测并拦截无故清零（`inc>=4, deleted>50%, cand<3`）且禁用 `trivial_doc_edit_ok`。 |
| **NR-3** | **NEW · P1** | `v42_mc2_b #1067,#1085`（两次误反驳 `exp-control_monotonicity`） | `playbook.py:72-102,1025-1095` 仅豁免 `ENGINEERING_OPS_TAGS`，未保护核心因果不变量标签 | **WS-C**：新增 `CAUSAL_INVARIANT_TAGS` 豁免：探针无退化且组合模型/特征改动的失败候选不再将核心因果不变量误判为 `overfit_trap`/`REFUTE`。 |
| **NR-4** | **NEW · P1** | `v42_mc2_b #1077,#1078`（2 制品模板误报 `2.43 IPC/origin > 1`） | `evolver.py:9176` 硬编码 `> 1.0` 阈值，忽视 `model_tools.json` 多制品声明 | **WS-B**：按声明模型槽位数将告警基线缩放至 `max(1.0, declared_model_slots) * 1.25`。 |
| **NR-5** | **NEW · P1** | `v42_gh1_a #767`（`hooks/audit_submission.py` 5 次 `check_candidate` 失败） | `tools.py:3562-3577` `_HOOK_RUNNER` 与用户 `audit()` 共用 `sys.stdout` 致 `print()` 破坏 JSON；`evolver.py` 未明示三参契约 | **WS-B + WS-C**：`_HOOK_RUNNER` 分离 `_real_stdout` 屏蔽用户 `print()` 污染；`evolver.py` 与 `evidence.py` `triage.md` 明确 `audit(summary, selection, files) -> list[str]` 契约。 |
| **NR-6** | **NEW · P1** | `v42_gh1_a #765`（`screen_templates` 误拦 `variants/<v>/modules/*/contract_test.py`） | `evolver.py:3716-3745` `_unimported_template_scratch_files` 仅跳过 `ecotk/` 未跳过扁平变体 `modules/` | **WS-B**：跳过 `modules/` 及 `modules/*/contract_test.py`（交由专用 `validate_modules` 与契约测试校验）。 |
| **PF2-3** | **PARTIAL · P1** | `v42_mc2_a #654,#655,#671,#692`（G7a `-92L [-14.98%]` `+258L` 模块失配；`scikit-learn` 遭拒） | `evolver.py:10128` 含 `new_module_lines>=100` 而 `gates.py:766` 忽略它且 `evolver.py` 缺 `inc_l>=500`；`L11536` 残留 `>=30%`；`modules.py:409` 拒 `scikit-learn` | **WS-B + WS-C**：两层统一 SSoT（`inc_l>=500`, `cand_l<inc_l`, `red>=15%` 或 `lines_red>=100` 或 [`new_mod_l>=100` & `lines_red>=50`]），修正 `>=15%` 文案，归一化 `scikit-learn → sklearn`。 |
| **PF2-4** | **PARTIAL · P1** | `v42_mc2_b #1096,#1097`（`predictor.py:705` 循环元组 `"event"` 误报） | `antipatch.py:1116-1140` 独立运行时仍对 `ast.For.iter` `(label, mask)` 元组启用前缀词干匹配 | **WS-C**：`_is_label_expr_pair_or_for_iter_tuple` 对内部标签元组收窄为仅精确匹配原始列名。 |
| **PF2-5** | **PARTIAL · P1** | `v42_mc2_b #1096,#1097`（G8a/b `98%` 重合 / `err_corr=0.9928` 绕过拦截） | `evolver.py:18251` 只要 `diff_fams=True` 即无条件放行近克隆兄弟 | **WS-B**：极端克隆（`share>=0.95` 且 `corr>=0.99` 且 `|Δ|<0.005`）跨家族强制拦截。 |
| **NR-7a/b/c** | **NEW · P2 / 守卫** | `v42_mc2_b #1090,#1094`；`v42_mc2_a #732,#733,#750,#769`；`v42_gh1_a #867,#1031` | 缺离线权重路径助手与 `uq<-0.25` 告警；VOI 正增益修错未高亮；`calibration_pre` 防过拟合闸门 | **WS-A/B/C**：新增 `find_acquired_model_dir(repo_id)` 与 `uq<-0.25` 防误记 `dead_end` 告警（`NR-7a`）；`triage.md` 高亮正增益在任 VOI 复探修错（`NR-7b`）；**保留** `calibration_pre -0.03` 防过拟合硬闸门不放松（`NR-7c`）。 |

### 7.4 V44 四条文件隔离工作流闭环总表（严守 `INV-1..INV-10` 与 12 层单向依赖）

| 工作流 | 闭合根因 | 严格隔离修改文件 | 关键不变量守恒 |
| --- | --- | --- | --- |
| **WS-A · Mode B 桥接可达性、严重 OOD 安全与 SDK** | `PF2-1`, `PF2-2`, `NR-7a` | `episodes/models/{acquire,broker,policy_contract,sandbox_py}.py`, `tests/ecogym/test_v44_wsa_modeb_bridge_ood_safety.py` | 纯 L8 内部演进、`INV-2` 零领域硬编码、`INV-3` 尺度不变、向后兼容注册表字段、离线零外网与严格路径防逃逸。 |
| **WS-B · 进化器能力真源、经验防清零、IPC、钩子与模块** | `NR-1`, `PF2-2`, `NR-2`, `NR-4`, `NR-5`, `NR-6`, `PF2-3`, `PF2-5`, `NR-7a` | `evolution/{evolver,diff_policy}.py`, `episodes/tools.py`, `harness/modules.py`, `tests/ecogym/test_v44_wsb_evolver_capabilities_lessons_hooks.py` | 12 层单向依赖、`stdout` 协议隔离、与 WS-C 统一 `pareto_modularize` 判定真源、零弱化有效防过拟合门控。 |
| **WS-C · 经验手册因果豁免、门控齐平、反补丁与 VOI 高亮** | `NR-3`, `PF2-3`, `PF2-4`, `NR-5`, `NR-7b` | `evolution/{playbook,loop,antipatch,evidence}.py`, `evaluation/gates.py`, `tests/ecogym/test_v44_wsc_playbook_gates_antipatch.py` | `INV-2`/`INV-8` 守恒、真正建模过拟合陷阱仍 100% 可反驳、VOI 高亮零隐藏期文本泄漏、仅计非样板活跃模块。 |
| **WS-D · Wave-2 集成、Colab V44 同步与文档刷新** | 文档实时刷新 & V44 发行同步 | `README.md`, `docs/technical-appendix.md`, `CHANGELOG.md`, 本报告；`colab/*.ipynb`, `scripts/build_colab_release.py`, `dist/v44_notebooks/` | 主 `README.md` 已完结留出冠军总表零改动（等待真实 `holdout_verified`）；确定性 `EXPECTED_SRC_SHA = cece072cdd1d`（`cece072cdd1d279e69ff90ce5a3c50348ecbf24e5687a534ca6ef87977196869`）同步、全仓 **`3,142` 项**单测与 6 项发布门控全绿、全站链接与锚点零断裂。 |
