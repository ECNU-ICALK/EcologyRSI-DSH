# EcologyRSI-DSH Round-3 跨夜 11 路 V44/V42 实跑法医审计、24h 生命周期与 V45 根因闭环报告（2027-01-01）

> **审计口径与数据来源**：全部指标直接提取自只读 SQLite 进化账本（`sqlite3 mode=ro&immutable=1`，零插值；全部 9 份有效账本均通过 `PRAGMA quick_check = [('ok',)]`，另 1 目录 `v44_lake1_mode_a` 在预检拦截下为 `0` 事件空账本），审计快照覆盖 **`2026-12-29` 至 `2027-01-01 00:55 UTC`** 跨双 Google Drive 账号（`jiezhousmile@gmail.com` 持久化根 `12wDUZq_hbRD1q6ddyPDzK8C2OuVrMAEo` [5 目录：4 路 `evo:*` + 1 路预检阻塞]；`zhinsist@gmail.com` 持久化根 `1FraeJKAsdKitw3g3ml6rZFnlvXpzDpC2` [4 目录：6 路 `evo:*`]）的**全量 11 路运行**，并逐项核验 `meta.json`、`.mount_check`、`harnesses.tar.gz`、`acquired_registry.json`、`model_artifacts.tar.gz`、`verifications.tar.gz` 及 `g3_workspace.tar.gz`，同时对照 `main @ 2e8cfcd`（V44 `EXPECTED_SRC_SHA = cece072cdd1d279e69ff90ce5a3c50348ecbf24e5687a534ca6ef87977196869`）完成从 V40 到 V44 的代码考古。  
> **配套文档**：[主 README](../README.md) · [技术附录 D0-V45](../docs/technical-appendix.md#d0-v45-2027-01-01-round-3-跨夜-11-路实跑法医账本v42-mc2-双模留出通过24h-生命周期与-v45-根因闭环) · [前序 Round-1/2 7 路审计（2026-12-31）](v42-v40-7runs-forensic-audit-2026-12-31.md) · [V39/V40 跨夜审计](v40-overnight-forensic-audit-2026-12-31.md) · [外部基线 `v2_disjoint` 总榜](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)

---

## 1. 核心结论速览与代码部署版本映射

### 1.1 四大核心结论（严守科学完整性口径）

1. **两路 V42 微宇宙 `@2` 独立留出验收新晋全线 PASS ✅（SQLite 逐条验真，晋升主文档）**：
   - **`v42_25ff9a3_mc2_mode_b_gpu_c8`（`evo:057f3c410ae0`，L4 GPU，`#1319` HOLDOUT PASS ✅）**：终版 `319080414de5`（G4b，Mode B 池化 `TabM a76f0261`，`action_policy_enforced=True`，`w=0.20`，全程 `100/100` 回合零错、`0` `mt_err`），`R=[4,4]` 独立未见留出 **`0.24727 → 0.31182`**（**`Δ = +0.06455`**，95% CI **`[+0.04047, +0.09571]`**，**`15/15` 格全正**，**`100.0%` Pr (`30/30`) / `100.0%` AC (`21/21`) / `100.0%` 不变性 (`9/9`) / `0.0%` 违约**）；`B1_OOD_B = 0.32644`（`4/4` 复本 `kept_start=True`），`B2_OOD_B = 0.29720`（**`Δ = +0.09439`**，CI `[+0.06048, +0.13411]`，超越 V40 Mode A `0.26554` 达 **`+0.0317`**）。
   - **`v42_25ff9a3_mc2_mode_a_cpu_c12`（`evo:80aa4779a21f`，CPU `c=12`，`#1010` HOLDOUT PASS ✅）**：终版 `eab57556641b`（G6b `pareto_modularize`，**5 个真实活跃 `modules/` [`570L` 实现 + `174L` 契约测试]**），`R=[4,4]` 独立未见留出 **`0.25463 → 0.28894`**（**`Δ = +0.03431`**，95% CI **`[+0.00022, +0.07683]`**，`14/15` 格正，`96.88%` Pr / `95.46%` AC / `100.0%` 不变性；`B1_OOD_B 0.31266`、`B2_OOD_B 0.26522 [+0.03032*]`）。
   - *顶部峰值保留原则*：主文档严格保留既有微宇宙 `@2` 留出历史峰值（V34 Mode A `0.3355`、V39 Mode B `0.3295`、V39 Mode A `0.3264`、V40 Mode A `0.3172`），两路新完结 V42 留出 PASS 以透明同口径并列汇报。
2. **非 PASS / 未验证运行严格标注（绝不 inflate 为 PASS）**：
   - **`v42_25ff9a3_gh1_mode_b_gpu_c8`（`evo:b31b92bcc704`，`#886` `complete=True`）**：`R=4` 留出 `0.22296 → 0.24258`（`Δ = +0.01963`，95% CI `[-0.01304, +0.05069]`，`100%/100%/0%`，`Sonoma 0.26937 [+0.03320*]`），明确标定 **`adopted=False (interval_crosses_zero)`** — 仅归档于附录与本报告。
   - **`v42_25ff9a3_gh1_mode_a_cpu_c12`（`evo:e426b4e58e8b`，`5436ddbdee3f`）**：**10/10 代干净完结**（`15.53h`，`5` 采纳，`27/27` 零超时进化器，`112/113` 洁净训练回合），纯模板训 **`0.0000 → 0.25752`**，建成全仓最完整 **7 个真实活跃 `modules/`（`596L` 实现 + `270L` 测试）**；留出仅因共享账号 Ink-Point 余额清零 `429` 记 `3× complete=False`（充值后可经 `verify.py:2212-2248` 无损重跑 `R=4` 留出）— 仅作工程里程碑记入附录与本报告。
   - **3 路跨夜 V44 运行（`v44_mc2_mode_b`、`v44_mc2_mode_a`、`v44_gh1_mode_b`）**：全部在 `5.81h–6.47h` 撞共享账号 `429 quota_exceeded` 终止，明确标注 **`FAILED / UNVERIFIED`（可续跑）**；同时现场验证了 V43/V44 修复成效（T4 G0 超时率 `42.9% → 0.0%`、Chronos 全系列零错解锁、零 0 字节 Chronos 桩、`0` `mt_err`、G2b `0.32000` TabM 与 G7a `0.29239` 双活跃模块）。
3. **直接回答“为何不到 24h 失效？24h 自动续跑机制失效了吗？”**：
   - 跨 11 路运行**无一例神秘死亡**，100% 精确拆解为 5 类机制：3 路活跃 V44 均被 `2026-12-31 ~18:00–18:32Z` 共享账户 **`429 quota_exceeded`（Ink-Point 余额不足）**叠加 **2 项 LIVE V44 P0 生命周期缺陷（`LC-1`、`LC-2`）**于 `5.81h–6.47h` 秒杀并在 13–18 分钟内退出 Colab VM；1 路 V42（`v42_gh1_b`）因 `c=8` 超订 + `LC-5` 提前 8.34h 收官；1 路 V44（`lake1`）被 `NEON_TOOK` 预检阻塞在 `0.00h`；3 路 V42 在 `8.79h–15.53h` 正常跑满 `10/10` 代；2 路续滚子运行因用户切换升级版本中断。
   - **自动续跑触发器本身未失效（合资格场景 2/2 次触发成功：`#860`、`#888`）**，但端到端 24h Colab 生命周期存在 **8 项 LIVE V44 架构缺陷（`LC-1..LC-8`）**——最典型的是 `service.py:1993` 在已运行 `18.0h` 的旧 Colab VM 上给续滚子运行 `evo:5112b7ef0a3f` 设出 **`vm_born + 42.00h`** 的必死死线！
4. **V45 四条隔离工作流全链路根因闭环（`WS-1..WS-4`）**：全面闭合 `LC-1..LC-8`、`#64 #3–#6`、`#65 B4–B8` 及阻塞 5 套件的 `NEON_TOOK` 稀疏分区根因（保持 `validation`/`final_test` 全局日历严格锁死零泄漏）。

### 1.2 精确部署版本 (`src_sha256` / Commit) 映射矩阵

| 代码队列 | Git Commit | 精确 `EXPECTED_SRC_SHA`（短/全长） | 对应实跑队列（11 路） | 核心定位与状态 |
| --- | --- | --- | --- | --- |
| **V39** | `7131487` | `8667fcac5cd8`（基线） | `zhi/v40_gh1_mode_b` 父运行 `evo:f36b0d8fabc4` | 历史已归档温室 Mode B 留出 PASS 冠军（`#858` `0.2926`）。 |
| **V40** | `868a1f9` | `390cfa157760` | `zhi/v40_gh1_mode_b` 子运行 `evo:380195cc630d` | 含 24h `auto_rollover`；缺失 V41–V44 批量 TSFM/T4 FP16/硬件并发修复。 |
| **V42** | `25ff9a3` | **`29ef681eb20a`** | `jie/v42_mc2_mode_b`、`jie/v42_mc2_mode_a`、`zhi/v42_gh1_mode_a`、`zhi/v42_gh1_mode_b`（父 `b31b92bc` + 子 `5112b7ef`） | 产出 **2 路新 MC2 留出 PASS ✅**、1 路 GH1-A 10/10 + 7 活跃模块；缺失 V43/V44 修复。 |
| **V44（LIVE HEAD）** | `8d41d50` / `2e8cfcd` | **`cece072cdd1d`**（`cece072cdd1d279e69ff90ce5a3c50348ecbf24e5687a534ca6ef87977196869`） | `jie/v44_mc2_mode_b`、`jie/v44_mc2_mode_a`、`jie/v44_lake1_mode_a`、`zhi/v44_gh1_mode_b` | 现场验证 `PF-4`/`NR-1`/`PF-5`/`PF2-1`/`PF-1`/WS-2；暴露 `LC-1..LC-8`、`#64 #3–#6`、`#65 B4–B8`、`NEON_TOOK`。 |
| **V45（本次闭环）** | `d06a941`（`WS-1..WS-4` + 接缝与对抗验真闭环） | **`a6a23b5aa9a9`**（`a6a23b5aa9a9cebf4cf94679601c0605575effbf2203c703aee52e151f55528e` · **`3,204` 项单测全绿**） | *(待余额充值与 V45 Colab 复测/续跑)* | 闭合本次 Round-3 审计定位的全部 P0/P1/P2 根因及跨工作流接缝（详见第 7 节）。 |

---

## 2. 双账号全量 11 路逐条账本总表（2026-12-29 至 2027-01-01）

> **口径核实**：全部 11 路跨 9 个 Drive 持久化目录；除 `v44_lake1_mode_a` 被预检拦截（`0` 事件、`runs=[]`）外，其余 9 份 SQLite 账本均通过 `PRAGMA quick_check = [('ok',)]`。

| # | 账号 · 目录 / `run_id` | 部署版本 (`commit`/`sha12`) | 套件 · 模式 · 硬件（有效 `c`） | `vm_born` → `start`（开机开销） | `deadline_unix`（vs `start` / vs `vm_born`） | 活跃进化 / 终态时间（`#seq`） | 进展（代/采纳/回合/FT/计费 tok） | 训练集演化（8/4 任务） | 独立留出验证（`exposures` / `#seq`） | 自动续跑与终结标签 |
| :-: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | `jie` · `v42_25ff9a3_mc2_mode_b_gpu_c8`<br>`evo:057f3c410ae0` | **V42** `25ff9a3` / `29ef681eb20a` | `mc@2` · Mode B · L4 22.49G (`sm_89, bf16`), 12 vCPU (`c=8`) | `12-30 22:03:09Z` → `22:10:16Z` (`+7.1m`) | `+24.00h` / `+24.12h` | **`12.659h`** evo + `1.065h` HO = **`13.724h`** (`#1128` `10:49:47Z`, `meta +3.4m`) | **10/10 完** · `ad=2` (`G3a,G4b`) · **`100/100` eps ok** (`0` `mt_err`) · `557.77M` tot / `75.91M` met | `0.2602 →` **`0.30376`** ep / **`0.30146`** FT (`TabM a76f0261` `w=0.20`, `enforced=True`) | **HOLDOUT PASS ✅ (`16` exp / `#1319`)**：**`0.24727 → 0.31182`** (`Δ=+0.06455`, CI `[+0.04047,+0.09571]`, **`15/15` 正**, **`100%/100%/100%/0%`**) | **10/10 正常完结**（无需续跑）· **晋升主文档 ✅** |
| **2** | `jie` · `v42_25ff9a3_mc2_mode_a_cpu_c12`<br>`evo:80aa4779a21f` | **V42** `25ff9a3` / `29ef681eb20a` | `mc@2` · Mode A · 8 vCPU 51G (`c=12`) | `12-31 02:16:23Z` → `02:21:00Z` (`+4.6m`) | `+24.00h` / `+24.08h` | **`7.927h`** evo + `0.859h` HO = **`8.786h`** (`#795` `10:16:37Z`, `meta +44.2m`) | **10/10 完** · `ad=3` (`G1a,G5b,G6b`) · `64/65` eps ok (`1` TLA) · `500.10M` tot / `67.53M` met | `0.2522 →` **`0.30556`** FT (**5 真实活跃模块 `570L` + `174L` 测试**) | **HOLDOUT PASS ✅ (`16` exp / `#1010`)**：**`0.25463 → 0.28894`** (`Δ=+0.03431`, CI `[+0.00022,+0.07683]`, `14/15` 正, `96.88%/95.46%/100%`) | **10/10 正常完结**（无需续跑；`#635/#636` SSL 73s 自愈）· **晋升主文档 ✅** |
| **3** | `jie` · `v44_8d41d50_mc2_mode_b_gpu_c8`<br>`evo:8cdf6ca24701` | **V44** `8d41d50` / `cece072cdd1d` (**HEAD**) | `mc@2` · Mode B · L4 22.49G, 12 vCPU (`c=8`) | `12-31 11:58:03Z` → `12:05:12Z` (`+7.1m`) | `+24.00h` / **`+24.12h`** | **`6.462h`** (`#802` `evolve_failed` `18:32:53Z`, `meta +13.1m`) | `G0..G3` (`ad=2`: `G1a,G2b`) · `88` eps (`67` ok, `1` TLA, `1` crash, `19` `infra_failed`, **`0` `mt_err`**) · `309.68M` / `42.57M` | `0.2527 →` **`0.32000`** ep / **`0.31799`** FT (`B2_OOD_A 0.3754`, `TabM e9655a4b`, 零 0B 桩) | **NONE (`0` exp)** — *`FAILED / UNVERIFIED`* | **外因 429 余额清零 + `LC-1`/`LC-2`/`LC-7`**（不续跑，Cell 4 `+13.1m` 退出，可续跑） |
| **4** | `jie` · `v44_8d41d50_mc2_mode_a_cpu_c16`<br>`evo:66a71cc5a873` | **V44** `8d41d50` / `cece072cdd1d` (**HEAD**) | `mc@2` · Mode A · 8 vCPU 51G (`c=16`, 同 `lake1` VM) | `12-31 12:13:35Z` → `12:27:28Z` (`+13.9m`) | `+24.00h` / **`+24.23h`** | **`5.812h`** (`#499` `evolve_failed` `18:16:11Z`, `meta +17.1m`) | `G0..G7` (`ad=6`) · **`28/28` eps ok** + `68` FT · `207.97M` tot / `28.92M` met | `0.2531 →` **`0.29239`** FT (**2 真实活跃模块 `410L` + `99L` 测试**, G8 VOI `errors={}`) | **NONE (`0` exp)** — *`FAILED / UNVERIFIED`* | **外因 429 余额清零 + `LC-1`/`LC-2`/`LC-7`**（不续跑，Cell 4 `+17.1m` 退出，可续跑） |
| **5** | `jie` · `v44_8d41d50_lake1_mode_a_cpu_c16`<br>*(无 `run_id`)* | **V44** `8d41d50` / `cece072cdd1d` (**HEAD**) | `lake@1` · Mode A · 8 vCPU 51G (`c=16`, `pid=435`) | `12-31 12:13:35Z` → *(未启动)* | N/A | **`0.000h`** (`0` 事件, `runs=[]`, `meta 12:23:37Z`) | `0` 代 · `0` 回合 · `0` tok | N/A（仅 `seed fc74fc10`） | **NONE (`0` exp)** | **预检阻塞 (`NEON_TOOK` `ProtocolError` + `LC-6d`)**；3m 后同 VM 改跑 `v44_mc2_mode_a` |
| **6** | `zhi` · `v44_8d41d50_gh1_mode_b_gpu_c8`<br>`evo:99560f9bca6b` | **V44** `8d41d50` / `cece072cdd1d` (**HEAD**) | `gh@1` · Mode B · T4 15G, 2 vCPU, 12.7G (**`c=4` 硬件自适应**) | `12-31 11:55:43Z` → `12:03:34Z` (`+7.9m`) | `+24.00h` / **`+24.13h`** | **`6.47h`** (`#203` `evolve_failed` `18:31:41Z`, `meta +17.9m`) | `G0` 完 + `G1 S1` 完 (`ad=0`) · `17` eps (**`0` TO**, `1` TLA) · `10.33M` met | `G0 0.1444`; `G1 S1 d8017f1d +0.1822` (`4/4` 正, `100%/100%/0%`); **Chronos 全解锁 `#194`** | **NONE (`0` exp)** — *`FAILED / UNVERIFIED`* | **外因 429 余额清零 + `LC-1`/`LC-2`**（G0 超时 `42.9%→0%`、`PF-5` `+17.9m` 退出） |
| **7** | `zhi` · `v42_25ff9a3_gh1_mode_a_cpu_c12`<br>`evo:e426b4e58e8b` | **V42** `25ff9a3` / `29ef681eb20a` | `gh@1` · Mode A · 8 vCPU 51G (`c=12`) | `12-31 02:16:00Z` → `02:21:05Z` (`+5.1m`) | `+24.00h` / `+24.08h` | **`15.53h`** evo (`#1688` `17:52:58Z`) · 留出至 `20:49Z` · `meta 00:45Z` (`22.49h`) | **10/10 完** · `ad=5` (`G2/G4/G6b/G9a/G10b`) · `27/27` 进化器 ok · `112/113` 训 + `144` 留出 · `114.03M` met | `0.0000 →` **`0.25752`** 纯模板 (`5436ddbdee3f`, `TheAutomators 0.3515`, **7 真实活跃模块 `596L` + `270L`**) | **INCOMPLETE (`16` exp / `3× complete=False` `#1828,#1925,#2022`)** — *充值后可无损续验* | **10/10 完结（无需续跑）**；留出撞 `~18:00Z` 429 引发 `144` 回合风暴（`LC-1`），随后 V42 `6h` 保活 |
| **8a** | `zhi` · `v42_25ff9a3_gh1_mode_b_gpu_c8`<br>`evo:b31b92bcc704` (父, `ri=0`) | **V42** `25ff9a3` / `29ef681eb20a` | `gh@1` · Mode B · T4 15G, 2 vCPU, 12.7G (`c=8` 超订) | `12-30 17:52:20Z` → `18:02:06Z` (`+9.8m`) | `+23.99h` / `+24.16h` | **`15.65h`** evo (`#728` `09:41:12Z`, **剩 `8.34h`!**) + `2.18h` HO | `G0..G3` (`ad=2`: `G1,G2`) · `86` 训 (`29` TO) + `20` 留 · `7/10` 进化器 TO · `47.53M` met | `0.1430 →` **`0.23084`** (`f2c3f70f`, tpl `0.2227`, `8/8` 正, `100%/100%/0%`, `0` `mt_err`) | **COMPLETE · NOT ADOPTED (`16` exp / `#886`)**：`0.22296 → 0.24258` (`Δ=+0.01963`, CI `[-0.01304,+0.05069]`, **`adopted=False [interval_crosses_zero]`**, `100%/100%/0%`) | `c=8` 超订 + **`LC-5`** 提前收官；**自动续跑 `+2s` 成功触发 (`#888`)** → `5112b7ef0a3f` |
| **8b** | `zhi` · `v42_25ff9a3_gh1_mode_b_gpu_c8`<br>`evo:5112b7ef0a3f` (子, `ri=1`) | **V42** `25ff9a3` / `29ef681eb20a` | **同一 18.0h 老 T4 VM!** (`c=8`) | 同上 `17:52:20Z` → `11:52:14Z` (`+18.00h`) | `+24.00h` / **`+42.00h`!!** | `0.003h` (`12s`, 末事件 `#892` `11:52:26Z`, `meta 11:54:29Z`) | `G0` 复用 `8/8` 瞬完 (`0` 新回合, `0` tok) | 继承 `f2c3f70f` (`0.2341` 复用基线) | **NONE (`0` exp)** | **实证 `LC-3` (`vm+42h` 必死死线)**；2m 后因用户切启 V44 T4（`11:52:20Z`/`11:55:43Z`）断联 |
| **9a** | `zhi` · `v40_868a1f9_gh1_mode_b_gpu_c8`<br>`evo:f36b0d8fabc4` (父, V39) | V39 `7131487` | `gh@1` · Mode B · GPU (`c=8`, 10.5h 预算) | `12-29 17:02:59Z` | `+10.18h` | `9.62h` evo (`#816`) + `0.98h` HO = `10.60h` | `G0..G2` (`ad=2`) · `68` 训 + `4` 留 · `43.81M` met | `0.1542 →` **`0.32321`** (`e1ac9799`, tpl `0.3285`, Chronos-3) | **HOLDOUT PASS ✅ (`4` exp / `#858`, `R=1`)**：`0.18536 → 0.29256` (`+0.10720`, 历史冠军) | V39 干净收官；次日新 V40 VM 启动时**跨 VM 自动续跑成功触发 (`#860`)** |
| **9b** | `zhi` · `v40_868a1f9_gh1_mode_b_gpu_c8`<br>`evo:380195cc630d` (子, `ri=1`) | V40 `868a1f9` / `390cfa157760` | `gh@1` · Mode B · T4 15G (`c=8`) | `12-30 07:20:55Z` → `07:28:04Z` (`+7.1m`) | `+24.00h` / `+24.12h` | `10.30h` (`#926` `17:46:19Z`, `meta 17:51:01Z` `10.50h`) | `G0` 完 (`8.18h`!), `G1` 筛至 `#926` · `12` eps (`5` TO) · `3.62M` met | 继承 `e1ac9799`（V40 无批处理 GPU 争用 `47,547.5s` 致 `G0` 掉至 `0.1914`） | **NONE (`0` exp)** | V40 未批处理 TSFM 争用（已在 V41/V42 闭合）+ 用户升级切跑 V42 (`17:45:16Z`) 中断 |

---

## 3. `<24h` 提前终止与 24h 自动续跑 (`auto_rollover`) 深度根因拆解（`LC-1..LC-8`）

> 直接回应核心追问：*“为何好多进化感觉没到 24 小时就失效了，同时设置了 24 小时快回收时自动启动新续跑的代码，到底失效了吗？”*

### 3.1 11 路提前结束的五类实证分解

1. **共享 API 账户 Ink-Point 余额耗尽（`2026-12-31 ~18:00–18:32 UTC`）叠加 `LC-1` + `LC-2` — 直接在 `5.81h–6.47h` 击杀全部 3 路活跃 V44 并打穿 V42 GH1-A 留出**：
   - 共享 `token-plan/Sage-S2.1-Flash-Data` 账户在完成两路 V42 MC2（`143.4M` 计费 tok）、两路 V42 GH1（`161.6M` 计费 tok）及三路 V44 早期消耗（`81.8M` 计费 tok）后，于 `18:00Z–18:32Z` 同步返回：
     `429: {"error":{"message":"Not enough Ink-Point balance for this model.","type":"quota_exceeded","param":null,"code":"quota_exceeded"}}`。
   - **为何本可等待 180 分钟恢复的故障在 13–18 分钟内永久杀死了 3 台 Colab VM**：① `LC-1` 使 `providers.answers()` 发送 16-token 极小 `ping` 探测误获 HTTP 200 `"ok"`，**全 3 路 V44 均跳过 180m `outage_started` 休眠（等待时长 = `0s`）**，在 `50–112s` 内直抛 `ServiceDown`；② `LC-2` 下 Colab Cell 3 传 `--no-auto-resume` 禁用了服务端续跑，Cell 4 保活循环又不监控 `status="failed"` (`service_down`)，叠加 V43 `PF-5` 将收官保活从 `6.0h → 0.25h`（15m），导致 3 台 VM 均在 `evolve_failed` 后 **`+13.1m / +17.1m / +17.9m`** 退出并被 Colab 回收！
2. **低并发/超时放大 `wall_clock_deadline` 过早收官（`LC-5`）**：`v42_gh1_mode_b`（`evo:b31b92bcc704`）在 `15.65h` 还剩 **`8.34h` (`30,032s`)** 时提前止步，因 V42 2-vCPU `c=8` 超订把 `estimated_agent_round_seconds` 拉高到 `24,633s (6.84h) + reserve 6,903s (1.92h) = 8.76h > 8.34h`。即使在 V43 `PF-4` 降并发 `c=4` 后，`loop.py:18577-18625` 解析波次下界在 8 任务 Mode B 随机接力下仍高达 `9.42h–11.46h` + `2.5h` 预留 = `12–14h`，仍可触发 10–12h 过早止步。
3. **预检阻塞（`NEON_TOOK`）**：`v44_lake1_mode_a` 在 `0.00h` 被 `service.py:470-558` `Bench.open()` 预检 HTTP 400 直接拦死（`0` 事件），影响 `aquatics.neon.daily@1` 与 4 个多域套件共 **5 套件**。
4. **正常 `<24h` 跑满 `10/10` 代（非失效）**：3 路 V42 运行均在 `7.93h–15.53h` 正常跑完 10 代（`v42_mc2_a` `8.79h` PASS、`v42_mc2_b` `13.72h` PASS、`v42_gh1_a` `15.53h` 完结 10/10），按设计无需续跑。
5. **人工版本切跑/GPU 槽位接管**：2 路续滚子运行（`v40_gh1_b` 子运行 `17:46Z` 对应新建 V42 `17:45Z`；`v42_gh1_b` 子运行 `11:54Z` 对应新建 V44 `11:52Z`）均在用户切版本启动新笔记本时中断。

### 3.2 `auto_rollover` 自动续跑到底失效了吗？与 V40→V44 代码考古

- **触发层未失效（2/2 次合资格均触发 ✅）**：`v40_gh1_b` 父运行（`#860`，跨 VM 启动 `reconcile_rollovers`）与 `v42_gh1_b` 父运行（`#888`，留出结束 `+2s` 同 VM 触发 `evo:5112b7ef0a3f` 并在 12s 内完成 G0 复用）均成功触发。
- **但端到端 24h Colab 架构在 V44 HEAD（`2e8cfcd`）存在 8 项实存缺陷（`LC-1..LC-8`）**：
  - V40（`ff85a72`..`33fd208`）上线 `ECOGYM_COLAB_MAX_HOURS=24.0` 与 `auto_rollover`，但引入了无视 `VM_BORN_FILE` 的同 VM 死线（`LC-3`）并保留 `--no-auto-resume`（`LC-2`）；
  - V42（`6c65353`..`25ff9a3`）新增 `_check_holdout_task_open` 预检暴露出 `NEON_TOOK`，并新增 `_needs_holdout_recovery` 但缺少永久配额 429 熔断（放大 `LC-1` 至 144 回合风暴）；
  - V43（`0e8a2ad`）`PF-4` 修复了 T4 并发超订，`PF-5` 将 `POST_FINISH_HOLD_HOURS` 由 `6.0h → 0.25h` 消除完结后空烧，却同步放大了 `LC-2`/`LC-4` 的 15 分钟秒退风险；
  - V44（`2e8cfcd`）专注 Mode B/进化器/反补丁闭环，未修改 24h 生命周期栈，因此 `LC-1..LC-8` 在 V44 HEAD 上 **100% LIVE**。

### 3.3 全部 8 项 LIVE V44 (`2e8cfcd`) 生命周期与自动续跑缺陷清单

| 编号 | 级别 | 实跑命中次数与证据 | 精确源码位置（`main @ 2e8cfcd`） | 根因机理 |
| :---: | :---: | --- | --- | --- |
| **`LC-1`** | **P0** | **命中 ×4**<br>`v44_mc2_a #497–#499`<br>`v44_mc2_b #757–#802`<br>`v44_gh1_b #199–#203`<br>`v42_gh1_a #1689–#2022` | `src/ecogym/episodes/gateway.py:318-334,5359-5410`<br>`src/ecogym/episodes/providers.py:273-281,362-366,441-495`<br>`src/ecogym/evolution/lifecycle.py:466-490`<br>`src/ecogym/evolution/loop.py:13700-13712,17867-17882`<br>`src/ecogym/evolution/verify.py:2250-2315` | `gateway.py` 盲重试 HTTP `429` 不读 JSON 体 `quota_exceeded`；`providers.answers()` 发送 `prompt="ping", max_tokens=16` 极小探测在残余余额下返回 HTTP 200 `"ok"`，使 `ServiceGate.confirm()` 返回 `False` **完全绕过 `180m` `outage_started` 休眠**（3 路 V44 均等 `0s` 即死）；`verify_holdout` 缺跨作业配额熔断，连同 Cell 4 恢复循环轰出 `144` 个失败留出回合覆盖 `8` 个已锁分回合。 |
| **`LC-2`** | **P0** | **命中 ×3**<br>`v44_mc2_a (+17.1m)`<br>`v44_mc2_b (+13.1m)`<br>`v44_gh1_b (+17.9m)` | `colab/*.ipynb` Cell 3 (`--no-auto-resume`) & Cell 4 keepalive<br>`src/ecogym/service.py:1673-1712,2233-2256`<br>`scripts/build_colab_release.py:714-716` | Cell 3 启动 `ecogym serve --no-auto-resume` 关闭服务端自动续跑，而 Cell 4 `while True:` 保活循环仅在启动时续跑一次、循环中只盯 `status=="finished"`（完全忽略 `resumable=="service_down"`/`"stopped"`），配合 `POST_FINISH_HOLD_HOURS=0.25h` 在 13–18 分钟内退出 Cell 4 致 Colab 回收 VM。 |
| **`LC-3`** | **P0** | **命中 ×1 + 结构性**<br>`evo:5112b7ef0a3f` (`vm+42.00h`)<br>全部 V44 根死线 `vm+24.12–24.23h` | `src/ecogym/service.py:1993-2010`<br>`colab/*.ipynb` Cell 4 (`L423,435,510,522,587,676`)<br>`scripts/build_colab_release.py:693-698` | `auto_rollover` 无法自开新 Colab VM，但 `service.py:1993` 仍在 18h 老 VM 上设 `child_deadline = time.time() + 24.0h = vm_born + 42.0h`（必遭 Colab 24h 硬杀，无留出无终态）；根死线亦为 `evo_start + 24h` 越过 `vm_born + 24h` 达 `5–40m`；`ECOGYM_COLAB_L4_SAFE_CAP_HOURS` 默认 `0` 且仅匹配 `"l4"` 忽略 `"t4"`。 |
| **`LC-4`** | **P0** | **潜伏高危陷阱** | `src/ecogym/evolution/loop.py:16717-16733,5535-5540` | 接力中途余额不足时抛 `RunStopped(stop_reason="deadline_relay_checkpoint")` 将运行置为 `status="stopped"`而非 `finished`，级联阻断 `verify_holdout`、`auto_rollover`、`Service.resumable()` 与 Cell 4 保活（15m 内退出永久搁浅）。 |
| **`LC-5`** | **P1** | **命中 ×1 + 续跑计时炸弹**<br>`evo:b31b92bcc704` (`15.65h`, 剩 `8.34h`) | `src/ecogym/evolution/loop.py:5157-5244,18221-18232,18577-18625`<br>`src/ecogym/evolution/fold.py:493-500` | ① `c=4`（T4）下解析波次下界 `estimate_upcoming_round_seconds` 高达 `9.42h–11.46h` + `2.5h` 预留 = `12–14h`，仍会在 10–12h 过早触发 `wall_clock_deadline`；② `round_finished` 未写活跃 `wall_seconds`，`_round_wall_duration_seconds` 直接算 `finished_at - started_at`，把跨天宕机空档算进轮次耗时毒化 `trailing_med`。 |
| **`LC-6`** | **P1** | **4 项续滚/监控脆弱点** | `src/ecogym/service.py:1244,1504,1878-1887,1911,2175-2177`<br>`src/ecogym/evolution/lifecycle.py:617-627`<br>`colab/*.ipynb` Cell 3/4 | (a) 跨 VM 遗留 `running` 孤儿因主机名不同锁定 `rollover_eligible` 长达 `5.5–6.0h`；(b) `reconcile_rollovers` 吞 `ApiError` 返回 `triggered: False` 且 Cell 4 不打印，`self._errors["rollover:*"]` 在 `evolutions()` 不可见；(c) 留出 2 次重试仍 `complete=False` 永久死锁续滚；(d) `_ensure_web_and_tunnel` 仅查 `cf.poll()` 不做公网 HTTP 探活（隧道 502/静默断联永不轮换），且启动 `POST /api/evolutions` 无异常包裹（HTTP 400 未同步 `INIT_SYNC` 即崩溃）。 |
| **`LC-7`** | **P1** | **命中 ×2**<br>`v44_mc2_b` (`0.32000`), `v44_mc2_a` (`0.29239`) | `src/ecogym/evolution/loop.py`, `src/ecogym/service.py` | `evolve_failed(service_down)` 搁置多代已采纳高分在任版本（`exposures=0`），既不触发自动留出也不进入续跑等待。 |
| **`LC-8`** | **P2** | **接力交接竞态窗口** | `src/ecogym/service.py:1493-1506` | `Service._launch` 在调用 `_maybe_trigger_rollover` 之前即删除 `self._threads[run_id]`，短暂窗口内 `active=False` 诱导 Cell 4 过早触发 `release-idle` 与 `FINAL_SYNC`。 |

---

## 4. SQLite 验真留出通过成果与严守口径的非 PASS / V44 现场验证记录

### 4.1 两路新完结独立留出 PASS ✅（晋升主 `README.md` 与附录）

#### 冠军 A：`v42_25ff9a3_mc2_mode_b_gpu_c8`（`evo:057f3c410ae0`，V42 `29ef681eb20a`，L4 GPU `c=8`）— **`#1319` HOLDOUT PASS ✅**

- **终版与过程可靠性**：G4b 采纳 `319080414de5`（`743L` `predictor.py` + Mode B 池化 `TabM` 制品 `a76f0261`：`action_policy={'*':{'dilution_event':'negative'}}`, `action_policy_enforced=True`, `w=0.20`；G9–G10 后段 `G9b` 正确拦截克隆 `err_corr=0.9999`，G10 训练 `CatBoost bb140ca3` 未过 CI 保持 `319080414de5`）。全程 `10/10` 代完结（`12.659h` 进化 + `1.065h` 留出 = `13.724h`），**`100/100` 回合（`84` 训 + `16` 留出）全部 `finished`，`0` 超时、`0` TLA、`0` 崩溃、`0` `mt_err`**（`1,208.6s` GPU 工具耗时，`557.77M` 总 / `75.91M` 计费 tokens）。
- **独立留出明细（`#1319`，`R=[4,4]`，`16` 曝光，`complete=True`, `adopted=True`, `reason="improved"`）**：

| 维度 / 留出任务 | `seed` (`fc74fc10`) | `final` (`319080414de5`) | `Δ` | 95% 置信区间 | 复本明细（`final` `R=4`） | 探针 / AC / 不变性 / 违约 |
| --- | ---: | ---: | ---: | --- | --- | :---: |
| **`B1_OOD_B`** | `0.29173` | **`0.32644`** | **`+0.03471`** | `[-0.00119, +0.08486]` | **`4/4` 复本全部 `kept_start=True` @ `0.32644`**（证明 Mode B TabM 模板开箱即达 `0.32644`） | `16/16` · `11/11` · `5/5` · `0.0%` |
| **`B2_OOD_B`** | `0.20281` | **`0.29720`** | **`+0.09439`** | **`[+0.06048, +0.13411]`** | `[0.30053, 0.30352, 0.29571, 0.28905]`（超 V40 Mode A `0.26554` **`+0.03166`**） | `14/14` · `10/10` · `4/4` · `0.0%` |
| **总体均值** | **`0.24727`** | **`0.31182`** | **`+0.06455`** | **`[+0.04047, +0.09571]`** | **`15/15` 目标×时距格全正**（`h1 +0.07765, h2 +0.04911, h3 +0.06689`） | **`100.0%` (`30/30`) / `100.0%` (`21/21`) / `100.0%` (`9/9`) / `0.0%`** |

#### 冠军 B：`v42_25ff9a3_mc2_mode_a_cpu_c12`（`evo:80aa4779a21f`，V42 `29ef681eb20a`，CPU 8 vCPU `c=12`）— **`#1010` HOLDOUT PASS ✅**

- **终版与 5 活跃模块库**：G6b 经 `pareto_modularize` 采纳 `eab57556641b`（`614L` `predictor.py` + **5 个真实活跃且经 G9 VOI 验真的 `scope="predictor"` 模块 [`570L` 实现 + `174L` 契约测试]**：`well_state 207L`、`panel_discovery 183L`、`knn_resid 80L`、`resid_boost 64L`、`act_path 36L`；训集 FT `0.30556`）。全程 `10/10` 代完结（`7.927h` 进化 + `0.859h` 留出 = `8.786h`，`64/65` 回合 ok，`#635/#636` SSL 瞬断 `73s` 自愈，`500.10M` 总 / `67.53M` 计费 tokens）。
- **独立留出明细（`#1010`，`R=[4,4]`，`16` 曝光，`complete=True`, `adopted=True`, `reason="improved"`）**：

| 维度 / 留出任务 | `seed` (`fc74fc10`) | `final` (`eab57556641b`) | `Δ` | 95% 置信区间 | 复本明细（`final` `R=4`） | 探针 / AC / 不变性 / 违约 |
| --- | ---: | ---: | ---: | --- | --- | :---: |
| **`B1_OOD_B`** | `0.27436` | **`0.31266`** | **`+0.03830`** | `[-0.02387, +0.11419]` | `[0.31078, 0.36254, 0.29352, 0.28379]`（`r1` 保留全部 5 模块夺最高分 **`0.36254`**） | `15/16` (`93.75%`) · `10/11` (`90.91%`) · `5/5` · `0.75%` (`≪5%`) |
| **`B2_OOD_B`** | `0.23489` | **`0.26522`** | **`+0.03032`** | **`[+0.00294, +0.05801]`** | `[0.24941, 0.27481, 0.24961, 0.28705]` | `14/14` (`100%`) · `10/10` (`100%`) · `4/4` · `0.0%` |
| **总体均值** | **`0.25463`** | **`0.28894`** | **`+0.03431`** | **`[+0.00022, +0.07683]`** | **`14/15` 格正**（仅 `log_gollo@2 = -0.03203`；`h1 +0.03611, h2 +0.03202, h3 +0.03481`） | **`96.88%` (`29/30`) / `95.46%` (`20/21`) / `100.0%` (`9/9`) / 决策门 `0` 违约** |

### 4.2 严格标注的非 PASS / 留出未完结 / 未验证运行（严禁计入主 PASS 榜）

1. **`v42_25ff9a3_gh1_mode_b_gpu_c8`（`evo:b31b92bcc704`, `f2c3f70f20d4`）— `COMPLETE · adopted=False (interval_crosses_zero)`**：
   - `#886`（`11:52:12Z`, `2.18h`, `R=4`, `complete=True`）：总体 `0.22296 → 0.24258`（`Δ = +0.01963`，95% CI **`[-0.01304, +0.05069]`**）；**`Sonoma` `0.23617 → 0.26937`（`Δ = +0.03320`, CI `[+0.00094, +0.06468]` 统计显著正）**，`Automatoes` `0.20974 → 0.21580`（`Δ = +0.00606`, CI `[-0.04758, +0.06014]`；`final` 四复本稳定在 `0.2137..0.2177`，但 `seed` 高方差 `0.1514..0.2783` 拉宽了总体 CI）；探针与违约跃升至 **`100.0%` Pr / `100.0%` AC / `0.0%` viol**（超越 `seed` 的 `90.0%/87.5%`）。因 `NR-1` 锁死了 Chronos TSFM 且仅进化 2 代，总体 CI 跨零按严格统计门控拒收（`adopted=False`）。
2. **`v42_25ff9a3_gh1_mode_a_cpu_c12`（`evo:e426b4e58e8b`, `5436ddbdee3f`）— 10/10 代完结工程里程碑 · 留出 `complete=False`（充值后可无损恢复）**：
   - **进化阶段（`#1..#1688`, `15.53h`）堪称标杆**：`27/27` 进化器零超时、`112/113` 训回合洁净、`228` 次快通、`5` 次采纳（`G2 d6647221` `0.22561` → `G4 cf7f4773` `0.24816` 解锁快通 → `G6b f29e9a78` `0.25011` `8/8` 全正 → `G9a fd64a68b` `0.25739` → `G10b 5436ddbdee3f` `pareto_modularize` **`0.25752`**）；纯模板 8 训任务均分 **`0.0000 → 0.25752`**（`TheAutomators 0.35154`, `Croperators 0.28738`, `tomato@1 0.26270`, `DeepGreens 0.25975`, `cucumber@1 0.24380`, `IUACAAS 0.23534`, `Digilog 0.22055`, `iGrow 0.19908`；**`100%/100%/0%`**）。
   - **全仓最完整温室 Mode A 模块库（源码 AST 实调验真）**：**7 个真实零硬编码 `scope="predictor"` 模块（`596L` 实现 + `270L` 契约测试）**：`exog_state_features (188L/76L)`、`oof_convex_stack (121L/44L)`、`drift_adaptive_recency (98L/83L)`、`unit_semantics (68L/14L)`、`phase_profile_blend (62L/24L)`、`control_path_fill (30L/13L)`、`recency_weights (29L/16L)`，将 `predictor.py` 由 `988L → 868L (-120L)`。
   - **留出可恢复性**：`17:53Z` 首波有 8 个回合在 `~18:00Z` 撞 429 前已锁分（含 `5436ddbd` **`0.2913` / `0.2990`**），随后被 3 波 `144` 回合重试风暴覆盖记 `3× complete=False`（`#1828,#1925,#2022`）；经核实 `verify.py:2212-2248`，因 0/16 槽位具有 `infra_valid` 得分，**充值 Ink-Point 后可直接无损重跑 `R=4` 独立留出**。
3. **3 路跨夜 V44 运行 — 明确标定 `FAILED / UNVERIFIED`（可续跑）及 V43/V44 现场验证成效**：
   - **`v44_8d41d50_mc2_mode_b_gpu_c8`（`evo:8cdf6ca24701`）**：仅 **2 代**即达 G2b `e54720ad` **`0.32000` 训回合 / `0.31799` 纯模板**（`B2_OOD_A 0.3754`，`TabM e9655a4b` `action_policy_enforced=True, w=0.20`），超越 V42 Mode B 10 代训分 `0.30376` 达 `+0.0162`；现场验证 **V44 `PF2-1`**（`acquired_registry.json` 零 0 字节桩：`chronos-2 455.8MB` `sandbox_accessible=True`、`chronos-3-small 296.91MB` & `chronos-bolt-small 182.05MB` `host_hf_cache_only`）、**V43 `PF-1`**（`0` `mt_err` / `1,086.5s` GPU）与 **V43 WS-2**（`#439` 在 63 次 bash / `4.65M` tok 干净熔断，对照 V42 659 次 / `58.56M` tok）。
   - **`v44_8d41d50_mc2_mode_a_cpu_c16`（`evo:66a71cc5a873`）**：7 代 6 次采纳达 G7a `880cdf75` **`0.29239` FT**（`28/28` 回合 `0` TO/TLA），通过 `pareto_modularize` 抽取 **2 个经 G8 VOI 验真活跃的模块（`410L` 实现 + `99L` 测试：`event_path_stats 234L`, `panel_stream 176L`, `errors={}`）**。
   - **`v44_8d41d50_gh1_mode_b_gpu_c8`（`evo:99560f9bca6b`）**：现场验证 **V43 `PF-4`**（2-vCPU T4 自动降并发 `c=4`，**Gen-0 回合超时率由 V42 `42.9% (9/21)` 暴降至 `0.0% (0/17)`**）、**V44 `NR-1`**（`#194` `list_model_tools` 全量解锁 `chronos3/2/bolt` 全系列）与 **V43 `PF-5`**（`evolve_failed` 后 `+17.9m` 干净收尾）；G1 S1 3 候选全过门控（`d8017f1d +0.1822`, `4/4` 正, `100%/100%/0%`）。

---

## 5. V44 实存缺陷全面分诊（`LC-1..LC-8`、`#64 #3–#6`、`#65 B4–B8`、`NEON_TOOK`）

> 以下全部缺陷均已在 **`main @ 2e8cfcd`（V44 `cece072cdd1d`）** 源码逐行坐实，并与第 4.2 节中已验证生效的 V41–V44 历史修复严格去重。

### 5.1 已在实跑中确认闭环的历史修复（无需返工）

| 已闭环项 | V43/V44 修复来源 | Round-3 实跑验证证据 |
| --- | --- | --- |
| 2-vCPU T4 `c=8` 严重超订超时 | V43 `PF-4` | `v44_gh1_mode_b`（`c=4`）：Gen-0 超时率 **`42.9% (9/21) → 0.0% (0/17)`**。 |
| `evolver.py:10552` 假缺包锁死预装 Chronos TSFM | V44 `NR-1` | `v44_gh1_mode_b #194`：`chronos3_cov/univar`、`chronos2`、`chronos_bolt` 全系列解锁。 |
| `acquired_registry.json` 0 字节 HF 桩 | V44 `PF2-1` | `v44_mc2_mode_b`：精确记录 `296.91MB`/`182.05MB`、`storage_scope="host_hf_cache_only"`、`sandbox_accessible=False`、`capability_probe`。 |
| Chronos 异构键 HTTP 500 & 熔断风暴 | V43 `PF-1` | `v44_mc2_mode_b`（`1,086.5s` GPU）与 `v42_mc2_mode_b`（`1,208.6s` GPU）均达成 **`mt_err = 0`**。 |
| 659 步无进展 bash 死循环 | V43 `RC-D` (WS-2) | `v44_mc2_mode_b #439` 在 63 次 bash / `4.65M` tok 干净熔断并保住起点分 `0.31784`。 |
| 14L `scaffold_module` 样板与 root 只读 | V43 `RC-B` / V44 `PF2-3` | `v44_mc2_mode_a` 成功抽取 2 个真实活跃模块（`410L`），G8 VOI 验真 `errors={}`。 |
| 完结后空烧 6 小时 GPU | V43 `PF-5` | 3 路 V44 均在终态后 `13.1–17.9m` 退出（但叠加 `LC-2` 暴露了 `service_down` 续跑缺口）。 |

### 5.2 CONFIRMED LIVE V44 HEAD (`2e8cfcd`) 缺陷分诊总表（除 `LC-1..LC-8` 外的 10 项非生命周期根因 + `NEON_TOOK`）

| 编号 | 级别 | 实跑证据（Run / Seq） | 精确源码位置（`2e8cfcd`） | 根因说明 |
| :---: | :---: | --- | --- | --- |
| **`#64 #3` (`ZHI-L3`)** | **P1** | `v42_gh1_a #1672`（静默掉分 `-0.068`） | `src/ecogym/evolution/evolver.py:3097-3098`<br>`src/ecogym/harness/modules.py:482-490` | `modules/` 下任一非法/空子目录触发 `load_modules()` 抛 `ConfigError`（`ValueError` 子类），被 `evolver.py` `contextlib.suppress(ValueError, OSError)` 整包静默吞掉，**导致所有合法兄弟模块同时失挂**！ |
| **`#65 B5`** | **P1** | `v44_mc2_b G3 #520,#521,#524`<br>`v44_mc2_a #373` | `src/ecogym/harness/modules.py:1249-1365`<br>`src/ecogym/evolution/evolver.py:15990` | `g3_workspace.tar.gz` 实锤：`v_b2/predictor.py:66-73` 在宽泛 `try...except Exception:` 中导入已删符号 `blend, load_digest`，静默把 5 个模块函数全置 `None` 引发 `TypeError`，进化器误判为“沙箱不挂载 `harness_modules`”并写入虚假 `dead_end #524` 毒化模块化！`validate_modules` 从未静态校验导入符号是否存在于 `impl.py`，也未警告宽泛 `except` 吞 `ImportError`。 |
| **`#65 B4`** | **P1** | `v44_mc2_a G4a #400,#404` | `src/ecogym/evolution/experience.py:3682-3695`<br>`src/ecogym/evolution/playbook.py:488,1094` | 通过 `pareto_modularize` 门控（`adopted=True, Δ=0.0, 164L` 模块）的 `G4a 063fcf63` 仅在多候选平局决胜中惜败于 `G4b`，却被 `experience.py` 错标为 `INEFFECTIVE_NOOP` 并在 `#404` 触发虚假 **`REFUTE exp-structural_representation (dead_end)`**！ |
| **`#64 #4` (`ZHI-L4`)** | **P1** | `v44_gh1_b #168..#188`（`3.0h` / `0.0s` GPU 未毕业） | `src/ecogym/evolution/evolver.py` | 3 步 Bootstrap 均因单一离群任务 `IUACAAS` 塌陷（`-0.1515` vs `seed -0.0612`）触发 `plateau_task_collapse` 未毕业，尽管 7/8 任务强于 `seed`（`0.1526 > 0.1444`）；Step 3 叠加 `O(T^2)` `176.8s >= 90s` 超限与进化器 `timeout`（`#185`），缺少结构化逐任务塌陷诊断回传。 |
| **`#65 B6`** | **P1** | `v44_mc2_a G2 #364` → `G8 VOI #457,#460,#482` | `src/ecogym/episodes/tools.py`<br>`src/ecogym/evolution/evolver.py` | G2 每 5 行在线重拟合造成 **9.1× 运行耗时陡降（`14.7s → 193.5s`, `spd=0.1102`）**，`evaluate_local`（10 探针样本）过关而 `submit_full`（24 探针样本）在 2/4 G8 VOI 回合触发 fail-closed `probe_run_timeout`。 |
| **`#65 B7` / `#66 Bonus` (`NEON_TOOK`)** | **P1** | `v44_lake1_mode_a`（`0` 事件，阻塞 **5 套件**） | `src/ecogym/protocol/partitions.py:72-127`<br>`src/ecogym/service.py:470-558,1379-1402` | 10 站共享全局 `2017–2026` 日历将 `calendar["fit"]` 置于 30% 处；北极晚部署站点 `NEON_TOOK` 在 `calendar["fit"]` 前仅有 `fit_end=42` 行（`cut=29, reach=21 → fit_origins=9<60, fit_blocks=2<8, uq_rows=7<30, uq_blocks=2<4`），在 `partitions.py:125` 抛 `ProtocolError`，连带阻塞 `aquatics.neon.daily@1` 与 `ecology.world_model.{4,5}domain@{1,2}` 共 **5 个套件**的启动预检！ |
| **`#65 B8`** | **P2** | `v44_mc2_b G3 #795,#796` | `src/ecogym/evolution/loop.py` | 19 个尾随回合 `provider_starved`（429 配额耗尽）后，G3 仍以 `missing=['b2', 'B2_OOD_A']` 产出残缺 `candidate_compared` 拒绝强快筛候选，而非暂停轮次。 |
| **`#64 #5` (`ZHI-L5`)** | **P2** | `v44_gh1_b #169,#170` | `src/ecogym/episodes/models/acquire.py:91,3525` | `ibm-granite/granite-timeseries-ttm-r2` 映射无版本约束 `"granite-tsfm"`，致使下载前 ABI 预检放行下载（`#169`），16s 后 `install_model_package(["granite-tsfm>=0.3.12"])` 才报 `torch==2.16.0` ABI 冲突（`#170`）。 |
| **`#64 #6` (`ZHI-L6`)** | **P2** | `v44_gh1_b #1` / `.mount_check` | `colab/*.ipynb`, `scripts/build_colab_release.py` | 2-vCPU T4 已自动钳位 `c=4`（`meta.json: mode_b_gpu_c4`），但 `.mount_check` 与 `evolve_started.label` 仍显示 `mode_b_gpu_c8` / `并发8`。 |

---

## 6. `NEON_TOOK` 零泄漏数学定位与波及范围

- **波及的 5 个套件**：`aquatics.neon.daily@1`、`ecology.world_model.4domain@1`、`ecology.world_model.4domain@2`、`ecology.world_model.5domain@1`、`ecology.world_model.5domain@2`（全部将 `"aquatics.neon.lakes@1:NEON_TOOK"` 列入留出集，在 V42 `_check_holdout_task_open` 预检下启动即报 HTTP 400）。
- **零泄漏第一性原理修法（V45 WS-3）**：
  - **绝对不变量**：`calendar["train"]`（`validation` 起点）与 `calendar["development"]`（`final_test` 起点）**100% 锁定至全站共享全局日历**，严守零跨站时间泄漏与封存期严格对齐；
  - **局部自适应边界**：仅当晚部署/稀疏站点在全局 `calendar["fit"]` 之前无法满足 `min_fit_origins`/`min_fit_blocks`/`min_uq_rows`/`min_uq_blocks`，且其 `[0, train_end)` 区间拥有充足观测时，在 `[0, train_end)` 内严格计算局部 `fit_end`，同时完整保留 `calibration_fit` ‖ `embargo` ‖ `calibration_uq` ‖ `feedback_gap` ‖ `model_selection`（非空且零重叠）；真正数据不足的损坏站点仍严格抛 `ProtocolError`。

---

## 7. V45 四工作流架构根因闭环总表（`WS-1..WS-4`）

| 工作流 | 闭合根因编号 | 严格隔离负责文件 | 核心架构闭环与守恒不变量 |
| --- | --- | --- | --- |
| **WS-1 · 配额 429、24h VM 感知续跑、接力收官与服务竞态**（`coder-v45-lifecycle`） | `LC-1`, `B8`, `LC-3`, `LC-4`, `LC-5`, `LC-6a/b/c`, `LC-8` | `src/ecogym/episodes/{gateway,providers}.py`, `src/ecogym/evolution/{lifecycle,verify,loop}.py`, `src/ecogym/service.py`, `tests/test_v45_ws1_quota_lifecycle_rollover.py` | 解析 429 JSON 体精准区分永久配额耗尽（`quota_exhausted`）与瞬态限流，禁绝 16-token 假活探针绕过 180m `ServiceGate` 休眠窗；`verify_holdout` 增跨作业配额熔断保护已锁分回合；大规模 `provider_starved` 暂停轮次而非残缺对比；贯通 `vm_born_ts` / `vm_hard_cap_hours` / `min_rollover_vm_hours` 钳位死线并在旧 VM 剩余寿命不足时安全延后滚动（`rollover_deferred=True`）；`deadline_relay_checkpoint` 转为干净 `wall_clock_deadline` 收官；`round_finished` 记录活跃 `wall_seconds` 并修正 `c=4` 波次下界；加速跨 VM 孤儿租约过期、透传 `rollover_error`/`rollover_deferred`/`quota_exhausted` 并修复 `_threads` 释放竞态。 |
| **WS-2 · 单模块故障隔离、导入符号校验、帕累托免误驳与 ABI 预检**（`coder-v45-modules`） | `#64 #3`, `#65 B5`, `#65 B4`, `#64 #4`, `#65 B6`, `#64 #5` | `src/ecogym/harness/modules.py`, `src/ecogym/evolution/{evolver,experience,playbook}.py`, `src/ecogym/episodes/tools.py`, `src/ecogym/episodes/models/acquire.py`, `tests/test_v45_ws2_modules_evolver_playbook.py` | 故障隔离加载有效兄弟模块并显式上报损坏目录（根除 `suppress` 静默全丢）；AST 校验 `from harness_modules.<id> import <sym>` / 属性访问符号是否存在于 `impl.py` 并检测宽泛 `except` 吞 `ImportError`；`experience.py`/`playbook.py` 豁免通过的 `pareto_modularize`/`pareto_speedup`/`pareto_probe_repair` 候选免判 `INEFFECTIVE_NOOP`/`REFUTE`；冷启动单任务塌陷结构化诊断（不放宽毕业门控）；`submit_full` 24 样本探针超时按比例缩放并提前预警陡降（`spd < 0.25`）；`granite-tsfm` 下载前版本/ABI 兼容性预检。 |
| **WS-3 · `NEON_TOOK` 零泄漏稀疏分区与 Colab Cell 1–4 生命周期加固**（`coder-v45-neon-colab`） | `NEON_TOOK` (`#66 Bonus`/`#65 B7`), `LC-2`, `LC-3`, `LC-6d`, `#64 #6` | `src/ecogym/protocol/partitions.py`, `colab/EcologyRSI_Colab_V16_AllDomains_{ModeA_CPU_C32,ModeB_GPU_C16}.ipynb`, `scripts/build_colab_release.py`, `tests/test_v45_ws3_neon_colab_lifecycle.py` | 严格锁定全局 `validation`/`final_test` 边界的晚部署稀疏站点局部 `fit_end` 自适应（一次性解锁 5 套件，零泄漏）；Cell 4 保活循环新增 `service_down`/`quota_exhausted` 有界探测与自动 `/resume`（`ECOGYM_SERVICE_DOWN_WAIT_HOURS=6.0`）；导出 `ECOGYM_VM_BORN_TS`、`ECOGYM_VM_HARD_CAP_HOURS=23.0`、`ECOGYM_MIN_ROLLOVER_VM_HOURS=4.0` 与覆盖 L4/T4 的 `ECOGYM_COLAB_GPU_SAFE_CAP_HOURS` 并处理 `deferred` 延后滚动诊断；Cell 3 公网隧道主动 HTTP 探活自动轮换；Cell 4 启动 `POST` 规范解码 HTTP 400 仍执行 `INIT_SYNC`；`.mount_check` 与 `label` 对齐实际硬件降并发。 |
| **WS-4 & 集成封签 · Round-3 法医审计、主线实证文档与跨工作流接缝齐平**（`docs-v45-writer` + `integrator-v45`） | 实证晋升、跨层接缝与发行封签 | `README.md`, `docs/technical-appendix.md`, `CHANGELOG.md`, 本报告, `evolution/fold.py`, `episodes/{agent,judge,module_runner}.py`, `harness/__init__.py`, `tests/test_colab_release_sync.py` | 主文档晋升两路新完结 SQLite 验真留出 PASS（`v42_mc2_b` `0.31182`, `v42_mc2_a` `0.28894`），保留 MC2 `@2` 顶部峰值；严守口径标定非 PASS/未验证运行；补齐 `fold.py`/`agent.py`/`service.py`/`loop.py`/`judge.py`/`module_runner.py`/`harness/__init__.py`/Colab Cell 4 跨工作流接缝；最终封签代码提交 **`d06a941`**、**`3,204` 项**全仓单测与确定性 V45 **`EXPECTED_SRC_SHA = a6a23b5aa9a9`**（`a6a23b5aa9a9cebf4cf94679601c0605575effbf2203c703aee52e151f55528e`）。 |
