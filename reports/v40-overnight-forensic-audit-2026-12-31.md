# EcologyRSI-DSH V39 收官与 V40 跨夜实跑法医审计报告（2026-12-31）

> **审计口径与数据来源**：全部指标均直接提取自只读 SQLite 进化账本（`mode=ro&immutable=1`，零插值，快照时刻 `2026-12-30 16:13–16:19 UTC`，全库通过 `PRAGMA quick_check=ok`）及同目录 `harnesses.tar.gz`、`model_artifacts.tar.gz`、`acquired_registry.json` 与 Colab 实跑笔记本日志；外部基线同口径对照见 [`benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md`](../benchmarks/external_baselines/results_v2_control_disjoint/BENCHMARK_SUMMARY.md)。  
> **配套文档**：[主 README](../README.md) · [技术附录 D0-V39](../docs/technical-appendix.md#d0-v39-2026-12-2931-v39-五路收官法医账本44-留出通过-v40-跨夜实跑与-v38v42-架构演进)

---

## 1. 三代代码版本归属矩阵（严禁混同队列）

在归因跨夜现象时，必须严格区分 **V39（已部署完结）**、**V40（已部署跨夜实跑）** 与 **V41 `main` `HEAD`（`314b5f9`，尚未部署至 V40 实跑）** 三个独立代码队列：

| 代码队列 | 对应提交 | `EXPECTED_SRC_SHA` | 审计覆盖运行 | 核心工程增量 |
| --- | --- | --- | --- | --- |
| **V39** | `7131487` → `048455d` | `8667fcac5cd8` | `v39_gh1_mode_a`, `v39_gh1_mode_b`, `v39_lake1_mode_a`, `v39_mc2_mode_a`, `v39_mc2_mode_b` | `calibration_pre` 塌陷否决、消除 `exit=0` 误杀、`fit_len≥320` + Mode B 桩不变性探针、`ecogym_train_sdk` + `dry_run_custom_trainer`、生命周期留出预留。 |
| **V40** | `ff85a72` .. `868a1f9` / `33fd208` | `390cfa157760` | `v40_gh1_mode_b`, `v40_mc2_mode_b`, `v40_mc2_mode_a` *(另 `v40_lake1_mode_b` 仅就绪未启动)* | 24h 会话预算与幂等自动接续滚动（`auto_rollover`）、`K=2` 固定任务 `R=4` 留出、偏态枢轴-`t` + 相关 Westfall-Young max-T FWER、`600s+600s` 解耦停顿/限速补偿、槽位释放式 429 重试、`evaluate_artifact_inference_safety` 安全真源（SSoT）。 |
| **V41 (`HEAD`)** | `63a6082` .. `314b5f9` | `ac1c56a877bb` | *(仅在 `main` 分支，未部署至 V40 实跑)* | 批量 OOF TSFM `forecast_tsfm_batch()`、Broker 动态微批/公平调度、队列等待豁免 `WarmupCircuitBreakerOpen`、`quadratic_probe` 45s 硬上限、Mode A `modules/` 增量激活（`15%/100L`, `>1000L` 门控）、1-SE 接力收缩与快通决赛保护、`45–60s` 缩放不变性超时。 |

---

## 2. 全部 8 路活跃/收官实跑 SQLite 全景总表

| 运行别名 / Run ID | 队列 · 套件 · 模式 · 硬件 | 状态与耗时（UTC） | 代数 / 采纳 | 训练集轨迹（基线 → 最佳/纯模板） | 独立未见留出验收（`holdout_verified`） | 实跑回合（完成 / 超时 / `starved`）+ 快筛 | `modules/` / 模板行数 |
| --- | --- | --- | :---: | --- | --- | --- | :---: |
| **`v39_gh1_mode_a`**<br>`evo:113afc6e2e07` | V39 · `gh@1` · Mode A CPU (`c=12`) | **FINISHED** (`20.61h` = `20.07h`+`0.55h`) | `10/10` / **7** | `0.1610 →` **`0.2654`** (`g10a` 纯模板, `82.5%/78.1%`, `0%` viol) | **PASS ✅ `0.3077`** (`Δ +0.1102`, CI `[+0.0604, +0.1980]`, `R=[2,2]`, `Sonoma 0.3362`, `Auto 0.2791`, `77.5%/70.8%`, `9/9` 格正) | `91` (`90` fin, `1` TO, `0` stv) + `232` FT | `0` / `1,593L` |
| **`v39_gh1_mode_b`**<br>`evo:f36b0d8fabc4` | V39 · `gh@1` · Mode B **A100** (`c=8`) | **FINISHED** (`10.60h`, `wall_clock_deadline`) | `2/10` / **2** | `0.1542 →` **`0.3232`** (纯模板 **`0.3285`**, `90.0%/89.1%`, `0%` viol) | **PASS ✅ `0.2926`** (`Δ +0.1072`, CI `[+0.0040, +0.1958]`, `R=[1,1]`, `Sonoma 0.3338`, `Auto 0.2513`, `87.5%/83.3%`, 全 10 `0.3171`) | `72` (`70` fin, `1` TO, `1` TLA, `0` stv) + `0` FT | `0` / `769L` |
| **`v39_mc2_mode_a`**<br>`evo:f2d9f6c23cf1` | V39 · `mc@2` · Mode A CPU (`c=12`) | **FINISHED** (`13.47h`) | `10/10` / **2** | `0.2605 →` **`0.3240`** (`g8b`, `95.3%/93.2%`, `0%` viol) | **PASS ✅ `0.3264`** (`Δ +0.0637`, CI `[+0.0185, +0.1272]`, `R=[2,2]`, `B1 0.3485`, `B2 0.3044`, **`100%/100%`**) | `72` (`72` fin, `0` TO, `0` stv) + `84` FT | `0` / `781L` |
| **`v39_mc2_mode_b`**<br>`evo:7316f8fa1685` | V39 · `mc@2` · Mode B **L4** (`c=8`) | **FINISHED** (`9.67h`, `wall_clock_deadline`) | `6/10` / **3** | `0.2512 →` **`0.3139`** (`g4a` `tabm+realmlp`, **`100%/100%`**) | **PASS ✅ `0.3295`** (`Δ +0.0864`, CI `[+0.0407, +0.1362]`, `R=[2,2]`, `B1 0.3534`, `B2 0.3056`, `96.4%/95.0%`) | `56` (`56` fin, `0` TO, `0` stv) + `48` FT | `0` / `806L` |
| **`v39_lake1_mode_a`**<br>`evo:5d94007310a1` | V39 · `neon@1` · Mode A CPU (`c=12`) | **FINISHED** (`16.85h`, `wall_clock_deadline`) | `4/10` / **1** | `+0.0597 →` **`+0.0812`** (G4 池化 `8/8` 正, `95.8%`; G3a `+0.0706` / 纯模板 **`+0.0789`**, `100%/100%`) | **未执行**（`0` 回合 / `0` `exposures` / `0` `verify_failed`，收官后静默空转 `6.0h`） | `108` (`99` fin, `9` TO, `7` stv) + `44` FT | `0` / `743L` |
| **`v40_mc2_mode_a`**<br>`evo:6acc1bd3205b` | V40 · `mc@2` · Mode A CPU (`c=12`, `ri=0`) | **RUNNING** (G7, `7.1h`) | `6/10` / **4** | `0.2243 →` **`0.3026`** (`g5b`, `96.9%/95.5%`, 4/4 正) | 待完结 | `45` (`43` fin, `2` TO, `0` stv) + `48` FT | `0` / `598L` |
| **`v40_mc2_mode_b`**<br>`evo:149d0663af20` | V40 · `mc@2` · Mode B **L4** (`c=8`, `ri=1` from `7316f8fa`) | **FINISHED** (`5.63h`+`26.9m`) | `4/4` / **0** | `0.3139 → 0.3139` (`Δ=0`; `0/4` `playbook_updated`) | **INCOMPLETE (`decision=null`)**：`R=4` 种子均分 **`0.3314`**（`B1 0.3578`, `B2 0.3049`），因 `seed==final` 与 4 缺失 `.npz` 报 `predictions_unavailable` | `28` (`28` fin, `0` TO, `0` stv) + `36` FT | `0` / `983L` |
| **`v40_gh1_mode_b`**<br>`evo:380195cc630d` | V40 · `gh@1` · Mode B **Tesla T4** (`c=8`, `ri=1` from `f36b0d8f`) | **RUNNING** (G1, `8.8h`) | `0/8` 完 / **0** | **崩塌 `0.3285 → 0.1913`**（纯模板 `0.2237`, `86,595` `mt_err`） | 待完结（父 `f36b0d8f` 已 PASS `0.2926`） | `12` (`6` fin, **`5` TO, `1` TLA**, `0` stv) + `0` FT | `0` / `769L` |

> *注*：`v40_lake1_mode_b` 目录仅预置 `_bundles`，对应笔记本未执行。V39 五路全部实跑合计 `399` 回合 **`infra_failed = 0`、`exit0_infra = 0`**。

---

## 3. 核心正面突破（SQLite 验真）

1. **V39 `4/4` 已完成独立未见留出验收全线通过 ✅ — 纯 CPU Mode A 温室留出反超 Mode B GPU**：
   - **`v39_gh1_mode_a` (`evo:113afc6e2e07`, `722724e4108c`)** 完整跑满 10 代（`20.61h`、7 次采纳），在 G3 (`c2715ce61dbf`, `eot=-0.0024`) 触发 `auto_fast_track=True` 后将单代评测由 `172–250m` 压缩至 `6.2–8.1m`，连续堆叠双路径 OOF 凸岭回归 + 控制盲 kNN (`k=24`) + LightGBM 委员会 + 7 日同相位残差气候学，训集达 **`0.2654`**（`82.5%` pr / `78.1%` AC / `0.00%` viol），并在独立留出集（`Sonoma` + `Automatoes`，`R=[2,2]`）实现 **`0.1975 → 0.3077`**（`Δ = +0.1102`，95% CI **`[+0.0604, +0.1980]`**，**`9/9` 格全正**，`77.5%` pr / `70.8%` AC / `0.00%` viol；`Sonoma 0.3362`、`Automatoes 0.2791`，全 10 加权 `0.2738`）。
   - 该纯 CPU 方案在温室未见留出集上**反超 V39 Mode B GPU（`0.2926`）`+0.0151`**、反超外部可行 #1 `Online_CatBoost (0.3040)` `+0.0037`、反超静态可行 #1 `TabM_Control (0.2745)` `+0.0332`、反超专家 `expert_eq (0.2510)` `+0.0567`，并击败无门控 `Online_ExtraTrees (0.2912❌)` / `TimesFM25 (0.2859❌)` / `TabICLv2 (0.2828❌)`。
2. **NEON 稀疏湖泊首次 Mode A 正式采纳并 G4 稳步收官**：`v39_lake1_mode_a`（`evo:5d94007310a1`）在 G3a (`7c94642c48b3`) 以 `+0.0706`（纯模板 **`+0.0789`**、`8/8` 站全正、`100%/100%` pr/AC、`0%` viol）实现 NEON 首次纯 CPU 采纳；G4 刷新池化在任（`seq=1156`, 16 回合）进一步达 **`+0.0812`**（`8/8` 站全正、`95.8%/95.8%`、`0%` viol）。
3. **V40 新机制在 Mode A 与 Mode B 安全校验上实证奏效**：
   - `v40_mc2_mode_a`（`evo:6acc1bd3205b`）借 V40 `deterministic_template_superior_nondegrading` 于 G2（`det +0.01252`）较 V39 提前 2 代解锁快通，配合 `CONFIRMED_MICRO_STEP` 串联 G3 (`+0.00382`) → G4 (`+0.00559`) → G5 (`+0.00985`, 4/4 正)，前 6 代即录得 4 采纳（`0.2243 → 0.3026`），且 `0` 误拒 CI。
   - `v40_mc2_mode_b`（`evo:149d0663af20`）中，V40 `empirical_perturbation_verified` 与干跑符号检查成功于注册前拦下 `gLV-UDE` 符号违约，并准确将全部 3 个劣质新制品（`1a09e65e` TabPFN 蒸馏 `-0.508`、`cb27bde3` gLV-UDE `-0.173`、`48235be9` `patchtst_revin` `-0.0042`）标为 `safe_for_inference=False`，零污染 `model_tools.json`；同时其 `R=4` 种子复测独立印证 V39 `c848ec86` 留出均值稳定在 **`0.3314`**。

---

## 4. 四大跨夜异常根因法医拆解（严格对照 V41 `HEAD 314b5f9`）

### 4.1 `v40_gh1_mode_b`（`evo:380195cc630d`）基线崩塌（`0.3285 → 0.1913`）与 G0 耗时 `8.18h`

父运行 `evo:f36b0d8fabc4` 在 **A100 (`sm_80`, bf16 312 TFLOPS)** 上 `g2a` (`e1ac97999aae`) 每回合 `model_tool_seconds` 仅 `1.3–3.0s`、`model_tool_errors = 0`，纯模板达 **`0.3285`**。V40 自动滚动至 **Tesla T4 15GB (`sm_75`)** 后，5 项叠加缺陷共同引爆崩塌：

1. **`[UNFIXED_IN_HEAD]` [P0] T4 强制退回纯 FP32（`worker_main.py:1832`）**：`torch.bfloat16 if is_bf16_supported() else torch.float32` 跳过 Turing `sm_75` 的 FP16 Tensor Cores（`8.1` FP32 vs `65` FP16 TFLOPS = **8× 减速**，较 A100 bf16 慢 **38.5×**）。
2. **`[PARTIALLY_FIXED_IN_HEAD]` [P0] 未分块 900s `warmup_stage_tsfm` + 120s 熔断重试死循环（`broker.py:85, 6545-6770`）**：`model_selection` 含 `683–1,101` 个起点，整段在 T4 FP32 上超过 `900s` 触发超时并杀死工作进程（笔记本遥测 `15:55:50Z` 实锤 `VRAM 573 → 3 MiB` 重启），落入 `WarmupCircuitBreakerOpen (TTL=120s)` 后 `e1ac9799:L751` 的 `except Exception: pass` 静默退回纯 Ridge（`0.19–0.25`，与 A100 纯 Ridge `g1a` 一致）；每满 `120s` 熔断过期，内层循环的 `6,147–9,909` 次调用又重触发整段 `900s` 预热，12 回合累计产生 **`86,595` 次 `model_tool_errors`**、耗尽 **`47,547.5s`（`13.21h`）** 模型工具时间。实证对照：`ep:3b67862517e1`（`Croperators`）仅含 ~180 起点的本地验证 `<900s` 得 **`+0.3272`**，同一程序进入 `683` 起点裁判即超 900s 跌至 **`+0.2500`**。V41 已修复槽位等待误触熔断与新模板批量接口，但整段未分块 `warmup_stage_tsfm` 与 120s 死亡循环仍未解决。
3. **`[UNFIXED_IN_HEAD]` [P0] 裁判忽略 TSFM 灾难性错误率（`judge.py:1667-1686, 4058-4068`）**：`9/12` 回合虽含 `6,440–10,549` 次 TSFM 报错仍被标为 `sc_st="ok"`；`iGrow`（`-0.0976`, `77.3%` 覆盖）与 `IUACAAS`（`-0.8175`, `15.0%` 覆盖）在 `3600+1200=4800s` 耗尽被截断，拖累 G0 均分由纯 Ridge `0.2237` 进一步跌至 **`0.1913`**。
4. **`[UNFIXED_IN_HEAD]` [P0] `template_attribution_checked` 耗时 `33.7m (2022.8s)` 击穿 `1200s` 上限（`loop.py:10973-10994`）**：`_replay_templates` 未传递 `wall_deadline=deadline`，致 `judge.py` 自动追加 `+1200s` 工具延期，令 `iGrow (1936.0s)` 与 `TheAutomators (2022.4s)` 各空烧 2 轮 900s 预热。
5. **`[UNFIXED_IN_HEAD]` [P0] 滚动硬件档位盲视（`service.py:1670-1830`）**：A100 冠军直接以 `concurrency=8` 滚上 T4 且未记录 GPU 型号/算力；V39→V40 `measurement` 摘要变化亦令 Gen-0 复用率为 `0/8`。

### 4.2 `v40_mc2_mode_b`（`evo:149d0663af20`）0/4 采纳与破损留出（`complete=False`）

1. **`[UNFIXED_IN_HEAD]` [P0] 毒丸代码锁定（`98.5%` 留存）+ 3 重经验手册致盲（`0/4` `playbook_updated`）**：
   - `g1a` (`977c5b8f`) 引入 `+67` 行 `oth`（竞争物种密度）+ `TOT_RECON`（群落总量协调）逻辑，全部 8/8 候选留存 `66/67` 行。该模块在 `block1` 8 孔 `calibration_uq` 上制造 `+0.013..+0.017` 局部过拟合幻觉，却在每代隐藏期 `b1.control@2` 上稳定造成 **`-0.010..-0.014` 退化**，抵消了 G3/G4 真实机理增益（EWMA 偏置、`envxh`、3-seed bagging 将 `B1_OOD_A` 抬至 `+0.0080`、`b2` 抬至 `+0.0075`）。反观 V40 Mode A 在 G2 (`#229`) 显式证伪该特征后一路攀升。
   - 使用 `HEAD` (`314b5f9`) 代码直接回放该账本复现了精确 **`0/4` `playbook_updated`**，根因在三处叠加：① `experience.py:2991-3047`（`non_inc_base_protected` 在 `base=None` 时仍以未采纳失败候选为基线，豁免 `LOCAL_TO_HIDDEN_ILLUSION`）；② `playbook.py:1738-1741`（`_tradeoff_diff_mechanisms` 与未采纳失败兄弟求差抵消为 `[]`）；③ `playbook.py:260, 1784`（`len(mechs) >= 3` 一律禁止 `REFUTE`）。
2. **`[UNFIXED_IN_HEAD]` [P0] `seed == final` 破损留出与缺失 `.npz` 永久死锁（`loop.py:4751-4796`, `verify.py:512, 1135, 1945-1946`）**：0 采纳时仍运行单臂 `[("seed", seed)]` 浪费 `26.9m` L4 GPU（`_compare` 恒返 `None`）；同时 `verify.py:1946` (`intact[-1] if intact else done_entries[-1]`) 强行复用未随目录迁移到 V40 VM 的父运行回合，造成 `4 × predictions_unavailable`、`complete=False` 与 `holdout_settled=False` 永久阻塞后续滚动并触发重启无限重试循环。
3. **`[UNFIXED_IN_HEAD]` [P1] 滚动 G1 快通锁定、Evolver 停顿拉伸与 TabPFN 探针矛盾**：温启动 G0（`inc_rep=1`, 4 回合, 0/4 正 VOI）因 `_auto_fast_track_status` 硬要求子运行 `n_episodes >= 8` 导致 G1 浪费 `82.9m` / 20 回合全智能体评测（`loop.py:5534, 18179`）；G1 Evolver `#749` 遇 5 次 180s 流空闲被拉伸至 `72.9m` 后判 `infra_failed` 并重试 `42.4m`（合计 `115.3m` 占全进化 60%）；`Prior-Labs/TabPFN-v2-reg` 权重探针标 `invocable_now=False / requires_sandbox_py` 与包级 `builtin_pretrained` 自相矛盾，且短面板（`p90_segment_len=12`）在连续 2 族序列模型证伪后仍向第 3/4 族序列模型（gLV-UDE、`patchtst_revin`）倾斜。

### 4.3 `v39_lake1_mode_a`（`evo:5d94007310a1`）收官后 `6.0h` 静默空转与缺失留出

1. **直接 SQLite 回放定位**：`09:52:30Z` 写入 `evolve_finished`（剩 `5.51h`），仅 `42s` 后进程归零并在 `09:53:12→15:53:32Z` 空转 360 次心跳。实测该账本上 `_finished_view`、`suite.digest`、`holdout_leakage=[]` 全部通过且 `exposures=0`，锁定异常发生在 `ledger.claim_exposure()` 之前，首要抛错点为 `verify.py:1901` `_open("NEON_PRLA" | "NEON_TOOK")` 稀疏冷湖分区校验。
2. **三层缺口归属**：
   - V39 吞错未写 `verify_failed` → **`[ALREADY_FIXED_IN_V41_HEAD]`**（`loop.py:4803-4814`）；
   - `service.py:293-357` `_suite_readiness` 仅检查原始文件存在，不对留出任务执行 `Bench.open()` 预检 → **`[UNFIXED_IN_HEAD]`**；
   - Colab Cell 4 保活循环仅在启动时检查 `_needs_holdout_recovery`，运行中收官失败从不触发恢复，且反向阻塞自动滚动导致 6h 空转 → **`[UNFIXED_IN_HEAD]`**。

### 4.4 V41 `HEAD`（`314b5f9`）跨版本架构审查缺口

- **`[V41-GAP-1 · P0]` Mode B `candidates=2` 章程饥饿（`beam.py:232-245`）**：当 `predictor.py ≥ 500L` 且 `modules=0` 时，Mode B 两支被锁死为 `["nonlinear_model", "modular_capability"]`，领域/特征探索名额降为 0。
- **`[V41-GAP-3 · P1]` `>1000L` 单文件门控 `ecotk/` `+1L` 逃生舱（`evolver.py:4020-4025`）**：向内置 `template/ecotk/*.py` 追加 1 行即可绕过膨胀拦截；同时 `variants/` 差异统计受内置 `ecotk/` 噪声影响（V40 Mode A G5 `removed=2421`）。
- **`[V41-GAP-4 · P1]` 跨滚动上下文清零（`loop.py:13470-13495`）**：`stagnant_b` 与 `monolith_growing_b` 仅扫描当前子运行轮次。
- **`[V41-GAP-5 · P1]` 缺少 `pareto_probe_repair` 采纳路径（`suite.py:2030-2068`）**：导致 V39 GH1 Mode A G9 `d426f027`（`+0.000322`、Clausius–Clapeyron VPD 物理修复将探针由 `82.5% → 100.0%`）因 `below_practical_delta` 被拒，遗留留出 `heating_to_vpd` 失败。
- **`[ARCH-7 · P1]` 持久化溯源盲区**：Colab Cell 3 `verifications.tar.gz` 过滤规则致其恒为 `0B`，且 `meta.json` 缺少 `src_sha256`、`git_commit` 与 GPU 型号/显存/SM 字段。

---

## 5. V41 已修复项 vs V42 根因修复映射表（严守 `INV-1..INV-10`）

| 缺陷编号 | `HEAD (314b5f9)` 状态 | 关键源码位置 | V42 根因修复方向 |
| --- | --- | --- | --- |
| **RC-1 / RC-2 (GH1 T4)** | `[UNFIXED]` / `[PARTIAL]` | `worker_main.py:1832`, `broker.py:85, 5469, 6545` | 非 bf16 CUDA 启用 `torch.float16`（含有限值检查与 FP32 回退）；分块增量缓存 `warmup_stage_tsfm`；消除执行超时 120s 死循环并加入并发微批微等待。 |
| **RC-3 / RC-4 (Judge/TAC)** | `[UNFIXED_IN_HEAD]` | `judge.py:1667, 4058`, `loop.py:10973` | 裁判识别灾难性 TSFM 错误率阻止静默 `status="ok"` 污染；`_replay_templates` 透传硬 `wall_deadline`。 |
| **RC-1 (MC2 Playbook)** | `[UNFIXED_IN_HEAD]` | `experience.py:2991`, `playbook.py:260, 1738, 1784` | 以真实在任锚定 `LOCAL_TO_HIDDEN_ILLUSION` 与机制求差，支持跨轮次复发毒丸反驳（经实跑 SQLite 回放验证告别 `0/4` 致盲）。 |
| **RC-2 / ARCH-2 (Holdout)** | `[UNFIXED_IN_HEAD]` | `loop.py:4751`, `verify.py:512, 1945`, `service.py:1740` | `seed == final` 零采纳优雅结算留出；`verify.py` 严禁复用缺失 `.npz` 的历史记录（缺失则重排评测）。 |
| **RC-5 / ARCH-1 / RC-3 (Rollover)** | `[UNFIXED_IN_HEAD]` | `service.py:1670`, `loop.py:5534, 13470, 18179` | 记录并比对滚动前后 GPU 档位以自适应并发；跨滚动继承 `stagnant_b`、`monolith_growing_b` 与父运行快通资格。 |
| **RC-7b / RC-7c / ARCH-7** | `[UNFIXED_IN_HEAD]` | `service.py:293, 1349`, `colab/*.ipynb` Cell 3/4 | `_suite_readiness` 增加留出任务 `Bench.open()` 预检；Cell 4 保活循环内联有界留出恢复；`meta.json` 写入版本与 GPU 溯源字段。 |
| **V41-GAP-1 / 3 / 5 & RC-5 (MC2)** | `[UNFIXED_IN_HEAD]` | `beam.py:232`, `evolver.py:4020, 25340`, `suite.py:2030`, `acquire.py` | 修复 Mode B `candidates=2` 章程饥饿、封堵 `ecotk/` 门控逃生舱与 diff 噪声、短面板引导表格训练器、统一 TabPFN 桥接探测、新增严守 `INV-8`（`FWER≤0.05`）的 `pareto_probe_repair` 采纳通道。 |
| **RC-4 (Gateway Stall)** | `[UNFIXED_IN_HEAD]` | `gateway.py:79, 5189`, `loop.py:12445` | 约束单次垂死 Evolver 的累计停顿拉伸上限（保留 `INV-10` 统一 AIMD 与解耦 `600s+600s` 补偿）。 |
| **RC-7a / RC-8 (Lake1) & G9 Invariance** | **`[ALREADY_FIXED_IN_V41_HEAD]`** | `loop.py:4803`, `gateway.py`, `relay.py`, `module_runner.py:2511` | V40/V41 已修复 `verify_failed` 落账、429 槽位释放、1-SE 接力收缩与 `45–60s` 缩放不变性探针超时，本轮保持防回归不变量。 |
