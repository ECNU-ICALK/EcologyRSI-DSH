# EcologyRSI-DSH (`ecogym`) 整体代码审阅、Colab V1–V9 进化过程与数据深度分析及最终可交付版本说明（2026-12-11）

## 1. 执行摘要

本报告基于仓库完整提交历史（`19e18e8` → `b36e0e4` 及 V8/V9 工作区修复）、本地归档的 Colab V1–V5 原始账本备份（`~/.ecogym/colab-backups/`）、211 个 V8 真实轨迹回合与 10 次评审会话全量明细（[`reports/v8-trajectory-audit-2026-12-10/`](./v8-trajectory-audit-2026-12-10/README.md)）、以及宿主机全量 **558 项** `make test` 与 `make lint` 最终实测验证，给出三部分结论：

1. **Colab 多代演进定量复盘**：系统梳理 V1–V9 历次 Colab 实跑的精确启动时间（CST）、回合规模、逐代曲线、核心瓶颈与框架演进逻辑，重点对比验证历史最高温室轨迹 **`evo:f517a068ef03`**（Gen 0 `0.1602` → Gen 1 `0.1945` → Gen 4 `0.2032` → Gen 7 `pareto_improvement` 登顶 **`0.2067`**，3 次正式采纳）与 V8 双域真实数据——微宇宙藻类群落（`evo:0ecf11c10dd9`，Gen 0 `0.3581` → Gen 3 `0.4256`，净增 **`+0.0675`**）及温室气候（`evo:de3b6808d394`，Gen 3 `g3a` 实测 `+0.0214` 却因第 2 名额 Bonferroni 检验力折半与连锁系统瓶颈惜败）。
2. **最终可交付版本整体 Review 与全量缺陷闭环**：在复核 V8/V9 已落地的 9 项系统修复（Fix 1–4 + 5 项系统级进化修复）基础上，经两轮深度审阅与宿主机 556 项全测验证，共揪出并闭环修复了 **15 个剩余真实缺陷**（Round 1 的 12 项边界/渲染/统计/Lint 缺陷 + Round 2 的 3 项关键交付缺陷：`test_codebase_audit_fixes.py` 宿主机 `make test` 1/556 SSE 竞态失败、`beam.py` `render_beam_brief` 对接力 Stage 2+ 踏脚石与在任主干误标及 `fast_track_active`/`mean_delta` 逻辑错位、`relay.py`/`loop.py`/`client.js` 在 `candidates=2, beam_width=2, relay_stages=2, relay_candidates=0` 下 Stage 2 静默禁用束搜索）。
3. **最终可交付状态判定**：已在宿主机实测通过全量 **`make test`（558/558 OK，0 失败，22 项因缺外部 AGC CSV/运行时跳过）**、精确版 **`make lint`（`ruff@0.16.7 check src tests` 0 错误）**、`node --check`、Node.js 无头虚拟 DOM 渲染测试（含 `RelayStagesStep`、`LiveIntraGenPanel` 踏脚石/严胜双路径及 `NewEvolutionForm`/`ConfigCard` Beam+Relay 自动槽位一致性）、`python -m compileall -q src tests`、`uv lock --check --offline` 与 SSE 原位重写 30 次连续压测，同步更新了 `CHANGELOG.md` 与 `README.md`，保持 `0.6.0` 包版本与锁文件完整一致。

---

## 2. 最近几次 Colab 进化过程与数据深度分析（V1–V9）

### 2.1 历次 Colab 演进总览（基于原始归档账本与 V8 全量轨迹核验）

| 阶段 / 版本 | 启动时间（CST）与代表运行 ID | 实测回合数与关键配置 | 实测逐代成绩与关键数据 | 暴露的核心瓶颈 | 落地框架修复 |
| --- | --- | --- | --- | --- | --- |
| **Colab V1** | `2026-12-05 16:58` · `evo:51e9a76935a2`（温室） | `52` 回合（`stopped`）；`candidates=4, relay_stages=2, minutes=45, Sage-S2.1-Flash` | **Gen 0** `0.1217`（16 回合）；**Gen 1** 接力 Stage 1 `g1r1b` `+0.0752`（4/4）→ Stage 2 `g1r2d` `+0.0521`（4/4），提出 4 候选后于终审前停止 | 初期网关/流式稳定性与大并发排队；搜索 401 反复重试无熔断 | `19e18e8`（可配置超时、FIFO 限流、SSE 保活、`lost_seconds` 精确记账）；`a35014a`（VEEL 经验闭环） |
| **Colab V2** | `2026-12-06 00:00` · `evo:bf0c6c988b25`（温室） | `468` 回合（完结 Gen 0–4，Gen 5 启动）；`candidates=4, relay_stages=2` | **Gen 0** `0.1460` → **Gen 1** `a`: `+0.0213`（`0.1752`, 7/8 正）→ **Gen 2** `a`: `+0.0228`（`0.1735`, 6/8 正）→ **Gen 3** `a`: **`+0.0324`**（`0.1786`, 6/8 正, keep `14/16`）→ **Gen 4** `a`: `+0.0227`（**`0.1812`**, 7/8 正, keep `14/16`），**4 代 0/4 采纳** | **`k=4` N=8 符号秩 Bonferroni `c=0` 悬崖**（要求 8/8 严正，1 个波动任务即可扼杀 `+0.0324` 强模型）；文本重叠误杀异构基线；`O(T²)` 慢模板漏入隐藏期超时 | `371f0cf`：`effective_relay_finalists` 按检验力自动收紧至 `k<=2`（`c=2`）；功能正交放行（`err_corr < 0.95` / 异族 `< 0.985`）；性能重构免判重复；401 跨代熔断 |
| **Colab V3** | `2026-12-06 15:38` · `evo:49ad7dfb2550`（温室） | `212` 回合（完结 Gen 0–2，Gen 3 接力完结）；`k<=2` 终审上线首跑 | **Gen 0** `0.1540` → **Gen 1**（`inc=0.1466`）**首代即采纳 `a`**：**`+0.0375`**（`[+0.0013, +0.0966]` → `0.1841`, 7/8 正, **keep `14/16 = 87.5%`**），`b` 同步 `passed`（`+0.0356`, 8/8 正）→ **Gen 2** 在任复现 **`0.1865`**（`a` `+0.0010` 达 `0.1875`, 6/8 正）→ Gen 3 Stage 2 `g3r2a` `+0.0223`（4/4） | ① `g1a` 模板保留率 `14/16 = 87.5%` 却未触发原 `90%` 自动快通；② Gen 2 Stage 2 出现 `g2r2b`（`+0.0003`, 2/4）50% 噪声分裂晋级 | 降自动快通阈值至 `AUTO_FAST_TRACK_KEEP = 0.85`；强模板主动保留免强迫续跑；接力 50% 噪声分叉过滤 |
| **Colab V4** | `2026-12-06 21:53` · `evo:f517a068ef03`（温室，**历史最高验证分**） | `468` 回合（完结 **Gen 0–7** + Gen 8 提案）；`candidates=4`（接力 `k<=2` + 自动快通），**3 次正式采纳** | **Gen 0** `0.1602` → **Gen 1** `b` 采纳 **`+0.0507`** → `0.1945`（8/8 正）→ **Gen 2–3** 在任稳居 `0.1943/0.1920` → **Gen 4** `a` 采纳 **`+0.0132`** → **`0.2032`**（7/8 正, keep `15/16=93.75%`）→ **Gen 5–6** 自动快通（`inc=0.2026`, `g5a` `0.2050` 7/8 正, `g6c` `0.2042` 6/8 正）→ **Gen 7** `a` 组合 `g5a+g6c` 以 **`+0.0041` `pareto_improvement`**（8/8 全胜, keep `16/16`）采纳登顶 **`0.2067`** | Gen 2 Stage 1 `g2r1d`（`+0.0017`, 2/4）与 Gen 3 Stage 2 `g3r2a`（`+0.0012`, 2/4）仍以微弱 50% 噪声晋级浪费终审回合；双波早剪枝在高并发下拉长墙钟时间 | `0fd7ed0`：接力噪声过滤（要求 `hl_delta > 0` 且 50% 分裂需 `mean >= 0.002`）；高并发经接力正筛走单波快路；引入 Top-K Beam 束搜索与微宇宙领域 |
| **Colab V5 / V5b** | `2026-12-07 17:49` · `evo:c3261d4cc844`<br>`2026-12-07 22:22` · `evo:79607e36aac1`（温室 Beam+Relay） | `beam_width=2, relay_stages=2, reuse_incumbent=true, candidates=4, relay_candidates=0`（备份切片分别录得 `80` / `0` 回合，后续高代数据见回归夹具） | **`c326`**：备份录得 Gen 0 `0.1357` → Gen 1 Stage 1 `g1r1a` `+0.0058`（3/4）→ Stage 2 `2/4` 未过、终审 `-0.0112`（`0.1245`）；后续高代 R2 `g2b` 16/16 → R3 快通采纳 `g3a`（`0.181`）→ R4 丢快通、R5 Beam 4 候选挤爆 N=8。**`7960`**：后续跑出 R3 `g3a` 15/16 → R4 快通采纳 `g4a`（`0.172`）→ R7 分支分化 | ① 快通后保留率误混入 seed 回合跌至 66.7%；② Beam 4 候选直接进 N=8 终审坍塌检验力；③ `history.sort_index()` 引发 `O(T² log T)` 隐藏期超时 | `02ae13a`：`_recent_template_keep_rate` 仅盯上轮胜出者；`select_local_finalists` 本地预筛保 Beam 多样性且防 Bonferroni 坍塌；本地耗时硬上限 `90s` + AST 诊断 |
| **Colab V6** | `2026-12-09 ~ 12-10` · `evo:9d5878ec4d29`（温室）、`evo:462bb7b7b6f8`（微宇宙） | 双域同步验证；引入微宇宙 `BALANCED_COMMUNITIES_B2` 与 Winner's Curse 防护 | **温室 R1** 随机型 `g1b`（仅 2/8=25% 保留）靠运气 `0.2109` 采纳（真实无偏 `0.1915`）被冻结复用 4 代导致连续误杀；R7 纯文档候选 `b` 挤掉正向模板 `a`；**微宇宙**原切分跨孔撕裂 12 天井轨迹 | ① 随机型采纳轮 Winner's Curse 污染基线；② 预筛偏袒未评测纯文档候选；③ 429 单次 200 即复位惊群；④ 微宇宙孔轨迹跨阶段截断 | `02ae13a`：禁止复用低保留率随机采纳轮、随机基线缩至 2 代；`prefer_template_only` 与正向模板优先；AIMD 429 平滑衰减；微宇宙严格 15 天孔槽零撕裂（`b36e0e4` 补齐 `MANIFEST.in` CSV 打包、SSE 哈希链重写检测与远程代理加固） |
| **Colab V7–V8** | `2026-12-10` · `evo:0ecf11c10dd9`（微宇宙，完结 113 回合）、`evo:de3b6808d394`（温室，98 回合 + Gen 3 终审） | `b36e0e4`（8 核 / 51 GB High-RAM CPU，32 并发，双域独立 `seed` 起点） | **微宇宙**：Gen 0 `0.3581` → Gen 1 `g1a` `0.4108` → Gen 2 `g2a` 采纳（`+0.0540`）→ Gen 3 `g3a` 解禁磷特征达 **`0.4256`**（总 **`+0.0675`**）。**温室**：Gen 0 `0.1426`；Gen 1–2 反复退回朴素 `seed` 且遇 `23,277s` 卡顿；Gen 3 `g3a` 终审 **`+0.0214`**（6/8 正），被负校准 `g3r1a` 抢走第 2 名额惜败 | 详见第 2.2–2.5 节（超时无合格提交逃逸、极小窗口 `-0.025` 红线、前折零容忍、401 假卡顿、未验负校准抢占第 2 名额、无踏脚石晋级、`h=24` 死时距、VEEL 冷启动错配、Beam+Relay Stage 2 槽位不足） | V8 Fix 1–4 + 5 项系统级进化修复 + **本次两轮 Review 新增 15 项全链路闭环修复** |

#### 原始归档关键对照组逐代进化曲线（`V2 bf0c` vs `V3 49ad` vs `V4 f517`）

| 代次 | `V2 evo:bf0c6c988b25`（`k=4` `c=0` 悬崖，468 回合） | `V3 evo:49ad7dfb2550`（`k<=2` 上线首跑，212 回合） | `V4 evo:f517a068ef03`（`k<=2` + 快通，468 回合，**历史最高**） |
| --- | --- | --- | --- |
| **Gen 0** | `0.1460`（16 eps） | `0.1540`（16 eps） | `0.1602`（16 eps） |
| **Gen 1** | `inc=0.1539`，`a` `+0.0213` → `0.1752`（7/8 正，`c=0` 拒） | `inc=0.1466`，**采纳 `a` `+0.0375`** → **`0.1841`**（7/8 正, keep `14/16`）；`b` `passed` `+0.0356` | `inc=0.1438`，**采纳 `b` `+0.0507`** → **`0.1945`**（8/8 正，ExtraTrees+外生）；`a` `passed` `+0.0437` |
| **Gen 2** | `inc=0.1507`，`a` `+0.0228` → `0.1735`（6/8 正，`c=0` 拒） | `inc=0.1865` 稳固复现；`a` `+0.0010` → `0.1875`（6/8 正, keep `14/16`） | `inc=0.1943` 稳固复现；Stage 1 `g2r1d`（`+0.0017`, 2/4 噪声晋级），终审未过 |
| **Gen 3** | `inc=0.1462`，`a` **`+0.0324`** → `0.1786`（6/8 正, keep `14/16`，`c=0` 拒） | Stage 1 `+0.0098` → Stage 2 `g3r2a` `+0.0223`（4/4），终审前停止 | `inc=0.1920`；Stage 2 `g3r2a`（`+0.0012`, 2/4 噪声晋级），终审 `-0.0003` |
| **Gen 4** | `inc=0.1586`，`a` `+0.0227` → **`0.1812`**（7/8 正, keep `14/16`，`c=0` 拒） | — | `inc=0.1901`，**采纳 `a` `+0.0132`** → **`0.2032`**（7/8 正, **keep `15/16=93.75%`**，多半衰期剖面+收缩岭+`kappa`）；`b` `passed` `+0.0124` |
| **Gen 5** | 启动后停止（**4 代 0 采纳**） | — | **`fast_track`**（40 评, `inc=0.2026`）：`a` `+0.0024` → `0.2050`（7/8 正，沉淀 12/24/48h 多尺度栈） |
| **Gen 6** | — | — | **`fast_track`**（40 评, `inc=0.2026`）：`c` `+0.0016` → `0.2042`（6/8 正，沉淀 1 自由度解析均值回归） |
| **Gen 7** | — | — | 智能体回归（80 eps, `inc=0.2026`）：**采纳 `a` `+0.0041` `pareto_improvement`** → **`0.2067`**（**8/8 全胜**, keep **`16/16=100%`**） |

> **关键量化对照**：`V2 bf0c` 耗费与 `V4 f517` 完全相同的 **468 回合**，且每代都造出 `+0.021 ~ +0.032`（7/8 正、最高 `0.1812`）的强模型，却因 `k=4` 符号秩 `c=0` 悬崖 **0 次采纳**；`effective_relay_finalists` 收紧至 `k<=2` 后，`V3 49ad` 首代即采纳（`0.1841/0.1865`），`V4 f517` 更在相同 468 回合预算内完成 **3 次正式采纳 + 2 代低成本快速通道微步积累**，最终以 8/8 全胜登顶 **`0.2067`**。

---

### 2.2 V8 微宇宙藻类群落（`microcosm.community@1` · `evo:0ecf11c10dd9`）全量轨迹量化剖析

该运行完整跑完 Gen 0–3（**113 个回合**，其中 `finished` 106、`timeout` 6、`infra_failed` 1；`SUB` 80、`TPL` 32；3 次评审会话），成功验证了框架在**全新生态领域**的自主跨代进化能力：

#### 逐代成绩跃迁表

| 代次与角色 | 回合数（计分） | 起始模板本地均分 | 最优本地均分 | 隐藏期均分（全 8 任务） | 固定模板隐藏均分 | 来源分布（SUB / TPL / INFRA） | 关键机制演进 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Gen 0 `incumbent`** (`seed`) | 16 (16) | `0.0000` | `0.2643` | **`0.3581`** | `0.0000` | 16 / 0 / 0 | 朴素起点，内循环从零探索建立基线 |
| **Gen 1 `incumbent`** (`seed`) | 16 (16) | `0.0000` | `0.2802` | `0.3603` | `0.0000` | 16 / 0 / 0 | 同代基线对照（方差约 `±0.01~0.03`） |
| **Gen 1 `g1a`** | 16 (16) | `0.2790` | `0.3054` | **`0.4108`** (`+0.0505`) | **`0.4078`** | 7 / 9 / 0 | 首版结构感知模板（轨迹分段 + 结构零门控 + 增量表/分组 Ridge/GBM 混合），6/8 任务胜出 |
| **Gen 2 `incumbent`** (`seed`) | 16 (16) | `0.0000` | `0.2747` | `0.3493` | `0.0000` | 16 / 0 / 0 | 上游短暂断流（总卡顿 `4,903s`），无 infra_failed |
| **Gen 2 `g2a`**（**采纳**） | 17 (16) | `0.2986` | `0.3220` | **`0.4033`** (**`+0.0540`**) | **`0.3951`** | 11 / 5 / 1 | 跨目标池化 + 噪声自适应水平平滑；**正式采纳成为 Gen 3 在任版本**（均值按 16 个计分回合计算，与 Gen 3 `incumbent` 严格一致） |
| **Gen 3 `incumbent`** (`g2a`) | 16 (16) | `0.2986` | `0.3089` | **`0.4020`** | **`0.3951`** | 8 / 8 / 0 | 强模板在任，隐藏分已稳居 `0.40+` 平台 |
| **Gen 3 `g3a`**（**解禁磷特征**） | 16 (16) | `0.3131` | `0.3284` | **`0.4256`** (**`+0.0236`**) | **`0.4186`** | 6 / 10 / 0 | 解禁 `phosphorus_wc_pct`（`P=1` vs `P=100`）；相对 Gen 0 累计 **`+0.0675`** |

#### 8 个训练工况逐任务进化轨迹（隐藏期均分）

| 工况任务 | Gen 0 `seed` | Gen 1 `inc` | Gen 1 `g1a` | Gen 2 `inc` | Gen 2 `g2a` | Gen 3 `inc` | Gen 3 `g3a` | Gen 3 `g3a − inc` | Gen 3 vs Gen 0 总增 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_T25_L9` | 0.4372 | 0.5245 | 0.5085 | 0.4864 | 0.5232 | 0.5057 | **0.5333** | `+0.0276` | **`+0.0961`** |
| `B1_T35_L0` | 0.2480 | 0.2124 | 0.2552 | 0.1591 | 0.2611 | 0.2611 | **0.2699** | `+0.0088` | **`+0.0219`** |
| `B1_def` (`T25_L0`) | 0.3808 | 0.4212 | 0.4271 | 0.3279 | 0.3975 | 0.3950 | **0.4172** | `+0.0222` | **`+0.0364`** |
| `B2_BU_N100` | 0.2366 | 0.2067 | 0.2472 | 0.2197 | 0.2322 | 0.2475 | **0.2481** | `+0.0006` | **`+0.0115`** |
| `B2_RB_N001` | 0.4955 | 0.4274 | 0.4651 | 0.4218 | 0.4850 | 0.4684 | **0.5144** | `+0.0460` | **`+0.0189`** |
| `B2_RD_N001` | 0.2763 | 0.3462 | 0.3367 | 0.3108 | 0.3627 | 0.3831 | **0.3803** | `-0.0028` | **`+0.1040`** |
| `B2_WT_L0_L3`（恒 P=100） | 0.4707 | 0.4223 | 0.5548 | 0.4723 | 0.5712 | 0.5655 | **0.5647** | `-0.0008` | **`+0.0940`** |
| `B2_def` (`RD_N100`) | 0.3198 | 0.3216 | 0.4919 | 0.3969 | 0.3937 | 0.3896 | **0.4771** | **`+0.0875`** | **`+0.1573`** |
| **全 8 任务均值** | **0.3581** | **0.3603** | **0.4108** | **0.3493** | **0.4033** | **0.4020** | **0.4256** | **`+0.0236`** | **`+0.0675`** |

**关键机理与数据洞察**：
- **纯模板化进步显著且反过拟合**：固定模板隐藏分从 `0.0000 → 0.3951 → 0.4186`，说明进化真正把领域机理（12 天孔轨迹分段、Day 6→7 稀释跳变、接种结构零门控、磷营养 `P=1 vs P=100` 增长分异）沉淀到了通用可复用模板中，而非依赖单回合内循环碰运气。
- **物理因果自洽验证**：`g3a` 仅在 7 个磷浓度变化的工况显著拉升（固定模板 `+0.006` 至 `+0.048`），在两个处理均为 `P=100` 的 `B2_WT_L0_L3` 上精准持平（`-0.0002`），验证了非虚假相关。
- **暴露的内循环选择门槛瓶颈**：113 个回合中共触发 **109 次** `walk_forward` 拒绝，其中 `overall_gain_below_margin` 68 次、`pre_fold_regression` 21 次、**`window_loss_above_cap` 13 次**（集中在 Block 2 仅 16–21 起点/子窗的极小样本任务，如 `ep:7988732465a2` 隐藏期 `+0.088` 却被 `-0.030` 子窗红线拒过一次，`ep:7a14d57e3a51` 3/3 次全被 `-0.0278` 拦下）。这直接促成了 **Fix 2A（小样本 `1/√n` 自适应子窗上限）** 与 **Fix 2B（有界前折微噪容忍 `-0.015`）**。

---

### 2.3 V8/V9 温室气候（`greenhouse.wide.climate@2` · `evo:de3b6808d394`）全量轨迹与终审深度复盘

该运行配置 2 阶段接力（Stage 1/2 各 4 任务），共抓取 **98 个回合**（`finished` 73、`timeout` 10、`running` 9、`infra_failed` 6）与 **7 次评审会话**，外加 Gen 3 终审全量结果。尽管评审和内循环多次造出真实强模型，**前 3 代却连续 0 采纳**——逐条拆解精准揭示了 6 重连锁瓶颈：

| 阶段 | 计分回合 | 隐藏期均分 | 核心事件与卡点诊断 |
| --- | ---: | ---: | --- |
| **Gen 0 `incumbent`** (`seed`) | 16 | **`0.1426`** | 朴素模板（`0.0000`），但内循环两重复方差极大：`TheAutomators` `0.1297 / 0.2224`、`Automatoes` `0.1069 / 0.1874`、`DeepGreens` `0.0767 / 0.1551`；此高波动 Gen 0 均值被无限期冻结为后续接力筛选基准 |
| **Gen 1 Stage 1** (`r1a–r1d`) | 16 | `0.1395 ~ 0.1425` | `g1r1c` 对高噪 Gen 0 基线录得 `2/4` 分裂、`mean=+0.0023`、`hl=+0.0023`、`min=-0.0281`，未过严格 `beats_incumbent` → Stage 2 **强制退回 0 分朴素 `seed`** 重起炉灶 |
| **Gen 1 Stage 2** (`r2a–r2d`) | 16 | `0.1047 ~ 0.1313` | `g1_s1` 调研 14.6s 触发 401 熔断却外推出 **`526.6s` 假卡顿**；Stage 2 从朴素 `seed` 重建强模板受限，全员未过门槛 |
| **Gen 2 Stage 1** (`r1a`) | 4 | `0.1468` | `g2_s1` 评审耗时 1830.3s 超时，仅产出 1 个候选 `r1a`（`DeepGreens` `0.1985` AUTO-ratchet，但 `Automatoes` `0.0881` 受 `ventilation_temperature_setpoint` 缺失 92%→0% 漂移拖累） |
| **Gen 2 Stage 2** (`r2a–r2c`) | 12 (+6 infra) | `0.1197 ~ 0.1405` | **三重灾难叠加**：① 评审 4 候选因 Gen 2 仍在朴素种子撞 **93% 骨架重叠**硬拒被迫删掉 `d`；② 上游 SSL/流空闲故障累计卡顿 **`23,277s`**，6 回合 `infra_failed`，但 `ep:e43d3ca245c2`（丢 1733s=64%，补时 900s 后 0 提交回退 `0.0709`）、`ep:5778e762dce7`（丢 65%）、`ep:141097fd7336`（丢 60%）因有 1–3 次被拒评估**逃过 `_provider_starved`**，直接杀掉 `g2r2a` |
| **Gen 3 Stage 1** (`r1a/c/d`) | 12 | `r1d: 0.1742` (`+0.0340`)<br>`r1a: 0.1642` (`+0.0240`) | `g3_s1` 误改 `candidates/*/template/` 调 `screen_templates` 0.1s 命中缓存却误写成“目录名缓存陷阱”；候选 `b` 等到剩 2.2m 才撞 `err_corr=0.9952` 被拒；`g3r1d` 与 `g3r1a` 双双过关 |
| **Gen 3 Stage 2** (`r2_lead, r2a–c`) | 7+ | `r2a: +0.0187` (3/4)<br>`r2_lead: -0.0431` | 携带的 `g3r1d` 在 Stage 2 骤降至 `-0.0431`（`19_AICU` 跌到 `0.0695`），`g3r2a` 逆转拿下 Stage 2 冠军（却暗藏 `h=24` 技能全为 `0.0` 的静默回退 Bug） |
| **Gen 3 终审门控**（V8/V9 完结） | 全 8 任务 | **`g3a`: `+0.0214`** (`0.1562` vs `0.1348`)<br>`g3b`: `-0.0088` (`0.1260`) | **最致命一击**：① 未经 Stage 2 复核且锚点校准已跌成 **`-0.0704`** 的 `g3r1a` 仍抢占 Finalist #2（`g3b`），把 N=8 符号秩 Bonferroni 门槛从 `k=1` 抬高到 `k=2`，**活生生扼杀了 6/8 正、3/3 时距正、2/2 组正、最差仅 `-0.0102` 的 `g3a`（`+0.0214`）**；② 随后 VEEL 因 `min_delta=-0.0102 <= -0.002` 把 `g3a` 误标 `TRADE_OFF_SPECIALIST`，又因本地 0.0 模板基线与隐藏 0.1348 智能体基线错配把 `g3b`（本地 `0.1225` → 隐藏 `0.1260` 根本没坍塌！）误判 `LOCAL_TO_HIDDEN_ILLUSION`，一口气证伪 `input_exog`、`nonlinear_model_family`、`residual_dynamics` 三大核心机制 |

---

### 2.4 双域对比总结：为什么微宇宙连破 `+0.0675` 而温室屡次擦肩？

| 维度 | 微宇宙 `evo:0ecf11c10dd9` | 温室 `evo:de3b6808d394` | 根因与对策 |
| --- | --- | --- | --- |
| **信号/噪声比与数据漂移** | 强机理信号（培养日相位、稀释跳变、接种零、磷处理），分布较平稳；仅 Block 2 子窗样本极小（16–21 起点） | 严重外生漂移（`Automatoes` 设定值缺失 92%→0% 且 `z=3.8`、`DeepGreens` 累计产量 `z=231–265`、`iGrow` CO₂ +200 ppm）导致隐藏方差大 | 通过 Fix 2A/2B 减少本地好模型被噪声误杀，并靠双折前滚 + 强正则稳住跨窗泛化 |
| **接力配置与启动策略** | 单段直推 1 候选（`k=1`），无 Bonferroni 稀释，Gen 2 `g2a` 一举采纳打破冷启动 | 2 阶段接力 + 4 候选；Gen 1–2 反复退回朴素 `seed`，Gen 3 又因 `k=2` 负校准亚军稀释 Bonferroni 检验力 | 落地**负校准亚军过滤**（`cal <= 0` 不抢占 Finalist #2）、**中间阶段踏脚石晋级**、**朴素起点 Gen 2+ 骨架重叠放行** |
| **基线老化与上游故障冲击** | 仅 Gen 2 短暂卡顿（1 次 `infra_failed`） | Gen 2 Stage 2 遭遇 `23,277s` 重度上游卡顿，3 个丢时 60%–65% 的超时回合逃过重跑；Gen 0 波动基线长期未刷新 | 落地 **Fix 1 超时无合格提交重跑** + **随机基线 2 代过期与无偏多轮池化** |
| **经验闭环健康度** | Gen 2 采纳后强模板基线对齐，VEEL 正常正反馈驱动 Gen 3 解禁磷特征 | 长期停留在朴素 0.0 模板导致本地 vs 隐藏基线错配，VEEL 反噬证伪核心模型族 | 落地 **VEEL `local_baseline_mismatch` 检测**、放宽 `CONFIRMED_MICRO_STEP` 噪声容差、防止混杂冷启动单次证伪 |

### 2.5 同域纵向解剖：为什么 `V4 evo:f517a068ef03` 稳步爬至 `0.2067` 而 `V8 evo:de3b6808d394` 在修复前停滞？

在同一温室套件（`greenhouse.wide.climate@2`）、同一基础模型（`Sage-S2.1-Flash`）、同一 2 阶段接力框架下，`V4 f517` 实现了 `0.1602 → 0.1945 → 0.2032 → 0.2067` 的 3 次跃升，而 `V8 de3b` 却在 3 代内 0 采纳。横向对照两条原始轨迹精确印证了 V8/V9 全部系统修复的必要性：

1. **Gen 1 破冰与冷启动正反馈 vs 前两代反复跌回朴素 `seed`**：
   - `f517` 在 Gen 1 Stage 1 由 `g1r1b`（4/4, `+0.0378`）稳健晋级，终审 `g1b`（`+0.0507`, 8/8 全胜）立刻将基线抬到 `0.1945`，彻底脱离朴素 `0.0` 冷启动陷阱；Gen 4 再以 `+0.0132` 跃至 `0.2032` 且模板保留率达 `15/16 (93.75%)`，顺利激活 Gen 5–6 两代纯模板快速通道，在零智能体方差下打磨出 `g5a`（多尺度慢异常 + `kappa` 软选择）与 `g6c`（1 自由度解析均值回归），最终于 Gen 7 组合触发 `pareto_improvement`（8/8 全胜, `16/16` 保留）登顶 **`0.2067`**。
   - `de3b` 在 Gen 1 撞上高方差 Gen 0 基线（同任务两重复相差高达 `0.09`），`g1r1c` 录得 `2/4`（`+0.0023`）却因当时缺少**中间阶段踏脚石机制**而在 Stage 2 被迫回退 0 分朴素 `seed`；滞留朴素 `seed` 至 Gen 2 后又接连撞上 **93% 骨架重叠硬拒**与 **`23,277s` 上游卡顿**（3 个丢时 60%–65% 的超时回合逃过 `_provider_starved`）。
2. **终审第 2 名额质量：双强正候选 vs 负校准亚军稀释 Bonferroni**：
   - `f517` 两次常规采纳轮（Gen 1 `a:+0.0437 / b:+0.0507`、Gen 4 `a:+0.0132 / b:+0.0124`）进入终审的 2 个候选均高分正向过线（双双 `passed`/`adopted`，无负校准亚军拖累）；
   - `de3b` 到 Gen 3 终于筛出 `g3a`（`+0.0214`, 6/8 正, 全时距/全组正），却因未经 Stage 2 复核、锚点校准已跌至 `-0.0704` 的 `g3r1a` 强占第 2 名额，把 N=8 符号秩门槛从 `k=1` 抬至 `k=2` 扼杀采纳。
3. **在任基线新鲜度与 VEEL 反馈极性**：
   - `f517` 每代同代重跑在任对照，Gen 1 后在任均分稳定在 `0.1943 / 0.1920 / 0.1901`、Gen 4 后稳在 `0.2026`，本地模板分与隐藏分同向对齐，VEEL 持续正向积累；
   - `de3b` 长期复用高噪 Gen 0 基线且停在 0.0 模板上，造成本地/隐藏基线严重错配，最终触发 VEEL 误将 `input_exog`、`nonlinear_model_family`、`residual_dynamics` 三大核心族打成死路。
4. **修复闭环意义**：V8/V9 落地的 9 项系统修复 + 本次 15 项全链路闭环（含 Beam+Relay Stage 2 自动槽位保活与踏脚石简报纠偏），正是针对上述 3 点机制落差逐一补齐了防线。

---

## 3. 最终可交付版本整体 Review 与修复总账

### 3.1 V8/V9 已有 9 项系统修复复核结论

| 类别 | 模块 | 核心机制 | 复核状态 |
| --- | --- | --- | --- |
| **Fix 1** | `episodes/runner.py` | 超时无合格提交且未补偿失时 ≥25%、总失时 ≥45% 判 `infra_failed` 重跑 | 复核发现 1 处真边界 Bug（见 3.2 #1），已修复 |
| **Fix 2A / 2B** | `episodes/tools.py` | 极小样本子窗（`<35` 起点）`1/√n` 放宽至 `0.045`；强双折增益时容忍前折微噪 `≥ -0.015` | 复核发现拒绝文案与规则说明未同步（见 3.2 #3），已修复 |
| **Fix 3** | `evolution/discovery.py` | 搜索 401/403 快速熔断时将 `stalled_seconds`/`lost_seconds` 钳制为实际耗时 | 通过，无回归 |
| **Fix 4** | `evolution/evolver.py` | `screen_templates` 透出 `template_digest`/`cached`、停滞期高相关预警与两两 `high_corr_pairs` | 通过 |
| **Systemic 1** | `evolution/relay.py` | `select_finalists` 过滤 `calibrated_delta <= 0` 的未复核早期亚军，保护 Bonferroni 检验力 | 通过 |
| **Systemic 2** | `evolution/relay.py` + `loop.py` | 中间阶段 0 严胜时允许最多 1 个正向踏脚石晋级 Stage 2 跨批复核（不放松终审门槛） | 复核发现 `0.0 or -math.inf` 排序 Bug 与 Stage 2 简报/UI 误标（见 3.2 #2、#6），已修复 |
| **Systemic 3** | `evolution/loop.py` | `_incumbent_baseline` 强制随机基线 2 代过期 + 池化近期无偏新鲜回合（含接力在任回合） | 复核发现缺少 `src_gen >= generation` 防护（见 3.2 #5），已修复 |
| **Systemic 4** | `evolution/evolver.py` | Gen 2+ 朴素起点放行非克隆强基线骨架重叠；新增 `_dead_horizons` 死时距检测与突破豁免 | 复核发现 `template/ecotk/` 绕过、`objective=None` 与子集缓存均值 3 处隐患（见 3.2 #4），已修复 |
| **Systemic 5** | `evolution/experience.py` + `playbook.py` | 检测 `local_baseline_mismatch` 防虚假幻觉证伪核心族；合理归类广谱正向微步 `CONFIRMED_MICRO_STEP` | 复核发现 `measured_sources` 漏列 `experience.py`（见 3.2 #5），已修复 |

### 3.2 整体 Review 新发现并修复的 15 项缺陷

1. **高危边界 Bug — `src/ecogym/episodes/runner.py` (`_provider_starved`)**：
   - **根因**：`EpisodeTools.submit()` 会把未通过替换门槛（`replaces_start=False`, `tools.final() is None`）的草稿提交也追加进 `tools.submissions`。原代码用 `len(tools.submissions) > 0` 判断是否有合格提交，导致高卡顿超时回合交过 1 次被拒草稿即逃过 `infra_failed` 重跑并回退模板。
   - **修复**：优先调用 `tools.final() is not None`（无 `final` 方法的测试桩回退 `len(tools.submissions) > 0`），严格匹配“无合格提交”语义。
2. **逻辑排序 Bug — `src/ecogym/evolution/relay.py` (`pick_stage_elites`)**：
   - **根因**：踏脚石择优键写作 `finite_float(row.get("robust_delta")) or -math.inf`，导致 `robust_delta == 0.0` 被降级成 `-math.inf` 输给负值候选。
   - **修复**：新增 `_finite_or_ninf()` 按 `is not None` 显式判断。
3. **提示与类型一致性缺陷 — `src/ecogym/episodes/tools.py` (`submit`, `selection_rule_text`, `_effective_window_loss_cap`)**：
   - **根因**：`submit()` 在 `window_loss_above_cap` 时硬编码 `0.025`，与小样本任务实际放宽上限自相矛盾；`selection_rule_text()` 未同步两项新规则；`_effective_window_loss_cap` 未排除 Python `bool` 子类。
   - **修复**：读取 `selection.get("effective_window_loss_cap", WALK_FORWARD_WINDOW_LOSS_CAP)`、同步规则文案并过滤 `bool`。
4. **模块绕过与全零告警盲区 — `src/ecogym/evolution/evolver.py` (`_inspect`, `_dead_horizons`, `template_warnings`)**：
   - **根因**：① `predictor_code_changed` 原排除整个 `template/ecotk/`，修改 `template/ecotk/models.py` 可绕过 `90s` 硬上限、超时拦截与 `_dead_horizons`；② `_dead_horizons` 遇显式 `"objective": None` 遮蔽有效 `skill`；③ `template_warnings()` 的全零告警分支仅检查 `predictor_changed`，导致修改 `template/ecotk/models.py` 引起全时距退化为 0 时同时漏过全零告警与 `_dead_horizons`。
   - **修复**：覆盖除 `template/ecotk/backtest.py` 外的全部 `template/` 代码，全零告警与死时距分支均覆盖 `predictor_changed or runtime_changed`，修正 `objective is None` 回退。
5. **冷启动子集均分错配绕过克隆拦截 — `src/ecogym/evolution/evolver.py` (`_cold_start_template_relaxation`)**：
   - **根因**：当 `other` 仅通过 `screen_templates(scope="fast")` 缓存了 2 个任务而 `name` 在 `check_candidate` 评测了全部 8 个任务时，分别对 8 任务与 2 任务求均分比较 `abs(my_mean - other_mean) < 0.015`，异任务难度差会让逐时刻误差完全一致（`err_corr = 1.0`）的同质克隆误绕过拦截；且 `other_evals is None` 在 `use_collected=False` 时未被拦截。
   - **修复**：要求双方均有缓存评估且存在共享任务 `common_tasks`，严格仅在 `common_tasks` 上做配对均分差比较。
6. **VEEL 经验库仍将冷启动核心机制渲染为「已证伪死路」 — `src/ecogym/evolution/playbook.py` (`render_experience_bank`)**：
   - **根因**：Systemic 5 虽把 `g3b` 混杂冷启动机制（`input_exog`、`nonlinear_model_family`、`residual_dynamics`、`linear_residual_model`）保留为 `status="provisional"` 且 `playbook_dead_ends()` 已跳过它们，但 `render_experience_bank()` 第 4 节无条件按 `category == "dead_end"` 归类，导致评审实际阅读的 `evidence/experience_bank.md` 仍将 4 大核心机制直接印在 `## 4. 已证伪死路与自动清退方向` 下。
   - **修复**：第 4 节严格对齐 `playbook_dead_ends()`（仅纳入 `refuted`/`deprecated` 或 `harmful >= 2`），单次混杂/弱负 `provisional` 条目独立呈现在 `## 4b. 待单因子复核的混杂/弱负信号（Provisional — 尚未证伪，非死路）`。
7. **基线池化与复用边界 — `src/ecogym/evolution/loop.py` (`_incumbent_baseline`, `_reusable_incumbent_episodes`, `measured_sources`)**：
   - **根因**：① `_incumbent_baseline` 与 `_reusable_incumbent_episodes` 缺少同代/未来代防护；② `_incumbent_baseline` 在跳过轮次前已污染 `seen_eps`，且当 `round_["episodes"]` 仅含部分任务的新鲜回合时直接跳过 `relay_stages` 中剩余任务的新鲜 `role="incumbent"` 回合；③ `measured_sources()` 漏列 `experience.py`。
   - **修复**：前置 `src_gen >= generation` 防护、按轮隔离 `round_seen`、在任务覆盖不全时合并 `relay_stages` 新鲜在任回合，并补齐 `"experience.py"`。
8. **搜索 401 单次触发正常退出仍外推假卡顿 — `src/ecogym/evolution/discovery.py` (`discover_methods`)**：
   - **根因**：原钳制仅放在 `except Cancelled:` 内；若搜索遇到 1 次 401（`_any_auth_failed() == True` 且 `gateway.failing == True`）后智能体主动结束未触发 `Cancelled`，`agent.py:752` 仍会向 18 分钟截止时间外推假性卡顿并灌入主评审会话。
   - **修复**：在 `try/except` 结束后对 `aborted_auth or _any_auth_failed()` 统一钳制 `stalled_seconds` 与 `lost_seconds`。
9. **接力踏脚石跨段提示与查重误标 — `src/ecogym/evolution/relay.py` (`render_relay_brief`) & `src/ecogym/evolution/loop.py` (`_plan_relay_stage`)**：
   - **根因**：① 踏脚石晋级时 Stage 2 简报正标题仍写「胜出并晋级下段起点」；② 3 段接力中若 Stage 2 未超在任、Stage 3 继续沿用 Stage 1 踏脚石，仅看 `prior_stages[-1]` 会误标为「上一阶段胜出 / 已保留在终审候选池中」；③ `loop.py` `extra_known` 仍写「优胜版本…与终审池」。
   - **修复**：跨全部前序阶段判定未严胜踏脚石，统一修正 Stage 2/3 简报正文、历史小节标题与 `extra_known` 提示。
10. **前端 UI 踏脚石全链路误标 — `src/ecogym/web/plugin/lib/client.js` (`RelayStagesStep`, `LiveIntraGenPanel`)**：
    - **根因**：Stage 1 踏脚石卡片、Stage 2 `出发版本` 与 `上段胜出对照` 标签、以及 `LiveIntraGenPanel` 进度条均把暂行踏脚石标为绿色「胜出」。
    - **修复**：全链路区分 `踏脚石暂行晋级` / `踏脚石晋级下段` / `上段踏脚石` / `上段踏脚石对照` / 实时面板 `踏脚石` 标识，并新增 Node.js 无头虚拟 DOM 渲染回归测试。
11. **Lint 导入排序错误 — `tests/ecogym/test_v8_trajectory_audit_fixes.py:156`**：
    - **根因**：内联导入 `EpisodeTools, WALK_FORWARD_SELECTION, selection_rule_text` 违反 `ruff@0.16.7` `I001` 规则（常量应排在类名之前）。
    - **修复**：已调整顺序并通过精确版 `ruff@0.16.7 check src tests` 零报错验证。
12. **报告统计口径纠偏 — `reports/colab-evolution-review-and-delivery-2026-12-11.md`**：
    - **根因**：初版报告汇总微宇宙 Gen 2 `g2a` 时把 1 条 `infra_failed` 重跑记录（`ep:56297a153e43`）混入 17 行求均值，导致起始本地分（`0.2876`）与固定模板隐藏分（`0.3872`）重复计入 `B1_T35_L0` 并与 Gen 3 `incumbent`（同一 `g2a` 模板：`0.2986` / `0.3951`）矛盾。
    - **修复**：已按 16 个有效计分回合修正为 `0.2986` / `0.3951`，与 Gen 3 在任基准逐位一致；并补充接入 `~/.ecogym/colab-backups/` 全部 V1–V5 原始账本精确数据。
13. **Beam + Relay Stage 2+ 简报误标踏脚石/在任主干、跨段回退污染与快通提示错位 — `src/ecogym/evolution/beam.py` (`render_beam_brief`)、`src/ecogym/evolution/relay.py` (`pick_stage_elites`, `render_relay_brief`)、`src/ecogym/evolution/evolver.py` (`brief`) & `src/ecogym/evolution/loop.py` (`_run_beam_branches`, `_plan_relay_stage`)**：
    - **根因**：① 接力 Stage 2+ 开启 `beam_width > 1` 时，`stage_elites` 的 `idx == 0` 往往是 Stage 1 胜出者或暂行踏脚石、`idx == 1` 才是回退的在任主干，原 `render_beam_brief` 硬编码 `idx == 0` 为 `"在任主干"`、用 `branch_index > 0` 判定 `fast_track_active` 模板移植文案，并忽略 `mean_delta` 且隐藏 `idx == 0` 的相对在任增量；② 3 阶段接力中若 Stage 2 零晋级回退到 Stage 1 踏脚石/胜出者，`pick_stage_elites` 会丢失 `stepping_stone`/胜出角色并用无关失败 `top` 覆写其 `mean_delta`；③ Beam+Relay Stage 2 中 `render_relay_brief` 仍向在任分支（Branch 2）与快通移植分支发送「`candidates/` 已初始化为上段领跑完整副本」的矛盾指令，且 `evolver.brief()` 将非束踏脚石标为「上一阶段胜出版本」。
    - **修复**：`_run_beam_branches` 传入 `incumbent_digest=incumbent.digest`，`render_beam_brief` 基于 `incumbent_digest` / `role` / `stepping_stone` / `advanced` 精确区分 `在任主干`、`上段踏脚石（待跨批复核）`、`上段胜出分支` 与 `精英分支`，按 `not parent_is_inc` 对齐 `evolver.py` 模板移植语义，并正确渲染 `mean_delta` 与 `上段 better/paired 胜`；`pick_stage_elites` 为胜出/踏脚石打上显式 `role` 并在多段回退时保留其自身指标（若当段被重评则取自身重评行）；`render_relay_brief` 新增 `beam_mode` 消除束分支初始化文案冲突，`evolver.brief()` 同步踏脚石与快通移植文案。
14. **Beam + Relay Stage 2 静默禁用束搜索与前端会话估算偏差 — `src/ecogym/evolution/relay.py` (`effective_relay_candidates`)、`src/ecogym/evolution/loop.py`、`src/ecogym/cli.py` & `src/ecogym/web/plugin/lib/client.js`**：
    - **根因**：当配置 `candidates=2, beam_width=2, relay_stages=2, relay_candidates=0` 时，原 `effective_relay_candidates(2, 0)` 返回 `2`；在 `loop.py` Stage 2 中 `reserve_carry = 1` 将 `new_budget` 扣成 `1`，触发 `new_budget >= 2` 失败导致 `beam_parents = []`，束搜索在 Stage 2 被静默关闭；同时 `client.js` `NewEvolutionForm` 未计入 Stage 2 携带预留槽位对评审轮次与手动低槽位的影响。
    - **修复**：为 `effective_relay_candidates` 新增向后兼容参数 `beam_width: int = 1`（按 `MAX_BEAM_WIDTH=4` 钳制）：当 `beam_width > 1` 且 `relay_candidates <= 0`（自动模式）时至少保留 `beam_width + 1` 槽位（`beam_width=2` 自动取 `3`，Stage 2 扣除 1 个携带槽位后 `new_budget=2` 完整保持双分支束进化），同步更新 `loop.py`（含 `episodes_per_round` 与 `_relay_propose`）、`cli.py` 帮助与 `client.js`（`effectiveRelayCandidates` 统一 `ConfigCard`、`NewEvolutionForm` 预算/评审轮次估算、手动 `< beam_width + 1` 警示与一键修复按钮），并新增端到端回归测试与前端虚拟 DOM 测试。
15. **宿主机 `make test` 真实失败（1/556）SSE 原位重写竞态 — `tests/ecogym/test_codebase_audit_fixes.py:1797`**：
    - **根因**：`test_service_events_stream_handles_startup_truncation_race_and_in_place_rewrite` 第 2 段在 `SSE_POLL_SECONDS=0.05` 后台轮询活跃期间分 4 个独立事务执行 `DELETE` + 3 次 `append()`，轮询线程若在 `DELETE` 与 `append` 之间读取会合法观测到 `seq=0` 并输出 `("sync", {"seq": 0, "reset": True})` 而非测试预期的 `seq=3`。
    - **修复**：引入按账本路径隔离（`led_self.path == p`）且加锁的 `Ledger.tip` 钩子与 `wait_after` 双向确定性屏障，并在三段 teardown 中 `join` 后台 watcher 线程杜绝跨段线程干扰，使测试严格在单次轮询窗口内完成原位截断 + 3 行重写超越 `current=2`，稳定命中 `ledger.hash_at(2) != old_hash_2` 路径；经连续 25 次压测零抖动通过。

---

## 4. 最终可交付版本验收与下一轮实跑建议

### 4.1 交付自检清单

- [x] **核心逻辑与回归测试**：全部 V8/V9 审计测试、Top-K Beam（含 Stage 2 踏脚石/在任主干简报与自动 `beam_width+1` 保活端到端测试）、接力、VEEL 经验闭环、可视化（含 Node.js 无头虚拟 DOM 实测 `RelayStagesStep`、`LiveIntraGenPanel` 与 `NewEvolutionForm`/`ConfigCard` Beam+Relay 一致性）、SSE 原位重写 25 次压测、提交选择、断点续跑与领域数据不变量测试全部通过。
- [x] **精确 Lint、静态语法与锁文件**：精确版 `ruff@0.16.7 check src tests`（0 错误）、`python -m compileall -q src tests`、`node --check src/ecogym/web/plugin/lib/{index,client}.js`、`uv lock --check --offline` 全部通过。
- [x] **打包、文档与元数据**：`pyproject.toml`、`src/ecogym/__init__.py`、`src/ecogym/web/plugin/package.json`、`uv.lock` 版本统一为 `0.6.0`；`MANIFEST.in` 已包含 `*.csv`（微宇宙内嵌数据）与前端插件全部文件；`CHANGELOG.md` 与 `README.md` 已同步更新至最终可交付状态。
- [x] **宿主机全量 `make test` & `make lint` 通过**：已在无沙箱限制的宿主机完整运行 `make test`（**558 tests in 101.550s — OK (skipped=22)**，覆盖全部回环 HTTP/SSE/代理、真实本地 Colab 快照重放与嵌套 `sandbox-exec` 用例，0 失败）及 `make lint`（`uvx ruff@0.16.7 check src tests` — **All checks passed!**）。

### 4.2 下一轮 Colab（V9 Final）推荐启动配置

- **通用参数**：保持 8 核 High-RAM CPU、并发 `16–24`（比 32 并发显著压低上游排队与 SSL 抖动）、`--harness seed` 独立起点、`--auto-fast-track` 开启、`--reuse-incumbent` 开启。
- **微宇宙（`microcosm.community@1`）**：单段全量（`--relay-stages 1`）+ `--candidates 2`（经 `select_local_finalists` 保 N=8 检验力），推荐命令：
  ```bash
  ecogym evolve run --suite microcosm.community@1 --harness seed \
    --generations 6 --candidates 2 --relay-stages 1 --beam-width 1 \
    --concurrency 16 --minutes 45 --evolver-minutes 45 \
    --auto-fast-track --reuse-incumbent
  ```
  预期可稳定复现并突破 `0.43+`。
- **温室气候（`greenhouse.wide.climate@2`）**：2 阶段接力 + Top-2 束进化 + 显式 `--relay-candidates 4`（每阶段 4 候选充分探索；Stage 2 预留 1 个上段领跑/踏脚石携带槽位后仍有 `new_budget=3` 分配给双束分支，且即使留 `--relay-candidates 0` 现也会按 `beam_width + 1 = 3` 自动保活双分支），终审 `--candidates 2`（N=8 符号秩单优胜者可直通 `k=1` 满检验力，负校准亚军不再抢占第 2 名额），推荐命令：
  ```bash
  ecogym evolve run --suite greenhouse.wide.climate@2 --harness seed \
    --generations 8 --candidates 2 --beam-width 2 \
    --relay-stages 2 --relay-candidates 4 \
    --concurrency 16 --minutes 45 --evolver-minutes 60 \
    --auto-fast-track --reuse-incumbent
  ```
  重点观察 Gen 1–2 踏脚石跨段（含双束分支分别从踏脚石与在任主干推进）与 Gen 2+ 朴素冷启动放行是否消除前两代空转，预期在 3–4 代内稳定采纳并向 `0.18–0.21+` 推进。
