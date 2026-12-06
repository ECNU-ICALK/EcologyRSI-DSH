# 多回合/多版本进化经验闭环（VEEL）：深度调研、实际数据诊断与 `EcologyRSI-DSH` 融合实现

## 1. 问题背景与文献核心结论

在多回合（Episode）、多版本（Generation / Candidate）的递归自我改进（RSI）与自进化智能体循环中，2025–2026 年的实证消融（AdMem、Meta-Harness、ACE、HGM-Dual、MetaShare、IDM、Skill Shadowing、*Not Always Faithful Self-Evolvers* 等）揭示了一个反直觉结论：**朴素地把前期历史总结成自然语言段落塞进后续 Prompt 往往无益甚至有害**。根源在于四类失效机制：

1. **有损摘要坍缩（Brevity Bias / Context Collapse）**：每代整篇重写历史经验会把具体机制与边界条件压缩成空泛口号（ACE, ICLR 2026）；Meta-Harness（2026）消融证明“分数+摘要”仅 34.9%，检索原始代码与轨迹可达 50.0%。
2. **信用分配与确认核销缺失**：单次候选常打包多个改动，只看标量总分 `Δ` 无法拆解单个机制贡献，也无法量化“本地检验有效 → 隐藏期反转”的假象（IDM, 2026；AdMem, 2026）。
3. **对失败经验失明与重复踩坑**：只抽精英程序忽略失败分支会导致跨代重复试错（AlphaEvolve 相对 MetaShare / HGM-Dual 的短板）。
4. **记忆腐烂与技能遮蔽（Skill Shadowing）**：无生命周期淘汰与“已合入模板”折叠机制时，过时或低质条目会持续误导后续模型（AdMem；Skill Shadowing, 2026）。

### 五大主流路线提炼（取其有效、避其短板）

| 路线与代表框架 | 真正有效的核心机制 | 主要不足 / 避坑点 | 在 `EcologyRSI-DSH` 的落地点 |
|---|---|---|---|
| **A. 程序库 + 元草稿本**<br>AlphaEvolve / ShinkaEvolve | 多岛程序库、灵感代码 Diff、周期性全局洞察 | 忽略失败教训；自由文本草稿缺硬验证 | 结合已有 `pareto.py` 三岛屿与 `crossover_brief.md`，补齐结构化确认式经验库 |
| **B. 谱系归因 + 失败共享**<br>HGM-Dual / MetaShare / AFlow | 祖先谱系逐跳因果链、节点局部失败分支、跨分支正负记忆库、任务盲机制覆盖审计 | 噪声下过早永久拉黑；多改动混杂难归因 | `evidence/lineage_chain.md` + 7 维任务盲覆盖审计 + 带边界条件的动态死路预警 |
| **C. 先预测后核销 + 单因子消融**<br>IDM / AdMem / MLE-STAR | 事前立 Flag + 事后实测惊奇核销、效用生命周期清退、组件级消融 | LLM 预测绝对分不准、LLM Critic 易误判 | 用**宿主确定性隐藏期分**替代 LLM Critic；`proposals/*.md` 结构化假设头 + 6 态确认对账；消融下沉至秒级 `screen_templates` |
| **D. 增量策展与正反双向蒸馏**<br>ACE / ReasoningBank / TF-GRPO | 严格增量 Delta（禁整篇重写）、正反边界条件、计数与状态机 | 无宿主校验易发生幻觉级联；强模板低方差组信号弱 | `playbook_updated` 增量账本事件 + `verify_playbook_delta` 防幻觉校验门禁 + `absorbed_in_incumbent` 自动折叠 |
| **E. 原始证据优先与审计**<br>Meta-Harness / EvoAudit | 保留原始轨迹与代码、跨代多维退化审计 | 缺索引时模型不主动打开原始证据 | `evidence/lessons.md` 确定性隐藏期可信度徽章 + 未检出多窗验证告警 |

---

## 2. 结合实际数据与任务情况的实证诊断

对本项目真实历史账本快照 `.runtime/audit-20261107/ledger.snapshot.sqlite3`（18 次进化运行、18,367 条事件、59 个完成全任务隐藏期比较的候选）、`reports/evolution-examples-review-2026-11-30/examples.jsonl`（37 次运行、200 个进化例子）与 `reports/episode-review-2026-12-01/episodes_diagnosis.csv`（2,674 个回合）进行定量复盘，得到 5 条直接决定架构设计的实证结论：

1. **强模板平台期的真实突破依赖“已确认微步叠加”与“时距/维度解耦”，而非参数微调**：
   - 200 例统计：`CAND_STRUCTURAL` 均增益 **`+0.0286`**（23/26 为正、7 次采纳），`CAND_PARAM_TWEAK` 均增益仅 `+0.0050`，`EV_REPEAT_FAILED` 均增益 **`-0.00006`**（0/11 采纳）。
   - `evo:0f0d4068b8b1` 第 6 代采纳（`+0.0064`，8/8）本质是叠加了 `g2a`（锚点一致性 `+0.0038`，8/8）+ `g4b`（h=1 残差上限 8σ `+0.0045`，8/8）+ `g3a`（h=6 廓线权重）。
   - `evo:23336384a1aa` 第 5 代采纳（`+0.0112`，8/8）是叠加了 `g4b`（`+0.0042`，8/8）+ `g4a` 物理驱动优先级；第 6 代把 `PROFILE_SHRINK 0.5→0.35` 与 `h=1 0.5/0.5 岭+树` 混杂打包（`+0.0023`），拖延 3 代到第 9 代才拆清前者为负（`g9b -0.0012`）、后者为正（`g9a +0.0050`）。
2. **本地→隐藏期反转与跨数据组/跨时距分化是最高频陷阱**：
   - `evo:23336384a1aa` 中 `g7a`（整体上调廓线权：本地 `+0.0032` → 隐藏 `-0.0026`，黄瓜正/番茄负）、`g9b`（`PROFILE_SHRINK`：本地 `+0.0020` → 隐藏 `-0.0012`）、`g7b`（跨目标从 `h=1` 扩至全时距：隐藏 `-0.0020`，`h=6 -0.004`）均呈现清晰的**适用边界条件**。
   - `evo:1f51cb6f659c` `g1a` 本地 `+0.0526` → 隐藏 `-0.0202`。
3. **5 条硬编码正则覆盖严重不足**：
   - 原 `MECHANISM_CLUSTERS` 在 `evo:0f0d4068b8b1` 18 个候选中命中 **0/18**，在 `evo:23336384a1aa` 22 个候选中仅命中 **3/22**，漏掉了 `PROFILE_SHRINK`、尾部偏差回加、廓线跳过当日、跨目标扩时距等真实高频方向。
4. **本地试错蒸发与 `note()` 时机错位**：
   - `evolver_note` 全在隐藏期比较之前写入，从未在隐藏期出结果后核销；每代 `screen_templates` 的大量本地变体试错随会话结束即丢失。
5. **内循环笔记存在约 20% 验证夸大与过时污染**：
   - 12 月 1 日审阅指出 20% 回合声称做过多窗/前滚验证但轨迹无对应记录，且强模板上本地增益与隐藏期增益相关系数仅 `0.03`，同时已合入模板的旧条目持续误导内循环。

---

## 3. VEEL 架构设计与实现落点

严格遵守 `EcologyRSI-DSH` 的工程约束：**零封存期/留出任务泄漏、不引入第三方依赖（仅 stdlib + numpy）、不破坏 `use_prior_runs=False` 默认隔离与纯模板快轨、不依赖不稳定上游 LLM 即可全确定性闭环**。

### 3.1 核心模块：`src/ecogym/evolution/experience.py`

1. **轻量结构化假设头（`parse_hypothesis`, `hypothesis_warnings`, `strip_hypothesis_frontmatter`）**：
   - 纯 Python stdlib 解析 `proposals/<name>.md` 顶部 7 字段 YAML Frontmatter（`base`, `mechanism_tags`, `edit_scope`, `expected_direction`, `expected_groups`, `falsification`, `ablation_variants`），兼容 0 缩进列表、制表符、UTF-8 BOM、多行块标量及 Markdown ```` ```yaml ```` 围栏，并限制解析体量上限。
   - 保持预生成空提案 `< PROPOSAL_MIN`（80 字）不变量；仅在非占位提案缺失关键元数据或打包 ≥2 模板机制且未提供消融变体时给出非阻塞提醒。
2. **领域无关 16 机制 + 7 维正交分类体系（`extract_change_profile`, `extract_diff_symbols`）**：
   - 自动抽取统一 diff 中的 `def` / `class` / 顶层及类内缩进 `UPPER_CONST` / 新增导入模型类符号与修改层级；
   - **纯文本隔离**：仅改 `instructions.md`/`memory/lessons.md`/`skills/`/`hooks/` 的候选不误标模板机制；自动剥离摘要中的不变与移除子句（如“锚点与数值卫生不变”“移除尾部偏差校准”），避免误归因。
3. **四维确定性归因与 6 态确认裁决（`build_attribution_records`, `render_attribution_ledger`）**：
   - 兼容 0.6.x 现代账本与 0.3.x 历史账本（缺失 `decision["horizons"]` 时自动按 `decision["cells"]` 聚合还原分时距增益）。
   - 自动判定 `CONFIRMED_WIN`、`CONFIRMED_MICRO_STEP`、`TRADE_OFF_SPECIALIST`（覆盖时距/分组/任务强分化及高整体增益单任务否决）、`INEFFECTIVE_NOOP`、`LOCAL_TO_HIDDEN_ILLUSION`、`CONFIRMED_REGRESSION`（及 `INCONCLUSIVE_NOISE`）；标记 `CONFOUNDED_BUNDLE`（但在已验证微步存档上正交叠加时免误标）；逐项核销事前预期与实测偏差（支持 `h1`/`h=6`/`horizon_24` 等键名）。
4. **祖先谱系因果链与节点分支日志（`build_lineage_chain`, `render_lineage_chain`）**：
   - 沿 `seed → incumbent`（含显式存档踏脚石 `base_digest` 跳次与环路保护）逐跳展示采纳机制、符号与分时距增益，并在当前在任节点与历史祖先节点下列出所有已证伪/未通过的派生分支（AFlow 节点局部日志）。
5. **`screen_templates` 本地试错持久化与单因子消融（`summarize_screen_batch`, `analyze_screen_ablations`, `render_trial_journal`）**：
   - 每次 `screen_templates` 调用写入紧凑账本事件 `evolver_screen`（含 `changed_symbols`、`mechanisms`、`gain`/`pre_gain`/`walk_forward_gain`/`err_corr`/`blend_wf_gain`/`group_split`），在试错账本中区分接力阶段并标明各本地原型是否已晋级候选。
   - 仅在同一兼容评测口径 `(generation, scope, task_count, incumbent)` 内优先解析提案 `ablation_variants` 显式声明、再自动识别单因子 + 组合消融三元组（同一变体取最新结果），计算边际贡献 `Δ(A)`、`Δ(B)`、`Δ(A+B)` 与交互项 `Δ(A+B) - Δ(A) - Δ(B)`（正向协同 / 近似可加 / 负向抵消）。
6. **确认式经验库 + ACE 防幻觉增量门禁 + AdMem 生命周期 + MetaShare 7 维审计（`build_experience_playbook`, `verify_playbook_delta`, `apply_playbook_deltas`, `curate_round_deltas`, `audit_mechanism_coverage`, `render_experience_bank`）**：
   - 上限 `MAX_PLAYBOOK_ENTRIES = 36` 条，自动维护状态机：`provisional` / `inherited_provisional` / `confirmed` / `contested` / `absorbed_in_incumbent` / `refuted` / `deprecated`。
   - **防幻觉门禁**：任何 `playbook_updated` 增量操作（`ADD`/`SUPPORT`/`REFUTE`/`REFINE_CONDITION`/`MERGE`/`MARK_ABSORBED`/`DEPRECATE`）的 `evidence_refs` 必须与账本实测 `(gen, cand, verdict, delta)` 精确一致（拒绝 `NaN`/`Inf`/非数值、`bool` 代次与极性倒置如用退化记录执行 `SUPPORT` 或伪造 `ADD` 计数），且按 `(gen, cand)` 严格幂等去重、禁止重复计数。
   - **已合入自动折叠**：凡主干采纳链已包含且无后续分化/退化的机制自动归入 `absorbed_in_incumbent` 折叠清单。
   - **跨运行严格隔离**：默认 `use_prior_runs=False` 仅折叠当前运行；开启时聚合所有经 `related_runs()` 过滤的历史运行，并将全部继承状态统一降级为 `inherited_provisional`（标注 `[跨运行继承·待本运行复核]`），绝不覆盖当前运行证据。
7. **内循环笔记客观可信度徽章（`episode_note_veracity_badge`）**：
   - 在 `evidence/lessons.md` 自动附加 `[替换模板 · 隐藏期 +0.018 ✅]` / `[❌ 反转]` / `[未替换模板 · 仅本地观察]` / `[⚠ 裁判异常未确认]` 与 `[⚠ 声称多窗/前滚验证但未检出对应记录]`（核验轨迹时仅扫描实际执行工具调用/结果块，屏蔽宿主提示、推理、回复与 `note` 自述，防止自证伪造）。

### 3.2 流水线集成清单

- `src/ecogym/evolution/fold.py`：新增 `evolver_screen` 与 `playbook_updated` 事件折叠，完全向后兼容历史账本。
- `src/ecogym/evolution/evidence.py`：`write_evidence` 输出 `attribution_ledger.md`、`lineage_chain.md`、`trial_journal.md`、`experience_bank.md`，并为 `lessons.md` 注入确定性可信度徽章。
- `src/ecogym/evolution/evolver.py`：持久化 `screen_templates` 至 `evolver_screen`；在 `dead_end_warnings` 中融合动态经验库已证伪/反转陷阱及边界条件提示；在 `EVOLVE.md` 嵌入结构化假设头模板、经验闭环摘要与新证据指引；向 `discovery.py` 注入脱敏后的盲区维度与动态证伪方向。
- `src/ecogym/evolution/evolver.md`：更新评审员操作规范，引导优先查阅四份新证据并执行单因子消融与假设头填写。
- `src/ecogym/evolution/loop.py`：每代 `round_finished` 后自动执行确定性 `_record_round_playbook`，记录主机校验后的 `playbook_updated` 增量事件；在候选事件中保留结构化 `hypothesis` 元数据。

---

## 4. 真实历史账本离线回放验收结果

在真实快照 `.runtime/audit-20261107/ledger.snapshot.sqlite3`（18 次运行、59 个已比较候选）上执行离线回放（自动化回归测试见 `tests/ecogym/test_evolution_experience.py`）：

- **机制覆盖率**：从原 5 条硬编码正则的 `< 15%` 提升至 **59/59（100%）**，纯文本候选零误标模板机制；全量 18 运行回放总耗时 `< 0.5s`。
- **确认裁决准确度**：
  - `evo:0f0d4068b8b1`：准确标出 `g2a`、`g4b` 为 `CONFIRMED_MICRO_STEP`、`g6b` 为 `CONFIRMED_WIN`；已合入主干机制自动折叠；7 维审计自动定位出零尝试盲区 **`nonlinear_model` 与 `oof_stacking`**——恰好对应下一运行 `evo:23336384a1aa` 的首代 `+0.0102` 突破方向。
  - `evo:23336384a1aa`：准确捕获 `g7a`（本地 `+0.0032` → 隐藏 `-0.0026`）与 `g9b`（本地 `+0.0020` → 隐藏 `-0.0012`）为 `LOCAL_TO_HIDDEN_ILLUSION`、`g7b` 为 `CONFIRMED_REGRESSION`、`g4a`/`g6b`/`g8a` 为 `TRADE_OFF_SPECIALIST`、`g4b`/`g8b` 为 `CONFIRMED_MICRO_STEP`；经验库自动将 `multi_scale_ensemble` 与 `nonlinear_model_family` 折叠入已合入清单，将 `cross_target_coupling`/`horizon_scalar_reweight`/`exog_feature_engineering` 标为带明确时距边界的 `contested`，并将 `profile_anchor_structure` 标为 `overfit_trap`。
