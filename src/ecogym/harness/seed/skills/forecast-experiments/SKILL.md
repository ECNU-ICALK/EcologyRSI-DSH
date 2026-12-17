---
name: forecast-experiments
description: 设计和执行预测实验：保底提交、在可见数据内做滚动检验、与基线比较、决定保留或回退。开始建模或比较两个方案时使用。
---

# 预测实验

## 起点基准与提交纪律
- 先查看 `data/start_eval.json`、`data/profile.md` 与 `task_info`：已有有效起始程序（`scored_now == "start"`）时不要在未修改前空跑 `evaluate_local` 或 `submit`。
- 只有起始程序缺失或无效时，才先修复并提交一版可运行保底基线。
- 每次改动经 `evaluate_local` 显示 `local_selection.passed == true` 且优于当前已提交版本时，立即调用 `submit` 锁定。
- 若充分验证后确认候选均不如有效起始模板，调用 `keep_start(reason)` 正式声明保留起始模板。

## 两种检验
- **拟合期多窗滚动检验：** `ecotk.backtest.rolling(Predictor, spec, history, count=3)` 在本地检验期之前的拟合期内部按当前步长自动切分多个因果窗口，适合快速筛选方案。
- **本地裁判检验：** `evaluate_local` 按正式裁判协议检验近期窗口、更早拟合前滚折及反事实探针（若任务声明），并按成对移动块标准误 `SE_paired` 判断是否显著优于起始程序。

## 实验记录与常见陷阱
- 每个实验记录假设、改动、验证窗口、各窗口与本地成绩及结论，关键经验与死路写入 `note`；仅声称实际运行过的验证。
- 避免未来信息泄漏（如中心化窗口、未来值插补或全期标准化）、对短窗口反复微调标量常数、以及在单步推理中重复全量重算或重训大模型导致超时。
