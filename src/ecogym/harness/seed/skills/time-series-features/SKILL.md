---
name: time-series-features
description: 多时距时间序列预测的特征与模型：滞后项、同一时刻（季节）项、异常项、外生输入、逐时距直接模型、相对基线的残差、集成。构建或改进预测模型时使用。
---

# 多时距预测的特征与模型

## 结构
- **直接法：** 每个目标、每个时距单独建模，y(t+h) ~ f(起点 t 时可得的信息)。
- **相对基线：** 预测 y(t+h) − 基线(t, h) 的残差，系数为 0 时退化为基线，更稳。
- **缩小残差：** 残差项乘一个 0–1 的系数，可以在不确定时向基线回退。

## 常用特征（都只用起点 t 及以前的数据）
- **当前值与近期变化：** y(t)、y(t−1)、y(t) − y(t−1)。
- **同一时刻：** y(t+h−P)、y(t+h−2P)，P 为季节周期（例如 24 步）。几天同一时刻的平均就是"廓线"。
- **异常：** y(t) − 廓线(t)，表示当前偏离常态的程度。
- **外生与已知未来控制对齐：** 以 `TASK.md` 和 `data/columns.csv` 为准，确认哪些列在起点已知（例如控制设定值或预报列）。当某格朴素基线为 `"seasonal"`（`y(t+h-P)`）时，已知未来控制差分必须与同相位基线对齐，计算 `a(t+h) - a(t+h-P)` 而非 `a(t+h) - a(t)`，避免把常规周期曲线重复计入残差；当历史控制列稀疏（`past_missing_share` 较高，起点 `past(t)` 为 `NaN` 而 `future(t+h)` 有限）时，须用有界因果前向填充 + 拟合期中位数兜底，切勿因 `past(t)` 缺失直接将未来控制响应清零。
- **时刻：** sin/cos(2π·时刻/周期)。

`ecotk.features` 提供了 `lag`、`seasonal`、`profile`、`time_of_day`，以及相位对齐控制差分与稀疏安全锚点 `baseline_anchor_lag`、`safe_past_series`/`safe_past_value`、`phase_aligned_control_delta`/`phase_aligned_control_delta_step`（支持 `O(1)` 流式单步推理）。

## 模型
- **岭回归与符号/盒约束岭回归（特征标准化）：** 快、稳，适合小样本与闭环混杂场景。见 `ecotk.models.Ridge` 与 `ecotk.models.ProjectedRidge`（`solve_projected_ridge`，预计算 Gram 矩阵 + 坐标下降，支持 `signs` 物理单调约束与 `predict_one` 低开销单步推理）。
- **梯度提升（sklearn 的 HistGradientBoostingRegressor）：** 能拟合非线性。要限制深度、设早停，样本少时容易过拟合。
- **集成：** 几个不同类型模型的平均，通常比单个模型稳。
- **快速自检：** 写入或重构 `predictor.py` 后，先用 `ecotk.synthetic_smoke(Predictor)`（<0.2 秒）验证 `fit`/`forecast` 输入形状、稀疏历史兜底与控制响应，及早暴露被 `try/except` 静默吞掉的零残差错误。

## 注意
- **漂移。** 拟合期和检验期的状态可能不同（季节、管理方式），偏好保持水平的结构（异常、残差、差分），少用对绝对水平的回归。
- **缺失。** 特征缺失时回退到基线，不要输出 NaN（缺失按 −1 计分）。
