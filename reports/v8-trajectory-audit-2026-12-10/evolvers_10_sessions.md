# V8 全部 10 次评审会话逐条审计

## Greenhouse (`evo:de3b6808d394`)

### `g1_s1.json` — Gen 1 Stage 1 (`finished`, 1613.5s, stalled=526.6s, llm=46, fail=4)
- 工具调用（共 48 步）：`{'bash': 24, 'read': 9, 'check_candidate': 6, 'write': 3, 'screen_templates': 3, 'note': 2, 'task_info': 1}`
- `screen_templates` 记录：
  - Step 25 (`scope=raw`, 0s, 剩 Nonem): `[]`
  - Step 27 (`scope=fast`, 44.6s, 剩 13.8m): `[('v_noexog', 'ok', 0.1022, 0.0751, 0.8658), ('v_shrink', 'ok', 0.0991, 0.0733, 0.9154), ('v_ridge', 'ok', 0.0922, 0.0485, 0.8749), ('v_prof5', 'ok', 0.0872, 0.0426, 0.8767)]`
  - Step 29 (`scope=fast`, 48.5s, 剩 12.5m): `[('v_nx_shrink', 'ok', 0.1072, 0.0889, 0.8946), ('v_blend_nx', 'ok', 0.1008, 0.0707, 0.8661), ('v_gbdt_nx', 'ok', 0.0346, 0.03, 0.8642)]`
- `check_candidate` 记录：
  - Step 39 (`name: "a"`, ok=`True`, 剩 8.1m): problems=`[]`
  - Step 40 (`name: "b"`, ok=`True`, 剩 7.5m): problems=`[]`
  - Step 41 (`name: "c"`, ok=`True`, 剩 7.0m): problems=`[]`
  - Step 42 (`name: "d"`, ok=`True`, 剩 6.9m): problems=`[]`
  - Step 44 (`name: "d"`, ok=`True`, 剩 5.7m): problems=`[]`
  - Step 46 (`name: "d"`, ok=`True`, 剩 4.3m): problems=`[]`
- Bash 错误（3 次）：`[(22, '[still running after 60000ms; moved to background job bash-17907128d27a4ef9]'), (33, "ModuleNotFoundError: No module named 'predictor'"), (34, "ModuleNotFoundError: No module named 'predictor'")]`

### `g1_s2.json` — Gen 1 Stage 2 (`finished`, 1636.7s, stalled=0.0s, llm=30, fail=0)
- 工具调用（共 41 步）：`{'read': 14, 'bash': 13, 'write': 5, 'check_candidate': 5, 'note': 2, 'task_info': 1, 'screen_templates': 1}`
- `screen_templates` 记录：
  - Step 25 (`scope=fast`, 202.4s, 剩 17.4m): `[('v1', 'ok', 0.1266, 0.0789, 0.8712), ('v3', 'ok', 0.1306, 0.0748, 0.8686), ('v2', 'ok', 0.0, 0.0, 1.0)]`
- `check_candidate` 记录：
  - Step 34 (`name: "a"`, ok=`True`, 剩 10.6m): problems=`[]`
  - Step 35 (`name: "b"`, ok=`False`, 剩 8.4m): problems=`['模板本地检验耗时严重超限：单任务 `greenhouse.agc2019.tomato.climate@1` 耗时 120.0s（≥ 硬上限 90s），在更长的隐藏期和高并发下极易触发裁判超时扣分并拖慢内循环。请先消除 O(T²) 逐起点全量重算（改为增量更新）或降低重拟合频率后再提交。', '模板在本地检验期触发裁判超时（`greenhouse.agc2019.tomato.climate@1`、`greenhouse.agc2019.tomato.climate@1:Automatoes`、`greenhouse.agc2019.tomato.climate@1:Digilog`）：短本地窗口已超时，在更长的隐藏期和高并发下极易再次超时扣分。请先消除 O(T²) 逐起点重算或降低单次拟合/预测开销后再提交。']`
  - Step 37 (`name: "c"`, ok=`True`, 剩 7.2m): problems=`[]`
  - Step 38 (`name: "d"`, ok=`True`, 剩 6.0m): problems=`[]`
  - Step 39 (`name: "b"`, ok=`True`, 剩 4.4m): problems=`[]`
- Bash 错误（1 次）：`[(26, 'ValueError: operands could not be broadcast together with shapes (875,) (900,)')]`

### `g2_s1.json` — Gen 2 Stage 1 (`timeout`, 1830.3s, stalled=0.0s, llm=26, fail=0)
- 工具调用（共 39 步）：`{'read': 15, 'bash': 11, 'edit': 9, 'task_info': 1, 'write': 1, 'screen_templates': 1, 'check_candidate': 1}`
- `screen_templates` 记录：
  - Step 36 (`scope=fast`, 99.0s, 剩 3.8m): `[('v1_robust', 'ok', 0.0917, 0.0521, 0.8554), ('v2_trifamily', 'ok', 0.0959, 0.0611, 0.8738), ('v4_xtarget', 'ok', 0.0782, 0.0225, 0.8499), ('v3_anchor', 'ok', 0.0, 0.0, 1.0)]`

### `g2_s2.json` — Gen 2 Stage 2 (`finished`, 1744.0s, stalled=0.0s, llm=36, fail=0)
- 工具调用（共 55 步）：`{'read': 15, 'bash': 12, 'edit': 9, 'write': 7, 'check_candidate': 6, 'screen_templates': 2, 'task_info': 1, 'record_method': 1, 'reset_candidate': 1, 'note': 1}`
- `screen_templates` 记录：
  - Step 34 (`scope=fast`, 64.1s, 剩 18.3m): `[('v_anchor', 'ok', 0.1036, 0.0729, 0.8536), ('v_b', 'ok', 0.0944, 0.0597, 0.8613), ('v_knn', 'ok', 0.0945, 0.0531, 0.8554), ('v_cross', 'ok', 0.0782, 0.0225, 0.8499)]`
  - Step 36 (`scope=raw`, 0s, 剩 Nonem): `[]`
- `check_candidate` 记录：
  - Step 43 (`name: "a"`, ok=`False`, 剩 9.0m): problems=`['候选 a 与 b 相对在任版本的改动重叠度高达 93%（≥ 硬上限 65%）：两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向（如参考 evidence/innovations.md 引入新特征、异构模型族或分时距/分目标解耦建模）。', '候选 a 与 d 相对在任版本的改动重叠度高达 93%（≥ 硬上限 65%）：两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向（如参考 evidence/innovations.md 引入新特征、异构模型族或分时距/分目标解耦建模）。']`
  - Step 44 (`name: "b"`, ok=`False`, 剩 9.0m): problems=`['候选 b 与 a 相对在任版本的改动重叠度高达 93%（≥ 硬上限 65%）：两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向（如参考 evidence/innovations.md 引入新特征、异构模型族或分时距/分目标解耦建模）。', '候选 b 与 c 相对在任版本的改动重叠度高达 92%（≥ 硬上限 65%）：两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向（如参考 evidence/innovations.md 引入新特征、异构模型族或分时距/分目标解耦建模）。', '候选 b 与 d 相对在任版本的改动重叠度高达 92%（≥ 硬上限 65%）：两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向（如参考 evidence/innovations.md 引入新特征、异构模型族或分时距/分目标解耦建模）。']`
  - Step 49 (`name: "a"`, ok=`False`, 剩 2.9m): problems=`['候选 a 与 d 相对在任版本的改动重叠度高达 93%（≥ 硬上限 65%）：两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向（如参考 evidence/innovations.md 引入新特征、异构模型族或分时距/分目标解耦建模）。']`
  - Step 50 (`name: "b"`, ok=`True`, 剩 2.7m): problems=`[]`
  - Step 52 (`name: "a"`, ok=`True`, 剩 2.3m): problems=`[]`
  - Step 53 (`name: "c"`, ok=`True`, 剩 2.0m): problems=`[]`

### `g3_s1.json` — Gen 3 Stage 1 (`finished`, 1840.5s, stalled=0.0s, llm=43, fail=0)
- 工具调用（共 52 步）：`{'bash': 23, 'read': 15, 'write': 4, 'screen_templates': 4, 'check_candidate': 4, 'task_info': 1, 'note': 1}`
- `screen_templates` 记录：
  - Step 34 (`scope=fast`, 25.9s, 剩 12.7m): `[('v_a', 'ok', 0.1062, 0.0501, 0.8647), ('v_b', 'ok', 0.0, 0.0, 1.0), ('v_c', 'ok', 0.0, 0.0, 1.0), ('v_d', 'ok', 0.0, 0.0, 1.0)]`
  - Step 39 (`scope=fast`, 0.1s, 剩 9.2m): `[('v_b', 'ok', 0.0, 0.0, 1.0), ('v_c', 'ok', 0.0, 0.0, 1.0), ('v_d', 'ok', 0.0, 0.0, 1.0)]`
  - Step 41 (`scope=fast`, 7.0s, 剩 7.5m): `[('v_c2', 'ok', 0.0809, 0.0602, 0.8509), ('v_d2', 'ok', 0.0278, 0.0099, 0.9422), ('v_b2', 'ok', -0.0854, -0.0852, 0.9541)]`
  - Step 43 (`scope=fast`, 17.0s, 剩 5.5m): `[('v_b3', 'ok', 0.0, 0.0, 1.0), ('v_d3', 'ok', 0.0, 0.0, 1.0)]`
- `check_candidate` 记录：
  - Step 47 (`name: "a"`, ok=`True`, 剩 2.5m): problems=`[]`
  - Step 48 (`name: "b"`, ok=`False`, 剩 2.2m): problems=`['停滞期行为新颖性硬拦截：候选 b 为范式切换/岛屿重置槽位，但与在任模板在本地检验期上的误差相关性高达 0.9952（≥ 上限 0.992），仍坍缩在原局部最优盆地；请换用异构模型族或特征范式后再提交。']`
  - Step 49 (`name: "c"`, ok=`True`, 剩 2.1m): problems=`[]`
  - Step 50 (`name: "d"`, ok=`True`, 剩 2.0m): problems=`[]`
- Bash 错误（3 次）：`[(35, "TypeError: array() got an unexpected keyword argument 'axis'"), (36, "AttributeError: 'Predictor' object has no attribute 'w'"), (37, "AttributeError: 'Predictor' object has no attribute 'w'")]`

### `g3_s2_b1.json` — Gen 3 Stage 2 (`finished`, 1800.5s, stalled=0.0s, llm=30, fail=0)
- 工具调用（共 36 步）：`{'bash': 30, 'task_info': 2, 'check_candidate': 2, 'screen_templates': 1, 'note': 1}`
- `screen_templates` 记录：
  - Step 29 (`scope=fast`, 6.6s, 剩 6.9m): `[('v_prof_all', 'ok', 0.0906, 0.091, 0.8914), ('v_prof', 'ok', 0.0747, 0.0505, 0.9537), ('v_atlas', 'ok', 0.0446, 0.0338, 0.9752), ('base', 'ok', 0.0265, 0.0118, 0.9797)]`
- `check_candidate` 记录：
  - Step 33 (`name: "a"`, ok=`True`, 剩 5.1m): problems=`[]`
  - Step 34 (`name: "b"`, ok=`True`, 剩 5.0m): problems=`[]`
- Bash 错误（2 次）：`[(20, 'candidates/a/template/ecotk/models.py'), (23, '[exit code: 1]')]`

### `g3_s2_b2.json` — Gen 3 Stage 2 (`finished`, 1270.6s, stalled=0.0s, llm=41, fail=0)
- 工具调用（共 54 步）：`{'bash': 18, 'read': 12, 'edit': 9, 'screen_templates': 5, 'check_candidate': 3, 'task_info': 2, 'write': 2, 'record_method': 2, 'note': 1}`
- `screen_templates` 记录：
  - Step 33 (`scope=fast`, 43.3s, 剩 18.5m): `[('v_merge', 'ok', 0.1231, 0.0697, 0.8473), ('v_comb', 'ok', 0.1228, 0.063, 0.8544), ('v_ar', 'ok', 0.0994, 0.0429, 0.8638)]`
  - Step 35 (`scope=fast`, 27.9s, 剩 17.4m): `[('v_merge', 'ok', 0.1112, 0.0777, 0.947), ('v_base', 'ok', 0.1062, 0.0501, 0.8647)]`
  - Step 37 (`scope=fast`, 27.6s, 剩 15.8m): `[('v_mhs', 'ok', 0.126, 0.085, 0.8917)]`
  - Step 38 (`scope=full`, 58.6s, 剩 14.6m): `[('v_mhs', 'ok', 0.141, 0.0805, 0.8937)]`
  - Step 50 (`scope=fast`, 30.5s, 剩 10.1m): `[('v_hd24', 'ok', 0.1275, 0.0834, 0.8907)]`
- `check_candidate` 记录：
  - Step 42 (`name: "a"`, ok=`True`, 剩 12.4m): problems=`[]`
  - Step 48 (`name: "a"`, ok=`True`, 剩 11.5m): problems=`[]`
  - Step 54 (`name: "a"`, ok=`True`, 剩 9.3m): problems=`[]`
- Bash 错误（1 次）：`[(19, '    return None')]`

## Microcosm (`evo:0ecf11c10dd9`)

### `g1.json` — Gen 1 Stage None (`finished`, 2955.3s, stalled=1071.0s, llm=79, fail=5)
- 工具调用（共 81 步）：`{'bash': 43, 'read': 11, 'screen_templates': 10, 'write': 5, 'edit': 3, 'check_candidate': 3, 'note': 3, 'todo_write': 2, 'task_info': 1}`
- `screen_templates` 记录：
  - Step 31 (`scope=fast`, 5.1s, 剩 42.6m): `[('hyb', 'ok', 0.2671, 0.2676, 0.8118), ('lin', 'ok', 0.2603, 0.2642, 0.802), ('tab', 'ok', 0.2336, 0.2196, 0.7781)]`
  - Step 36 (`scope=fast`, 5.5s, 剩 39.3m): `[('hybt', 'ok', 0.2741, 0.2666, 0.7997), ('hyb', 'ok', 0.2658, 0.2641, 0.8044), ('lin', 'ok', 0.2631, 0.2628, 0.8004), ('tab', 'ok', 0.2336, 0.2196, 0.7781)]`
  - Step 39 (`scope=fast`, 4.4s, 剩 38.7m): `[('hybe', 'ok', 0.2699, 0.273, 0.7928), ('hybg', 'ok', 0.2743, 0.2667, 0.8005)]`
  - Step 40 (`scope=raw`, 0s, 剩 Nonem): `[]`
  - Step 45 (`scope=full`, 12.9s, 剩 36.3m): `[('hybg', 'ok', 0.2711, 0.2608, 0.7427), ('hybt', 'ok', 0.2711, 0.2608, 0.7427)]`
  - Step 48 (`scope=full`, 0.1s, 剩 34.9m): `[('hybt', 'ok', 0.2734, 0.2611, 0.7467)]`
  - Step 62 (`scope=full`, 10.6s, 剩 24.0m): `[('hybt', 'ok', 0.2734, 0.2611, 0.7467)]`
  - Step 66 (`scope=fast`, 0.1s, 剩 20.9m): `[('hybt', 'ok', 0.2741, 0.2666, 0.7997), ('hybz', 'ok', 0.2741, 0.2666, 0.7997)]`
  - Step 71 (`scope=fast`, 8.2s, 剩 15.7m): `[('hybt', 'ok', 0.293, 0.276, 0.7795), ('hybz', 'ok', 0.2776, 0.2659, 0.7977)]`
  - Step 72 (`scope=full`, 21.7s, 剩 15.0m): `[('hybt', 'ok', 0.279, 0.264, 0.7344)]`
- `check_candidate` 记录：
  - Step 56 (`name: "a"`, ok=`True`, 剩 29.7m): problems=`[]`
  - Step 63 (`name: "a"`, ok=`True`, 剩 23.6m): problems=`[]`
  - Step 74 (`name: "a"`, ok=`True`, 剩 13.9m): problems=`[]`
- Bash 错误（7 次）：`[(25, "AttributeError: 'Predictor' object has no attribute 'inoc_col'"), (29, '[exit code: 1]'), (33, "FileNotFoundError: [Errno 2] No such file or directory: 'hybt/predictor.py'"), (41, '[exit code: 1]'), (42, '[exit code: 1]')]`

### `g2.json` — Gen 2 Stage None (`finished`, 2995.1s, stalled=0.0s, llm=116, fail=0)
- 工具调用（共 140 步）：`{'bash': 61, 'read': 51, 'edit': 6, 'screen_templates': 6, 'note': 4, 'task_info': 3, 'wait_agent': 3, 'check_candidate': 2, 'subagent': 2, 'reset_candidate': 1, 'write': 1}`
- `screen_templates` 记录：
  - Step 26 (`scope=fast`, 8.9s, 剩 53.7m): `[('v3_pool_tab', 'ok', 0.3206, 0.3054, 0.786), ('v1_poolgbm', 'ok', 0.3246, 0.301, 0.7838), ('v2_tab02', 'ok', 0.2938, 0.2754, 0.7818)]`
  - Step 30 (`scope=raw`, 0s, 剩 Nonem): `[]`
  - Step 32 (`scope=fast`, 10.4s, 剩 50.1m): `[('v6_leaf25', 'ok', 0.3201, 0.3154, 0.7928), ('v7_pr_tab', 'ok', 0.3162, 0.3081, 0.803), ('v5_gbm60', 'ok', 0.3222, 0.302, 0.7851)]`
  - Step 33 (`scope=full`, 25.1s, 剩 49.4m): `[('v6_leaf25', 'ok', 0.2987, 0.2939, 0.7452), ('v5_gbm60', 'ok', 0.2981, 0.2918, 0.7377)]`
  - Step 50 (`scope=fast`, 7.8s, 剩 41.9m): `[('v9_tab035', 'ok', 0.3166, 0.3114, 0.7918), ('v8_zero0', 'ok', 0.3077, 0.3075, 0.8035)]`
  - Step 58 (`scope=full`, 12.0s, 剩 35.7m): `[('v10_tabh', 'ok', 0.2976, 0.2928, 0.7456)]`
- `check_candidate` 记录：
  - Step 47 (`name: "a"`, ok=`True`, 剩 44.5m): problems=`[]`
  - Step 78 (`name: "a"`, ok=`True`, 剩 31.2m): problems=`[]`
- Bash 错误（1 次）：`[(28, '[exit code: 1]')]`

### `g3.json` — Gen 3 Stage None (`finished`, 3490.7s, stalled=493.9s, llm=73, fail=1)
- 工具调用（共 80 步）：`{'bash': 52, 'screen_templates': 9, 'edit': 5, 'write': 3, 'check_candidate': 3, 'record_method': 3, 'note': 3, 'read': 1, 'task_info': 1}`
- `screen_templates` 记录：
  - Step 46 (`scope=raw`, 0s, 剩 Nonem): `[]`
  - Step 47 (`scope=raw`, 0s, 剩 Nonem): `[]`
  - Step 50 (`scope=raw`, 0s, 剩 Nonem): `[]`
  - Step 52 (`scope=full`, 12.3s, 剩 32.6m): `[('vA5', 'ok', 0.308, 0.0127, 0.9966), ('vZ1', 'failed', None, None, None)]`
  - Step 55 (`scope=full`, 16.7s, 剩 30.5m): `[('vA6', 'ok', 0.3099, 0.0133, 0.9951), ('vZ1', 'ok', 0.2984, None, 0.9988)]`
  - Step 56 (`scope=full`, 18.2s, 剩 29.1m): `[('vB4', 'ok', 0.3072, 0.0003, 0.9902)]`
  - Step 58 (`scope=raw`, 0s, 剩 Nonem): `[]`
  - Step 60 (`scope=full`, 19.4s, 剩 23.1m): `[('vC1', 'ok', 0.3008, -0.0004, 0.9994), ('vC2', 'ok', 0.2972, None, 0.9964)]`
  - Step 75 (`scope=raw`, 0s, 剩 Nonem): `[]`
- `check_candidate` 记录：
  - Step 66 (`name: "a"`, ok=`True`, 剩 16.3m): problems=`[]`
  - Step 78 (`name: "a"`, ok=`True`, 剩 11.7m): problems=`[]`
  - Step 80 (`name: "a"`, ok=`True`, 剩 10.9m): problems=`[]`
- Bash 错误（6 次）：`[(21, '[exit code: 1]'), (28, "SyntaxError: unmatched ')'"), (34, "AssertionError: pattern not found exactly 1 times in /workspace/work/variants/vB1/predictor.py: 'from numpy as"), (36, '[exit code: 1]'), (40, "vT1 fit=1.13s bad=0 sample={'log_synwsp': [3.31, 3.31, 3.31], 'log_chlre': [0.0, 0.0, 0.0]}")]`

