# 微宇宙实验数据字典（温度×光照×磷 实验 + 后续光色/光强实验，2026 批次）

## 文件清单
| 文件 | 说明 |
| --- | --- |
| initial_community.csv | 初始的群落：21 个群落的孔位、类型、加样体积与物种组成（50 行） |
| initial_environment.csv | 初始的环境：处理设计表（24 行：block 1 = 本实验 8 处理，block 2 = 后续实验 16 处理） |
| block1_data.csv | 实验中的群落密度：block 1 主数据长表（4800 行：8 个环境 × 21 群落 × 12 天 × 各群落设计物种行） |
| block2_data.csv | 实验中的群落密度：block 2 主数据长表（10368 行：16 个环境 × 21 群落 × 12 天 × 各群落设计物种行） |
| README.md | 本说明文档（readme） |

五个文件分别代表：初始的群落（initial_community.csv）、初始的环境（initial_environment.csv）、
实验中的群落密度（block1_data.csv、block2_data.csv）与本说明文档（README.md）。

## 标准条件（未注明即标准）
- 温度：25℃
- 光色：白光
- 氮、磷：WC 培养基标准浓度（100%）
- 光强：无滤光片

## 批次（block）
| block | 内容 |
| --- | --- |
| 1 | 第一批实验：温度×光照×磷，8 处理（本实验，主数据 block1_data.csv） |
| 2 | 第二批实验：光色×氮×磷 12 处理 + 光强 4 处理，共 16 处理（后续实验，主数据 block2_data.csv） |

## 环境 ID（env_id 数字 + env_id_code 字母版）
`env_id` 为数字环境 ID，全局唯一，用于各文件间关联；`env_id_code` 为等长 19 字符字母版，
自编码全部环境因子：`T{温度2位}_{光色2字母}_L{光强1位}_N{氮3位}_P{磷3位}`
（光色 WT=白光、RD=红、BU=蓝、RB=红+蓝；光强 0=无滤光片、3=3ND、6=6ND、9=9ND；氮磷 100 / 001）。

block 1 的 8 个环境为 env_id 1–8（与设计表行序一致），主数据 block1_data.csv 以此标识环境；
block 2 的新增环境接续编号 9–22，与 block 1 相同环境的两行复用编号：
`L0`（WC 对照）与 block 1 的 env_id 2 为同一环境，`L9ND` 与 block 1 的 env_id 4 为同一环境。

| env_id | env_id_code | block | 实验 | 温度(℃) | 光色 | 滤光片 | 氮(%WC) | 磷(%WC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | T25_WT_L0_N100_P001 | 1 | 温度×光照×磷 | 25 | 白光 | none | 100 | 1 |
| 2 | T25_WT_L0_N100_P100 | 1,2 | 温度×光照×磷 | 25 | 白光 | none | 100 | 100 |
| 3 | T25_WT_L9_N100_P001 | 1 | 温度×光照×磷 | 25 | 白光 | 9ND | 100 | 1 |
| 4 | T25_WT_L9_N100_P100 | 1,2 | 温度×光照×磷 | 25 | 白光 | 9ND | 100 | 100 |
| 5 | T35_WT_L0_N100_P001 | 1 | 温度×光照×磷 | 35 | 白光 | none | 100 | 1 |
| 6 | T35_WT_L0_N100_P100 | 1 | 温度×光照×磷 | 35 | 白光 | none | 100 | 100 |
| 7 | T35_WT_L9_N100_P001 | 1 | 温度×光照×磷 | 35 | 白光 | 9ND | 100 | 1 |
| 8 | T35_WT_L9_N100_P100 | 1 | 温度×光照×磷 | 35 | 白光 | 9ND | 100 | 100 |
| 9 | T25_RD_L0_N001_P001 | 2 | 光色×氮×磷 | 25 | 红 | none | 1 | 1 |
| 10 | T25_RD_L0_N001_P100 | 2 | 光色×氮×磷 | 25 | 红 | none | 1 | 100 |
| 11 | T25_RD_L0_N100_P001 | 2 | 光色×氮×磷 | 25 | 红 | none | 100 | 1 |
| 12 | T25_RD_L0_N100_P100 | 2 | 光色×氮×磷 | 25 | 红 | none | 100 | 100 |
| 13 | T25_BU_L0_N001_P001 | 2 | 光色×氮×磷 | 25 | 蓝 | none | 1 | 1 |
| 14 | T25_BU_L0_N001_P100 | 2 | 光色×氮×磷 | 25 | 蓝 | none | 1 | 100 |
| 15 | T25_BU_L0_N100_P001 | 2 | 光色×氮×磷 | 25 | 蓝 | none | 100 | 1 |
| 16 | T25_BU_L0_N100_P100 | 2 | 光色×氮×磷 | 25 | 蓝 | none | 100 | 100 |
| 17 | T25_RB_L0_N001_P001 | 2 | 光色×氮×磷 | 25 | 红+蓝 | none | 1 | 1 |
| 18 | T25_RB_L0_N001_P100 | 2 | 光色×氮×磷 | 25 | 红+蓝 | none | 1 | 100 |
| 19 | T25_RB_L0_N100_P001 | 2 | 光色×氮×磷 | 25 | 红+蓝 | none | 100 | 1 |
| 20 | T25_RB_L0_N100_P100 | 2 | 光色×氮×磷 | 25 | 红+蓝 | none | 100 | 100 |
| 21 | T25_WT_L3_N100_P100 | 2 | 光强 | 25 | 白光 | 3ND | 100 | 100 |
| 22 | T25_WT_L6_N100_P100 | 2 | 光强 | 25 | 白光 | 6ND | 100 | 100 |

3ND / 6ND / 9ND 滤光片的透光率未提供，仅以滤光片标识区分，不做百分比换算。

## 群落-孔位对照（community 1–21 ↔ 24 孔板孔位，按物种组成配对）
来源 initial_community.csv；S# 即物种编号（S1=SYNWSP、S2=CHLRE、S3=GOLLO、S4=SCESP、S5=CHLVU）。

| community | well | plate_community | type | 物种组成 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 1 | C2 | S1 | monoculture | SYNWSP |  |
| 2 | D5 | S2 | monoculture | CHLRE |  |
| 3 | C4 | S3 | monoculture | GOLLO |  |
| 4 | D2 | S4 | monoculture | SCESP |  |
| 5 | C5 | S5 | monoculture | CHLVU |  |
| 6 | C6 | S1+S2 | biculture | CHLRE+SYNWSP |  |
| 7 | A5 | S1+S3 | biculture | GOLLO+SYNWSP |  |
| 8 | B5 | S1+S4 | biculture | SCESP+SYNWSP |  |
| 9 | A3 | S1+S5 | biculture | CHLVU+SYNWSP |  |
| 10 | C3 | S2+S3 | biculture | CHLRE+GOLLO |  |
| 11 | D1 | S2+S4 | biculture | CHLRE+SCESP |  |
| 12 | A1 | S2+S5 | biculture | CHLRE+CHLVU |  |
| 13 | B6 | S3+S4 | biculture | GOLLO+SCESP |  |
| 14 | C1 | S3+S5 | biculture | CHLVU+GOLLO |  |
| 15 | B1 | S4+S5 | biculture | CHLVU+SCESP |  |
| 16 | B4 | S1+S2+S3+S4 | 4-species | CHLRE+GOLLO+SCESP+SYNWSP |  |
| 17 | B3 | S1+S2+S3+S5 | 4-species | CHLRE+CHLVU+GOLLO+SYNWSP |  |
| 18 | D3 | S1+S2+S4+S5 | 4-species | CHLRE+CHLVU+SCESP+SYNWSP |  |
| 19 | A4 | S1+S3+S4+S5 | 4-species | CHLVU+GOLLO+SCESP+SYNWSP |  |
| 20 | B2 | S2+S3+S4+S5 | 4-species | CHLRE+CHLVU+GOLLO+SCESP |  |
| 21 | A6 | S1+S2+S3+S4+S5 | 5-species | CHLRE+CHLVU+GOLLO+SCESP+SYNWSP |  |

## 物种标准代号（实验 5 物种）
| species_id | YOLO 标签 | 中文名 | 拉丁名 | sp_code |
| --- | --- | --- | --- | --- |
| 1 | z1 | 聚球藻（蓝藻） | Synechococcus sp. | SYNWSP |
| 2 | w0 | 莱茵衣藻 | Chlamydomonas reinhardtii | CHLRE |
| 3 | w4 | 多芒藻 | Golenkinia longispicula | GOLLO |
| 4 | k3 | 栅藻 | Scenedesmus sp. | SCESP |
| 5 | k65 | 普通小球藻 | Chlorella vulgaris | CHLVU |

## 主数据列定义（block1_data.csv）
| 列 | 含义 |
| --- | --- |
| block | 批次（均为 1） |
| env_id | 数字环境 ID（1–8，见环境 ID 表） |
| env_id_code | 19 字符字母版环境 ID（自编码环境因子，见环境 ID 表） |
| community | 群落编号 1–21（1–5 单培养；6–15 双培养；16–20 四物种；21 五物种；孔位对照见上） |
| well | 24 孔板孔位（与 community 一一对应） |
| diversity | 群落多样性标注（按设计组成：1 单培养 / 2 双培养 / 4 四物种 / 5 五物种） |
| species_id | 物种编号 1–5 |
| species_code | 标准 5 字母代号（见物种标准代号表） |
| day | 采样天数 1–12 |
| density | 细胞密度（cells/ml）；空值（未检出）记为 0 |
| detected | 检出标志：1=检出，0=未检出 |

## 主数据列定义（block2_data.csv）
与 block1_data.csv 相同的 11 列结构；block 均为 2，env_id 为 16 个环境（2、4、9–22，见环境 ID 表）。差异说明：
- density 为「限制规则」计数 n_comm_S*（模型只在该孔实际接种的物种中选择最可能的类别，四个物种计数之和等于该孔总可用细胞数 n_used；「自由规则」计数 n_*（约 0.8% 的细胞被分给未接种物种）未采用），并按取样体积换算为 cells/ml：t1–t2 50 µL；t3–t6 20 µL；t7–t8 50 µL；t9 板 P1/P2 50 µL、P3/P4 20 µL；t10–t12 20 µL。
- 识别模型只有 4 个类别（S1/S2/S4/S5），无 S3（GOLLO 在 block 2 未生长）：群落设计含 S3 的行 density=0、detected=0。
- community 3（S3 单种孔）未进入图像流程（outside_pipeline）：输出 S1–S5 五行全 0 占位。
- 同一 (day, 板) 有重复采集时取 status=ok 较多的一次（t2_P4、t4_P4、t5_P3、t8_P1）；采集失败的孔（no_segmented_fields 等）density=0、detected=0。

## 设计表列定义（initial_environment.csv）
| 列 | 含义 |
| --- | --- |
| block | 批次（1=本实验，2=后续实验） |
| env_id | 数字环境 ID（见环境 ID 表） |
| env_id_code | 19 字符字母版环境 ID（自编码环境因子） |
| experiment | 实验类型（温度×光照×磷 / 光色×氮×磷 / 光强） |
| temperature_C | 温度（℃） |
| light_color | 光色（白光/红/蓝/红+蓝） |
| light_filter | 光强滤光片（none/3ND/6ND/9ND） |
| nitrogen_wc_percent | 氮浓度（% WC） |
| phosphorus_wc_percent | 磷浓度（% WC） |

## 群落×物种表列定义（initial_community.csv）
| 列 | 含义 |
| --- | --- |
| community | 群落编号 1–21 |
| well | 24 孔板孔位 |
| plate_community | 板图群落标签（如 S1+S4，S#=物种编号） |
| type | 群落类型（monoculture/biculture/4-species/5-species） |
| S1_volume_uL … S5_volume_uL | 各物种加样体积（µL），未加入的物种为 0 |
| species_id | 物种编号 1–5 |
| species_yolo | YOLO 图像分类标签（z1/w0/w4/k3/k65） |
| species_code | 标准 5 字母代号 |
| species_latin | 拉丁名 |
| name_cn | 中文名 |
| note | 备注（当前无；旧模型对 community 8 的 CHLVU 误检已由重训模型修复） |

## 注意事项
1. day 6 采样后进行稀释（dilution）：取 500 µL 旧培养液加入 12 mL 新培养基（约 25 倍稀释）；day 7 起的密度为稀释后的值，分析时间动态时需考虑。
2. block 1 的 density 为图像分割原始 count，未经体积换算校正，"cells/ml" 的量值换算关系需核实；block 2 的 density 已按取样体积换算为 cells/ml（见 block2_data.csv 列定义）。
3. 设计表各因子列已按"未注明即标准"补齐：温度 25℃、光色 白光、氮磷 100%、光强 无滤光片。
4. ND 滤光片（3ND/6ND/9ND）的透光率未提供，不作百分比标注。
5. env_id 为数字环境 ID（block 1 主数据 1–8；block 2 主数据 2、4、9–22）；env_id_code 为 19 字符字母版环境 ID，二者一一对应（见环境 ID 表）。
6. block 2 的 density 为限制规则计数 n_comm_* 按取样体积（t1–t2、t7–t8 50 µL；t3–t6、t10–t12 20 µL；t9 P1/P2 50 µL、P3/P4 20 µL）换算后的 cells/ml，四者之和等于该孔总可用细胞数的换算值；自由规则计数 n_* 未采用。
7. block 2 识别模型只有 4 类（S1/S2/S4/S5）；S3（GOLLO）未生长、无计数，S3 行 density=0；community 3（S3 单种）未进入图像流程，输出 S1–S5 五行全 0 占位。
8. block 2 重复采集（t2_P4、t4_P4、t5_P3、t8_P1）取 status=ok 较多的一次；失败孔（no_segmented_fields/no_paired_images/no_classifiable_cells）density=0、detected=0。
9. block 1 主数据为 2026-12-03 重训 YOLO 模型输出（block1.csv，4800 行 = 8 环境 × 21 群落 × 12 天 × 各群落设计物种行，未检出行 count 为空占位）：修复了 community 8 的 CHLVU 误检（0 例非设计物种检出），GOLLO 检出显著改善，总计数较旧模型上调约 29%（共享行 Pearson r=0.987），各群落频率结论基本不变。旧版模型数据勿与新版混用。
