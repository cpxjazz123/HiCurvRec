# Issue #1205：购买关系特征与模体预测偏好的交互效应分析（RQ2 机制分析）

本报告对应 GitHub Issue #1205，复用既有 RQ2 的 24,772 个 Instruments 测试事件和七组正式 per-sample Top-10 hit NPZ；不重新训练 RQ-VAE/T5，不调用 LLM。分析为探索性机制分析：阈值、特征与合同在读取新分组结果前按训练数据冻结（见 `CONTRACT.md`）。

## 核心结论（先读）

- 输入对齐通过：7 个 NPZ 的 `global_row` / `target_item` 与 `test.parquet` 逐行一致；七个模型命中总数={'tiger': 2345, 'full_graph': 2469, 'p4': 2558, 'k13': 2205, 'c4': 2450, 'uniform_fusion': 2459, 'task_fusion': 2579}，逐项等于官方 `rq2_full_results.json`。
- 任务一完整输出 40 个非空关系组 + 总体；所有组均覆盖于七模型 Recall 表；无低支持组被从主检验中剔除。
- 任务二主分析：8 特征×3 单模体对=24 个整体交互检验中，Holm 校正后显著 6 个。
  copurchase_lift p4_vs_k13（范围 4.87pp，Holm p=0.0057）；copurchase_lift k13_vs_c4（范围 4.92pp，Holm p=0.00098）；neighbor_jaccard p4_vs_k13（范围 3.46pp，Holm p=0.00098）；next_dist_similarity p4_vs_k13（范围 2.54pp，Holm p=0.0178）；next_dist_similarity k13_vs_c4（范围 1.97pp，Holm p=0.0027）；transition_directionality p4_vs_k13（范围 4.25pp，Holm p=0.0110）。
- 任务三固定目标商品分析：24 个固定目标斜率检验中，Holm 校正后显著 3 个；控制目标商品固定效应、来源商品流行度、历史长度、来源训练转移支持度。
  brand_same p4_vs_k13（β=3.176pp，Holm p=0.0088）；copurchase_lift p4_vs_k13（β=1.113pp，Holm p=0.0027）；copurchase_lift k13_vs_c4（β=-1.043pp，Holm p=0.0014）。
  **同时通过主分析与固定目标检验的关系交互：** copurchase_lift p4_vs_k13（主范围 4.87pp，Holm=0.0057；固定目标 β=1.113pp，Holm=0.0027）；copurchase_lift k13_vs_c4（主范围 4.92pp，Holm=0.00098；固定目标 β=-1.043pp，Holm=0.0014）。因此可以在这些具体特征/模体对上有条件地声称相对预测优势随关系特征变化。
- 未发现 P4 与 C4 的稳健关系交互；除上述特征/模体对外，其余主显著项在固定目标控制后不显著或仅方向性支持。不声称所有关系特征下模体都发生偏好互换，也不从案例推断真实购买动机。

## 1. 输入、对齐与审计

固定输入：`results/stage0_build_parquet_2018/{train,test}.parquet`、`results/research/rq2_full_pipeline/per_sample/*_top10_hits.npz`、`results/research/rq2_full_pipeline/rq2_full_results.json`、`dataset/Amazon_2018_Instruments/{metadata.attributes.jsonl,meta_Musical_Instruments.json.gz}`、`stage1_GeneEmbedding/output_2018/sentence_t5.npy`。训练阈值只用 `train.parquet` 的 131,837 个 `(history[-1], target)` 对；行为统计（共购 Lift、邻居 Jaccard、下一商品分布、转移方向性、支持度）仅来自训练交互。

| 审计项 | 结果 |
| --- | --- |
| 测试事件数 | 24,772 |
| 唯一真实目标商品数 | 7,075 |
| 七模型命中总数（对齐官方） | tiger=2345 / full_graph=2469 / p4=2558 / k13=2205 / c4=2450 / uniform_fusion=2459 / task_fusion=2579 |
| 重复购买：A==B | 0 (0.0000%) |
| 重复购买：B 出现在历史（含/不含末项） | 0 (0.0000%); 早于末项 0 |
| 训练期未见有向转移对 (A,B) | 21,821 (88.09%) |
| 训练期未见无向共购商品对 | 17,403 (70.25%) |
| 测试源/目标无训练转移支持 | 61 / 93 |
| 测试目标事件数分布（min/median/max） | 1 / 2 / 190 |

**分析：** 七个 per-sample NPZ 的 global_row/target_item 与测试表逐行严格一致，且每个模型的命中总数与官方 `rq2_full_results.json` 的 formal 与 diagnostic 结果双重一致，因此后续分组与配对差可以直接按事件共享同一目标商品。测试集中没有 A==B 或 B 出现在历史的重复购买事件；但训练期未见的有向转移对占 88.09%、无向共购对占 70.25%，说明共购 Lift/Jaccard 的零值在测试集代表大量未见商品对，按合同将其独立成 `zero` 组，而不是混入低正值分位组。

特征定义与训练固定阈值、缺失率见补充表 S0；八特征按现有 `rq2_relation_preference.py` 实现：语义余弦、类别层级距离、同品牌、价格绝对对数比、训练唯一商品序列共购 Lift、训练共购邻居 Jaccard、下一商品分布 `1-sqrt(JSD_base2)`、双向转移概率差。连续特征统一将精确零值独立为 `zero` 组，其余非零值用训练分位数固定四分位边界（合并重复边界）；类别变量 `brand_same` 按原始 0/1/缺失分组；Lift 阈值在 `log1p` 空间计算。

## 2. 表 1：各关系特征分组的样本量与七模型 Recall@10（完整分组）

模型列顺序：TIGER、完整共购图、P4、K1,3、C4、均匀融合、任务导向融合。`n` 为测试事件数，`目标数` 为该组不同 target_item 数；`*` 表示低支持组（n<30 或目标数<10）。Recall@10 为组内 `hit_top10` 均值；完整分组表包含所有 8 特征的全部非空组，不按显著性筛选。

| 特征 | 分组 | n | 目标数 | TIGER | 完整共购图 | P4 | K1,3 | C4 | 均匀融合 | 任务导向融合 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| semantic_cosine | Q1 | 6187 | 3195 | 0.03734 | 0.04429 | 0.04914 | 0.04057 | 0.04558 | 0.04752 | 0.05107 |
| semantic_cosine | Q2 | 6147 | 3338 | 0.05271 | 0.06117 | 0.06768 | 0.05124 | 0.05970 | 0.06101 | 0.06458 |
| semantic_cosine | Q3 | 6189 | 3245 | 0.08564 | 0.09194 | 0.09048 | 0.07529 | 0.08677 | 0.08935 | 0.09323 |
| semantic_cosine | Q4 | 6249 | 2760 | 0.20163 | 0.20003 | 0.20451 | 0.18771 | 0.20227 | 0.19795 | 0.20627 |
| category_distance | zero | 1738 | 1011 | 0.28021 | 0.27733 | 0.27560 | 0.24971 | 0.28251 | 0.27215 | 0.28884 |
| category_distance | Q1 | 5617 | 2671 | 0.07513 | 0.08403 | 0.08741 | 0.07175 | 0.08385 | 0.08189 | 0.08830 |
| category_distance | Q2 | 5963 | 2810 | 0.15546 | 0.15915 | 0.16451 | 0.15127 | 0.15428 | 0.16099 | 0.16099 |
| category_distance | Q3 | 6856 | 3271 | 0.04201 | 0.04711 | 0.05076 | 0.04011 | 0.04565 | 0.04565 | 0.05163 |
| category_distance | Q4 | 2620 | 1577 | 0.04160 | 0.05115 | 0.05573 | 0.03855 | 0.05229 | 0.05534 | 0.05458 |
| category_distance | missing | 1978 | 1186 | 0.05662 | 0.05511 | 0.05713 | 0.04550 | 0.05966 | 0.05460 | 0.06269 |
| brand_same | 0 | 21144 | 6550 | 0.06167 | 0.06617 | 0.06948 | 0.05737 | 0.06522 | 0.06650 | 0.07000 |
| brand_same | 1 | 2520 | 1148 | 0.39444 | 0.40000 | 0.40873 | 0.37619 | 0.40357 | 0.39563 | 0.40992 |
| brand_same | missing | 1108 | 712 | 0.04242 | 0.05596 | 0.05325 | 0.03971 | 0.04874 | 0.05054 | 0.05957 |
| price_log_ratio | zero | 638 | 460 | 0.14890 | 0.13636 | 0.16144 | 0.11129 | 0.15987 | 0.13636 | 0.15831 |
| price_log_ratio | Q1 | 4207 | 1956 | 0.18184 | 0.19135 | 0.19539 | 0.18208 | 0.18945 | 0.18517 | 0.19634 |
| price_log_ratio | Q2 | 4451 | 2293 | 0.11503 | 0.12155 | 0.12447 | 0.10896 | 0.12357 | 0.12267 | 0.12514 |
| price_log_ratio | Q3 | 4418 | 2424 | 0.07990 | 0.08171 | 0.08850 | 0.07175 | 0.07945 | 0.08556 | 0.08533 |
| price_log_ratio | Q4 | 4398 | 2376 | 0.08481 | 0.08640 | 0.09459 | 0.08231 | 0.08890 | 0.09050 | 0.09482 |
| price_log_ratio | missing | 6660 | 3477 | 0.03709 | 0.04429 | 0.04084 | 0.03063 | 0.03889 | 0.04069 | 0.04520 |
| copurchase_lift | zero | 17403 | 6671 | 0.02477 | 0.02580 | 0.02816 | 0.02028 | 0.02557 | 0.02597 | 0.02798 |
| copurchase_lift | Q1 | 3598 | 988 | 0.21512 | 0.22957 | 0.23708 | 0.21707 | 0.22540 | 0.23013 | 0.24125 |
| copurchase_lift | Q2 | 2057 | 849 | 0.44482 | 0.46184 | 0.47010 | 0.43607 | 0.45698 | 0.46427 | 0.46087 |
| copurchase_lift | Q3 | 955 | 696 | 0.15393 | 0.18010 | 0.18325 | 0.12670 | 0.18115 | 0.16649 | 0.19058 |
| copurchase_lift | Q4 | 759 | 573 | 0.10277 | 0.09486 | 0.09618 | 0.06983 | 0.10672 | 0.08564 | 0.12385 |
| neighbor_jaccard | zero | 1442 | 1175 | 0.00347 | 0.00347 | 0.00347 | 0.00208 | 0.00416 | 0.00277 | 0.00277 |
| neighbor_jaccard | Q1 | 10704 | 5466 | 0.03401 | 0.03447 | 0.03709 | 0.03055 | 0.03587 | 0.03429 | 0.03821 |
| neighbor_jaccard | Q2 | 4815 | 2592 | 0.04611 | 0.05213 | 0.05462 | 0.04237 | 0.04901 | 0.05421 | 0.05358 |
| neighbor_jaccard | Q3 | 3840 | 1558 | 0.07526 | 0.08490 | 0.08620 | 0.06563 | 0.07786 | 0.08568 | 0.08594 |
| neighbor_jaccard | Q4 | 3971 | 928 | 0.36892 | 0.38227 | 0.39335 | 0.35734 | 0.38403 | 0.37723 | 0.39738 |
| next_dist_similarity | zero | 8985 | 4668 | 0.01547 | 0.01614 | 0.01736 | 0.01224 | 0.01658 | 0.01603 | 0.01925 |
| next_dist_similarity | Q1 | 4627 | 2616 | 0.01210 | 0.01448 | 0.01362 | 0.01016 | 0.01448 | 0.01318 | 0.01729 |
| next_dist_similarity | Q2 | 3660 | 1731 | 0.10464 | 0.10383 | 0.11175 | 0.08934 | 0.10164 | 0.10738 | 0.10929 |
| next_dist_similarity | Q3 | 3760 | 1703 | 0.09681 | 0.10612 | 0.11330 | 0.08564 | 0.10532 | 0.10638 | 0.11170 |
| next_dist_similarity | Q4 | 3564 | 962 | 0.39254 | 0.41386 | 0.42116 | 0.39226 | 0.41105 | 0.40937 | 0.42200 |
| next_dist_similarity | missing | 176 | 93 | 0.02273 | 0.01705 | 0.01705 | 0.00568 | 0.00568 | 0.01136 | 0.01136 |
| transition_directionality | zero | 20918 | 6929 | 0.03887 | 0.04169 | 0.04427 | 0.03447 | 0.04116 | 0.04183 | 0.04446 |
| transition_directionality | Q1 | 1492 | 465 | 0.29021 | 0.32172 | 0.34048 | 0.29223 | 0.31635 | 0.32775 | 0.34048 |
| transition_directionality | Q2 | 812 | 506 | 0.23522 | 0.26232 | 0.26970 | 0.21921 | 0.24877 | 0.25369 | 0.26970 |
| transition_directionality | Q3 | 669 | 343 | 0.47235 | 0.46786 | 0.46936 | 0.42750 | 0.47683 | 0.46039 | 0.48430 |
| transition_directionality | Q4 | 881 | 232 | 0.67196 | 0.67083 | 0.67083 | 0.66288 | 0.67650 | 0.65948 | 0.67877 |
| Overall | 全部 | 24772 | 7075 | 0.09466 | 0.09967 | 0.10326 | 0.08901 | 0.09890 | 0.09927 | 0.10411 |

**分析：** 表 1 覆盖了 8 个特征共 40 个非空关系组的全部 24,772 个测试事件；组内最小样本量 176、最小目标商品数 93，没有低支持组。七模型在总体上的 Recall@10 次序与官方结果一致：tiger=9.47%、full_graph=9.97%、p4=10.33%、k13=8.90%、c4=9.89%、uniform_fusion=9.93%、task_fusion=10.41%。关系组的绝对预测难度差异很大：任务导向融合在组层面的 Recall@10 从 0.28%（neighbor_jaccard/zero, n=1,442）到 67.88%（transition_directionality/Q4, n=881）。表中只作描述性分层：绝对 Recall 受组难度共同影响，是否改变模体相对优势必须看配对差 `D_mn = H_m - H_n` 的整体交互检验与固定目标检验，不能把“所有模型在某组一起变好”解释为特定模体优势。

每个分组的单模体相对完整共购图差值（百分点）及三单模体两两 discordant hit（m-only/n-only）见补充表 S1、S2；所有数值与图的数据均在 `results.json` / `thresholds.json`。

## 3. 表 2A：主分析——8 特征×3 单模体对整体交互检验（目标商品聚类稳健）

对每对 `(m,n)`（P4−K1,3、P4−C4、K1,3−C4），事件配对差 `D_mn(e)=H_m(e)−H_n(e)∈{−1,0,1}`；在支持组内拟合组均值并用 `target_item` 聚类稳健协方差做整体 Wald 检验。效应量为支持组均值 `D_mn` 的最大−最小范围（百分点，正值表示某组相对另一组更偏向 m，不是单一方向性斜率）；95% CI 为 1000 次目标商品聚类 bootstrap percentile CI（seed=20261220）。Holm 校正 family 为全部 24 个主检验。完整组均值及 CI 见补充表 S3。

| 特征 | 模体对 | 支持组数 | n | 范围 effect (pp) | 95% CI (pp) | raw p | Holm p | Holm<0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| semantic_cosine | p4_vs_k13 | 4 | 24772 | 0.82 | [0.45, 1.80] | 0.1081 | 1.0000 | 否 |
| semantic_cosine | p4_vs_c4 | 4 | 24772 | 0.57 | [0.22, 1.41] | 0.4199 | 1.0000 | 否 |
| semantic_cosine | k13_vs_c4 | 4 | 24772 | 0.96 | [0.37, 1.96] | 0.2015 | 1.0000 | 否 |
| category_distance | p4_vs_k13 | 6 | 24772 | 1.52 | [0.67, 3.98] | 0.6024 | 1.0000 | 否 |
| category_distance | p4_vs_c4 | 6 | 24772 | 1.71 | [0.80, 3.59] | 0.1740 | 1.0000 | 否 |
| category_distance | k13_vs_c4 | 6 | 24772 | 2.98 | [1.34, 5.12] | 0.0105 | 0.1882 | 否 |
| brand_same | p4_vs_k13 | 3 | 24772 | 2.04 | [0.73, 4.13] | 0.0601 | 0.7811 | 否 |
| brand_same | p4_vs_c4 | 3 | 24772 | 0.09 | [0.19, 2.33] | 0.9896 | 1.0000 | 否 |
| brand_same | k13_vs_c4 | 3 | 24772 | 1.95 | [0.78, 4.18] | 0.0428 | 0.6417 | 否 |
| price_log_ratio | p4_vs_k13 | 6 | 24772 | 3.99 | [1.27, 6.98] | 0.1538 | 1.0000 | 否 |
| price_log_ratio | p4_vs_c4 | 6 | 24772 | 0.82 | [0.60, 3.48] | 0.5820 | 1.0000 | 否 |
| price_log_ratio | k13_vs_c4 | 6 | 24772 | 4.20 | [1.73, 7.48] | 0.0351 | 0.5620 | 否 |
| copurchase_lift | p4_vs_k13 | 5 | 24772 | 4.87 | [2.70, 7.69] | 0.00027 | 0.0057 | 是 |
| copurchase_lift | p4_vs_c4 | 5 | 24772 | 2.37 | [1.05, 5.51] | 0.2935 | 1.0000 | 否 |
| copurchase_lift | k13_vs_c4 | 5 | 24772 | 4.92 | [3.22, 7.53] | 4.25e-05 | 0.00098 | 是 |
| neighbor_jaccard | p4_vs_k13 | 5 | 24772 | 3.46 | [2.14, 5.19] | 4.10e-05 | 0.00098 | 是 |
| neighbor_jaccard | p4_vs_c4 | 5 | 24772 | 1.00 | [0.58, 2.39] | 0.1634 | 1.0000 | 否 |
| neighbor_jaccard | k13_vs_c4 | 5 | 24772 | 2.46 | [1.15, 4.09] | 0.0181 | 0.3084 | 否 |
| next_dist_similarity | p4_vs_k13 | 6 | 24772 | 2.54 | [1.82, 4.33] | 0.00094 | 0.0178 | 是 |
| next_dist_similarity | p4_vs_c4 | 6 | 24772 | 1.22 | [0.85, 3.22] | 0.1841 | 1.0000 | 否 |
| next_dist_similarity | k13_vs_c4 | 6 | 24772 | 1.97 | [1.21, 3.50] | 0.00012 | 0.0027 | 是 |
| transition_directionality | p4_vs_k13 | 5 | 24772 | 4.25 | [3.15, 8.85] | 0.00055 | 0.0110 | 是 |
| transition_directionality | p4_vs_c4 | 5 | 24772 | 3.16 | [1.71, 7.41] | 0.1797 | 1.0000 | 否 |
| transition_directionality | k13_vs_c4 | 5 | 24772 | 4.26 | [2.15, 8.67] | 0.0499 | 0.6990 | 否 |

**分析：** 24 个主检验中有 6 个在 Holm 校正后显著：copurchase_lift p4_vs_k13（范围 4.87pp，95% CI [2.70, 7.69]，raw p=0.00027，Holm p=0.0057）；copurchase_lift k13_vs_c4（范围 4.92pp，95% CI [3.22, 7.53]，raw p=4.25e-05，Holm p=0.00098）；neighbor_jaccard p4_vs_k13（范围 3.46pp，95% CI [2.14, 5.19]，raw p=4.10e-05，Holm p=0.00098）；next_dist_similarity p4_vs_k13（范围 2.54pp，95% CI [1.82, 4.33]，raw p=0.00094，Holm p=0.0178）；next_dist_similarity k13_vs_c4（范围 1.97pp，95% CI [1.21, 3.50]，raw p=0.00012，Holm p=0.0027）；transition_directionality p4_vs_k13（范围 4.25pp，95% CI [3.15, 8.85]，raw p=0.00055，Holm p=0.0110）。
 原始 p<0.05 但 Holm 不显著的有：category_distance k13_vs_c4（raw=0.0105，Holm=0.1882）、brand_same k13_vs_c4（raw=0.0428，Holm=0.6417）、price_log_ratio k13_vs_c4（raw=0.0351，Holm=0.5620）、neighbor_jaccard k13_vs_c4（raw=0.0181，Holm=0.3084）、transition_directionality k13_vs_c4（raw=0.0499，Holm=0.6990）；这些不按显著证据解释。
 主分析中 P4−C4 三对的 8 个特征×配对组合均无 Holm 显著项；显著项集中在共购 Lift、邻居 Jaccard、下一商品分布相似度和购买方向性，说明关系特征确实与部分模体对的相对命中差相关，但是否由目标商品构成或上下文字段驱动必须由表 2B 的固定目标检验判定。

## 4. 表 2B：固定目标商品 B 的目标内交互检验（目标 FE + 来源流行度/历史长度/训练支持控制）

固定目标模型仅使用同一真实目标 B 内有足够特征变异的事件：目标内至少 2 个有效事件且特征方差 >1e-12（`brand_same` 要求同时出现 0/1）。控制变量为 `log1p(source_item_user_popularity)`、`test_history_length`、`log1p(source_transition_support)`，对 D、特征和三个控制变量全部做目标内去均值（等价目标商品固定效应），共享同一 `target_item` 的聚类稳健标准误；效应量报告为百分点。连续特征先按训练集非缺失均值/标准差标准化（效应为每 1 训练标准差）；`brand_same` 为 same-vs-different 的百分点差。Holm family 为 24 个固定目标检验。

| 特征 | 模体对 | 效应量 (pp) | 95% CI (pp) | 单位 | raw p | Holm p | Holm<0.05 | 事件/目标数 | 事件覆盖率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| semantic_cosine | p4_vs_k13 | 0.599 | [0.077, 1.120] | pp_per_1_train_sd | 0.0244 | 0.3660 | 否 | 21,949/4,279 | 88.6% |
| semantic_cosine | p4_vs_c4 | 0.220 | [-0.238, 0.678] | pp_per_1_train_sd | 0.3467 | 1.0000 | 否 | 21,949/4,279 | 88.6% |
| semantic_cosine | k13_vs_c4 | -0.379 | [-0.886, 0.128] | pp_per_1_train_sd | 0.1426 | 1.0000 | 否 | 21,949/4,279 | 88.6% |
| category_distance | p4_vs_k13 | -0.306 | [-0.828, 0.216] | pp_per_1_train_sd | 0.2503 | 1.0000 | 否 | 19,310/3,555 | 78.0% |
| category_distance | p4_vs_c4 | 0.364 | [-0.113, 0.842] | pp_per_1_train_sd | 0.1346 | 1.0000 | 否 | 19,310/3,555 | 78.0% |
| category_distance | k13_vs_c4 | 0.671 | [0.233, 1.109] | pp_per_1_train_sd | 0.0027 | 0.0566 | 否 | 19,310/3,555 | 78.0% |
| brand_same | p4_vs_k13 | 3.176 | [1.417, 4.936] | same_vs_different | 0.00040 | 0.0088 | 是 | 8,238/905 | 33.3% |
| brand_same | p4_vs_c4 | 0.853 | [-0.752, 2.458] | same_vs_different | 0.2976 | 1.0000 | 否 | 8,238/905 | 33.3% |
| brand_same | k13_vs_c4 | -2.324 | [-3.939, -0.708] | same_vs_different | 0.0048 | 0.0964 | 否 | 8,238/905 | 33.3% |
| price_log_ratio | p4_vs_k13 | -0.575 | [-1.138, -0.012] | pp_per_1_train_sd | 0.0454 | 0.5902 | 否 | 15,901/3,066 | 64.2% |
| price_log_ratio | p4_vs_c4 | 0.051 | [-0.485, 0.588] | pp_per_1_train_sd | 0.8508 | 1.0000 | 否 | 15,901/3,066 | 64.2% |
| price_log_ratio | k13_vs_c4 | 0.626 | [0.093, 1.160] | pp_per_1_train_sd | 0.0213 | 0.3416 | 否 | 15,901/3,066 | 64.2% |
| copurchase_lift | p4_vs_k13 | 1.113 | [0.546, 1.680] | pp_per_1_train_sd | 0.00012 | 0.0027 | 是 | 14,895/1,881 | 60.1% |
| copurchase_lift | p4_vs_c4 | 0.071 | [-0.465, 0.606] | pp_per_1_train_sd | 0.7962 | 1.0000 | 否 | 14,895/1,881 | 60.1% |
| copurchase_lift | k13_vs_c4 | -1.043 | [-1.552, -0.533] | pp_per_1_train_sd | 6.03e-05 | 0.0014 | 是 | 14,895/1,881 | 60.1% |
| neighbor_jaccard | p4_vs_k13 | 0.710 | [-0.001, 1.420] | pp_per_1_train_sd | 0.0504 | 0.6043 | 否 | 21,761/4,209 | 87.8% |
| neighbor_jaccard | p4_vs_c4 | -0.221 | [-0.916, 0.474] | pp_per_1_train_sd | 0.5328 | 1.0000 | 否 | 21,761/4,209 | 87.8% |
| neighbor_jaccard | k13_vs_c4 | -0.931 | [-1.706, -0.156] | pp_per_1_train_sd | 0.0186 | 0.3174 | 否 | 21,761/4,209 | 87.8% |
| next_dist_similarity | p4_vs_k13 | 1.048 | [0.190, 1.906] | pp_per_1_train_sd | 0.0167 | 0.3174 | 否 | 16,548/2,333 | 66.8% |
| next_dist_similarity | p4_vs_c4 | 0.174 | [-0.619, 0.966] | pp_per_1_train_sd | 0.6674 | 1.0000 | 否 | 16,548/2,333 | 66.8% |
| next_dist_similarity | k13_vs_c4 | -0.874 | [-1.593, -0.155] | pp_per_1_train_sd | 0.0172 | 0.3174 | 否 | 16,548/2,333 | 66.8% |
| transition_directionality | p4_vs_k13 | 0.624 | [-0.275, 1.523] | pp_per_1_train_sd | 0.1736 | 1.0000 | 否 | 11,030/1,027 | 44.5% |
| transition_directionality | p4_vs_c4 | -0.382 | [-1.236, 0.472] | pp_per_1_train_sd | 0.3809 | 1.0000 | 否 | 11,030/1,027 | 44.5% |
| transition_directionality | k13_vs_c4 | -1.006 | [-1.896, -0.116] | pp_per_1_train_sd | 0.0268 | 0.3751 | 否 | 11,030/1,027 | 44.5% |

**分析：** 24 个固定目标检验中 Holm 校正后显著 3 个：brand_same p4_vs_k13（3.176pp，95% CI [1.417, 4.936]，raw p=0.00040，Holm p=0.0088，事件/目标=8,238/905，覆盖率=33.3%）；copurchase_lift p4_vs_k13（1.113pp，95% CI [0.546, 1.680]，raw p=0.00012，Holm p=0.0027，事件/目标=14,895/1,881，覆盖率=60.1%）；copurchase_lift k13_vs_c4（-1.043pp，95% CI [-1.552, -0.533]，raw p=6.03e-05，Holm p=0.0014，事件/目标=14,895/1,881，覆盖率=60.1%）。 其中 `brand_same P4−K1,3` 虽有固定目标显著效应（+3.176pp，same-vs-different），但可识别事件覆盖率仅 33.3%（8,238 个事件、905 个目标商品；主分析 Holm p=0.781、raw p=0.060，范围 2.04pp），不能单独作为稳健主结论；`copurchase_lift` 的 P4−K1,3 与 K1,3−C4 两对则在主分析与固定目标分析均 Holm 显著，是同时满足两项标准的证据。其余特征固定目标覆盖率在 44.5%–88.6% 之间（category 77.9%、price 64.2%、neighbor 87.8%、next-dist 66.8%、direction 44.5%、semantic 88.6%），但其固定目标斜率在 Holm 校正后均不显著，说明主分析里的若干显著项不能排除目标身份/来源流行度/历史长度/训练支持度等上下文差异；不能把按目标分层后的总体模型比较误称为关系交互，本表直接估计的是目标内特征斜率。

## 5. 图：单模体相对完整共购图的 Recall@10 差值（百分点）与目标聚类 95% CI

![图 1：各关系特征分组的单模体相对完整共购图 Recall@10 差值](figure_motif_relative_to_fullgraph.svg)

**分析：** 图 1 覆盖全部 8 个关系特征，每个子图横轴为完整固定分组（标签给出 `n`，`*` 为低支持组），纵轴为 `Recall@10(motif) − Recall@10(完整共购图)`（百分点），三条曲线分别对应 P4、K1,3、C4，误差棒为 1000 次目标商品聚类 bootstrap 95% CI。图中总体及多数分组里 P4 相对完整共购图的差值高于 K1,3，且 K1,3 在多个中高分位组明显低于完整共购图；但该图只作描述性相对差值，不替代表 2A/2B 的配对交互检验；分组间的曲线变化正对应表 2A 中显著的关系交互，而在固定目标分析后仅共购 Lift 等少数关系保持稳健，不能仅凭视觉上两条曲线分开就声称关系偏好。

## 6. 显著交互的代表性真实商品对案例（预先固定抽样规则）

案例触发规则：仅当某特征×模体对的主分析 Holm p<0.05 或固定目标 Holm p<0.05 时抽样。抽样规则：在主分析支持组中按组均值 D 取最高/最低极端组；最高组按 global_row 升序取最多 2 个 m-only 事件（D=+1），最低组按 global_row 升序取最多 2 个 n-only 事件（D=−1），不足则如实少取。本轮触发统计：主分析显著 6 对，固定目标显著 3 对，共选中 26 个事件（完整案例清单见补充表 S5；完整历史、全部命中数组见 `cases.json`）。以下展示同时通过主与固定目标检验的 `copurchase_lift` 两对的正反例；案例只作真实记录与特征/hit 展示，不推断真实购买动机，也不将关系特征等同于人工标注的功能互补/替代/适配类别。

| 特征/模体对 | 案例类型 | 特征组 | global_row | 最后历史商品 A(标题) | 真实目标 B(标题) | 类别 A→B | 价格 A→B | 特征原值 | 历史长度 | 七模型 Top-10 命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| copurchase_lift p4_vs_k13 | positive_m_only | Q3 | 238 | 2192: Big Softee Real Soft Leather Guitar Strap… | 449: Fender Strap Blocks (2 Pair) | Musical Instruments > Instrument … → Musical Instruments > Instrument … | 4.00 → 2.99 | 81.487 | 20 | TIGER=0 Full=0 P4=1 K13=0 C4=0 Unif=0 Task=1 |
| copurchase_lift p4_vs_k13 | positive_m_only | Q3 | 584 | 303: Evans EMAD2 Clear Bass Drum Head, 20 Inch | 1516: Evans EQ Pad Bass Drum Damper | Musical Instruments > Drums & Per… → Musical Instruments > Instrument … | 36.95 → 17.95 | 32.055 | 6 | TIGER=1 Full=1 P4=1 K13=0 C4=1 Unif=0 Task=1 |
| copurchase_lift p4_vs_k13 | negative_n_only | zero | 213 | 2005: Casio SP-20 Upgraded Piano-Style Sustain … | 33: LyxPro Balanced XLR Cable 3 ft Premium Se… | Musical Instruments > Instrument … → Musical Instruments > Live Sound … | 2.01 → 11.99 | 0 | 5 | TIGER=0 Full=0 P4=0 K13=1 C4=0 Unif=0 Task=0 |
| copurchase_lift p4_vs_k13 | negative_n_only | zero | 577 | 3958: Kala Satin Mahogany Soprano Ukulele with … | 3209: Portable Folding Ukulele Stand by Hola! M… | Musical Instruments > Ukuleles, M… → Musical Instruments > Instrument … | 14.99 → 12.95 | 0 | 5 | TIGER=1 Full=1 P4=0 K13=1 C4=1 Unif=1 Task=1 |
| copurchase_lift k13_vs_c4 | positive_m_only | zero | 197 | 1640: YMC Tint Bridge Pin+String Winder Plus Nu… | 711: D'Addario Assorted Pearl Celluloid Guitar… | Musical Instruments > Instrument … → Musical Instruments > Instrument … | 4.90 → 3.70 | 0 | 4 | TIGER=1 Full=1 P4=1 K13=1 C4=0 Unif=1 Task=1 |
| copurchase_lift k13_vs_c4 | positive_m_only | zero | 213 | 2005: Casio SP-20 Upgraded Piano-Style Sustain … | 33: LyxPro Balanced XLR Cable 3 ft Premium Se… | Musical Instruments > Instrument … → Musical Instruments > Live Sound … | 2.01 → 11.99 | 0 | 5 | TIGER=0 Full=0 P4=0 K13=1 C4=0 Unif=0 Task=0 |
| copurchase_lift k13_vs_c4 | negative_n_only | Q3 | 559 | 1770: Froggys Fog - 1 Quart (32 Oz.) Organic Fo… | 3895: Chauvet Lighting Chauvet DJ 700 Hurricane… | Musical Instruments > Live Sound … → Musical Instruments > Live Sound … | 10.99 → 33.99 | 87.755 | 14 | TIGER=1 Full=0 P4=0 K13=0 C4=1 Unif=0 Task=1 |
| copurchase_lift k13_vs_c4 | negative_n_only | Q3 | 584 | 303: Evans EMAD2 Clear Bass Drum Head, 20 Inch | 1516: Evans EQ Pad Bass Drum Damper | Musical Instruments > Drums & Per… → Musical Instruments > Instrument … | 36.95 → 17.95 | 32.055 | 6 | TIGER=1 Full=1 P4=1 K13=0 C4=1 Unif=0 Task=1 |

**分析：** 表中正例为 `D=+1`（m 命中、n 未命中），负例为 `D=−1`（m 未命中、n 命中）；它们来自共购 Lift 的极端组，说明同一类购买关系下不同模体确实出现相反的相对命中事件，可配合表 2A/2B 理解效应方向。这些是单事件示例，不能作为总体统计或购买动机证据；所有选中案例的完整字段见补充表 S5/`cases.json`。

## 7. 结论、边界与研究知识增量

- **H1（关系特征改变相对优势）**：在主分析 24 项中 6 项 Holm 显著，且在固定目标控制后 `copurchase_lift` 的 P4−K1,3、K1,3−C4 两对仍 Holm 显著，支持“关系特征可改变模体相对预测优势”这一有限形式；但不能推广为所有关系特征或所有模体对，尤其 P4−C4 没有显著交互。
- **H0（只有共同难度变化）**：显著配对差 D 的组间范围及固定目标斜率说明并非所有组间变化都是所有模型一起变好；H0 作为全局无差异解释被排除，但在 P4−C4 等未显著组合中仍与数据一致。
- **H2（目标身份/上下文混淆）**：固定目标 FE 与三个上下文控制后，主分析中除共购 Lift 外的其余显著特征（neighbor Jaccard、next-dist、transition directionality）的固定目标斜率均不显著（Holm>0.05）；因此不能把这些主分析交互都归因于真实关系特征；共购 Lift 的两对维持显著，支持其相对稳健性（但仍受探索性单数据集限制）。
- **H3（识别性限制）**：所有特征都有可识别目标商品，覆盖率 33.3%–88.6%；`brand_same` 仅 33.3%（905 个目标内同时有品牌同/不同事件），其固定目标显著结果仅作有限证据；`next_dist_similarity` 等含缺失事件按合同排除并报告覆盖率。
- **探索性边界**：既有 Instruments 测试集已用于探索；本轮未使用独立数据集复核，不声称泛化结论；重复购买事件为 0，但未见训练商品对占 70.25%，高 Lift/零组比较应结合支持度审计解释。若要求独立复核，应在冻结本方案后用未使用数据集/新测试样本重复同一分析。

## 8. 复现命令与产物

```bash
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest tools/research/tests/test_rq2_relation_feature_interaction.py -q
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -u tools/research/rq2_relation_feature_interaction.py 2>&1 | tee results/research/rq2_relation_feature_interaction/logs/analysis_run.log
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -u tools/research/rq2_relation_feature_interaction_report.py
```

证据：`results.json`（完整统计）、`thresholds.json`（阈值与特征缺失）、`alignment_audit.json`（对齐与 SHA-256）、`feature_audit.json`、`cases.json`、`figure_data.json`、`figure_motif_relative_to_fullgraph.svg`、`SUPPLEMENT_TABLES.md`；Issue 记录：`results/research/issue1205/{CONTRACT,DIAGNOSIS,HYPOTHESES,RUN_LOG,VERDICT,CHECK_1205,PROGRESS}.*`。
