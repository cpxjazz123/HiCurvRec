# RQ2：不同局部连接模式的结构监督价值与融合机制（连续预测关联监督重跑）

本报告重跑 RQ2 实验一/二：五组新增实验均使用 Stage2 MCP 生成确定性连续监督 target（训练集 next-item 分布 JSD 相似度的全对 Pearson 相关监督，3087 个 support 商品，6500 次更新），Stage3 MCP 完成 4 卡 1000 epoch seed 42 SID 训练，Stage4 MCP 完成 150 epoch / beam 20 / 确定性 T5 训练。G 组在相同统一词表布局下重跑；TIGER 无结构监督行保留历史参照并单独标明协议差异。

统一 Stage4 token layout：`semantic_vocab_size=788, base_user_token=789, eos=790, vocab_size=791`。

## 实验一：不同局部连接模式的结构监督价值

| 结构监督方式 | R@5 | R@10 | N@5 | N@10 | Top-10 hits | 相对其余6组独有命中 |
|---|---:|---:|---:|---:|---:|---:|
| TIGER（无结构监督，历史参照） | 0.076498 | 0.094663 | 0.064607 | 0.070484 | 2345 | 113 |
| 完整共购图（连续监督） | 0.080010 | 0.099992 | 0.067167 | 0.073619 | 2477 | 119 |
| 四节点链 P4（连续监督） | 0.080857 | 0.098660 | 0.068406 | 0.074144 | 2444 | 136 |
| 三叶星形 K1,3（连续监督） | 0.074964 | 0.093896 | 0.064243 | 0.070360 | 2326 | 93 |
| 无弦四环 C4（连续监督） | 0.076175 | 0.096803 | 0.063617 | 0.070243 | 2398 | 91 |
| 多模体均匀融合（连续监督） | 0.081463 | 0.101122 | 0.068170 | 0.074553 | 2505 | 109 |
| 多模体连续监督融合 G（任务导向 attention） | 0.079000 | 0.097207 | 0.066776 | 0.072641 | 2408 | 84 |

三单模体并集命中 3155，三者交集 1711，七组总并集 3752；最佳单模体为 `p4`。
- `task_fusion_vs_uniform_fusion`: delta=-0.3916pp, McNemar p=0.00137.
- `task_fusion_vs_full_graph`: delta=-0.2785pp, McNemar p=0.0239.
- `uniform_fusion_vs_full_graph`: delta=+0.1130pp, McNemar p=0.3692.
- `full_graph_vs_p4`: delta=+0.1332pp, McNemar p=0.3099.
- `full_graph_vs_k13`: delta=+0.6096pp, McNemar p=1.214e-06.
- `full_graph_vs_c4`: delta=+0.3189pp, McNemar p=0.009167.

`TIGER` 为历史无结构监督参照（旧 T5 token layout `vocab=808/eos=807`），只作为背景列示，不参与新统一词表协议的严格同配置比较；五组新实验与 G 均使用相同统一词表。

## 实验二：不同局部连接模式与购买关系特征的联系

复用既有 `rq2_relation_feature_interaction` 分析程序，在相同 24,772 个测试事件和八个训练集特征上重新统计新 per-sample Top-10 命中。下表单元格为该特征各支持关系组之间的 Recall@10 跨度（百分点，最大组/最小组）；完整分组 Recall 表、交互 Wald 检验、固定目标控制与案例在 `relation_feature_interaction/results.json`。

| 购买关系特征 | 四节点链 P4 | 三叶星形 K1,3 | 无弦四环 C4 |
|---|---:|---:|---:|
| semantic_cosine | 16.10 (Q4/Q1) | 14.93 (Q4/Q1) | 14.24 (Q4/Q1) |
| category_distance | 24.56 (zero/Q3) | 21.64 (zero/Q4) | 21.10 (zero/Q3) |
| brand_same | 35.09 (1/missing) | 33.43 (1/missing) | 33.29 (1/missing) |
| price_log_ratio | 14.64 (Q1/missing) | 15.15 (Q1/missing) | 14.75 (Q1/missing) |
| copurchase_lift | 43.33 (Q2/zero) | 42.11 (Q2/zero) | 42.88 (Q2/zero) |
| neighbor_jaccard | 37.56 (Q4/zero) | 36.99 (Q4/zero) | 37.21 (Q4/zero) |
| next_dist_similarity | 39.81 (Q4/missing) | 39.39 (Q4/missing) | 39.92 (Q4/missing) |
| transition_directionality | 64.28 (Q4/zero) | 63.08 (Q4/zero) | 61.45 (Q4/zero) |

### 模体对交互检验摘要

| 特征 | 模体对 | 组间范围 (pp) | 未校正 p | Holm p |
|---|---|---:|---:|---:|
| semantic_cosine | p4_vs_k13 | 1.3412 | 0.1452 | 1 |
| semantic_cosine | p4_vs_c4 | 1.8643 | 0.078 | 1 |
| semantic_cosine | k13_vs_c4 | 0.7251 | 0.3534 | 1 |
| category_distance | p4_vs_k13 | 2.9644 | 0.02036 | 0.4071 |
| category_distance | p4_vs_c4 | 3.7133 | 0.002682 | 0.0617 |
| category_distance | k13_vs_c4 | 1.2834 | 0.4284 | 1 |
| brand_same | p4_vs_k13 | 1.7259 | 0.03014 | 0.5727 |
| brand_same | p4_vs_c4 | 2.4311 | 0.003645 | 0.08018 |
| brand_same | k13_vs_c4 | 0.7053 | 0.4655 | 1 |
| price_log_ratio | p4_vs_k13 | 2.8072 | 0.3218 | 1 |
| price_log_ratio | p4_vs_c4 | 3.2299 | 0.08296 | 1 |
| price_log_ratio | k13_vs_c4 | 0.9420 | 0.8308 | 1 |
| copurchase_lift | p4_vs_k13 | 5.3556 | 0.0007268 | 0.01744 |
| copurchase_lift | p4_vs_c4 | 4.6719 | 0.007524 | 0.158 |
| copurchase_lift | k13_vs_c4 | 1.0487 | 0.7863 | 1 |
| neighbor_jaccard | p4_vs_k13 | 0.7988 | 0.514 | 1 |
| neighbor_jaccard | p4_vs_c4 | 0.6576 | 0.6362 | 1 |
| neighbor_jaccard | k13_vs_c4 | 0.8418 | 0.2028 | 1 |
| next_dist_similarity | p4_vs_k13 | 0.8777 | 0.9357 | 1 |
| next_dist_similarity | p4_vs_c4 | 1.0456 | 0.4034 | 1 |
| next_dist_similarity | k13_vs_c4 | 0.5619 | 0.595 | 1 |
| transition_directionality | p4_vs_k13 | 3.6752 | 0.1831 | 1 |
| transition_directionality | p4_vs_c4 | 5.8797 | 0.09296 | 1 |
| transition_directionality | k13_vs_c4 | 3.7544 | 0.3013 | 1 |

## 补充诊断与协议核对

- 结构目标三类商品对距离、SID 前缀共享与融合 attention：`STRUCTURE_DIAGNOSTICS.md`
- 实验三旧结果与新统一 token layout 的协议差异：`EXPERIMENT3_PROTOCOL_AUDIT.md`

## 复现与证据

- 目标: `results/research/motifgraphsid/stage5_targets/rq2_G_{full,p4,k13,c4,uniform}/`
- SID 指标: `results/stage2_RQ-VAE/<arm>/stage2_metrics/`
- T5 正式: `results/stage3_T5Train/<arm>/logs/Amazon_2018_Instruments/`
- 逐样本命中: `results/research/rq2_continuous/per_sample/`
- 关系特征完整结果: `results/research/rq2_continuous/relation_feature_interaction/results.json`
- 机器可读汇总: `results/research/rq2_continuous/results.json`
