# RQ2: 不同模体的预测价值与多模体互补性实验

## 0. 实验口径

- 数据：Amazon-2018 Instruments；结构表示学习只使用训练前缀图与训练转移，不训练 RQ-VAE 或 Stage3 T5。
- 共同有效商品集合：9416 / 9922 个商品同时在 P4、K1,3、C4 和完整共购图视图中有非零扩散行。
- 训练事件：24465；valid 事件：24195；test 事件：24106；候选 catalog：9913。
- 六种表示与四个单视图实验共享完全相同的训练事件、评测事件、catalog、ViewFusion 结构、full-catalog Euclidean CE、500 epochs、batch 2048、lr 1e-3、候选表权重衰减 0.1、seed 42。
- 多模体均匀融合：保留每视图投影与候选表训练，但冻结注意力 scorer 为零，使有效视图的注意力权重固定为均匀分布；任务导向融合：注意力 scorer 可学习。
- 所有表示均使用 `S + 0.5 S^2` 对称归一化扩散与 rank-32 截断 SVD；完整共购图直接使用前缀共购图作为扩散输入。

## 1. 实验一：不同局部连接模式的预测价值

- 比较三种单模体表示 P4、K1,3、C4 在同一 next-item ranking 任务上的 Recall@10，并分析同一评测事件上命中集合的差异（unique-only、交集、精确子集、配对 McNemar 精确检验与 Jaccard）。

| 表示方式 | valid R@10 | test R@10 | test R@5 | test R@1 |
|---|---:|---:|---:|---:|
| 四节点链 P4 | 0.095309 | 0.078155 | 0.061727 | 0.032855 |
| 三叶星形 K1,3 | 0.083323 | 0.066830 | 0.054136 | 0.029993 |
| 无弦四环 C4 | 0.093325 | 0.074131 | 0.057869 | 0.030532 |

### 实验一：同事件命中差异（valid / test）

- valid（n=24195）：hits P4=2306，K1,3=2016，C4=2258；三模体并集 hits=2943，三者交集=1561；unique-only P4=295，K1,3=198，C4=374。
  - p4_vs_k13: Jaccard=0.6824, candidate_only=553, baseline_only=263, McNemar exact p=1.504e-24
  - p4_vs_c4: Jaccard=0.6627, candidate_only=487, baseline_only=439, McNemar exact p=0.1224
  - k13_vs_c4: Jaccard=0.6140, candidate_only=390, baseline_only=632, McNemar exact p=3.629e-14
- test（n=24106）：hits P4=1884，K1,3=1611，C4=1787；三模体并集 hits=2379，三者交集=1228；unique-only P4=258，K1,3=151，C4=295。
  - p4_vs_k13: Jaccard=0.6771, candidate_only=473, baseline_only=200, McNemar exact p=2.041e-26
  - p4_vs_c4: Jaccard=0.6477, candidate_only=441, baseline_only=344, McNemar exact p=0.0006029
  - k13_vs_c4: Jaccard=0.6021, candidate_only=334, baseline_only=510, McNemar exact p=1.493e-09

## 2. 实验二：多模体预测信息的互补性

| 结构表示方式 | valid R@10 | test R@10 | test R@5 | test R@1 | 训练耗时(s) |
|---|---:|---:|---:|---:|---:|
| 完整共购图 | 0.094978 | 0.075666 | 0.058865 | 0.032689 | 12.1 |
| 四节点链 P4 | 0.095309 | 0.078155 | 0.061727 | 0.032855 | 12.2 |
| 三叶星形 K1,3 | 0.083323 | 0.066830 | 0.054136 | 0.029993 | 12.2 |
| 无弦四环 C4 | 0.093325 | 0.074131 | 0.057869 | 0.030532 | 12.2 |
| 多模体均匀融合 | 0.098946 | 0.078528 | 0.060815 | 0.033975 | 13.5 |
| 多模体任务导向融合 | 0.099235 | 0.079524 | 0.062930 | 0.034431 | 14.6 |

### 互补性统计

- valid：最佳单模体 p4 R@10=0.095309；三单模体并集 hits=2943（并集 R@10=0.121637），交集 hits=1561。
  - 多模体均匀融合：R@10=0.098946，相对最佳单模体 +0.364pp；fusion_only_vs_single_union=198，single_union_only_vs_fusion=747，命中但非三单模体全中=870；vs 最佳单模体 McNemar p=0.0004665。
  - 多模体任务导向融合：R@10=0.099235，相对最佳单模体 +0.393pp；fusion_only_vs_single_union=190，single_union_only_vs_fusion=732，命中但非三单模体全中=877；vs 最佳单模体 McNemar p=0.0001954。
  - 任务导向融合 vs 均匀融合：task_only=193，uniform_only=186，McNemar p=0.758。
  - 任务导向融合 vs 完整共购图：hits 2401 vs 2298，McNemar p=0.0009431；均匀融合 vs 完整共购图：hits 2394 vs 2298，McNemar p=0.002367。
- test：最佳单模体 p4 R@10=0.078155；三单模体并集 hits=2379（并集 R@10=0.098689），交集 hits=1228。
  - 多模体均匀融合：R@10=0.078528，相对最佳单模体 +0.037pp；fusion_only_vs_single_union=134，single_union_only_vs_fusion=620，命中但非三单模体全中=683；vs 最佳单模体 McNemar p=0.7214。
  - 多模体任务导向融合：R@10=0.079524，相对最佳单模体 +0.137pp；fusion_only_vs_single_union=146，single_union_only_vs_fusion=608，命中但非三单模体全中=717；vs 最佳单模体 McNemar p=0.1649。
  - 任务导向融合 vs 均匀融合：task_only=163，uniform_only=139，McNemar p=0.1856。
  - 任务导向融合 vs 完整共购图：hits 1917 vs 1824，McNemar p=0.001074；均匀融合 vs 完整共购图：hits 1893 vs 1824，McNemar p=0.0144。

## 3. 输出

- 汇总 JSON：`results/research/rq2_motif_predictive_value/rq2_results.json`
- 数据 cache 元数据：`results/research/rq2_motif_predictive_value/rq2_dataset_metadata.json`
- 每个 arm 的 JSON 与命中数组位于同目录 `arm_<arm>.json`、`arm_<arm>_hits.npz`。
