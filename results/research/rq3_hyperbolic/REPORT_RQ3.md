# RQ3 实验报告：多粒度商品预测关联、欧氏/双曲几何表达与生成式推荐

数据：Amazon-2018 Instruments；seed=42；实验一/二使用冻结训练资产，实验三复用欧氏 v3 正式结果并新跑双曲 arm 的正式 Stage2/Stage3。

## 实验一：商品预测关联的多粒度组织特征

- 训练事件转移总数：131837；主分析商品集合：3087/9922（下一商品支持度 ≥ 10）；用户半分割共同项：3024。
- 距离：`D_pred(i,j)=sqrt(JS(P_i,P_j))`；聚类：exact JSD 平均连接层次聚类；level 0 粗→level 5 细。

| level | JSD阈值 | 相似度阈值 | 群组数 | 平均规模 | 最大群 | 平均分支 | 群内相似度 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.830 | 0.170 | 13 | 237.46 | 2564 | — | 0.189 |
| 1 | 0.828 | 0.172 | 49 | 63.00 | 1733 | 3.77 | 0.191 |
| 2 | 0.825 | 0.175 | 104 | 29.68 | 870 | 2.12 | 0.194 |
| 3 | 0.820 | 0.180 | 202 | 15.28 | 484 | 1.94 | 0.201 |
| 4 | 0.810 | 0.190 | 411 | 7.51 | 212 | 2.03 | 0.212 |
| 5 | 0.800 | 0.200 | 768 | 4.02 | 154 | 1.87 | 0.220 |

### 跨样本一致性

| level | ARI(A,B) | NMI(A,B) | ARI(A,main) | ARI(B,main) |
|---|---:|---:|---:|---:|
| 0 | 0.005 | -0.002 | 0.049 | 0.177 |
| 1 | 0.146 | 0.072 | 0.280 | 0.274 |
| 2 | 0.061 | 0.063 | 0.185 | 0.154 |
| 3 | 0.063 | 0.061 | 0.171 | 0.139 |
| 4 | 0.047 | 0.048 | 0.130 | 0.128 |
| 5 | 0.029 | 0.031 | 0.105 | 0.102 |

- 独立用户半分割的样本对距离 Spearman：0.094。

| level | valid same-rate | valid chance | valid lift | test same-rate | test lift |
|---|---:|---:|---:|---:|---:|
| 0 | 0.889 | 0.834 | 1.066 | 0.886 | 1.060 |
| 1 | 0.647 | 0.500 | 1.293 | 0.636 | 1.283 |
| 2 | 0.420 | 0.264 | 1.592 | 0.396 | 1.566 |
| 3 | 0.299 | 0.171 | 1.750 | 0.274 | 1.720 |
| 4 | 0.223 | 0.118 | 1.892 | 0.195 | 1.870 |
| 5 | 0.185 | 0.094 | 1.969 | 0.156 | 1.915 |
- 说明：保留所有负向结果——独立用户半 ARI/NMI 较低，但 held-out valid/test 的同一 cluster 命中率随粒度细化始终高于机会水平（lift 1.07→1.97）。

## 实验二：欧氏与双曲空间的多粒度关系表达能力

- 参照商品：3087；每级 pair 定义：fine_same、coarse_same_cross_fine、inter_coarse；距离均除以各自空间全局平均对距离得到 normalized distance。
- 欧氏：冻结 v3 ViewFusion 32d unit-norm target；双曲：同三模体视图/ViewFusion/事件/目录/优化器/seed/500 epochs，仅将 ranking logits 改为负 Lorentz 距离（curvature -1，self-candidate 排除；target 为原点 log map 切空间向量）。
- Target 统计：欧氏 eff_rank=25.31，双曲 tangent eff_rank=5.88；双曲训练/final loss=7.654（欧氏 6.145）；切空间 round-trip max abs=2.22e-16，Hyperbolic vs Tangent Spearman=1.0000，top-10 neighbor overlap=1.000。

### 最细粒度 level 5（典型结果；完整 6 级见 exp2_results.json）

| 空间 | fine_same(norm) | coarse_cross(norm) | inter(norm) | 粗粒度近邻纯度 | 细粒度近邻纯度 | 理想排序 |
|---|---:|---:|---:|---:|---:|---:|
| euclidean | 0.858 | 0.893 | 1.001 | 0.089 | 0.054 | True |
| hyperbolic | 0.630 | 0.745 | 1.003 | 0.079 | 0.048 | True |
| hyperbolic_tangent | 0.603 | 0.724 | 1.003 | 0.079 | 0.048 | True |

- 各粒度均检查 `d_fine < d_coarse < d_inter`；详细 pair 概率与 raw/normalized 距离见 `exp2_results.json`。

## 实验三：双曲结构监督的生成式推荐性能

| 结构监督方式 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| 多模体融合 + 欧氏排序 | 0.0836 | 0.1041 | 0.0694 | 0.0760 |
| 多模体融合 + 双曲排序 | 0.0803 | 0.0987 | 0.0685 | 0.0744 |

- 双曲 arm：Stage2 run_id `stage2_58d28af1c37d477ba3b2243d522b79f3`；SID sha256 `6da1aa67c0b55c2c44e99e8cdfe9b6cca33eccb591f751b310d2bc7813e2b463`；Stage3 checkpoint sha256 `6256a7c963b41ad6c5265112eb87fe4b6c91fa36a30af0f0a11e4c4c954e7bd0`。
- 配对 Top-10：hyper=2445 vs euclid=2579，delta=-0.5409pp，hyper-only=380，euclid-only=514，McNemar exact p=8.34883e-06。
- 双曲诊断预测与正式 `test_final` 一致：metrics_match=True，top10_hit_count_match=True；逐样本 NPZ：`results/research/rq3_hyperbolic/per_sample/rq3_hyperbolic_top10_hits.npz`。
- 因果隔离：欧氏与双曲两组仅结构监督 target 不同；RQ-VAE 架构、码本/层数、监督损失权重、T5 训练超参、beam 与测试事件一致；保留负向或不显著结果。

## 产物

- `results/research/rq3_hyperbolic/exp1_results.json`
- `results/research/rq3_hyperbolic/exp2_results.json`
- `results/research/rq3_hyperbolic/rq3_hyperbolic_target_stats.json`
- `results/research/rq3_hyperbolic/exp3_results.json`
- `results/research/rq3_hyperbolic/REPORT_RQ3.md`
- `tools/research/rq3_experiment1_multigranularity.py`
- `tools/research/rq3_build_hyperbolic_target.py`
- `tools/research/rq3_experiment2_geometry.py`
- `tools/research/rq3_experiment3_analysis.py`
