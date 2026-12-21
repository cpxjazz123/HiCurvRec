# E relation-only 诊断与 F 同锚点修正实验

## 1. 对照设置

- Control：确定性 v3（`TIGER_2018_motifgraphsid_v3_det_rq`，等价于固定 A 目标的 canonical 路径）。
  - Stage2 run: `stage2_fd3ef02ba4b44e74ac766d425fecc659`
  - SID sha256: `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`
  - Stage4 test_final: `results/stage3_T5Train/TIGER_2018_motifgraphsid_v3_det_rq/logs/Amazon_2018_Instruments/Dec-21-2026_14-52-04/test_final.json`
- E：独立抽样多粒度关系监督（已有结果）。
  - Stage2 run: `stage2_d590d0341703413bb3846d72e85c3733`
  - SID sha256: `5d32adf46d883af1c9c2b98fefe2813ddd74e3a840ef754639e81634b84066e7`
  - Stage4 test_final: `results/stage3_T5Train/TIGER_2018_motifgraphsid_E_relation_rq/logs/Amazon_2018_Instruments/Dec-21-2026_15-52-11/test_final.json`
- F：同锚点三 triplet 采样（本报告新增机制）。
  - Stage2 target: `results/research/motifgraphsid/stage5_targets/v3_F_same_anchor/target.npz`
    - target sha256: `0c94a383a4a283d67f3626ed5f05d3e2bcb8df48849bb1ee3636c8c9679f67db`
    - content digest: `cdf27b4f06d17e63e4871c9bef1c47976907a5cf201e841bdbdfcd12f57884aa`
    - 两独立进程 repeat verification: bitwise equal
  - Stage2 run: `stage2_883a6e16bb074f268dfb84db14f72b5e`
  - SID sha256: `ab3eaebcff1df599d1bab113816b99bc1b3251282aa7295f31c94034889639bf`
  - Stage4 test_final: `results/stage3_T5Train/TIGER_2018_motifgraphsid_F_anchor_rq/logs/Amazon_2018_Instruments/Dec-21-2026_16-38-17/test_final.json`

F 相对 E 的唯一机制改动是：将独立采样的 fine/coarse/inter 商品对改为同一 anchor 的 `(anchor, fine, coarse, inter)` triplet，并以对齐后的距离做
`softplus(d_fine - d_coarse) + softplus(d_coarse - d_inter)`。其余保持：欧氏空间、相同 canonical views、32 维、unit norm fusion、500 epochs、13 updates/epoch（6500 updates）、seed 42、无 candidate next-item ranking table、无额外正则。

## 2. 实验一：按多粒度监督覆盖分层

关系监督覆盖 3,087/9,922 个商品（31.11%）；但测试集有 16,599/24,772 行（67.01%）的目标商品落在这 3,087 个商品中，说明覆盖商品本身更偏高频。

| 测试目标分层 | 行数 | Control R@5 / R@10 | E R@5 / R@10 | F R@5 / R@10 |
|---|---:|---:|---:|---:|
| Covered target | 16,599 | 0.119164 / 0.148322 | 0.110609 / 0.137056 | 0.115007 / 0.141756 |
| Uncovered target | 8,173 | 0.000367 / 0.000734 | 0.000000 / 0.000000 | 0.000000 / 0.000000 |
| Overall | 24,772 | 0.079969 / 0.099629 | 0.074116 / 0.091838 | 0.077063 / 0.094986 |

关键结论：E 相对 Control 的下降几乎全部发生在 **covered target**（-1.1266pp R@10；uncovered 行仅差 6 个命中）。覆盖率不足不是 E 回退的主因；F 相对 E 的恢复也集中在 covered target（+0.4699pp R@10），但仍低于 Control -0.6567pp。

## 3. 实验二：F 同锚点采样的正式结果

| 模型 | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits | vocab/eos |
|---|---:|---:|---:|---:|---:|---:|
| Control (deterministic v3) | 0.0799693 | 0.0996286 | 0.0669396 | 0.0732017 | 2468 | 789 / 788 |
| E (independent relation pairs) | 0.0741159 | 0.0918376 | 0.0629506 | 0.0686398 | 2275 | 777 / 776 |
| F (same-anchor triplets) | 0.0770628 | 0.0949863 | 0.0652689 | 0.0710291 | 2353 | 778 / 777 |

- F vs E：R@10 `+0.3149pp`，full hits `+78`，恢复 E 相对 Control 差距的约 40%。
- F vs Control：R@10 `-0.4642pp`，仍明显落后；同锚点教学信号部分有效，但不足以弥补去掉 next-item ranking 监督的损失。
- F 的 SID 指标：L1 distinct `141`、L2 distinct `6,203`、L3 distinct `9,717`、L3 collision `0.02066`、L1 hard ER `0.90534`。
- F 的 T5 完整 150 epoch、beam 20、确定性训练完成；final full hits `2,353`，L1 `16,649` / L2 `3,895` / L3 `2,925`；`L2|L1=0.23395`、`L3|L2=0.75096`。

## 4. 实验五：独立交互上的多粒度关系保真度

只用 held-out valid/test 交互重建层级参照；模型目标坐标在该参照上计算（越接近 `fine < coarse < inter` 越好）：

| Target | Split | fine_norm | coarse_norm | inter_norm | joint order prob |
|---|---|---:|---:|---:|---:|
| Control | train | 0.9108 | 0.9520 | 1.0109 | 0.2987 |
| Control | valid | 0.9073 | 0.9512 | 1.0103 | 0.3070 |
| Control | test | 0.9033 | 0.9461 | 1.0097 | 0.3046 |
| E | train | 0.3898 | 0.5652 | 1.1517 | 0.4910 |
| E | valid | 0.4312 | 0.6079 | 1.1305 | 0.4530 |
| E | test | 0.4565 | 0.6262 | 1.1159 | 0.4446 |
| F | train | 0.4438 | 0.5836 | 1.1629 | 0.4492 |
| F | valid | 0.4604 | 0.6134 | 1.1367 | 0.4288 |
| F | test | 0.4857 | 0.6340 | 1.1172 | 0.4211 |

- E/F 的目标几何在 held-out 层级参照上显著强于 Control（joint order：E test 0.4446、F test 0.4211 vs Control 0.3046），说明关系监督并非只拟合训练关系池。
- 但 E/F 从 train 到 test 有明显衰减（E 0.4910→0.4446，F 0.4492→0.4211），Control 基本稳定（0.2987→0.3046），提示关系监督存在对训练层级的部分过拟合。
- 独立 held-out **same-anchor triplet** 评估：F 的 joint order（valid 0.3680，test 0.3473）略高于 E（0.3652，0.3340），也高于 Control（0.3270，0.3262）；同锚点实现确实学习了锚点中心的三元组顺序，但提升幅度有限。

## 5. 连续相似度诊断（实验三的只读前置分析）

在 valid 层级商品上直接比较目标坐标距离与连续 JSD 距离（200k sampled pairs + 全量 top-10 邻居）：

| Target | Pearson | Spearman | top-10 neighbor overlap vs JSD |
|---|---:|---:|---:|
| Control | 0.2654 | 0.1829 | 0.04744 |
| E | 0.2615 | 0.2065 | 0.03032 |
| F | 0.2678 | 0.2201 | 0.02788 |

E/F 的 Spearman 全局排序相关略高于 Control，但 top-10 局部连续邻居保持更差（0.030/0.028 vs 0.047）。这说明当前离散群组关系损失保留了一部分全局连续信息，却未改善局部连续结构的保留；是否改用连续相似度目标需通过新的训练实验（尚未训练）。

## 6. Stage5 诊断（E/F vs 确定性 v3 Control）

E vs Control（`mcp__stage5_collect`）：

- validation paired top1 `-0.7439pp`（p=1.59e-23，CI `[-0.8895,-0.6024]`）
- top5 `-1.6455pp`（p=1.07e-55，CI `[-1.8558,-1.4353]`）
- top10 `-2.0296pp`（p=8.75e-65，CI `[-2.2561,-1.7829]`）
- SID layer collision：L1 distinct 150 / collision 0.98488 / max bucket 499；L2 5681 / 0.42743 / 37；L3 9580 / 0.03447 / 6
- bucket migration：L1 same 0.00837，changed 9839；L2/L3 changed 9922
- target geometry：effective rank 3.0254，mean pairwise cos 0.14759，neighbor overlap@10 vs baseline 0.09813

F vs Control：

- validation paired top1 `-0.9905pp`（p=1.35e-53，CI `[-1.1240,-0.8571]`）
- top5 `-2.0498pp`（p=5.54e-92，CI `[-2.2723,-1.8436]`）
- top10 `-2.2358pp`（p=3.94e-73，CI `[-2.4743,-1.9851]`）
- SID layer collision：L1 distinct 141 / collision 0.98579 / max bucket 314；L2 6203 / 0.37482 / 27；L3 9717 / 0.02066 / 7
- bucket migration：L1 same 0.01401，changed 9783；L2/L3 changed 9922
- target geometry：effective rank 3.3073，mean pairwise cos 0.17855，neighbor overlap@10 vs baseline 0.07818

## 7. 结论与未完成项

1. **覆盖率不是主因**：E 的回退集中在 covered targets，uncovered 组两种关系监督都几乎零命中。
2. **同锚点是部分原因**：F 修复同锚点采样后 R@10 相对 E +0.3149pp、full hits +78，held-out same-anchor order 也略优于 E；这支持“独立对采样弱化了逐商品关系组织”，但只解释约 40% 的总差距。
3. **纯关系监督仍不足**：即使增强关系几何，E/F 的 recommendation 仍落后 Control；Control 保留的 next-item ranking supervision 对 SID 下游预测更重要。
4. **离散关系损失现象仍在**：E/F 全局 Spearman 略高但局部连续 top-10 overlap 更差；需要单独训练连续相似度目标实验（实验三）验证。
5. **T5 词表差异未对齐**：Control 789/788、E 777/776、F 778/777；严格排除该混杂因素需对 Control 与 E/F 同时采用同一固定 vocab/eos 配置重训 Stage4（实验四，未执行）。
6. **建议下一步**：保持纯欧氏+关系监督，优先比较连续 JSD 监督目标与同锚点/独立对目标；若要严格归因，再固定统一 T5 vocab/eos 重训控制与候选。

## 8. 证据文件

- Coverage: `results/research/motifgraphsid/coverage_analysis/coverage_stratified_results_control_E_F.json`
- Held-out relation: `results/research/motifgraphsid/same_anchor_diagnostics/heldout_relation_fidelity.json`
- Held-out same-anchor triplets: `results/research/motifgraphsid/same_anchor_diagnostics/heldout_same_anchor_triplets.json`
- Continuous JSD: `results/research/motifgraphsid/same_anchor_diagnostics/continuous_fidelity.json`
- E Stage2 metrics: `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_E_relation_rq/stage2_metrics/5d32adf46d883af1c9c2b98fefe2813ddd74e3a840ef754639e81634b84066e7.json`
- F Stage2 metrics: `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_F_anchor_rq/stage2_metrics/ab3eaebcff1df599d1bab113816b99bc1b3251282aa7295f31c94034889639bf.json`
- Stage5 collects:
  - `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_E_relation_rq/TIGER_2018_motifgraphsid_v3_det_rq/030f17a13250_7300088a4971/collect.json`
  - `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_F_anchor_rq/TIGER_2018_motifgraphsid_v3_det_rq/0c94a383a4a2_7300088a4971/collect.json`
