# RQ2 完整训练链路实验：不同局部连接模式的结构监督价值与互补性

## 1. 实验设置

- 数据集：Amazon-2018 Instruments；seed=42。
- 七组实验均使用相同的 Stage2 RQ-VAE / Stage3 T5 配置；结构监督目标不同，除 TIGER 无结构监督外，其余组仅替换结构监督坐标目标。
- 结构表示学习阶段统一使用欧氏 full-catalog next-item ranking 监督，不使用双曲机制。
- 结构监督目标：完整共购图、四节点链 P4、三叶星形 K1,3、无弦四环 C4、多模体均匀融合（固定等权注意力）、多模体任务导向融合（学习注意力；复用既有 v3 目标）。TIGER 为无结构监督基线。
- 评测：统一在 24,772 个 test 事件上比较 Stage3 生成式推荐 Recall@5/10 与 NDCG@5/10；核心指标为 test R@10。

## 2. 表 3：不同局部结构监督方式的生成式推荐性能

| 结构监督方式 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| TIGER | 0.076498 | 0.094663 | 0.064607 | 0.070484 |
| 完整共购图 | 0.079485 | 0.099669 | 0.066734 | 0.073206 |
| 四节点链 | 0.083481 | 0.103262 | 0.070152 | 0.076488 |
| 三叶星形 | 0.071653 | 0.089012 | 0.060951 | 0.066543 |
| 无弦四环 | 0.079081 | 0.098902 | 0.067766 | 0.074142 |
| 多模体均匀融合 | 0.079243 | 0.099265 | 0.066594 | 0.073039 |
| 多模体任务导向融合 | 0.083643 | 0.104109 | 0.069381 | 0.075952 |

## 3. 逐样本 Top-10 命中与互补性分析

- 七个实验组落在完全相同的 24772 个 test 事件上，target 事件序列 SHA-256：`ce9c59b0424995e59bf7ab93d4ae074fc4fb91b8e624c7a312116c6a66422d42`。
- 每个实验组的逐样本 Top-10 命中结果与预测 JSONL 已保存于 `results/research/rq2_full_pipeline/stage3_predictions/` 和 `per_sample/`。

### 3.1 不同单模体的推荐性能与独有命中

| 单模体 | R@10 | 命中的 test 数 | 独有命中数 |
|---|---:|---:|---:|
| 四节点链 | 0.103262 | 2558 | 418 |
| 三叶星形 | 0.089012 | 2205 | 224 |
| 无弦四环 | 0.098902 | 2450 | 288 |

- 三单模体并集命中 3227（R@10=0.130268），三者交集 1689；P4/K1,3/C4 的成功样本存在明显差异。
- 配对比较：
  - p4_vs_k13: ΔR@10=+1.425pp, Jaccard=0.6206, McNemar exact p=2.124e-26
  - p4_vs_c4: ΔR@10=+0.436pp, Jaccard=0.6677, McNemar exact p=0.0006989
  - k13_vs_c4: ΔR@10=-0.989pp, Jaccard=0.6572, McNemar exact p=2.676e-15

### 3.2 多模体融合与完整共购图/最佳单模体/均匀融合的比较

- full_graph_vs_tiger: a_hits=2469, b_hits=2345, ΔR@10=+0.501pp, McNemar exact p=0.0001364, a_only=583, b_only=459
- p4_vs_full_graph: a_hits=2558, b_hits=2469, ΔR@10=+0.359pp, McNemar exact p=0.004935, a_only=535, b_only=446
- k13_vs_full_graph: a_hits=2205, b_hits=2469, ΔR@10=-1.066pp, McNemar exact p=2.857e-17, a_only=358, b_only=622
- c4_vs_full_graph: a_hits=2450, b_hits=2469, ΔR@10=-0.077pp, McNemar exact p=0.5514, a_only=447, b_only=466
- uniform_fusion_vs_full_graph: a_hits=2459, b_hits=2469, ΔR@10=-0.040pp, McNemar exact p=0.7576, a_only=420, b_only=430
- task_fusion_vs_full_graph: a_hits=2579, b_hits=2469, ΔR@10=+0.444pp, McNemar exact p=0.0004352, a_only=536, b_only=426
- uniform_fusion_vs_tiger: a_hits=2459, b_hits=2345, ΔR@10=+0.460pp, McNemar exact p=0.0003429, a_only=556, b_only=442
- task_fusion_vs_tiger: a_hits=2579, b_hits=2345, ΔR@10=+0.945pp, McNemar exact p=1.212e-12, a_only=659, b_only=425
- uniform_fusion_vs_p4: a_hits=2459, b_hits=2558, ΔR@10=-0.400pp, McNemar exact p=0.00176, a_only=442, b_only=541
- uniform_fusion_vs_k13: a_hits=2459, b_hits=2205, ΔR@10=+1.025pp, McNemar exact p=1.488e-16, a_only=602, b_only=348
- uniform_fusion_vs_c4: a_hits=2459, b_hits=2450, ΔR@10=+0.036pp, McNemar exact p=0.7934, a_only=471, b_only=462
- task_fusion_vs_p4: a_hits=2579, b_hits=2558, ΔR@10=+0.085pp, McNemar exact p=0.5396, a_only=542, b_only=521
- task_fusion_vs_k13: a_hits=2579, b_hits=2205, ΔR@10=+1.510pp, McNemar exact p=5.797e-32, a_only=701, b_only=327
- task_fusion_vs_c4: a_hits=2579, b_hits=2450, ΔR@10=+0.521pp, McNemar exact p=2.874e-05, a_only=534, b_only=405
- task_fusion_vs_uniform_fusion: a_hits=2579, b_hits=2459, ΔR@10=+0.484pp, McNemar exact p=6.734e-05, a_only=507, b_only=387

## 4. 忠实记录与限制

- 所有数值来自正式 Stage3 test_final；逐样本命中来自同一 checkpoint 的 test-only 诊断评估，并与正式指标核对。
- 单次 seed=42 结果保留所有负向或不显著结果，不据此单独宣称融合有效性。
- 当前仓库只含 Amazon-2018 Instruments 数据资产；Beauty、Sports and Outdoors 数据资产未在本仓库中，需先提供对应 Stage0/Stage1 数据后再扩展；多个随机种子稳定性评价尚未完成。

## 5. 产物路径

- 汇总 JSON：`results/research/rq2_full_pipeline/rq2_full_results.json`
- 逐样本 Top-10 命中 NPZ：`results/research/rq2_full_pipeline/per_sample/`
- 诊断预测目录：`results/research/rq2_full_pipeline/stage3_predictions/`
- Stage2 SID 源文件路径与 SHA-256 已写入汇总 JSON。

## 七组统一独有命中数（每模型命中且其余模型均未命中）

| 模型 | Top-10 总命中 | 五组统一独有命中 | 七组统一独有命中 |
|---|---:|---:|---:|
| TIGER | 2345 | — | 113 |
| 完整共购图 | 2469 | — | 86 |
| 四节点链 P4 | 2558 | 236 | 171 |
| 三叶星形 K1,3 | 2205 | 117 | 77 |
| 无弦四环 C4 | 2450 | 148 | 95 |
| 多模体均匀融合 | 2459 | 127 | 82 |
| 多模体任务导向融合 | 2579 | 186 | 126 |

- 五组定义：在 `{p4, k13, c4, uniform_fusion, task_fusion}` 中仅本模型命中；TIGER/完整共购图不属于该五组，故不填。
- 七组定义：在 `{tiger, full_graph, p4, k13, c4, uniform_fusion, task_fusion}` 七组中仅本模型命中。
- 逐样本 NPZ：`results/research/rq2_full_pipeline/per_sample/<group>_top10_hits.npz`（7 个文件已入库）。
- 结构化重算 JSON：`results/research/rq2_full_pipeline/unified_unique_hits.json`；脚本 `tools/research/rq2_unified_unique_hits.py`。

## 表 3：不同结构监督方式之间的 Top-10 命中补偿

单元格 `(row, column) = |H_column \ H_row|`：对照方式命中、原监督方式未命中的样本数；对角线为 —。

| 原监督方式 \ 对照方式 | Full Graph | P4 | K1,3 | C4 | Uniform | Task-guided |
|---|---:|---:|---:|---:|---:|---:|
| Full Graph | — | 535 | 358 | 447 | 420 | 536 |
| P4 | 446 | — | 381 | 445 | 442 | 542 |
| K1,3 | 622 | 734 | — | 604 | 602 | 701 |
| C4 | 466 | 553 | 359 | — | 471 | 534 |
| Uniform | 430 | 541 | 348 | 462 | — | 507 |
| Task-guided | 426 | 521 | 327 | 405 | 387 | — |

- 逐样本输入：`results/research/rq2_full_pipeline/per_sample/<group>_top10_hits.npz`。
- 结构化输出：`results/research/rq2_full_pipeline/hit_compensation.json`；脚本 `tools/research/rq2_hit_compensation.py`。
