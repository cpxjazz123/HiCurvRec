## #872 完成（绘图数据与执行摘要，禁训）：`PLOT_DATA_V23.json` + `EXECUTIVE_SUMMARY_V23.md`，6 passed

**未启动任何训练、未改动任何既有代码树或 `issue855..870` 文件。** 从四个冻结 JSON 只读抽取四组数据系列：

- **Series A**：五模体 `K_geo v23` vs 冻结欧氏基线 vs Stage-1 vs `base_rq` 的 hits@10（v23 另含
  R@10/NDCG@10；`base_rq` R@10 取自 `issue868`；基线/Stage-1 在命名源中只记录 hits，缺失指标显式记 null
  并注明原因，不虚构）；
- **Series B**：五模体 `L2|L1`、`L3|L2` 条件命中与首失分布 L1/L2/L3/full；
- **Series C**：离线构建 kernel/SVD/total/零曲率耗时 vs 相对冻结欧氏基线的 hits@10 增益；
- **Series D**：`base_rq` 2,093、v23 均值 **2,372.80** / 最佳 **2,497**、五个 v23 臂与 21 个外部臂按
  hits 降序（1,286 GHRQ-VAE – 2,422 ReSID，均值 1,940.24）。

`EXECUTIVE_SUMMARY_V23.md` 为中英一页式摘要（头部数字 + Series A-C 表 + 完整外部臂排序）。
`test_plot_data.py` 重开 `issue857/865/868/869` 并逐值重算 Series A-D、源 SHA-256 与摘要头部数字——
**6 passed**。证据位于 `results/research/issue872/`。
