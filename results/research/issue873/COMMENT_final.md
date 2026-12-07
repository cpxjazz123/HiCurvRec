## #873 完成（论文插图渲染，禁训）：四组出版级图表 + LaTeX 图注，3 passed

**未启动任何训练、未改动任何既有代码树或 `issue855..872` 文件。** 基于 `issue872 PLOT_DATA_V23.json`
渲染四组图，每组同时输出矢量 `.pdf` 与 300-dpi `.png`：

| 图 | 内容 |
|---|---|
| `fig1_motif_gains` | Series A：五模体 v23 / 冻结欧氏基线 / Stage-1 / base_rq 的 hits@10 分组柱状图，v23 柱上标注 `+Δhits`（+46 / +66 / +112.67 / +54.67 / +13） |
| `fig2_level_breakdown` | Series B：`L2\|L1` vs `L3\|L2` 条件命中率 + 首失 L1/L2/L3/full 与 hit@10 的堆叠分布（每个模体堆叠总和相同） |
| `fig3_overhead_vs_gain` | Series C：离线总耗时 vs hits@10 增益散点，标注 kernel/SVD 用时与 “0 extra parameters at inference” |
| `fig4_external_ranking` | Series D：21 个外部复现臂横向排序，叠加 base_rq 2,093、v23 均值 2,372.80 / 最佳 2,497 参考线 |

- `FIGURE_DATA.json` 记录全部绘图数值与源 SHA-256；`FIGURES_CAPTIONS.tex` 提供四个 `figure*` 环境
  （唯一 label，图注数字与绘图值同源）；
- 渲染后逐张目视检查，修正了 fig2 图例遮挡、fig3 注记压零线、fig4 数值标签/图例与参考线碰撞；
- `test_figures.py`（system python3 + matplotlib）校验 8 文件存在/非空、`%PDF-` 与 PNG 魔数、
  PNG 像素尺寸、`FIGURE_DATA` 与 `PLOT_DATA_V23.json` 逐值一致（含外部臂均值与堆叠完整性）、图注数字
  与绘图值逐项一致——**3 passed**。

证据位于 `results/research/issue873/`。
