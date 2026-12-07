## #875 完成（论文图文终版汇编，禁训）：四张矢量插图并入正文，5 passed

**未启动任何训练、未改动任何既有代码树或 `issue855..873` 文件。** 基于 `issue870 PAPER_EXPERIMENTS_COMPLETE.tex`：

- 引入 `graphicx`，用 `\graphicspath{{../issue873/}{results/research/issue873/}}` 嵌入 `issue873` 的
  4 张矢量 `.pdf`（fig1 主结果、fig2 条件/首失、fig3 开销-增益、fig4 外部排序）；
- 四张图分别带 `\label{fig:motif-gains}`、`fig:level-breakdown`、`fig:overhead-gain`、
  `fig:external-ranking`，正文各有 `\ref`；图注沿用 `FIGURES_CAPTIONS.tex`；
- 6 份源表逐字包含与 issue869 表的局部 `\begingroup\catcode`\_=12\relax` 安全包裹保持不变；
- 两遍 `pdflatex`（cwd=issue875）均 exit 0：**6 页 PDF（399,909 bytes）**，**0 undefined reference**，
  无缺图；aux 解析四张图为 Figure 1–4；
- `test_paper_with_figures.py` 校验 6 源表逐字、4 图入文/存在、`fig:`/`tab:` label-ref 配对、
  括号/环境平衡与两遍编译——**5 passed**。

证据位于 `results/research/issue875/`。
