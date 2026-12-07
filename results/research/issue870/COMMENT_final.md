## #870 完成（论文全量实验与附录汇编，禁训）：`PAPER_EXPERIMENTS_COMPLETE.tex` 交付，4 passed

**未启动任何训练、未改动任何代码树或 `issue855..869` 文件。** 以 `issue867 APPENDIX_BUNDLE_V23_FINAL.tex`
为基底，在 `\appendix` 前并入 **External tokenizer baselines** 小节：

- 逐字内嵌 `issue869 LATEX_BASELINE_COMPARISON_TABLE.tex`（SHA-256 `100031fd…`），27 行
  `base_rq` + 21 个外部复现臂 + `K_geo v23` 五模体；
- 新增 `\label{tab:external-baselines}` / `\ref{tab:external-baselines}` 交叉引用，与内嵌表自带的
  `\label{tab:baseline-comparison}` 指向同一张表（编译后 aux 均为 Table 7）；
- 因 issue869 表中 `base_rq` 的裸下划线在文本模式会触发 LaTeX 下标错误，内嵌块用局部
  `\begingroup\catcode`\_=12\relax … \endgroup` 包裹——**源字节保持逐字不变**，仅编译语义局部调整；
- 全文共 6 份源表逐字包含（issue858 公式/主表/Stage2、issue863 29 条反证、issue865 开销、issue869 外部对比）；
- 两遍 `pdflatex` 均 exit 0：5 页 PDF（342,955 bytes），**0 undefined reference**；
- `test_complete_paper.py` 校验 6 源逐字包含、label/ref 配对（含 aux 解析）、花括号/环境平衡与两遍编译——
  **4 passed**。

证据位于 `results/research/issue870/`（`PAPER_EXPERIMENTS_COMPLETE.tex`、`BUILD.log`、`COMPILE.log`、
`PYTEST.log`）。
