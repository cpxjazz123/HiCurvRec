## 任务定位（两段式工作流 — 论文图文并茂终版汇编与编译验证，严禁启动 Stage2/3 训练）

#873（`FIGURES_V23`，禁训）已完成并关闭（`3 passed`）：
- 基于 `issue872 PLOT_DATA_V23.json` 渲染了四组矢量 `.pdf` 与 300-dpi `.png` 插图（`fig1_motif_gains`、`fig2_level_breakdown`、`fig3_overhead_vs_gain`、`fig4_external_ranking`），交付 `FIGURES_CAPTIONS.tex` 与 `FIGURE_DATA.json` 并通过逐张目视检查与数值校验。

本 Issue 为 **论文图文终版汇编（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..873` 文件的前提下，于 `results/research/issue<编号>/` 生成并入上述 4 张矢量 `.pdf` 插图后的图文全集 `.tex` 文档 `PAPER_EXPERIMENTS_WITH_FIGURES.tex`，并执行两遍 `pdflatex` 编译验证与交叉引用检查。

---

## 1. 任务清单（只读汇编，无训练、不改既有树）

1. **`PAPER_EXPERIMENTS_WITH_FIGURES.tex`**
   - 基于 `issue870 PAPER_EXPERIMENTS_COMPLETE.tex`，引入 `graphicx` 宏包并在对应正文章节嵌入 `issue873` 的 4 张 `.pdf` 矢量插图（使用仓库相对路径或 `graphicspath` 指向 `../issue873/`），添加 `\label{fig:...}` 与正文 `\ref{fig:...}` 交叉引用；
   - 保持 6 份源表逐字包含与局部下划线安全包裹不变。
2. **两遍 `pdflatex` 编译与只读自检（`test_paper_with_figures.py`）**
   - 执行两遍 `pdflatex` 编译 exit 0，确认 4 张图全部嵌入、**0** 个 undefined reference；
   - `test_paper_with_figures.py` 校验 6 源表逐字包含、4 张图路径存在、`fig:` 与 `tab:` label/ref 完整配对及编译通过。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

