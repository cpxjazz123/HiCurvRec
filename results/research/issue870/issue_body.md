## 任务定位（两段式工作流 — 论文全量实验与附录终版汇编，严禁启动 Stage2/3 训练）

#869（`BASELINE_COMPARISON_V23`，禁训）已完成并关闭（`4 passed`）：
- 覆盖 `base_rq`（`2,093`）+ 全部 **21 个已完结外部方法复现臂**（`1,286–2,422`，均值 `1,940.24`）+ `K_geo v23` 五模体（`2,497 / 2,372 / 2,414 / 2,289 / 2,292`，均值 `2,372.80`、最佳 `2,497`），共 27 行；
- `test_baseline_comparison.py` 逐条重开 `test_final.json` 校验表格每一格与归档代际一致（`4 passed`）。

本 Issue 为 **论文全量实验与附录终版汇编（禁训）**：在不修改任何既有代码树与 `issue855..869` 文件的前提下，于 `results/research/issue<编号>/` 生成并入 `#869 LATEX_BASELINE_COMPARISON_TABLE.tex` 后的全量可编译论文文档 `PAPER_EXPERIMENTS_COMPLETE.tex`，并完成 `pdflatex` 编译与交叉引用校验。

---

## 1. 任务清单（只读生成，无训练、不改既有树）

1. **`PAPER_EXPERIMENTS_COMPLETE.tex`**
   - 基于 `issue867 APPENDIX_BUNDLE_V23_FINAL.tex` 增补 External Tokenizer Baselines Comparison 小节，逐字内嵌 `issue869 LATEX_BASELINE_COMPARISON_TABLE.tex`（`\label{tab:external-baselines}` / `\ref{tab:external-baselines}` 交叉引用），与主表、Stage2 诊断表、公式与共享核验表、三段式 29 条反证表及复杂度/零推理开销表共同构成全量 6 表汇编文档；
   - 执行两遍 `pdflatex` 编译 exit 0 且无 undefined reference。
2. **`test_complete_paper.py`**
   - 校验全部 6 份源 `.tex` 表格逐字包含、`\label`/`\ref` 配对完整、花括号/环境平衡及两遍 `pdflatex` 编译通过。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

