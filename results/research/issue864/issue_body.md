## 任务定位（两段式工作流 — 论文完整汇编定稿，严禁启动 Stage2/3 训练）

#863（论文全链反证附录更新，禁训）已完成并关闭（`4 passed`）：
- 已交付 `LATEX_COMPLETE_REFUTATIONS.tex`（上—中—下游三段式 29 条反证与 5 条标定表）与 `COMPLETE_AUDIT_SUMMARY.json`（`issue855/857/858/859/860/861` 全部 99 个交付物 SHA-256）。

本 Issue 为 **论文汇编定稿（禁训）**：在不修改任何既有候选树与 `issue855..863` 文件的前提下，于 `results/research/issue<编号>/` 生成可直接独立编译/嵌入论文的完整 `.tex` 汇编包 `APPENDIX_BUNDLE_V23.tex` 及其交叉引用/数值自检脚本。

---

## 1. 任务清单（只读生成，无训练、不改候选树）

1. **`APPENDIX_BUNDLE_V23.tex`**
   - 整合 `issue859 PAPER_SECTION_DRAFT.md`（学术正文）与 `issue858`（`LATEX_MAIN_TABLE.tex`、`LATEX_STAGE2_DIAGNOSTICS.tex`、`LATEX_FORMULA_BLOCK.tex`）及 `issue863`（`LATEX_COMPLETE_REFUTATIONS.tex`），组织为带完整 `\documentclass` 导言区（`amsmath,amssymb,booktabs`）、`\section`/`\label`/`\ref` 交叉引用的可独立渲染论文实验与附录汇编文件。
2. **只读自检测试（`test_appendix_bundle.py`）**
   - 校验全部 `\label{...}` 与 `\ref{...}` 配对完整、无悬空引用、花括号/环境/math mode 完全平衡、内嵌四张核心表格内容与源 `.tex` 逐行一致（如安装了 `pdflatex`/`latexmk` 可选执行只读编译检查；未安装则记录并仅做静态语法/结构校验）。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

