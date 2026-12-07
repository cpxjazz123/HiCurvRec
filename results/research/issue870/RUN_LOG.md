# Issue #870 RUN_LOG — complete paper experiments + appendix bundle (no training)

- issue: #870 【图结构监督迭代】论文全量实验与附录终版汇编(禁训):并入外部方法横向对比表生成
  PAPER_EXPERIMENTS_COMPLETE
- issue body sha256: `ce628f7e98750eedc6c6a7b69bd700378145adca090d9e390859e5cfca654c3c`
  (`issue_body.md`)
- locked repo SHA: `3d6d006a4f564a75167cf1723accb06445cc42fd`
- INFRA_MODE: **FROZEN** — 原句 "所有产出仅写入 `results/research/issue<编号>/`"、"严禁修改任何既有
  `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`" 与 "不修改任何既有代码树与
  `issue855..869` 文件"。本轮只新增 `results/research/issue870/`。
- training: **NONE** — 原句 "绝对禁训:严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练"。
- 修改范围: 仅文档汇编 (`PAPER_EXPERIMENTS_COMPLETE.tex`、`test_complete_paper.py`、证据文档)。
  不重跑任何计算证据;唯一执行的检查是 `pdflatex` 两遍编译与 pytest。

## Inputs (read-only, by hash)

| input | sha256 |
|---|---|
| `results/research/issue867/APPENDIX_BUNDLE_V23_FINAL.tex` | recorded in BUILD.log at build time |
| `results/research/issue858/LATEX_FORMULA_BLOCK.tex` | recorded in BUILD.log |
| `results/research/issue858/LATEX_MAIN_TABLE.tex` | recorded in BUILD.log |
| `results/research/issue858/LATEX_STAGE2_DIAGNOSTICS.tex` | recorded in BUILD.log |
| `results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex` | recorded in BUILD.log |
| `results/research/issue865/LATEX_OVERHEAD_TABLE.tex` | recorded in BUILD.log |
| `results/research/issue869/LATEX_BASELINE_COMPARISON_TABLE.tex` | recorded in BUILD.log |

## Results

- BUILD.log: six sources SHA-256 recorded; `PAPER_EXPERIMENTS_COMPLETE.tex` 21,053 bytes,
  sha256 `2ebb80bb…`.
- COMPILE.log: two passes exit 0; 5 pages, 342,955 bytes; 0 undefined references.
- PYTEST.log: 4 passed (six-source verbatim containment, label/ref, balance, two-pass compile).
