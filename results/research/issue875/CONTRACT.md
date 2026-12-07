# Issue #875 CONTRACT — paper with figures (no training)

- issue: #875 (【图结构监督迭代】论文图文终版汇编, 禁训)
- body sha256: ed4b0d7c99d0c759af7cec5642a2ab155c797b3e289d0abf06c87159862b660f
- locked repo SHA: 5d67e95cdefb51c67397e21e74c4af80a1028d37
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue875/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..873`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | `PAPER_EXPERIMENTS_WITH_FIGURES.tex` embeds the four issue873 vector PDFs | 4 `\includegraphics`, files exist | issue870 doc + issue873 figures | builder writes only issue875 |
| C1a | `graphicx` + `\graphicspath` added | preamble only | — | LaTeX source |
| C1b | `fig:` labels and body `\ref` pairs | 4 labels, 4 refs, all resolved | compiled aux | two-pass pdflatex |
| C1c | six source table blocks remain verbatim; underscore catcode guard unchanged | all 6 substrings + one guard | issue858/863/865/869 | exact containment |
| C2 | two-pass compile, 0 undefined references | exit 0 both passes | the output document | pdflatex, cwd=issue875 |
| C2b | `test_paper_with_figures.py` | all checks pass | the document + figures | pytest (system python3) |

## Scope of changes

Only `results/research/issue875/**`.
