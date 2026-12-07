# Issue #870 CONTRACT — complete paper experiments + appendix bundle (no training)

- issue: #870 (【图结构监督迭代】论文全量实验与附录终版汇编, 禁训)
- body sha256: ce628f7e98750eedc6c6a7b69bd700378145adca090d9e390859e5cfca654c3c
- locked repo SHA: 3d6d006a4f564a75167cf1723accb06445cc42fd
- INFRA_MODE: **FROZEN** — the issue permits outputs only under `results/research/issue<编号>/`
  and forbids edits to `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/`
  and to the `issue855..869` files.
- training: **NONE** (绝对禁训).

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1a | `PAPER_EXPERIMENTS_COMPLETE.tex` exists and is based on `issue867/APPENDIX_BUNDLE_V23_FINAL.tex` | `\section{External tokenizer baselines}` present | issue867 bundle + issue869 table | builder writes the file into `results/research/issue870/` |
| C1b | issue869 `LATEX_BASELINE_COMPARISON_TABLE.tex` embedded verbatim | source text is a contiguous substring of the output | issue869 `.tex` (sha256 recorded in RUN_LOG) | exact string containment |
| C1c | cross-reference pair for the external table | `\label{tab:external-baselines}` and `\ref{tab:external-baselines}` both present and the ref resolves | compiled aux | two-pass `pdflatex`, no `undefined` in log |
| C1d | six source `.tex` blocks embedded verbatim | all 6 contiguous substrings present | issue858 formula/main/stage2, issue863 refutations, issue865 overhead, issue869 baselines | exact string containment |
| C1e | two-pass compile | exit 0 both passes; PDF > 10 KB; no undefined reference | the output `.tex` | `pdflatex -interaction=nonstopmode -halt-on-error` |
| C2 | `test_complete_paper.py` enforces C1b-C1e | `pytest` all pass | the output `.tex` + six sources | `genrec_env_v2` python3.9 |

## Scope of changes

Only `results/research/issue870/**`. No computed evidence is regenerated; the only executable check
is `pdflatex`. Historical issue855..869 artifacts are read-only inputs.
