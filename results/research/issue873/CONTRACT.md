# Issue #873 CONTRACT — paper figure rendering (no training)

- issue: #873 (【图结构监督迭代】论文插图渲染归档, 禁训)
- body sha256: 6724dee8afcddd7587750fbabba7a316ee8728488644744dd0f26057edcb6dd9
- locked repo SHA: 7b5ccbd56595588364d68eeefdd919b60874fdc9
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue873/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/`, or `issue855..872`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | four figures, each `.pdf` + `.png` | 8 files, non-empty | issue872 PLOT_DATA_V23.json Series A-D | matplotlib Agg, PNG dpi=300 |
| C1a | fig1 Series A grouped hits@10 + net gain vs baseline | five motifs, four groups | Series A + Series C delta | bar chart |
| C1b | fig2 Series B conditional rates + first-loss breakdown | five motifs | Series B + Series A hits | two-panel chart |
| C1c | fig3 total offline time vs hits gain | five points, "0 extra params" | Series C | scatter |
| C1d | fig4 v23 mean/best vs base_rq vs 21 external arms | 21 external + 3 reference lines | Series D | horizontal ranking |
| C2 | `FIGURES_CAPTIONS.tex` | four figure envs, unique labels, core numbers match PLOT_DATA | FIGURE_DATA.json | LaTeX template |
| C2b | `test_figures.py` | 8 files magic/size, FIGURE_DATA == PLOT_DATA, caption numbers ⊆ plotted values | the figures + JSON | pytest (system python3, matplotlib) |

## Scope of changes

Only `results/research/issue873/**`.
