# Issue #873 REPORT — four paper figures (no training)

## 1. Method

`build_figures.py` reads `issue872/PLOT_DATA_V23.json` (SHA-256 frozen in `FIGURE_DATA.json`) and
renders four matplotlib Agg figures, each as a vector `.pdf` and a 300-dpi `.png`:

- **fig1** (Series A): grouped hits@10 per motif for K_geo v23, the frozen Euclidean baseline,
  Stage-1 and base_rq, with the net gain `+Δhits` annotated over the v23 bars (Series C deltas);
- **fig2** (Series B): (a) L2|L1 vs L3|L2 conditional rates, (b) stacked first-loss rows
  (L1/L2/L3/full) plus the hit@10 rows; the stack sums to the same test population per motif;
- **fig3** (Series C): total offline construction seconds vs hits@10 gain, with kernel/SVD splits
  annotated and the "0 extra parameters at inference" note;
- **fig4** (Series D): the 21 external arms ranked, with base_rq 2,093 and the v23 mean 2,372.80 /
  best 2,497 reference lines.

`FIGURE_DATA.json` records every plotted value and the source hash; `FIGURES_CAPTIONS.tex` provides
four `figure*` environments whose captions cite the plotted values.

## 2. Result

8 non-empty files: PDF 13.7-17.8 KB, PNG 58-152 KB (widths 1,380-2,110 px at 300 dpi). Figure
layouts were visually inspected after rendering; the fig2 legend, fig3 annotation and fig4 value
labels/legend were re-placed to remove overlaps.

## 3. Verification

`test_figures.py` (system python3 + matplotlib): **3 passed** — 8 files with `%PDF-`/PNG magic and
minimum dimensions; `FIGURE_DATA` equals the Series A-D values (including the external mean and the
complete per-motif stacks); every numeric token in the four captions is the plotted value at the
printed precision.
