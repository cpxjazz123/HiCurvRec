## #767 — v8 signed-curvature implementation complete, no training

Diagnosis: v7's `|c_k|` weights were anti-correlated with #729 on 7,156 recip edges — Pearson **−0.603**, sign agreement **29.6%**. Negative blocks have median scales 3.177/1.736 vs positive 0.429/0.494.

v8 uses signed curvature weights: `z=Σ(c_k/Σ|c|)(1−r_k²)+0.5(1−mean r²)`, `f=z/(1+|z|)`, `K=exp(g f)`. Against #729: Pearson **0.9489**, sign agreement **89.35%**. For all-positive motifs the same formula keeps near enhancement/far decay; no branch.

- `model/*.py` zero diff; stable SVD retained; issue729 calibration unchanged.
- Target `6ab2305a…`; 2,052 valid; kernel `0.658724–1.453885`, mean `1.040317`, enhanced `47.7921%` / damped `52.2079%`.
- 43 tests passed; 4-rank DDP smoke `DDP_OK world=4 loss=1.63234293 coord=0.00986497`.
- Zero curvature bit-identical to `graphrecip.build_arrays`; crossing-zero continuity `<1e-5`.

No Stage2/SID/Stage3/Stage4 was run. Ready for re-audit.
