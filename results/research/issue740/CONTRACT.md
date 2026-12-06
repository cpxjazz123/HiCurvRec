# Issue #740 contract — graphm4 unified kernel validation

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`; candidate `TIGER_2018_graphm4_unified_rq`; `model/*.py` byte-identical.
- Calibration: `results/research/issue553/motif_m4_curvdiff_coords.npz`; all-positive `c=[0.060445,0.308802,0.069431,0.515110]`; zero-curvature gain `g=0.116375`.
- Frozen #738 template: `K=exp(g·1.0·tanh(Σ c_k(1−r_k²)))`, `r_k=d_k/Q50(d_k)`; no motif branch, no Jaccard damping, no double-kernel product.
- Target: `results/research/issue740/graphm4_unified_coords.npz`; valid 9,754; kernel `0.890499–1.089961`, mean `0.997060`, enhanced 46.134% / damped 53.866%.
- Stage2: four ranks, 1024/rank, global 4096, 1000 epochs, seed 42. Stage3 150/beam 20; first threshold `>2,306`.
