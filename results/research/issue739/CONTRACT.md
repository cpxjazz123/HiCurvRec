# Issue #739 contract — graphwedge unified kernel validation

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; candidate `stage2_RQ-VAE/TIGER_2018_graphwedge_unified_rq`; `model/*.py` byte-identical.
- Calibration: `results/research/issue572/motif_wedge_curvdiff_coords.npz`; `c=[-0.318715,+0.622218,+0.660948,+0.645086]`; zero-curvature gain `g=0.405094`.
- Frozen template from #738: `K=exp(g·1.0·tanh(Σ c_k(1−(d_k/σ_k)²)))`, `σ_k=Q0.50(d_k)`; no motif branch, no double-kernel product, no orth head.
- Target: `results/research/issue739/graphwedge_unified_coords.npz`; valid 9,913; kernel range `0.666925…1.496852`, mean `1.028691`, enhanced 48.619% / damped 51.381%.
- Stage2: four ranks, 1024/rank, global 4096, 1000 epochs, seed 42. Stage3: 150 epochs, beam 20, one run. First threshold: `>2,451`.
