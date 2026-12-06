# Issue #732 contract — two-scale unified curvature kernel v3

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565…`); candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_v3_rq`; `model/*.py` byte-identical.
- Mixed calibration reused from #729: 2 hyperbolic + 2 spherical blocks, `c=[-0.994333,-0.994150,+0.497443,+0.185471]`, `g=0.987817`.
- Quantile bandwidths on the reciprocal edges: `σ_-f=3.284268`, `σ_-c=3.865111`, `σ_+f=0.530257`, `σ_+c=0.703633`.
- `K=exp(g·0.5·0.5[tanh(D_-²/σ_-f² − D_+²/σ_+f²)+tanh(D_-²/σ_-c² − D_+²/σ_+c²)])`.
- Target SHA-256 `b0ad1149…`, digest `0b155775…`; kernel range `0.610237…1.638670`, mean `1.035884`, enhanced 44.075% / damped 55.925%.
- Fine=coarse reduces to #729 v1 exactly; `g=0`/zero curvature restores `graphrecip.build_arrays`.
- Frozen Stage2: four ranks, 1024/rank, global 4096, 1000 epochs, seed 42; Stage3 150/beam 20; one run.
