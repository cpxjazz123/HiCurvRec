# Issue #730 contract — UnifiedCurvKernelRecipRQ v2

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (tree `HEAD:a351a565…`); candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_v2_rq`; `model/*.py` byte-identical.
- Input: forward graph SHA-256 `775f99b7…`; item ids `d425d664…`; frozen train parquet.
- Mixed calibration reused from #729: `results/research/issue729/motif_recip_mixed_coords.npz` (2 hyperbolic + 2 spherical blocks, seed 42, curvdiff 3000 steps); `c=[-0.994333,-0.994150,+0.497443,+0.185471]`, block scales `[0.840536,0.687083,0.993526,0.991718]`.
- Gain `g=0.987817` (SVD32-relative held-out audit).
- `σ_-=3.86511`, `σ_+=0.703633`.
- Kernel: `K=exp(g·0.5·tanh((D̃_-²−D̃_+²) − 0.25·(D̃_-²+D̃_+²−2)))`.
- Target: `results/research/issue730/recip_unifiedcurv_v2_coords.npz`, SHA-256 `15535808…`, digest `ae919855…`.
- Kernel range `0.610237…1.638362`, mean `1.066877`, enhanced 50.363% / damped 49.637%; median point `(1,1)` exactly 1.
- `g=0` or zero curvature restores `graphrecip.build_arrays` bit-for-bit.
- Frozen Stage2: four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans 42. Stage3: 150 epochs, beam 20, one run only.
