# Issue #729 contract — UnifiedCurvKernelRecipRQ

## Frozen start
- Source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565499802f039325ba9c2750a92b46a2fa0`).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_rq`; `model/*.py` byte-identical.
- Input: `assets/behavior_graph_2018/forward.npz` SHA-256 `775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc`; item ids `d425d664…`; train parquet frozen.
- Mixed calibration: `results/research/issue729/motif_recip_mixed_coords.npz` SHA-256 `901f4a83…`; stats `mixed_curvdiff_stats.json`.
- Mixed calibration fit: two hyperbolic blocks (c<0) + two spherical blocks (c>0), `c=±c_max·sigmoid(θ)`, `c_max=1.0`, `curvdiff` 3000 steps, seed 42, on `graphrecip`; no graph curvature.

## Mechanism
For each reciprocal edge:
- `D_-` = Euclidean norm of the two 8-d hyperbolic block geodesic distances;
- `D_+` = norm of the two spherical block geodesic distances;
- `σ_-=median(D_-)`, `σ_+=median(D_+)`;
- `K = exp(g·0.5·tanh((D_-/σ_-)^2 − (D_+/σ_+)^2))`;
- `A' = A ⊙ K`; explicit zero-diagonal diffusion and rank-32 SVD.
- `g=(D_svd32−D_adaptive)/D_svd32=0.987817` from the held-out audit.
- Fitted `c=[-0.994333,-0.994150,+0.497443,+0.185471]`, `σ_-=3.86511`, `σ_+=0.703633`.
- `K` range `0.610237…1.638633`, mean `1.064012`; enhanced 48.714%, damped 51.286%.
- `g=0` or all zero curvature ⇒ K≡1 and target equals `graphrecip.build_arrays`.

## Frozen training
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42; Stage3 150 epochs, beam 20; one formal run; no tuning/ablation/seed sweep.
