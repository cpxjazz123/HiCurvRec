# Issue #734 contract — per-block signed curvature weighted kernel v4

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565…`); candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_v4_rq`; `model/*.py` byte-identical.
- Free-sign 4-block calibration from issue #600: `results/research/issue600/motif_recip_curvdiff_coords.npz`, `curvatures=[0.578157,0.423478,0.673045,0.504241]`, `block_scales` from file; `g=0.974400` (SVD32-relative held-out gain).
- Per-block median bandwidths on reciprocal edges: `sigmas=[0.443335,0.572467,0.518627,0.558200]`.
- `E=Σ_k (−c_k)(d_k²/σ_k² − 1)`, `K=exp(g·tanh(E))`, `A'=A⊙K`.
- Target SHA-256 `1e97977f…`, digest `6701aab4…`; `K∈[0.377419,2.579986]`, mean `1.049483`, enhanced 45.472% / damped 54.528%.
- `g=0`/zero curvature restores `graphrecip.build_arrays`; active target uses deterministic PROPACK SVD because ARPACK did not converge on the free-sign diffusion matrix (c=0 path keeps the frozen SVD).
- Frozen Stage2: four ranks, 1024/rank, global 4096, 1000 epochs, seed 42; Stage3 150/beam 20; one run.
