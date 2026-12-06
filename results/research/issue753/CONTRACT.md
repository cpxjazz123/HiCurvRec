# Issue #753 contract — graphm4 v5 implementation only

- Start `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`; candidate `TIGER_2018_graphm4_geokernel_v5_rq`; `model/*.py` byte-identical.
- No Stage2, SID export/admission, Stage3, or Stage4 is run by this issue.
- Reuses the frozen `#751` amplitude map (`results/research/issue749/amplitude_map.npz`, SHA `b44576b0…`) and the v5 stable-SVD `graphcoord.py` canonicalisation unchanged. No graphm4 refit, no Jaccard damping, no motif branch, no two-kernel product, no `+1` head.
- Calibration: `results/research/issue553/motif_m4_curvdiff_coords.npz`; `c=[0.06044503,0.30880156,0.06943120,0.51510966]`, `g=0.11637524`.
- Target `22e57ea4…`; 9,754 valid; kernel `0.765273–1.060543`, mean `0.946915`, enhanced `14.4497%` / damped `85.5503%`.
- Zero curvature uses the frozen `graphm4.build_arrays` branch bit-for-bit; nonzero curvature uses the v5 stable-SVD builder.
