# Issue #755 contract — graphm3 v5 implementation only

- Start `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; candidate `TIGER_2018_graphm3_geokernel_v5_rq`; `model/*.py` byte-identical.
- No Stage2, SID export/admission, Stage3, or Stage4 is run by this issue.
- Reuses the frozen `#751` amplitude map (`b44576b0…`) and stable-SVD `graphcoord.py`. No graphm3 refit, no Jaccard/graph-curvature term, no motif branch, no two-kernel product, no `+1` head.
- Calibration: `results/research/issue572/motif_tri_curvdiff2_coords.npz`; `c=[0.59174591,0.54325897,0.51090944,0.38133621]`, `g=0.16092169`.
- Target `0d2325fb…`; 7,852 valid; kernel `0.483652–1.084676`, mean `0.891206`, enhanced `9.8942%` / damped `90.1058%`.
- Zero curvature uses the frozen `graphm3.build_arrays` branch bit-for-bit; nonzero curvature uses the v5 stable-SVD builder.
