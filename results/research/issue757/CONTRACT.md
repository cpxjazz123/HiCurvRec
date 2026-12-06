# Issue #757 contract — graphm3 v6 analytic kernel (implementation only)

- Start `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; candidate `TIGER_2018_graphm3_geokernel_v6_rq`; `model/*.py` byte-identical.
- No Stage2/SID/Stage3/Stage4 is run by this issue.
- Removed the wedge 257-knot amplitude lookup entirely. v6 uses an analytic, motif-adaptive map:
  - `z = 2(1−(D_full/q50(D))²) + 0.5(1−mean r²) + 0.2Σw(1−r²)`;
  - `p = max(softplus(z)−ln2, 0)`, `n = softplus(−z)−ln2`;
  - `decay = 1` only when negative-curvature mass `Σmax(0,−c)/Σ|c| > 0`, else `0`;
  - `f = 0.5 tanh(p/0.5) − decay·4.5 tanh(n/4.5)`, `K=exp(g f)`.
- All-positive graphm3 therefore has no decay branch: `K ∈ [1, 1.083732]`, enhanced `47.6058%`, damped `0%`, mean `1.026913`.
- Stable-SVD `graphcoord.py` and `zero_diag.py` are retained; calibration is issue572 `motif_tri_curvdiff2_coords.npz` (`c=[0.591746,0.543259,0.510909,0.381336]`, `g=0.160922`).
- Target `5f290f25…`; 7,852 valid. Zero curvature uses `graphm3.build_arrays` bit-for-bit.
