# Issue #755 report — graphm3 K_geo v5 implementation (no training)

## Scope
Implementation and tests only. No Stage2 training, SID export/admission, Stage3, or Stage4 was started.

## Implementation
- Candidate `TIGER_2018_graphm3_geokernel_v5_rq`, copied from `graphcoord/TIGER_2018_graphm3_rq`; `model/*.py` byte-identical (`model_diff=[]`).
- Frozen v5 amplitude map reused unchanged (`b44576b0…`); `ABS_WEIGHT=2`, `NORM_WEIGHT=0.5`, `LOCAL_WEIGHT=0.2`.
- Stable-SVD `graphcoord.py` reused unchanged (2×rank margin, relative-gap grouping `<0.01`, fixed projection, sign rule, truncate to 32).
- Only motif construction (`graphm3.triangle_adjacency`) and graphm3 calibration (`issue572`, `c=[0.591746,0.543259,0.510909,0.381336]`, `g=0.160922`) changed.
- No Jaccard/graph-curvature term, no motif branch, no double-kernel product, no `+1` residual head.

## Target
- Path `results/research/issue755/graphm3_geokernel_v5_coords.npz`
- SHA-256 `0d2325fb5bb1e798017fd0761732ddcb107f30b2c386199f28274775e1aaa6eb`
- valid nodes 7,852
- kernel min / mean / max `0.483652 / 0.891206 / 1.084676`
- enhanced `9.8942%`, damped `90.1058%`

## Verification
- 49 tests passed.
- Zero-curvature branch is bit-identical to `graphm3.build_arrays` for `raw/coords/mu/sd/valid/item_ids` on a triangle-bearing graph.
- Sign inversion identical; kernel positive and finite; target hash bound; stable-SVD perturbation test; model byte identity.
- Four-rank gloo DDP kernel-target smoke: `DDP_OK world=4 loss=1.63439965 coord=0.01192170`, finite forward/backward.

## Status
Ready for the separate second-stage authorization issue. This issue deliberately contains no training result and no R2 archive.
