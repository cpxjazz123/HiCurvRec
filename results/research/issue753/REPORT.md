# Issue #753 report — graphm4 K_geo v5 implementation (no training)

## Scope
Implementation and tests only. No Stage2 training, SID export/admission, Stage3, or Stage4 was started.

## Implementation
- Candidate `TIGER_2018_graphm4_geokernel_v5_rq`, copied from `graphcoord/TIGER_2018_graphm4_rq`; `model/*.py` byte-identical (`model_diff=[]`).
- Frozen v5 amplitude map reused unchanged (`b44576b0…`); same `ABS_WEIGHT=2`, `NORM_WEIGHT=0.5`, `LOCAL_WEIGHT=0.2`.
- Stable-SVD `graphcoord.py` reused unchanged: 2×rank margin, relative-gap grouping `<0.01`, fixed projection `diag(1+0.5 sin(2πi/n))`, sign rule, truncate to 32.
- Only motif construction (`graphm4.square_motif_adjacency`) and graphm4 calibration (`issue553`, `c=[0.060445,0.308802,0.069431,0.515110]`, `g=0.116375`) changed.
- No Jaccard overlap damping, no motif branch, no double-kernel product, no `+1` residual head.

## Target
- Path `results/research/issue753/graphm4_geokernel_v5_coords.npz`
- SHA-256 `22e57ea4d02a59a5d2eae82f1e3dde7e433f1bd44368cebfcdbeefc37a21d4bf`
- valid nodes 9,754
- kernel min / mean / max `0.765273 / 0.946915 / 1.060543`
- enhanced `14.4497%`, damped `85.5503%`

## Verification
- 46 tests passed.
- Small-graph zero-curvature branch is bit-identical to `graphm4.build_arrays` for `raw/coords/mu/sd/valid/item_ids`.
- Sign inversion identical; kernel positive and finite; target hash bound; stable-SVD perturbation test; model byte identity.
- Four-rank gloo DDP kernel-target smoke: `DDP_OK world=4 loss=1.64755487 coord=0.02507685`, finite forward/backward.

## Status
Ready for the separate second-stage authorization issue. This issue deliberately contains no training result and no R2 archive.
