# Issue #1161 report - v61 L3 curvature-diffusion mechanism

## Delivered

- Copied the frozen Euclidean baseline to
  `stage2_RQ-VAE/TIGER_2018_graphrecip_v61_l3diff_rq`.
- Added `v61_l3diff.py`: degree-stratum Forman residual `F_orth`, closed-form
  weights, normalized Laplacian, fixed spectral time, Chebyshev heat kernel,
  target build, degree-confound gate, and L3 target loss.
- Added `v61_wiring.py`: frozen Phase-1 L1/L2 prefix, trainable L3 residual,
  L3-only head, and token export.
- Added `v61_target.py`: hash-bound target loader and digest checks.
- Added `v61_export.py`: frozen L1/L2 assertion, repository `g1_check.py`
  integration, and `STAGE2_MANIFEST.json/.sha256`.
- Rewired `train_rqvae.py` to the v61 target, v61 wiring, v61 target loader,
  and v61 export. DDP uses `find_unused_parameters=True` for frozen levels.
- Added `scripts/build_target_v61.py`; built the local target from the frozen
  Phase-1 target and reciprocal graph.

## Target result

- reciprocal edges `3,578`; largest component `1,456`;
- `eta=0.7120894225032312`; degree Pearson `0.05196849036777734`, Spearman `0.05125919896550236`;
- `t=0.5000000000000003`; `K=64`; `tol=1e-10`;
- `T0_sha256=bc09e02f8185bbb7896bc39a3457c9669339d759ca4dd75a54e31961e6d08d97`;
- `T_kappa_sha256=2e78078b7efb1ce1fdbaf939d4c0b5c70db1d5a4bb98cef12815d67ff7c6ba9a`.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2 training or evaluation was run. The target
`.npz` remains local per repository binary policy; `target_identity.json`,
the `.npz` SHA, and the build script are tracked.
