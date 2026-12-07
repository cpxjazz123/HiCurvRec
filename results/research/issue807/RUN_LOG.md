# Issue #807 Run Log

- 2026-12-07: read issue #807, confirmed DRQCL tree at `8a60a46b0dfbd337ca69360e30fdbb611d32d968`, clean working tree, alignment evidence `ALIGNED` 7/7.
- 2026-12-07: current host exposes one A100-SXM4-40GB; the tree declares the `GENREC_SINGLE_GPU` contract, so Stage2 will run its single-card branch (global batch 4096) and the deviation will be recorded.
- Next: `stage2_start` on `stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq`.
