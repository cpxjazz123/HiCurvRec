# Issue #715 run log

- Mode: `FROZEN` (issue asks for a mechanism fix, not infrastructure).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_v2_rq`, copied
  from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` at
  `7db15627a9668e677cd4ef71f888eee66b6f0a10`.
- Diagnosis: #710's `c_grad` was nonzero only for the first batch at c=0,
  then exactly zero because the distance/loss detached `c`. #710 Stage3 is
  not evidence about signed curvature.
- Mechanism: `c=0.5*tanh(theta)`, `theta0=atanh(-0.1/0.5)`, Huber on
  `d_c^2`, explicit bitwise `c=0` control, every-epoch `c_grad` and branch
  counts, fail-closed after 5 zero-gradient active epochs.
- Infra snapshot at start: `infra_snapshot_start.json` (242 files).
- Tests: pending.
