# Issue #1187 report: v64 triangle-Forman transport target (no training)

## Implemented

- New candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v64_tri_forman_rq`,
  copied from the Euclidean recip baseline; `model/*.py` 4/4 unchanged.
- `v64_target.py`:
  - `F_ij = 4 - d_i - d_j + 3*T_ij`;
  - `g_i = sum_tri (F_ij - F_ik)(h_j - h_k) / max(1, tri_i * ||h||_scale)`;
  - `T64 = T0 + g`, no gain/eta/lambda/threshold variables.
- `T64` target: `results/research/issue1187/v64_target.npz`;
  identity: `results/research/issue1187/target_identity.json`.
- Zero-flow: no triangles or constant curvature differences returns T0 bitwise.

## Verification

- v64 focused tests: 16 passed.
- Full candidate suite: **80 passed**, exit 0, 62.55s.
- Target digest: `b2e1275e895e9c6a010e73f2cf844c985e8a528c67b487dd9d3d98ece2ea70dd`.
- Target SHA-256: `2ff0a388fcbde7f5ec4b86a07eecc558dc6647edb9675f9e6819832fa64803f2`.

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, tuning or replay.
