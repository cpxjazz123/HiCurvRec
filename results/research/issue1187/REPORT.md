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

- v64 focused tests: 5 passed.
- Full candidate suite: **70 passed**, exit 0, 8.33s.
- Target digest: `d841ff5cda9e8c112a5d5d5bbdff339fe127b05adfff4c4bd1d73846556ca4d4`.
- Target SHA-256: `5f43a5c6732240047553e26e095580a97c237258ca0850a651f71eab1f4cedde`.

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, tuning or replay.
