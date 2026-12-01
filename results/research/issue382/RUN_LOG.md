# Issue #382 — two-level graph-coordinate supervision

- Issue: https://github.com/cpxjazz123/HiCurvRec/issues/382
- Body: `results/research/issue382/ISSUE.md`, sha256 `bb354693aad82933006ee381f4915d13895134ba514d14a8271e16857c210833`
- Mode: FROZEN (only the new candidate and mechanism evidence).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphcoord2_rq`, copied from the archived GraphCoord tree.
- Training: required by the issue (new Stage2 candidate, Stage3 fixed); four-card DDP, per-rank 1024, global 4096, seed 42, 1000 epochs.

## Acceptance

| id | criterion |
|---|---|
| C1 | keep the frozen 32-d training-graph target and final hard cumulative readout |
| C2 | add an independent linear head from the actual L1+L2 selected-code sum to the first 16 target coordinates |
| C3 | intermediate forward equals `z + stopgrad(q_L1+q_L2-z)`; single encoder STE path; no new assignment |
| C4 | same mask, FP32 Huber(delta=1), stopped target; auxiliary weights 0.015 final + 0.005 intermediate on the 0.02 ramp |
| C5 | intermediate hard vector equals the actual L1/L2 indices; swapping its target changes only its loss |
| C6 | both heads and encoder get finite nonzero gradients; rank reduction and logs are consistent |
| C7 | zero-weight SID path is unchanged; both heads and target are persisted and reload-verified; occupancy/max bucket logged |

## Frozen inputs

- target `results/research/issue378/graph_coords.npz`, sha256 `a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef`, digest `3b77e7b0…`.
- SID/export, Sinkhorn, code lengths and Stage3 decoding unchanged.
