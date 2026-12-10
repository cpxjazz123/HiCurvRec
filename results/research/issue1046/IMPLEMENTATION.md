# Issue #1046 — U4 CACI first segment

## Mechanism
Frozen Phase 1 target/graph/loss/model/SID export. Only the KMeans sample weights used to
initialise the RQ-VAE codebooks change:

`u_i,k = ||raw_i[k*8:(k+1)*8]|| / block_scales_k`, `s_i = ||u_i - median_valid(u)||`,
`z_i = clip(robust_z(s_i), -Z, Z)`, `kappa = ||c||/(||c||+C0)`,
`w_i = clip(exp(kappa*gamma*z_i), 0.5, 2.0)`, scaled by the shared factor that makes
`mean_valid(w)=1` while keeping the bounds (same constrained normalisation as CALK).
Invalid rows get 1.0. Weights are subset to the trainer's `train_ids` before KMeans.

The trainer runs the frozen `init_codebook`, then `caci.apply_initial_codebook` overwrites
each `VQLayer.embed.weight` through the existing `_copy_init_embed` hook. No model file is
changed. `c=0` or `gamma=0` returns immediately, leaving the baseline codebooks bitwise.

## Verification
| motif | kappa | w min/p50/max | unique | enhanced | damped | L1 codebook Chamfer |
|---|---:|---|---:|---:|---:|---:|
| m3 | 0.5063 | 0.6715 / 0.8570 / 1.6138 | 6544 | 0.2979 | 0.7021 | 0.000024 |
| ffl | 0.4935 | 0.6948 / 0.8637 / 1.6006 | 6212 | 0.2986 | 0.7014 | 0.000025 |
| wedge | 0.5367 | 0.5655 / 0.8931 / 1.7467 | 9418 | 0.3628 | 0.6372 | 0.000026 |
| m4 | 0.3780 | 0.7860 / 0.8821 / 1.4148 | 8070 | 0.3013 | 0.6987 | 0.000025 |
| recip | 0.6005 | 0.6177 / 0.8294 / 1.6588 | 1776 | 0.4074 | 0.5926 | 0.000022 |

- `caci.py` SHA-256 `21a57c2cb27e6725b9c979b8a8ae054aea3034437c360cdfc949cb4e1cca9a46` in all five.
- tests: 51/46/46/48/45 passed (zero curvature/gamma bitwise, bounded weights, finite
  codebook, loud failure when the codebook hooks are missing, shared SHA, unchanged
  target/loss/SID, model 20/20).
- 1-step CPU/CUDA: CACI applied once, 3 levels, non-degenerate, 10 optimizer steps,
  finite loss and graph loss; DDP gloo 4-rank and CUDA smokes PASS.
- Target SHAs match the Phase 1 files; no new target NPZ.
- No Stage2/SID/Stage3/Stage4 or formal run.
