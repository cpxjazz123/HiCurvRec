# Issue #384 — signed diffusion-difference coordinate supervision

- Candidate `stage2_RQ-VAE/TIGER_2018_graphdiff_rq`, copied from the archived two-head arm.
- Target: `W = S^2 - S` (diagonal removed), 16-d sign-fixed SVD with seed 42; valid rows standardized;
  file `results/research/issue384/diff_coords.npz`, sha `a5421d40…`, digest `2c9bd689…`; 9,913 valid / 9 isolated.
- Final 32-d GraphCoord target retained (`a386926a…`). Two independent heads read the **same public final
  hard-quantized vector**; no intermediate regression, no second encoder call, no behaviour pairs.
- Weights 0.015 final + 0.005 difference on the same 0.02 ramp; Huber delta=1; isolated rows skipped.
- Four-card DDP, 1024/rank, global 4096, seed 42, KMeans random_state=42.
- Stage2 `stage2_d1c2c87876c94a1aa1e3b2c64cc0a99b`: SID sha `5aa66cab…`, collision 0.0418, occupancy 249/256/256,
  max 211/194/116; both heads reload-verified.
- Stage3: pending.
