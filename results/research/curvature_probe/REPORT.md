# Curvature-temperature assignment probe

Frozen GraphCoord checkpoint `8c81a83c...` (R2 163) is encoded once; no Stage2 training.
Curvature is the #400-verified degree-corrected mean `c_i` (target `b25b625b...`).

| probe | change | collision | baseline collision | L1/L2 changed |
|---|---|---:|---:|---:|
| L3 curvature temperature | 1,940 L3 codes | 0.036283 | 0.037089 | 0 |
| L1 curvature Sinkhorn | 5,344 L1 codes | 0.124975 | 0.037089 | 5,344 |

- L3-only temperature is harmless to collision but leaves L1/L2 untouched; the dominant
  GraphCoord-only failures first drop at L1 (355 of 686), so this probe cannot address them.
- L1 curvature Sinkhorn balances all 256 L1 codes but cascades residual L2/L3 and raises
  three-code collision from 3.7% to 12.5%. Rejected.
- The stable log-domain Sinkhorn was required; the naive `exp(-cost/eps)` implementation
  underflows at eps≈0.00075 and produced NaN/invalid assignments, so the first L3 numbers
  were discarded.

No Stage3 run: the diagnostic SID is outside `results/stage2_RQ-VAE/` and has no
checkpoint-bound export manifest; `stage3_start` correctly refuses it. The probes are
offline counterfactuals, not formal candidates.
