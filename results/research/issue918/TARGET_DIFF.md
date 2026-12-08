# Issue #918 — v28 vs #579 target construction white-box diagnosis

## Verdict

**The 0.281 / 0.564 target-coordinate gap is not a construction defect.**
With the same input weights, the v28 construction pipeline reproduces the #579
target to `3e-11`; the v28-vs-#579 gap (`0.5719` sign-aligned mean abs, `0.5638`
Procrustes) is fully attributable to #579's **forbidden double kernel**
(`K_- * K_+`, `beta_minus=0.6374`, `beta_plus=0.2677`). No target-construction
step deviates. The `0.281` quoted from #749 is a *v4* phenomenon: v4 weights are
near-pointwise equal to #579 (Spearman `0.999825`, max abs edge diff `0.04076`),
and the stock `svds` basis for a near-degenerate subspace rotates arbitrarily;
canonicalising that subspace moves **away** from #579 (`0.280 → 0.316`), so it
cannot be used to align. v31 therefore keeps the v28 kernel and construction
unchanged; its coordinates are bitwise equal to v28.

## Measurements (9,913 shared valid items)

| item | value |
|---|---|
| v28 target reproduced through its pipeline | Procrustes `1.79e-15` |
| #579 weights through the v28 pipeline vs #579 target | Procrustes `2.96e-11` |
| v28 vs #579 (sign-aligned mean abs) | `0.5719426179` |
| v28 vs #579 (Procrustes) | `0.5637654` |
| rank 16 / 32 / 64 Procrustes (same weights) | `0.31113 / 0.56377 / 0.52687` |
| v28 weights min/q50/max/mean | `0.41830 / 1.00000 / 1.70621 / 0.95098` |
| #579 weights min/q50/max/mean | `0.90518 / 79.62878 / 248.07601 / 80.61846` |
| weight Pearson / mean abs diff / relative L2 | `-0.20954 / 79.667 / 90.076` |
| v4 stock vs #579 (sign-aligned / Procrustes) | `0.280143 / 0.155812` |
| v4 canonical vs #579 (sign-aligned / Procrustes) | `0.315992 / 0.507471` |
| v4 stock vs v4 canonical (sign-aligned / Procrustes) | `0.330846 / 0.513764` |

## Step-by-step audit (v28 vs #579)

| step | v28 | #579 | verdict |
|---|---|---|---|
| motif adjacency | `graphwedge.motif_matrix(...)[0]` | same | identical (same `graphwedge.py`) |
| edge weights | v28 single `exp(clip(gain*amp))` | double `hyp*sph` | **different kernel — forbidden to copy** |
| zero-diagonal diffusion | `zero_diag` explicit diagonal subtraction | same code (docstring only differs) | identical |
| SVD | `GC.truncated_svd` (`svds`, fixed `v0`, k=rank+8) | same | identical |
| rank | 32 | 32 | identical |
| sign convention | max-abs pivot per column in `standardize`? none in SVD; svds signs | same | identical |
| whitening/standardise | `GC.standardize` (mean/std over valid) | same | identical |
| norm clipping | none | none | identical |
| column order | singular-value descending | same | identical |

## Must-align vs allowed-keep

- **Must-align: none.** Feeding #579's own weights through the v28 pipeline
  reproduces the #579 target; every construction step already matches.
- **Allowed-keep: all steps.** Changing the SVD basis stabilisation, rank, sign
  rule or standardisation would move the target away from #579 and/or break the
  frozen-target reproducibility.
- **Cannot align without violating the hard constraints:** the remaining gap is
  the double-kernel weighting itself. Copying it would violate "禁止双核代数重写
  (`K_- * K_+`)" and "无模体分支".

## Why v31's target does not beat 0.281 vs #579

v31 keeps the v28 weights, which are far from #579's (Pearson `-0.21`), so its
target-vs-#579 difference is the same `0.5719` (sign-aligned). Making it smaller
requires either #579's double kernel or a fitted single-scalar map like v4
(which #749 proved does **not** recover the hits: v4 = 2,474 vs #579 = 2,610).
Per the Issue's fallback, the cause is recorded and no motif branch/double
kernel is introduced; a kernel-side proposal is left for a future trained Issue.

## v31 target

`results/research/issue918/graphwedge_geokernel_v31_coords.npz`
sha `8aaeb221…`, digest `b734d85a…`, valid 9,913;
kernel `0.41830 / 1.00000 / 1.70621 / 0.95098` (identical weights to v28);
coordinates bitwise equal to the v28 target (`max_abs = 0.0`), raw differs only
by `5.7e-14` from `svds` floating-point nondeterminism (digest therefore differs).
