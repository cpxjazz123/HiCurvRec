# Issue #1111 design review — Ricci-Diffusion edge weights

## Classification

The proposed update is

```
A_ij^(t) = w_ij^(t) * exp(+kappa_rel_ij^(t))
w^(t+1) = A^(t)
T_on    = k64 diffusion(W')
```

This is a pairwise edge-weight transform `W' = W ⊙ K`, with
`K_ij = exp(kappa_rel_ij)`.  Ollivier-Ricci instead of Forman-Ricci changes
the curvature estimator, not the family.  The iterative Ricci-flow shell is a
sequence of the same edge-weight updates.

## Stop rule

#1099 permanently closed the curvature edge-weight family after 0/5 valid
positives and explicitly prohibited gain/gamma/top-k/schedule/hop/threshold/
weight scans.  #1106 rejected the 4D pairwise kernel for the same reason.
v44 is another `W ⊙ K` edge-weight variant, so it is not a new high-level
hypothesis.  The allowed outcome in #1111 itself applies: close and stop.

## Decision

**REJECTED.**  Do not create
`stage2_RQ-VAE/TIGER_2018_graphrecip_v44_riccidiff_rq`; do not implement,
calibrate or train.  No Stage2/SID/Stage3/Stage4/R2.

The Ricci-Diffusion edge-weight direction is terminated.  Any future restart
requires a genuinely different high-level hypothesis (not `W ⊙ K`, not a
curvature-kernel/parameter variant) and a new preregistered first stage with
white-box review.
