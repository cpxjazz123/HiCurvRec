# Issue #1106 design review — 4D curvature edge weight

## Classification

The proposed kernel is:

```
K_ij = exp(-||c_i - c_j||_1)
W'   = W ⊙ K
T_on = k64 diffusion(W')
```

This is a **pairwise edge-weight transform**: every edge is independently
multiplied by a curvature kernel.  Replacing the scalar curvature with a 4D
vector changes the kernel argument, not the structural family.  It is exactly
the v24–v26 mechanism class (`W' = W ⊙ K`) with a richer curvature statistic.

## Conflict with #1099

#1099 permanently stopped the curvature edge-weight family after 0/5 valid
positives, and explicitly prohibited further edge-weight structural variants
(no gain/gamma/L1-strength/top-k/schedule/hop/threshold/structure scans).

A 4D pairwise kernel is an edge-weight **structure variant**, not a new
high-level hypothesis.  Its causal path is the same one that already failed:
modifying every edge weight perturbs the L1 prefix allocation.  The 4D vector
does not add a new supervision mechanism, graph construction, or inter-level
coupling.

## Decision

**Design REJECTED.**  Do not create
`stage2_RQ-VAE/TIGER_2018_graphrecip_v42_fourspace_rq`, do not implement, do not
train.  This is not a valid 5/5 candidate.

Per #1106's own clause and #1099's stop decision: terminate the 5/5 campaign
rather than continue with another edge-weight variant.  A future research
direction requires a genuinely different high-level hypothesis and a new
first-stage design; it cannot be a reparameterization of `W ⊙ K`.

No Stage2/SID/Stage3/Stage4/R2 and no code change.
