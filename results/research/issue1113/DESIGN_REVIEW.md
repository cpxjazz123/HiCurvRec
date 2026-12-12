# Issue #1113 design review — Ricci-Transport edge construction

## Classification

The proposal keeps the original graph and adds transport-plan edges:

```
T_uv = sum_(i,j in E) gamma_ij_uv
A'   = A + tau * T
T_on = k64 diffusion(A')
```

This is **not** `W ⊙ K`: the original edges are not multiplied by a kernel.
It is, however, an additive **graph-construction** operator: the target graph is
changed by adding a new dense/high-order edge set derived from Ollivier
transport plans.

## Stop-rule conflict

#1105 closed the pure graph-construction direction after its curvature
self-check failure; #1112 then recorded the terminal decision:

> "不再接受 edge-weight、容量、图构造、混合选码、L1 先验/L3 bias/residual 或参数变体。"

v45 is a curvature/transport-guided graph construction.  Renaming it
"transport edges" instead of "A=B+B^T" does not make it a new high-level
hypothesis: it still constructs a new adjacency and changes the diffusion
target.  The issue's own white-box clause therefore applies.

The fact that the original edge weights are unchanged is not sufficient:
`A' = A + tau*T` is a graph-structure change, and the ban covers graph
construction, not only multiplicative `W⊙K`.

## Decision

**REJECTED.**  Do not create
`stage2_RQ-VAE/TIGER_2018_graphrecip_v45_riccitransport_rq`; do not implement,
calibrate or train.  No Stage2/SID/Stage3/Stage4/R2.

The Ricci-Transport graph-construction direction is stopped under #1112.
A future Ricci-Diffusion proposal must be a genuinely different high-level
mechanism (not `W⊙K`, not another adjacency/transport construction, not a
parameter variant), with a new preregistration, first stage and white-box
review.
