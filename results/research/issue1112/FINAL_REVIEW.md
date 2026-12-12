# Issue #1112 - Ricci-Diffusion rejection and research-line stop

## Final classification

v44 is a pairwise edge-weight mechanism:

```
A_ij^(t) = w_ij^(t) * exp(kappa_rel_ij^(t))
W'       = W ⊙ K,  K_ij = exp(kappa_rel_ij)
```

Ollivier-Ricci instead of Forman-Ricci and the Ricci-flow loop change the
curvature estimator and update shell, not the `W ⊙ K` family.  #1099 permanently
closed that family after 0/5 valid positives; #1106 rejected the 4D kernel for
the same reason.  v44 was not implemented, calibrated or trained.

## Status of the research lines

| direction | evidence | status |
|---|---|---|
| edge-weight (`W⊙K`: scalar/4D/graph/Ricci) | #1099, #1106, #1111 | CLOSED |
| codebook capacity | #1103 | CLOSED |
| pure graph construction | #1105 | CLOSED |
| mixed-curvature selection | #1109, #1110 | STOPPED (alignment failed) |
| 5/5 campaign | #1107 | ARCHIVED at 0/5 |
| active direction | — | none |

## Decision

1. Terminate the Ricci-Diffusion graph-curvature edge-weight direction.
2. Accept no further edge-weight, capacity, graph-construction, mixed-selection,
   L1-prior/L3-bias/residual, or parameter variants.
3. The 5/5 campaign remains archived at 0/5; there is no active direction.
4. Any restart must be a genuinely different high-level hypothesis, with a new
   preregistration, first-stage implementation and white-box review.
5. This review is documentation only: no Stage2/SID/Stage3/Stage4/R2, no code
   change.
