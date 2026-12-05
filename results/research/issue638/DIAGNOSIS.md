# Issue #638 diagnosis (LearnableKappaSpaceRQ, graphwedge)

## Result
- `kappa = 0.5*tanh(theta)`: `theta_kappa=0.00530815`, final `kappa=0.00265405` (positive/spherical). Kappa gradient was live and finite.
- Stage2 `final_collision=0.047672`; Stage3 `2,344 / 24,772`, `R@10=0.0946230`; gate A `2,481` **FAIL** by 137.
- vs #501 `-107`; vs #612 `-167`; vs #579 `-266`; vs #604 `-267`.
- L1 first-loss `12,829` (worse), L2 `7,425` (better), L3 `885` (much better), full-SID `1,289` (much worse).

## Interpretation
The learnable curvature path is implemented and trained end-to-end: kappa moved from 0 to `+0.00265`, so the mechanism is active, not a no-op. The positive drift improves L2/L3 but catastrophically worsens L1 and full-SID, producing `2,344` hits, below the Euclidean baseline. The tangent-space residual loss is a valid differentiable geometry layer, but its learned curvature direction on graphwedge is harmful at this scale.
