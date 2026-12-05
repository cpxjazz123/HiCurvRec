# Issue #663 contract

## Mechanism
Same as #647/#648: `K_sph = 1 + beta_+ (1-phi) [0.5 exp(-D+^2/(2σ_c^2)) + 0.5 exp(-D+^2/(2σ_f^2))]` on the m4 square motif; `K_hyp` unchanged. No tuning for 4-rings.

## Equivalence
`beta=0` returns the m4 motif adjacency and the target arrays equal `graphm4.build_arrays` exactly.

## Decision
`>=2,306` records the motif as passing; `>2,306` positive gain; `<2,306` no universal gain.
