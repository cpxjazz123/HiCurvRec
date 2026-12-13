# Issue #1148 diagnosis - structural L1 isolation

## Phenomenon

v51b-v58 coupled curvature supervision to the L1 representation. Historical
runs show `fullDelta ≈ 0.15 × L1Delta`; the only consistent gain was conditional
`L3|L2`. More curvature in the same representation repeats the L1 damage.

## Competing hypotheses

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | L1 capacity competition causes the damage. | v51b-v58 slope and L1-first-loss history. | SUPPORTED |
| H2 | Freezing L1 from Phase-1 removes the damage structurally. | frozen L1/codebook; gradient test; token invariance. | SUPPORTED (offline) |
| H3 | The curvature shape mode is inert on the real graph. | 15 nonzero components; Delta max 0.633; beta zero 93.62%. | REFUTED |
| H4 | The shape mode will improve future `L2|L1`/`L3|L2`. | no training authorized. | UNTESTED |

## Six questions

1. Problem: curvature changes L1 and final hits.
2. Evidence: archived v51b-v58 L1/full coupling.
3. Mechanism: Phase-1 L1 is frozen; curvature reads only residual `r=z-q1`.
4. Difference: structural gradient barrier, not loss weights.
5. Metric: future run must keep L1 hits 11,604; future gates `L2|L1 > 0.3216`,
   `full > 2,136`; any L1 movement is INVALID.
6. If it fails: close the Stage-2 curvature channel; do not tune.

## Offline result

`offline_precheck.json`: `inert=false`, `beta_zero_fraction=0.93617`,
`delta_norm_max=0.63301`, `degree_gate_pass=true`, component mean error
`1.39e-17`, Laplacian row sum `9.77e-15`. The pre-empty gate passes.
