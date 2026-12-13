# Issue #1159 report - v61 hypothesis now in main

## Result

The #1159 audit was correct for `9f3885cb80`, but is stale at the current
`main`: `V61_HYPOTHESIS.md` and `V61_HYPOTHESIS.json` are now committed and
hash-pinned, `STATUS.json` says `COMPLETE_READY_FOR_V61_IMPLEMENTATION` with
`closed=true`, and `VERDICT.md` agrees.

The hypothesis now carries explicit formulas and fixed constants:

`r_i = z_i - e_{a_i} - e_{b_i}`

`u_i = kappa_i / sqrt(mean_valid(kappa^2) + 1e-12)`

`phi_ic = 1 - <u_i,s_c> / (||u_i|| ||s_c|| + 1e-12)`

`C_ic = ||r_i - e_c||^2 + lambda * phi_ic`

`lambda = 1 / (mean_valid(|u_i|) + 1e-12)`, with baseline Sinkhorn
`epsilon=0.003`, `iters=50`; no argmin, no per-motif branch, no lookup.

## Gate audit

- G1 design fixture: `g1_check.py` reports `col1=0`, `col2=0`, `pass=true`.
- G1 v60g negative control: `col1=0`, `col2=7,127`, `pass=false`.
- G2: L1/L2 Jaccard `1.0` by design; L3 Jaccard measured, `1.0` at `lambda=0`.
- G3: per-query dump pre-authorized; `COUNT_ONLY` is `ATTRIBUTION_UNDERPOWERED`.
- G4: trade-off explanation and falsifier `L1 hits < 11,604` are explicit.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, tuning, or
`model/*.py` edit was performed. The fixture is only a checker fixture, not a
trained v61 target.
