# Issue #580 contract — ZeroDiagRankRicciRQ

## Mode

`FROZEN`; candidate trees are copies of the graphcoord baselines.  Only the
kernel activation law, explicit zero-diagonal helper, target wiring, arm name
and dedicated tests change.

## Mechanism

1. Compute `g_dist` and `g_rank` from the frozen `curvdiff` audit.
2. `eta_rank = min(1, g_rank/(g_dist+1e-12))`; `c_eff = eta_rank c*`.
3. `beta_- = min(0.8, 2 max(0,-c_eff))`; `beta_+ = g_dist max(0,c_eff)`.
   Keep the #572 positive-distance formula and spherical exponent.
4. Build the target through `zero_diag_diffusion_matrix` (canonicalize,
   explicitly subtract the diagonal, assert zero), then `truncated_svd` and
   `standardize`; retain the principal mode.
5. `graphcoord.py`, `model/` and motif files remain byte-identical to baseline.

## Falsifiable predictions

| prediction | metric | direction |
|---|---|---|
| graphwedge keeps full curvature | `eta_rank=1`, `c_eff=c*` | exact |
| graphm3 collapses to Euclidean | `eta_rank=0`, `c_eff=0` | exact |
| gate A survives | Stage3 hits | `>=2,481` |
| gate B is recovered | Stage3 hits | `>=2,468` |

## Acceptance

1. Hashes in `PROVENANCE.json`.
2. Tests: gain limits, continuity, canonical zero diagonal, K3 1.25, #572
   regressions, DDP smoke.
3. Stage2 four ranks, 1024/rank, 1000 epochs, seed 42.
4. SID admission `allow=true`.
5. Stage3 four ranks, 150 epochs, seed 42, beam 20, same-run traces.
6. Stage4 `PASS`; R2 archive.
7. Paired report against #488/#572/#579/base/R2 163/R2 123.
