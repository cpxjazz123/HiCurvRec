# Issue #582 contract — CauchyRicciRQ

## Mode

`FROZEN`; candidate copies of the graphcoord baselines, with only kernel,
zero-diagonal helper, target wiring, arm name and tests changed.

## Mechanism

1. `beta_- = min(0.8, 2 max(0,-c*))`; `K_hyp` keeps the #579 two-scale
   exponential pruning kernel.
2. `alpha_+ = sqrt(sum_{c*>0} c*^2)`; `D_+ = sqrt(sum_{c*>0} d_k^2)`;
   `K_sph = exp(alpha_+ [0.5/(1+(D_+/sigma50)^2) + 0.5/(1+(D_+/sigma25)^2)])`.
3. `W = W_motif * K_hyp * K_sph`; `c*=0` gives both kernels exactly 1.
4. Target uses explicit zero-diagonal diffusion and retains the principal mode.

## Acceptance

1. Hashes in `PROVENANCE.json`.
2. Tests: zero-curvature degeneracy, exact Cauchy formula, `K_sph(0)=e^alpha`,
   zero-diagonal/K3, inherited #572 regressions, DDP smoke.
3. Stage2 four ranks, 1024/rank, 1000 epochs, seed 42.
4. SID admission.
5. Stage3 four ranks, 150 epochs, seed 42, beam 20.
6. Stage4 PASS and R2.
7. Report versus #501/#579/#580/base/R2 163/R2 123.

Gate B is executed only if gate A passes >=2,481.
