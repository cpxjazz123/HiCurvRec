# Issue #584 contract — MyersHeatRicciRQ

## Mode

`FROZEN`; only the heat operator, target wiring, arm name and dedicated tests
change.

## Mechanism

1. Keep the #579 full signed Ricci double kernel.
2. `kappa = max(0, min(c*))`.
3. `G_heat = S + 0.5 S^2 + kappa(0.5 S^3 + 0.25 S^4)` with the diagonal
   subtracted exactly; `kappa=0` delegates to the verified zero-diagonal target.
4. SVD is matrix-free with sparse `S @ v` products, deterministic seed 42.
5. `graphcoord.py`, `model/` and motif files remain baseline-identical.

## Falsifiable predictions

| prediction | metric | direction |
|---|---|---|
| wedge kappa=0 | target sha equals #579 | exact |
| m3 kappa>0 | target top/spectrum changes | differs |
| gate A survives | Stage3 hits | >=2,481 |
| gate B improves | Stage3 hits | >=2,468 |

## Acceptance

1. Hashes in `PROVENANCE.json`.
2. Dense heat equivalence `<1e-12`, zero curvature, zero diagonal, #572
   regressions, DDP smoke.
3. Stage2 four ranks, 1000 epochs; SID admission.
4. Stage3 four ranks, 150 epochs, seed 42, beam 20.
5. Stage4 PASS; R2 archive.
6. Paired report versus #501/#579/#580/#582/base/R2 163/R2 123.
