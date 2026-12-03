# Issue #586 contract — IsoSpecRicciRQ

## Mode

`FROZEN`; only the standardization, target wiring, arm name and tests change.

## Mechanism

1. Keep #579 zero-diagonal full signed Ricci kernel and SVD.
2. Replace column z-score with `coords=(raw-mu)/s_iso`, where
   `s_iso=sqrt(mean_i ||raw_i-mu||^2)` over valid rows; `sd=s_iso` repeated.
3. Preserve zero-curvature and zero-diagonal invariants; no other change.

## Falsifiable predictions

| prediction | metric | direction |
|---|---|---|
| spectrum weights are preserved | all `sd` equal; distance ratio `1/s_iso` | exact |
| gate A survives | Stage3 hits | >=2,481 |
| gate B improves | Stage3 hits | >=2,468 |

## Acceptance

1. Hashes, tests (iso invariance, zero curvature, zero diagonal, #572
   regressions, DDP).
2. Stage2/3 frozen protocol; SID admission; Stage4; R2; paired report.
Gate B runs only after gate A.
