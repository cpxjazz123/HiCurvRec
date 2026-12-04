# Issue #606 run log

## Implementation
- `staged_orthogeospec.py`: 32-d QR orthogonal-complement residual, `eta_orth_32`,
  parameter-free `kappa/lambda_man`, and `orth_weight(epoch, ...)` ramp starting at 750.
- Full #579 spec head at full weight; orth head starts only after epoch 750.
- Target identities: wedge eta `0.685428`, lambda `0.453032`,
  orth corr `4.77e-15`; m3 eta `0.034584`, lambda `0.020465`,
  orth corr `1.94e-15`.
- Frozen `model/layers.py` / `model/model.py` remain unchanged.

## Gate A
- Stage2 `stage2_a094606eecc24ffda4c0a51a29bc404c`: collision `0.035477`.
- Stage3 `2,528 / 24,772` hits, `R@10=0.102051`, gate A PASS.
- Stage4 `audit_20261204T042730Z` PASS; R2 `r2:genrec/304/`.

## Gate B
- Stage2 `stage2_bb7f0c7caa6f4348a6461e058e806e50`: collision `0.077404`.
- Stage3 `2,316 / 24,772` hits, `R@10=0.093493`, gate B FAIL.
- Stage4 `audit_20261204T044331Z` PASS; R2 `r2:genrec/305/`.
