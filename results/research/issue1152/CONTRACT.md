# Issue #1152 contract - v60e collapse wiring, abs direction, SHA alignment

**INFRA_MODE = FROZEN.** No Stage2/SID/Stage3/Stage4/R2 training; no Stage3
rerank; no tuning.

## Required repairs

1. `collapse_gate` is called at every epoch on the live residual; the trainer
   records `collapse_ratio` and raises `COLLAPSE` when
   `mean||r|| < 0.7 * mean||r0||`.
2. Direction gate uses `abs(cos) < 0.9`; `W.direction_cosine` is the single
   estimator used by both `direction_precheck.py` and the trainer.
3. The external frozen target is the authoritative `f1ea4cc2...` file; all
   manifests and module hashes use the same identity.
4. The tautological test is replaced by a real negative test
   (`collapse_gate(0.5*r0, r0)` must fail).

## Frozen target

`results/research/issue1151/frozen_delta.npz` (gitignored) has SHA
`f1ea4cc23722bf84527018d2bca8c541b02baa979e03d41b1ccead86f3bcb57d`;
`frozen_delta_manifest.json` records the same SHA. The trainer loads this file
and never constructs `Delta` from live `r`.

## Acceptance

- Collapse monitoring appears in the training loop and logs `collapse_ratio`.
- Negative collapse test passes; `|cos|` negative examples pass.
- 15 current tests pass on the host; clean checkout skips host-local tests.
- `MODULE_CHECKS.json` hashes all match final files; no training.
