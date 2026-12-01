## Implementation and pre-Stage3 evidence

- New target `W = S^2 - S` (diagonal removed), 16-d seed-42 sign-fixed SVD, standardized valid rows; file `results/research/issue384/diff_coords.npz` sha `a5421d40…`, digest `2c9bd689…`; 9,913 valid, 9 isolated.
- Both heads read the same public final hard-quantized vector; the #382 intermediate head was removed. Weights 0.015 final + 0.005 difference on the 0.02 ramp; Huber delta=1; same mask.
- Tests: 8 passed, including `W` known entries, target reload/recompute, diff-target swap isolation, both heads/encoder gradients, zero weight.
- Real-data module checks PASS; both heads persisted with target/checkpoint state-dict/run binding and reload-verified.
- Stage2 `stage2_d1c2c87876c94a1aa1e3b2c64cc0a99b`: collision 0.0418, occupancy 249/256/256, max 211/194/116, SID `5aa66cab…`.
- Stage3 running in the four-rank global-batch-4096 layout; result follows.
