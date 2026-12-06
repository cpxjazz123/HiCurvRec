## #765 — graphrecip v7 implementation complete, no training

graphrecip v7 is implemented from the frozen baseline with the #761 balanced continuous kernel reused unchanged. Only the reciprocal motif and issue729 mixed-sign calibration were substituted.

- `model/*.py` zero diff.
- Target `99ff7b9f…`; 2,052 valid; kernel `0.650967–1.405704`, mean `0.947582`, enhanced `41.3918%` / damped `58.6082%`.
- Calibration `c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`.
- 43 tests passed, including bit-identical zero-curvature target, crossing-zero continuity `<1e-5`, both mixed-sign branches, target hash, stable-SVD perturbation, and model identity.
- 4-rank gloo DDP kernel-target smoke: `DDP_OK world=4 loss=1.63216019 coord=0.00968219`.

No Stage2/SID/Stage3/Stage4 was run. Ready for re-audit.
