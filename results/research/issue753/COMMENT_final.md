## #753 — implementation complete, no training

graphm4 v5 is implemented from the frozen baseline with the #751 amplitude map and stable-SVD builder reused unchanged. Only `graphm4.square_motif_adjacency` and the issue553 calibration were substituted; no Jaccard damping, no refit, no motif branch, no double-kernel product, no `+1` head.

- `model/*.py` zero diff.
- Target `22e57ea4…`; 9,754 valid; kernel `0.765273–1.060543`, mean `0.946915`, enhanced `14.4497%` / damped `85.5503%`.
- 46 tests passed, including bit-identical zero-curvature target, sign inversion, target hash, stable-SVD perturbation, and model identity.
- 4-rank gloo DDP kernel-target smoke: `DDP_OK world=4 loss=1.64755487 coord=0.02507685`.

No Stage2, SID export/admission, Stage3, or Stage4 was run. Ready for the separate second-stage authorization issue.
