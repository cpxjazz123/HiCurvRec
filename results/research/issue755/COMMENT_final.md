## #755 — implementation complete, no training

graphm3 v5 is implemented from the frozen baseline with the #751 amplitude map and stable-SVD builder reused unchanged. Only `graphm3.triangle_adjacency` and the issue572 calibration were substituted; no Jaccard/graph-curvature term, no refit, no motif branch, no double-kernel product, no `+1` head.

- `model/*.py` zero diff.
- Target `0d2325fb…`; 7,852 valid; kernel `0.483652–1.084676`, mean `0.891206`, enhanced `9.8942%` / damped `90.1058%`.
- 49 tests passed, including bit-identical zero-curvature target, sign inversion, target hash, stable-SVD perturbation, and model identity.
- 4-rank gloo DDP kernel-target smoke: `DDP_OK world=4 loss=1.63439965 coord=0.01192170`.

No Stage2, SID export/admission, Stage3, or Stage4 was run. Ready for the separate second-stage authorization issue.
