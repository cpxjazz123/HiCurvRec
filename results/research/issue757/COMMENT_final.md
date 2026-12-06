## #757 — analytic v6 implementation complete, no training

Diagnosis: v5 damped **90.1%** of graphm3 triangle edges; #579 enhances **100%** (kernel mean `1.0501`). The wedge-fitted 257-knot map was the structural mismatch.

v6 removes the lookup entirely and uses an analytic motif-adaptive kernel. For all-positive graphm3 curvature the decay branch is disabled: target kernel `1.0–1.083732`, mean `1.026913`, enhanced `47.6058%`, damped `0%`. Zero curvature remains bit-identical to `graphm3.build_arrays`.

- `model/*.py` zero diff; stable-SVD retained; issue572 calibration unchanged.
- Target `5f290f25…`; 7,852 valid.
- 49 tests passed; 4-rank DDP kernel smoke `DDP_OK world=4 loss=1.63445818 coord=0.01198014`.
- No amplitude-map dependency, no Jaccard/graph curvature, no motif branch, no double-kernel product, no `+1` head.

No Stage2/SID/Stage3/Stage4 was run. Ready for the separate second-stage authorization.
