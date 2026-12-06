# Issue #765 report — graphrecip v7 implementation (no training)

## Implementation
- Candidate `TIGER_2018_graphrecip_geokernel_v7_rq`, copied from the frozen baseline; `model/*.py` byte-identical (`model_diff=[]`).
- Frozen #761 balanced continuous kernel reused unchanged: `z=2(1−(D/q50)²)+0.5(1−mean r²)+0.2Σw(1−r²)`, `f=z/(1+|z|)`, `K=exp(g f)`.
- Only `graphrecip.reciprocal_adjacency` and the issue729 mixed-sign calibration changed.
- No amplitude-map lookup, no Jaccard/graph-curvature term, no binary sign gate, no motif branch, no double-kernel product, no `+1` head.

## Target
- Path `results/research/issue765/graphrecip_geokernel_v7_coords.npz`
- SHA-256 `99ff7b9fdb2f78513c60f13b09a9c43b694ad8f62751c1b62add566221cf7022`
- valid 2,052; kernel `0.650967–1.405704`, mean `0.947582`, enhanced `41.3918%`, damped `58.6082%`.
- Calibration `c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`.

## Verification
- 43 tests passed.
- Zero curvature bit-identical to `graphrecip.build_arrays` on a reciprocal test graph.
- Crossing-zero curvature continuity `<1e-5`; mixed-sign kernel positive/finite and both branches present.
- Target hash, stable-SVD perturbation, model byte identity.
- Four-rank gloo DDP kernel-target smoke: `DDP_OK world=4 loss=1.63216019 coord=0.00968219`.

No Stage2, SID export/admission, Stage3, or Stage4 was run.
