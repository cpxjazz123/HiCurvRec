## #675 freeze / admission — c=0 by the prescribed ORC map

- `INFRA_MODE=FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_sphericalquant_rq`, copied from `graphcoord/TIGER_2018_graphm3_rq`.
- Target unchanged: `results/research/issue488/motif_tri_coords.npz` (sha `25cc820c…`).
- **Critical measurement:** mean Ollivier–Ricci curvature over a deterministic 4,096-edge exact sample of the m3 motif graph is **−0.4487002** (positive share `0.0097656`). The issue's fixed map `c=clamp(κ̄/(1+κ̄),0,cmax)` therefore gives **c=0**; the spherical quantizer is a no-op relative to the frozen Euclidean path. This is recorded, not tuned.
- `c=0` path is bitwise the frozen `VQLayer`; spherical `exp/log`, geodesic assignment, radius maintenance and STE are implemented and tested at synthetic c>0.
- 53 tests pass; 5 spherical mutations; grad_check PASS (encoder/codebook/readout gradients); 4-rank DDP PASS.
- Stage2 `stage2_aabf1a59abf94d37a4866c13ac2e4581`: SID `5d3f3be7…`, collision `0.0821407`, layer `l3_collision 0.0821407`.
- Stage3 started; admission `allow=true`.
