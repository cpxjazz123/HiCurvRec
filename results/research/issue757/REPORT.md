# Issue #757 report — graphm3 v6 analytic kernel (no training)

## Diagnosis
| item | v5 graphm3 (#756) | #579 graphm3 |
|---|---:|---:|
| Stage3 hits | 2,296 | 2,366 |
| kernel min / mean / max | 0.4837 / 0.8912 / 1.0847 | 1.00006 / 1.05006 / 1.09407 |
| enhanced share | 9.8942% | 100% |
| damped share | 90.1058% | 0% |
| L3 collision | 0.079016 | — |

The v5 wedge-fitted 257-knot map was inappropriate for all-positive graphm3 curvature: 90.1% of triangle edges were damped, while #579 enhances every edge. That over-sparsified the triangle graph and coincides with the L3 collision rise.

## v6 implementation
- Candidate `TIGER_2018_graphm3_geokernel_v6_rq`, from `graphcoord/TIGER_2018_graphm3_rq`; `model/*.py` byte-identical.
- **No amplitude-map file or lookup.** Analytic formula:
  - `z = 2(1−(D/q50)²) + 0.5(1−mean r²) + 0.2Σw(1−r²)`;
  - `p=max(softplus(z)−ln2,0)`, `n=softplus(−z)−ln2`;
  - `decay=1` only if negative-curvature mass >0, else 0;
  - `f=0.5 tanh(p/0.5) − decay·4.5 tanh(n/4.5)`, `K=exp(g f)`.
- Stable-SVD `graphcoord.py`/`zero_diag.py` retained; issue572 calibration unchanged.

## Target
- `results/research/issue757/graphm3_geokernel_v6_coords.npz`
- SHA-256 `5f290f25145f5532198ee0ce9d0af88ee98e175007e8ff5f91b7d36db724b6e9`
- valid 7,852; kernel `1.0–1.083732`, mean `1.026913`, enhanced `47.6058%`, damped `0%`.
- No wedge lookup dependency.

## Verification
- 49 tests passed.
- Zero-curvature branch bit-identical to `graphm3.build_arrays`.
- All-positive branch has no decay (`K>=1`); mixed-sign branch is positive/finite.
- Target hash, stable-SVD perturbation, model byte identity.
- Four-rank gloo DDP kernel-target smoke: `DDP_OK world=4 loss=1.63445818 coord=0.01198014`.

No training, SID export/admission, Stage3, or Stage4 was run. Ready for the separate second-stage authorization.
