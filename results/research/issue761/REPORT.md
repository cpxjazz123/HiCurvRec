# Issue #761 report — graphm3 v7 balanced kernel (implementation only)

## Diagnosis
| item | v5 #756 | v6 #759 | v7 | #579 |
|---|---:|---:|---:|---:|
| Stage3 hits | 2,296 | 2,273 | — | 2,366 |
| kernel min / mean / max | 0.4837 / 0.8912 / 1.0847 | 0.4847 / 0.9652 / 1.1975 | **0.8552 / 0.9908 / 1.1239** | 1.0001 / 1.0501 / 1.0941 |
| enhanced / damped | 9.89% / 90.11% | 47.61% / 52.39% | 47.61% / 52.39% | 100% / 0% |
| Stage2 L3 collision | 0.079016 | 0.074078 | — | n/a |

The graphm3 baseline L3 collision is already `0.0744–0.0752` (two #653 runs), so v5/v6's `0.074–0.079` is not a kernel anomaly. The failing factor is the 9× asymmetric decay on a sparse 146,894-edge triangle graph: v6 still cuts far edges to 0.4847 while #579 never decays below 1.0001.

## v7 mechanism
- Candidate `TIGER_2018_graphm3_geokernel_v7_rq`, copied from the frozen baseline; `model/*.py` byte-identical.
- Removed the wedge lookup and the softplus asymmetry. Balanced continuous map:
  `z=2(1−(D/q50)²)+0.5(1−mean r²)+0.2Σw(1−r²)`,
  `f=1.0·z/(1.0+|z|)`, `K=exp(g f)`.
- Same branch shares as v6 (47.6/52.4%) but the far tail only reaches `0.8552` instead of `0.4847`; mean `0.9908`.
- Zero curvature is bit-identical to `graphm3.build_arrays`; stable SVD retained; issue572 calibration unchanged.

## Target
- `results/research/issue761/graphm3_geokernel_v7_coords.npz`
- SHA-256 `7a56959f0c78dfb342d27e6234e0e16d260ad04b1deec93e7a0ed4def91c4a18`
- valid 7,852; kernel `0.855169–1.123861`, mean `0.990809`, enhanced `47.6058%`, damped `52.3942%`.

## Verification
- 50 tests passed (including crossing-zero continuity `<1e-5`, all-positive both branches, zero-curvature bit identity).
- `model/*.py` zero diff.
- Four-rank DDP kernel-target smoke: `DDP_OK world=4 loss=1.63443124 coord=0.01195318`.

No Stage2, SID export/admission, Stage3, or Stage4 was run.
