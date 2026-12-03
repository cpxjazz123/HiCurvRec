# Issue #555 diagnosis — CurvAlignDiffRQ

## Phenomenon
#550/#553/#551 all fit a product constant-curvature manifold in the raw motif frame and
beat `c=0` in held-out raw distortion, but the Stage2 readout regressed the *Euclidean
standardised* `coords` with flat Huber. Re-evaluating the same #550 target in the isotropic
tangent frame gives `0.004835 -> 0.056029` (11.6x), #553 `0.006740 -> 0.078508` (11.6x),
#551 `0.006968 -> 0.078508` (11.3x); the same runs lose L1/first-failure mass
(visible as the Stage3 L1 regressions in #550/#553/#551).

## Competing hypotheses
| id | explanation | evidence | status |
|---|---|---|---|
| H16 | The Stage2 readout is two-sheeted: it fits the tangent `coords`, not the same product-geodesic geometry that produced `raw`, `c*`, `s*`. A same-manifold geodesic Huber readout removes the 8-11x isotropic rebound and recovers L1. | #550/#553/#551 `curvdiff_stats.json`; issue #555 audit table. | REFUTED: 2,378 vs graphwedge 2,451 (−73), despite L1 first failures −472 |
| H17 | The geodesic readout changes only the readout metric, not the SID assignment; Stage3 therefore stays at/below graphwedge 2,451. | Null alternative. | SUPPORTED: 2,378 ≤ 2,451; 408 gained / 481 lost |
| H18 | The frozen `c*`/`s*` are enough; learning curvature during Stage2 would be noisy and is unnecessary. | #550 raw gate; no Stage2 curvature learning in baseline. | REFUTED: stable frozen metric but −73 vs graphwedge |

## Six pre-training questions
1. **Problem**: remove the tangent-frame distortion rebound between the manifold target and the
   Stage2 RQ readout, and test whether it recovers the L1 first-failure loss.
2. **Evidence**: raw adaptive distortion beats `c=0` in all three motifs, but the isotropic
   tangent frame loses by 8-11x; Stage3 L1 first failures are the largest bucket.
3. **Mechanism**: `head(q)` and `raw` are both points in the same origin tangent space, so
   `D_{c*,s*}(head(q), raw)/sqrt(32)` is the exact product-geodesic residual; Huber on that
   distance is minimized instead of the flat coordinate Huber.
4. **Substantive difference vs prior**: only the readout loss/metric changes; encoder, RQ layers,
   Euclidean argmin/Sinkhorn, decoder, STE, KMeans seed and all frozen hyperparameters are
   untouched; `c*`/`s*` are frozen target geometry, not learned.
5. **Decision metric**: Stage3 hits vs graphwedge `2,451`; gate A needs `>= 2,481` (+30).
   Secondary: L1/L2/L3/4th first failures, conditional survival, `er`, and the target
   raw/isotropic audit.
6. **Knowledge if it fails**: separates "geometry-aware readout" from "better SID assignment";
   a null/negative result means the 8-11x frame rebound is not the binding constraint.

## Low-cost checks before Stage2
- `GeoTarget` loads `raw/c*/s*` and proves masked raw is zero, input hashes and coverage.
- Gradcheck the geodesic loss through `head(q)` and `q` for negative/zero/positive blocks;
  zero-curvature equivalence; synthetic tree/sphere probes; four-rank smoke.
