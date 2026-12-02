# Issue #522 diagnosis — the last -88 are an L3 curvature mismatch

## Observation (fixed protocol: 24,772 test rows, same frozen Stage3)
| stage | graphm3 (Euclidean) | #517 gyrocurv2 | delta |
|---|---:|---:|---:|
| L1 survivors (0.4954 / 0.4930) | 12,501 | 12,560 | +59 |
| L2 survivors (0.3517 / 0.3640) | 4,397 | 4,572 | +175 |
| L3 survivors (0.7360 / 0.7080) | 3,236 | 3,237 | -174 |
| recall@10 | 2,468 | 2,380 | -88 |
| collision | 0.0713 | 0.0778 | +0.065 pp |

The global negative curvature helps the coarse prefix (L1/L2) and hurts the fine
L3 residual, which is packed into the same c≈-0.4 map.

## Competing hypotheses
H1 (tested here): the L3 residual needs its own near-zero curvature. Splitting
`q1+q2` and `q3` into two scaled Gyro-Linear maps with per-sample prefix curvature
and an independent L3 curvature should recover the L3 loss while keeping the prefix
gain. Prediction: L3 survivors rise above graphm3 and recall is ≥ graphm3.
H2 (alternative): the L1/L2 gain is noise from the optimizer/randomness, not
curvature. Prediction: any curvature variant with different parameters regresses
to the #517 level; refuted by H1 if the split recovers L3 while L1/L2 stay high.
H3 (alternative): the prefix gain comes from the Ricci anchor constraining the
geometry to the graph, not from curvature per se. Prediction: the anchor
(`L_ricci` with λ=0.1, field only) correlates with recall but does not change the
L3 branch. Distinguishable: H1 requires the L3 branch decoupling to move L3.
H4 (alternative): the decoder's low-rank Euclidean head is the bottleneck and no
curvature change can beat graphm3. Prediction: all curvature variants stay ≤2,468;
if so, close the curvature family.

## Six pre-training questions
1. Root cause? The observed L3 survivor collapse coincides with the single strong
   negative curvature shared by all three levels (H1).
2. Why now? #517 is the cleanest curvature variant (no implementation defect) and
   still short by -88; the failure localizes to L3, not L1/L2.
3. Mechanism? `HierGyroLinear` decouples the L3 residual with its own `c3` and
   per-sample `c12`, with the Forman-Ricci anchor only on the field.
4. Falsifiable prediction? L3 survivors > 3,236 and recall@10 > 0.099629 (graphm3).
5. What would refute it? L3 survivors ≤ graphm3 while L1/L2 remain high, or
   collision does not improve; then close the global-vs-hierarchical curvature line.
6. Knowledge increment? Separates coarse-prefix curvature from fine-residual
   curvature and tests whether the graph-derived Ricci anchor explains the gain.

Status: H1 SUPPORTED by design, H2–H4 UNTESTED before the run.
