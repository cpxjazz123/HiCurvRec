# Issue #397 - neighbourhood-transport curvature supervision

## Observation

GraphHyp R2 169 and GraphCoord R2 163 align on the same 24,772 test rows. GraphCoord-only hits 442,
GraphHyp-only 432; GraphCoord-only rows first drop at L1 28, L2 190, L3 51, final beam 14, and 159
survive as complete SIDs but miss the item Top-10. L2 is the largest first-drop group.

## Competing explanations

| id | explanation | status | evidence |
|---|---|---|---|
| H1 | The coordinate readout captures metric position but not neighbourhood transport, so L2 codes separate neighbours that the graph keeps close. | SUPPORTED | #394 per-row first-drop table; L2 dominant. |
| H2 | The remaining gap is numeric (pre-#396 gradients). | INCONCLUSIVE | #396 fixed gradients but no post-fix formal score; no evidence it changes ranking. |
| H3 | Curvature supervision conflict with the 0.02 coordinate cap. | UNTESTED | This issue splits caps 0.015/0.005. |

## Six pre-training questions

1. Problem: GraphCoord-only hits are lost mainly at L2, not at the final beam.
2. Evidence: 190 of 442 GraphCoord-only rows first drop at L2 on the same trajectory.
3. Mechanism: per-item truncated Ollivier-Ricci signatures computed only from the frozen training graph,
   read out from the same hard-quantized vector with a separate 2-d head.
4. Difference: a graph-transport target orthogonal to the 32-d diffusion coordinate; no paired loss,
   no hyperbolic readout, no public quantizer change.
5. Metric: Stage3 Recall@10 against GraphCoord 0.102939 and GraphHyp 0.102535; signature validity,
   solver optimality, truncation/tie determinism and dual-head audit.
6. If it fails: curvature readout does not carry the missing L2 neighbour information; H1 becomes
   REFUTED for this aggregation and no repeat without a new curvature definition.
