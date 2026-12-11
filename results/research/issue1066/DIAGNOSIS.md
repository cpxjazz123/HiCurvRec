# Issue #1066 diagnosis

## Inherited failure

#1065 v27: full 1,904 vs Phase 1 2,136 and v26 2,072; L3|L2 0.6501 vs 0.7471.
The joint-training L3 cost bias reduced L1/L2 relative to v26 (L1 -573, L2 -331)
even though their code paths were unchanged.

## Competing explanations

| id | explanation | status |
|---|---|---|
| H1 | A post-hoc L3 calibration can change only L3 without perturbing the v26 L1/L2 training trajectory. | UNTESTED (implementation) |
| H2 | The remaining L3 loss is not a code-selection problem; post-hoc code remapping is neutral or harmful. | UNTESTED |
| H0 | Any L3 change is neutral. | UNTESTED |

## Six questions

1. **Problem:** fix L3 refinement without repeating v27's joint-training disturbance.
2. **Evidence:** v27 shows a joint L3 cost bias changes the whole SID trajectory;
   the L1/L2 paths need to remain frozen.
3. **Mechanism:** post-hoc L3 code remapping inside fixed L2 buckets using frozen
   target centroids and graph-neighbour context.
4. **Difference:** no training-time L3 cost, no model change; L1/L2 tokens are fixed.
5. **Metric:** implementation checks here; later Stage3 full/L3|L2.
6. **Knowledge if it fails:** distinguishes an L3 code-selection fix from a
   capacity/data-order problem.
