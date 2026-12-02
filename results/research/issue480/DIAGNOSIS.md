# Issue #480 diagnosis

## Root cause from #479

`#479` is the first graph-structure candidate with a completed Stage2/Stage3/Stage4 chain.
Its same-run trace had:

- first failure L1 12,347 rows; L2 8,189; L3 1,028; full SID 3,208;
- only 0.4% of L1 first failures had the true L1 code in rank<20 (median rank 60/256);
- L2/L3 first failures were mostly rank<20 (69–78% / 98%+), so they are pushed out by the
  accumulated beam rather than missing locally;
- graphhub's net loss against R2 163 was not in its L2 action surface: it lost 81 L2-first
  rows and 0.0081 conditional L2, while gaining L1-first rows and SID-class rows.

`H1` (refuted, inherited): a parent-group L2 split improves Recall. `H2` (supported): the
L2 split changes the centers without changing the protocol. `H3` (open): a true L1 ranking
failure is the next actionable surface.

## Competing explanations for the L1 failure

| hypothesis | evidence | status |
|---|---|---|
| L1 codebook rows are semantically mixed because a cluster's induced graph is disconnected, so many items lack a connected backbone. | #480 asks for skeleton/anchor initialization; #479 trace gives L1 rank<20 0.4%. | UNTESTED |
| L1 failure is a model-capacity or training-budget effect, not initialization. | no current probe separates initialization from capacity; frozen protocol forbids additional tuning. | UNTESTED |
| L1 failure is caused by the L2/L3 accumulated beam, not by L1. | L2/L3 first failures are mostly local, but L1 first failures are true ordering failures. | INCONCLUSIVE |

The mechanism is deliberately restricted to L1 initialization, so the experiment can
distinguish "L1 initialization" from "loss/training" for the local ranking surface.

## Six pre-training answers

1. **Problem**: true L1 target ranking is the largest first-failure class.
2. **Evidence**: #479 decode trace, 12,347 L1 first failures and 0.4% rank<20.
3. **Why this mechanism**: a connected skeleton and high-degree anchors make each L1
   cluster's initial center set cover graph-connected regions instead of one centroid that
   crosses disconnected pieces.
4. **Difference from prior work**: #456/#463/#465/#471 adjusted assignments/bias; this
   changes the L1 center *initialization* using the induced training graph.
5. **Metric**: Stage3 `test_R@10` versus `0.1035846923946391`, plus L1 first-failure,
   conditional L2/L3, and SID metrics.
6. **Knowledge if it fails**: whether L1 initialization affects the L1 ordering surface;
   a negative result narrows the next intervention to the training/loss path, not the
   codebook assignment.

## Engineering findings

- The copied baseline's four-rank `__main__` returned for torchrun children without calling
  `main()`. Fixed by calling `main()` on child ranks; the no-op launch produced no artifacts
  and is not counted as a formal run.
- The graphbone initialization is CPU-computed and broadcast to all ranks; only the L1 table
  is replaced, then L2/L3 use the baseline `init_codebook` calls.
- The full-data smoke receipt shows 6 backbone codes and 224 `no_backbone`; this is a
  measured property of the frozen graph and the baseline KMeans partition, not a fallback
  chosen by score.
- No public admission threshold or frozen Stage2/Stage3 recipe was changed.
