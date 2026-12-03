# Issue #560 diagnosis — HierCurvPrefixRQ

## Phenomenon
The #558 audit is fault-free but its Stage3 decomposition is 2,317 hits / R@10
0.093533, −134 vs graphwedge. L1 first failures are the best seen (12,044, −763 vs
graphwedge) and L3 is better (598, −289), but L2 first failures are 9,140 (+1,175) and
`L2|L1` stays at 0.2819. #555 has the same shape (8,939 L2 failures; 0.2813) with rank
blow-up; #558 fixed rank (`10.48→3.07`) but not L2.

## Competing hypotheses
| id | explanation | evidence | status |
|---|---|---|---|
| H22 | The whole #550/#555/#558 family supervises only `s3`; `s2=q1+q2` has no geometric target and the L2 codebook partitions an unsupervised residual. | #558 Stage2/Stage3: L2 +1,175; all prior mechanisms apply the readout to `s3` only | SUPPORTED |
| H23 | Convex shared-head supervision of `s1/s2/s3` forces a coarse-to-fine geodesic trajectory and recovers L2 while preserving L1/L3. | Mechanism derivation; `pi=(0.15,0.35,0.50)` | UNTESTED |
| H24 | If prefixes are supervised but L2 still fails, the limit is codebook/assignment capacity or geometry, not missing prefix supervision. | Null alternative; #558 rank/quant diagnostics already healthy | UNTESTED |

## Low-cost evidence before training
The diagnosis reuses the closed #555/#558 artifacts: Stage3 analysis for the layer
decomposition, Stage2 metrics for quantisation/rank, and the candidate source audit. No
retraining was used for diagnosis.

## Six pre-training questions
1. **Problem**: eliminate the unsupervised middle-prefix `s2` and recover L2.
2. **Evidence**: #558 L2 first failures 9,140 vs graphwedge 7,965 while L1/L3 improve;
   #558's loss depends only on the final quantized vector.
3. **Mechanism**: expose `s1/s2/s3` and apply the same block-RMS-locked geodesic Huber to
   each with fixed convex weights; no new parameters.
4. **Difference vs #558**: only the prefix supervision path and the prefix API change;
   geometry, encoder/RQ assignment, readout head, target, hyperparameters and evaluation
   stay frozen.
5. **Decision**: Stage3 hits vs graphwedge 2,451, gate A >= 2,481; L2 first failures and
   L2|L1 are the mechanism-level probes.
6. **Knowledge if it fails**: distinguishes missing prefix supervision from hard-code
   capacity/geometry; a failure with nonzero prefix gradients points to the latter.

## Frozen protocol
Four-card Stage2, 1024/rank, global 4096, 1000 epochs, seed 42; Stage3 four ranks, 150
epochs, seed 42, beam 20; one formal run, no seed/ablation/baseline retraining.
