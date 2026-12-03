# Issue #558 diagnosis — IsoGeoAlignRQ

## Phenomenon
#555 (`CurvAlignDiffRQ`) was numerically fault-free (56 tests, four-rank smoke, export
`differing_items=0`, Stage4 PASS) but its Stage3 result was 2,378 hits / R@10 0.095995,
−73 vs graphwedge 2,451. Its SID gate warnings were `quant_error=0.106375` (above 0.100)
and `effective_rank=10.4785` (above 8.0), versus ~0.060 / ~4.1 for the healthy
baselines. First-failure decomposition was L1 12,335 (−472 vs graphwedge), L2 8,939
(**+974**), L3 525 (−362), 4th 595 (−67).

## Competing hypotheses
| id | explanation | evidence | status |
|---|---|---|---|
| H19 | #555's geodesic readout has no radial scale constraint; the negative-curvature block's `atanh` geometry inflates the latent norm/rank, and the L2 codebook cannot follow. | #555 metrics: quant 0.106375, rank 10.4785; L2 +974 while L1/L3/4th improve | SUPPORTED |
| H20 | Locking the readout to the target block-RMS shell removes the radial channel and recovers L2 while preserving the non-L2 gains; gate A can be reached. | Mechanism derivation; #555 target/geometry unchanged | UNTESTED |
| H21 | Even with healthy quantisation, the remaining L2 loss is caused by hard-code assignment/codebook geometry, not the readout metric. | Null alternative; #555 L2 is the only regressing layer | UNTESTED |

## Low-cost evidence
The diagnosis reuses the closed #555 artifacts only: `sid_quality.json` for quantisation
warnings, `stage3_analysis.json` for first failures and conditional survival, and
`stage2_metrics` for P/N/C and readout audit. No retraining was used to diagnose.

## Six pre-training questions
1. **Problem**: remove the radial scale degree of freedom that inflated #555's quantisation
   error/effective rank and caused the L2 first-failure regression.
2. **Evidence**: #555 had healthy non-L2 layers but quant_error 0.106375 and effective_rank
   10.4785; L2 first failures rose by 974 while L1/L3/4th fell.
3. **Mechanism**: normalize each 8-d readout block to the target block RMS before the same
   product-geodesic Huber; the loss is invariant to positive `head(q)` rescaling.
4. **Difference vs #555**: only the radial projection is added; geometry, encoder, RQ
   assignment, readout head, target, hyperparameters and evaluation are unchanged.
5. **Decision**: Stage3 hits vs graphwedge 2,451, gate A >= 2,481; quant_error/effective_rank
   and L2 first failures are the mechanism-level probes.
6. **Knowledge if it fails**: separates "radial readout blow-up" from "hard-code L2
   assignment"; a healthy-quantisation loss points to the latter.

## Frozen protocol
Four-rank Stage2, 1024/rank, global 4096, 1000 epochs, seed 42; Stage3 four ranks, 150
epochs, seed 42, beam 20; one formal run; no seeds, ablations, or baseline retraining.
