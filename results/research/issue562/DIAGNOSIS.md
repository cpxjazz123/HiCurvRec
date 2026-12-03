# Issue #562 diagnosis — CurvQuantRQ

## Phenomenon
The #550/#555/#558/#560 line moves curvature into the external readout but L2 first
failures stay at 8,939 / 9,140 / 9,031 versus graphwedge 7,965; L1 improves (12,044 at
#558, 12,285 at #560), so the remaining regression is concentrated in the middle code.

## Competing hypotheses
| id | explanation | evidence | status |
|---|---|---|---|
| H25 | Euclidean codeword selection and `r-e` residual subtraction inside the quantizer are the missing curvature path; external readout curvature cannot repair the L2 partition. | #555/#558/#560 all use Euclidean RQ internals and all miss L2; L1/L3 gains show the readout is not inert | SUPPORTED |
| H26 | Endogenous four-block geodesic selection + Möbius residual recursion recovers L2 and passes gate A while retaining the #501 target. | Mechanism derivation; alpha=0 is exact Euclidean | UNTESTED |
| H27 | If internal curvature still misses L2, the limit is codebook capacity or the block-curvature parameterization. | Null alternative; #560 already had active prefix gradients | UNTESTED |

## Low-cost evidence
The diagnosis uses the closed #555/#558/#560 Stage3 analyses and their Stage2 quantisation
records; no retraining was used. The key separation is that adding more external losses
(#560) changed L2 by only -109 while total hits fell.

## Six pre-training questions
1. **Problem**: repair the L2 mid-scale partition by moving curvature into RQ selection
   and residual recursion.
2. **Evidence**: all external-readout variants regress L2 while L1/L3 improve; internal
   Euclidean selection is the common untested path.
3. **Mechanism**: exact four-block product-geodesic codeword distance and Möbius residual
   update, with four learnable signed curvatures initialized at zero.
4. **Difference vs #560**: the quantizer internals change; the #501 Euclidean target,
   readout, encoder/decoder, KMeans and hyperparameters stay frozen.
5. **Decision**: Stage3 hits vs graphwedge 2,451 and L2 first failures vs 7,965.
6. **Knowledge if it fails**: separates missing quantizer curvature from codebook capacity
   or block-curvature parameterization.

## Frozen protocol
Four-card Stage2, 1024/rank, global 4096, 1000 epochs, seed 42; Stage3 four ranks, 150
epochs, seed 42, beam 20; one formal run; no seeds/ablations/baseline retraining.
