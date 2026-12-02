# Issue #524 diagnosis — keep the Euclidean decoder and bend only the latent chart

## Evidence from the five previous generations
The best curvature runs (#517 2,380; #523 2,316) beat `graphm3` on L1 (12,560 / 13,372)
and L2 but lose at L3: bending the decoder/readout forces the L3 residual to absorb the
nonlinear distortion, while Euclidean `graphm3` keeps 3,236 L3 survivors and 768
fourth-level collisions. The native RQ and decoder are the invariant that no previous
generation preserved on both sides.

## Competing hypotheses
H1: an exact involutive chart around the *unchanged* Euclidean RQ+decoder, with
energy-preserving per-part curvature, keeps the L1/L2 geometry gain while restoring L3
(prediction: > 2,468 hits).
H2: the chart is still a distortion the L3 residual cannot tolerate; the result stays
<= 2,468 with no L3 recovery.
H3: the gain of #517/#523 came from the bent decoder, not from latent curvature; an
involutive latent chart alone will not reproduce the L1 gain.

## Six questions
1. Root cause: previous mechanisms bent the decoder/readout, so L3 paid the distortion;
   the latent was never wrapped by an invertible energy-preserving chart.
2. Why now: #523 is the cleanest negative and its L1/L2 gains plus L3 collapse localise
   the conflict to the decoder-side curvature.
3. Mechanism: radial `psi_c` product chart (C^1 at zero), frozen reference grids,
   per-part energy normalisation, exact inverse before the native decoder.
4. Prediction: with a correct chart the L3 survivors stay at graphm3's level and the
   coarse-layer gain survives; otherwise H2.
5. Refutation: a chart rank divergence, non-invertibility or energy drift.
6. Knowledge: separates decoder-side curvature from latent-chart curvature.
