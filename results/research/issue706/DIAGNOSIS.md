# Issue #706 diagnosis

## Observation

The calibrated ffl baseline is 2,324 and the gate is 2,354. The best existing
expert (#683) is 2,321, 33 below. Real SVD direction embeddings are insufficient.

## Competing explanations

- H1: a Hermitian magnetic Laplacian with q=0.25 encodes directed phase more
  completely than SVD; a learned curvature + gate can add it without breaking T0.
- H0: the remaining 33 hits are outside this target family; the gate will be
  active but the Stage3 result stays below 2,354.

## Evidence

- q=0.25 on a directed 3-cycle changes the spectrum from the symmetric case.
- A same-degree orientation reversal changes the complex embedding.
- Magnetic eigenvectors are localised; per-dimension standardisation is clipped
  to [-5,5] to keep the frozen Huber term finite.

## Six pre-training questions

1. Problem: ffl experts remain 33 hits short of the calibrated gate.
2. Evidence: real SVD direction features have already failed; directed phase is
   the missing order.
3. Mechanism: phase enters the Hermitian connection, changes eigenvectors and
   the gated/curved target.
4. Difference: complex phase + learned curvature, not another real SVD.
5. Metric: Stage3 hits > 2,354 with alpha>0 and c!=0.
6. If negative: whether the localised magnetic spectrum is the limiting factor.

## Uncertainty

Alpha is initialised at the clamp boundary. If its gradient is negative it can
remain 0; the run then reports mechanism-not-activated rather than a scientific
negative.
