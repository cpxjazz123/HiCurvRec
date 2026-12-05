# Issue #705 diagnosis

## Observation

#700 calibrated the frozen ffl baseline with three full reruns: 2,307 / 2,206 /
2,324, so `baseline_ref=2,324` and `S(ffl)=2,354`. The best existing ffl expert
(#683) is 2,321, 33 below the new threshold; #685 and #665 are lower.

## Competing explanations

- H1: the real symmetric FFL diffusion discards the forward direction's phase;
  a Hermitian magnetic Laplacian with fixed nonzero flux supplies a signal that
  real FFL coordinates cannot represent, raising the Stage3 ceiling.
- H0 (null): the ffl family's remaining gap is mechanism-independent noise or a
  Stage3 capacity limit; a complex target will not exceed 2,354.

## Low-cost evidence

- #700 measured ffl run-to-run span 118, so the 33-hit gap is not obviously noise
  but is within the family's observed variation.
- The directed forward graph is available and hash-bound; a dense 2-node/3-node
  check shows the magnetic phase changes the spectrum of a directed 3-cycle
  from {0,3,3} to {2-sqrt3, 2, 2+sqrt3}.
- The real graph's magnetic eigenvectors are available without training; the
  embedding computation is deterministic in the fixed `v0=ones`.

## Six pre-training questions

1. Problem: all ffl experts fail the calibrated S=2,354.
2. Evidence this is the cause: real FFL target is symmetric and cannot encode
   directed phase; the directed graph is available.
3. Why the mechanism acts: phases enter the Hermitian connection, change the
   Laplacian eigenvectors, and those coordinates replace the target in the same
   assignment/loss path.
4. Difference: real FFL diffusion vs explicit complex magnetic eigenvectors;
   no change to codebooks or Sinkhorn.
5. Metric: Stage3 hits > 2,354.
6. Knowledge if negative: whether a complex phase target can move the ffl
   ceiling, or whether the remaining gap is outside this supervision family.

## Remaining uncertainty

The magnetic Laplacian on a noisy real graph can localise eigenvectors; the
fixed `alpha=1.0` deliberately avoids tuning but may over-weight localised
components. A negative result is still informative for the ffl family.
