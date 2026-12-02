# Issue #456 contract

- Mode: `FROZEN` — the issue authorizes a candidate mechanism and its dedicated
  tests only; it explicitly does not authorize training, analysis, or new public
  infrastructure.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphtri_rq`, copied file-for-file from
  `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`.
- Mechanism: only the first-level RQ assignment cost receives a stop-gradient
  code bias from triangle-closure intensity `tau`; `eta = 0.01` fixed.
- Preserve: GraphCoord encoder/decoder, coordinate readout and ramp, Sinkhorn
  constants, code lengths/budgets, collision extension and evaluation.
- No training, no Stage3, no re-training of a baseline.

## Targeted root cause

The #163 graphcoord run is behind the behavior baseline mainly in L1 entry
(6536 vs 7107; 18,236 test rows first drop at L1), while its conditional L2/L3
are higher. The untested hypothesis is that the L1 assignment cost has no local
topology signal.

## Causal path

`undirected` training graph -> per-item triangle closure `tau` -> current
first-level soft assignment `pi` -> code-side `bias_k` -> first-level cost ->
first-level hard code -> residual passed to levels 2/3.

## Falsifiable predictions

1. `tau` is finite in [0,1], masked for degree < 2, and not a pure degree proxy
   (nonzero within-degree-bucket variance).
2. `eta = 0` reproduces the baseline first-level cost, tokens and SID exactly.
3. `eta > 0` changes the first-level cost/tokens with finite values and leaves
   the second/third Sinkhorn configuration unchanged.
4. Masked samples never contribute to `mass_k`; zero-mass codes produce a
   zero, finite bias.

## Acceptance metrics

Code acceptance only: known-answer tau tests, degree-bucket report, zero-eta
bitwise agreement, nonzero-eta finite/gradient checks, mask/zero-mass behavior,
and a recorded tau/bias fingerprint. No Recall claim is made here.
