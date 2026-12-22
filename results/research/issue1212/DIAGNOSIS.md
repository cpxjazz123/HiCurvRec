# Issue #1212 diagnosis

## Failure to address

Historical RQ2 single-motif runs used old RQ-VAE codebooks with severe low-level dead-code collapse; #1210 proved periodic dead-code revival reaches 256/256/256 on the no-structure TIGER baseline. The question is whether the four original RQ2 single-motif structural supervise values remain valid when trained under the same improved quantization mechanism.

## Competing explanations / hypotheses

- H1212-1: The old per-layer collapse was a quantization/framework artifact rather than a property of the motif targets; under identical revival all four structural groups should reach the public gate while preserving distinct target semantics. Evidence: target hashes/digests match original RQ2 constants and all target rows pass loader invariants (`UNIT_NORM`, coverage 9885/9922, 9883/9922, 9416/9922); #1210 no-structure run already reached 256/256/256.
- H1212-0: Different structural targets could still induce different codebook occupancy; gate results need independent measurement per arm.
- Out of scope: new fusion/quantization mechanisms, warm-start from old runs, or tuning per arm.

## Pre-training controls

- `config/train_config.json` byte-identical across all four candidates and #1210 (`00ed04f4...`), including `POOLING` none.
- Targets loaded through original per-variant `motifgraphsid.py`; sha256 and content digest checked at import/load.
- Unit tests: 17 per tree, covering target binding, hard-quantization cumulative tensor, structural loss gradient to readout and encoder, revival behavior, DDP readout test, math tests.
