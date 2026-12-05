# Issue #649 verdict: direct layer-2+ commitment gradient

## Mechanism

The admitted #632 scaled-hybrid reconstruction is restored unchanged.  In
`RQLayer.forward`, levels 2+ now report their commitment term with the
numerically identical hard residual but a direct encoder graph:
`e - sg(sum of previous cumulative hard codes)`.  The current level's target
code stays stop-gradient; the hard residual used for code selection and
reconstruction, the first-level commitment, all codebook terms, the beta
weights, the SID export and the disabled item-pair supervision are unchanged.

Mechanism checks (`tests/test_commitment_path.py`, 15 tests in the tree pass):

- per-level loss forward values, codebook parts and SID identical to the
  control flag;
- decoder value = hard Q and reconstruction VJP = the #632 parallel sum;
- the layer-2+ commitment VJP to the encoder equals the direct identity-path
  reference, and the control flag provably differs;
- no commitment gradient reaches the codebooks.

## Short control

Same weights, item order, init, optimiser and 1000-epoch LR schedule:

| epoch | control (#632 path) | direct |
|---|---|---|
| 1 | [250,250,251] qr 0.990 | [250,250,251] qr 0.990 |
| 15 | [62,110,177] qr 0.938 | [167,180,221] qr 0.946 |
| 30 | [24,41,100] qr 0.828 | [30,122,220] qr 0.970 |

The direct path improves L2/L3 occupancy and keeps `qr` near 1.0, so the
mechanism difference is verifiable on the real path.

## Formal Stage2

| item | value |
|---|---|
| run | `stage2_6a58ec6a341f4033adee1cc2f7740b0b` |
| SID sha256 | `146821500c87e6ba040e5063647013e1bcfce74cef676ad33f1f099482f47bf2` |
| levels [L1,L2,L3] | `[96, 120, 253]` |
| collision (exported SID) | **0.40375** |
| trainer final_collision | 0.40385 |
| gate | collision must be < 0.40 -> **GATE_REJECT** |
| Stage3 | not started (issue rule: no Stage3 when the gate fails) |

## Verdict

The commitment path change is implemented and verified, and it measurably
improves occupancy, but the formal SID remains just above the admission gate
(0.40375 vs 0.40).  Per the issue instruction, the failure is recorded and the
issue is closed; no same-version retrain is attempted.

Evidence: `results/research/issue649/short_control.json`,
`results/stage2_RQ-VAE/TIGER_2018_rot2_rq/stage2_metrics/146821500c87….json`;
mechanism commit `f0c9c8b`.
