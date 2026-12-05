# Issue #652 verdict: L3-only direct commitment

## Mechanism

The admitted #632 scaled-hybrid reconstruction is unchanged.  In
`RQLayer.forward`, only L3 (0-indexed level 2) uses the direct commitment
encoder graph `e - sg(previous cumulative hard codes)`; L2 restores the #632
per-level residual backprop.  The #632 (empty), #649 ({1,2}) and #651 ({1})
paths are reproducible from the same code.

Mechanism checks (`tests/test_commitment_path.py`, 14 tree tests pass):

- per-level loss forward values and SID identical across the four modes;
- decoder value = hard Q and reconstruction VJP = the #632 parallel sum;
- L3 commitment VJP equals the direct identity reference; L2 in the L3-only
  mode equals the #632 control's L2 VJP, while the #649 both-levels mode
  differs;
- no commitment gradient reaches the codebooks.

## Short control

| epoch | control #632 | both #649 | L2-only #651 | L3-only #652 |
|---|---|---|---|---|
| 15 | [61,124,170] qr 1.019 | [173,182,216] qr 0.946 | [118,167,204] qr 0.955 | [112,159,206] qr 0.965 |
| 30 | [28,50,94] qr 0.851 | [24,130,220] qr 0.973 | [27,80,186] qr 0.940 | [29,71,184] qr 0.934 |

## Formal Stage2

| item | value |
|---|---|
| run | `stage2_4b80bd3ea3cf46f5a3aab40eb89d4a69` |
| SID sha256 | `e3fd5e1976b1f60fe06faadb88d32c238d7e9f8414025dcf60356c9d15e30064` |
| levels [L1,L2,L3] | `[91, 110, 256]` |
| collision (exported SID) | **0.47299** |
| trainer final_collision | 0.47319 |
| gate | collision must be < 0.40 -> **GATE_REJECT** |
| Stage3 | not started |

## Verdict

L3-only direct commitment is worse than both-levels (0.40375) and L2-only
(0.42139): the coarse L2 direct path carries the useful part of the effect.
The formal SID is above the gate, so the failure is recorded and the issue is
closed; no same-version retrain.

Evidence: `results/research/issue652/short_control.json`,
`results/stage2_RQ-VAE/TIGER_2018_rot2_rq/stage2_metrics/e3fd5e19….json`;
mechanism commit `f9f8752`.
