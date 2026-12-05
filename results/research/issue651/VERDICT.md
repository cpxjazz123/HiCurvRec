# Issue #651 verdict: L2-only direct commitment

## Mechanism

The admitted #632 scaled-hybrid reconstruction is unchanged.  In
`RQLayer.forward`, only L2 (0-indexed level 1) uses the direct commitment
encoder graph `e - sg(previous cumulative hard codes)`; L3 restores the #632
per-level residual backprop.  The #632 (empty set) and #649 ({1,2}) paths are
reproducible from the same code.

Mechanism checks (`tests/test_commitment_path.py`, 14 tree tests pass):

- per-level loss forward values and SID identical across the three modes;
- decoder value = hard Q and reconstruction VJP = the #632 parallel sum;
- L2 commitment VJP equals the direct identity reference; L3 in the L2-only
  mode equals the #632 control's L3 VJP, while the #649 both-levels mode
  differs;
- no commitment gradient reaches the codebooks.

## Short control

| epoch | control #632 | both #649 | L2-only #651 |
|---|---|---|---|
| 15 | [61,124,170] qr 1.019 | [173,182,216] qr 0.946 | [118,167,204] qr 0.955 |
| 30 | [28,50,94] qr 0.851 | [24,130,220] qr 0.973 | [27,80,186] qr 0.940 |

The L2-only path is intermediate between the control and the both-levels
variant, so the two layers' contributions are now separated.

## Formal Stage2

| item | value |
|---|---|
| run | `stage2_dec53d9fb47f44c1b23916e9bcc86f2f` |
| SID sha256 | `be32a1fb9ab80cc11e783c8b495b36d7adc3fc7c616a414eac46b945b879c925` |
| levels [L1,L2,L3] | `[80, 100, 254]` |
| collision (exported SID) | **0.42139** |
| trainer final_collision | 0.42129 |
| gate | collision must be < 0.40 -> **GATE_REJECT** |
| Stage3 | not started |

## Verdict

Separating the two commitment layers is measurable and produces the expected
intermediate occupancy, but the formal SID is above the gate (0.42139) and is
worse than #649 (0.40375).  Per the issue instruction, the failure is recorded
and the issue is closed; no same-version retrain.

Evidence: `results/research/issue651/short_control.json`,
`results/stage2_RQ-VAE/TIGER_2018_rot2_rq/stage2_metrics/be32a1fb….json`;
mechanism commit `63d7080`.
