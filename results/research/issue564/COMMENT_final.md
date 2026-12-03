## #564 closed — GeoQuantRQ rejected at the SID gate

The implementation is fault-free: 44 tests, four-rank `token_consistent=True`,
and a complete 1000-epoch four-card run with exit `0`.  The mandatory gate then
rejected the export:

| quantity | value |
|---|---:|
| SID SHA256 | `0c71f819...3353ba` |
| three-level collision | `0.8538601088490224` (limit `0.40`) |
| L1 / L2 / L3 unique | `2 / 100 / 211` |
| raw unique SIDs | `1450 / 9,922` |
| L1 hard ER | `1.0415203656` |
| L1 positive / negative rate | `0.5360487647 / 0.5146791003` |

The zero-curvature 100-epoch warmup and frozen `c*` ran exactly as specified:
`c_eff = 0` at initialization, `0.5c*` at epoch 50, and `c*` after epoch 100.
The training loss nevertheless grew to `151513.8342`; the gate measured
`quant_error=458.5502` and `effective_rank=1.0000000007` in the diagnostic-only
vector pass.  The hard gate record stays `allow=false`.

**H28 is refuted; H27/H29 are supported; H30 is inconclusive.**  Removing the
learned curvature shortcut is not sufficient: assignment/codebook capacity is
now the leading explanation for the L1 collapse.  Stage3, Stage4, and R2 were
intentionally not run because Issue #564 explicitly makes `allow=true` a
mandatory stop condition.  No retry, seed, ablation, or reference retraining was
performed.

Evidence: `results/research/issue564/VERDICT.md`,
`results/stage2_RQ-VAE/TIGER_2018_graphwedge_geoquant_rq/stage2_metrics/0c71f819303cc145169101e4a936082d588d29e6720a6b64a70ce6f7723353ba.json`,
`results/stage2_RQ-VAE/_runs/stage2_d6893ec0c8484f7a8a37af00155a640d/TIGER_2018_graphwedge_geoquant_rq/result/`.
