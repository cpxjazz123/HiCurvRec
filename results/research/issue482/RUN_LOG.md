# Issue #482 run log

## Code acceptance

| command | result |
|---|---|
| `pytest stage2_RQ-VAE/TIGER_2018_graphfrag_rq/tests -q` | 34 passed |
| `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4 loss=1.62474346 frag=0.22654223` |
| `checks.run_all(...)` | entry PASS; behavior_graph NOT_APPLICABLE; admissible true |
| target build | 9,922 nodes, 115,364 edges, 9 isolated, 31 degree-one, 9,882 valid |
| target non-popularity | Pearson `-0.002525`, Spearman `-0.048427` |

## Stage2 formal run

Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42. The first formal run reached
epoch 1000 but the rank-0 frag audit called an all-reduce while the other ranks were waiting
at the final barrier; it was stopped, the `_skip_ddp_reduce` guard was added around the frag
audit, and the formal run was restarted. The restarted run completed with exit 0.

| item | value |
|---|---|
| final in-memory collision | `0.037996` |
| occupancy | L1 247, L2 256, L3 256 |
| `frag_head` audit | `frag_audit_loss=0.42135605216026306`, `frag_audit_swap_delta=0.00010117888450622559` |
| final SID | `b4560d5a280811f196bd49ab841f5fabb704af14ed06d438b52a79c4698b0153` |
| export drift | 109 items; checkpoint-reproduced table, `tokens_match=true` |
| final collision | `0.03789558556742589` |
| P / N / ER | `0.10915549814306474` / `0.0065130296797629396` / `16.759557918525832` |
| SID gate | `allow=true`; quant error `0.1064`; effective rank `9.0396`; two warnings |
| encoding change vs R2 163 | L1 `0.9623`, L1+L2 `0.99970`, L1+L2+L3 `1.0` (0/9,922 all-three same) |

`frag_loss` and `frag_weight` were zero through epoch 500 and logged active values afterward
(e.g. epoch 996: `frag=0.423275`, `fw=0.00992`). The target reload audit reproduced the
saved head and L1 codebook with `missing=[]`, `unexpected=[]`.

## Stage3 actual run

Generation `results/stage3_T5Train/TIGER_2018_graphfrag_rq/logs/Amazon_2018_Instruments/Dec-02-2026_18-06-32`.

| item | value |
|---|---|
| completed epochs | 150 / 150 |
| world / batch / seed / beam | 4 / 1024 per rank / 42 / 20 |
| n_eval | 24772 |
| R@5 / R@10 | `0.08009042467301793` / `0.0988616179557565` |
| NDCG@5 / @10 | `0.06681779923185961` / `0.07286215638802807` |
| wall time | 472.717 s |
| trace | `decode_trace.npz`, `decode_trace_table.csv`, `decode_trace_table.meta.json` |

## Stage4 and report

Stage4 `PASS`, `archive_ready=true`, no issues; report `audit_20261202T071621Z.json`.
`stage3_analysis.json` records paired differences, first-failure decomposition and y-quantile
groups. Encoding changes versus R2 163 are L1 `0.9623`, L1+L2 `0.99970`, L1+L2+L3 `1.0`.
The mechanism is a negative result; no retune or rerun is permitted.

## Provenance repair and R2

The original direct-launcher checkpoint lacked immutable run provenance, so the R2 archiver
correctly refused it. The run was rebound **without retraining, re-export or weight changes**
by `tools/issue252/rebind_top_level_run.py`:

- run `stage2_rebind_b4560d5a2808`;
- source snapshot `_runs/stage2_rebind_b4560d5a2808/TIGER_2018_graphfrag_rq/src`;
- checkpoint copy SHA `2e703412257ff474fc835bc29329a5bb3adf5002b09a56db2e097129968199db`;
- archive binding built by `create_binding`/`validate_binding`;
- Stage4 re-audited `PASS`, `archive_ready=true`.

R2 dry-run staged 45 files; the live upload used `--generation
Amazon_2018_Instruments/Dec-02-2026_18-06-32` and completed:
`r2:genrec/194/` (ledger key in `results/research/issue139/r2_ledger.json`).
