# Issue #482 verdict

## Status

**COMPLETED — negative scientific result; full Stage2 -> Stage3 -> Stage4 chain.**

`TIGER_2018_graphfrag_rq` adds the training-time L1 dual ego-network fragmentation
readout. Stage3 `test_R@10=0.0988616179557565`, below threshold
`0.1035846923946391` and below R2 163 `0.10293880187308252`. The mechanism is not adopted.

## Acceptance table

| # | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | baseline copy + egofrag target/path | 34 tests pass; 9922 nodes/115364 edges; 9882 valid/40 masked; Pearson `-0.002525`, Spearman `-0.048427` | `stage2_RQ-VAE/TIGER_2018_graphfrag_rq/`, `results/research/issue482/PROVENANCE.json`, `egofrag_stats.json` | PASS |
| 2 | four-rank, 1024/rank, global 4096, 1000 epochs, seed 42 | completed; frag active after epoch 500 | `results/stage2_RQ-VAE/TIGER_2018_graphfrag_rq/logs/`, `frag_trajectory.json` | PASS |
| 3 | SID gate | SID `b4560d5a...0153`; collision `0.0378956`; occupancy 247/256/256; gate `allow=true` | `item_sids.json`, `stage2_metrics/`, `sid_quality.json` | PASS |
| 4 | Stage3 150 epochs, same-run trace | 150/150; world 4; R@5 `0.08009042467301793`; R@10 `0.0988616179557565`; 24,772 rows | generation `Dec-02-2026_18-06-32` | PASS (protocol), negative metric |
| 5 | Stage4 audit | `PASS`, `archive_ready=true`, `issues=[]` | `stage4_audit.json`; audit `audit_20261202T071621Z.json` | PASS |
| 6 | report | paired and layered report below | `stage3_analysis.json` | PASS |

## Stage2 diagnostics

| item | value |
|---|---|
| collision | `0.037996` in memory / `0.03789558556742589` checkpoint-reproduced |
| occupancy | L1 247 / L2 256 / L3 256 |
| P / N / ER | `0.10915549814306474` / `0.0065130296797629396` / `16.759557918525832` |
| `frag_audit_loss` | `0.42135605216026306` |
| `frag_audit_swap_delta` | `0.00010117888450622559` |
| reload audit | `missing=[]`, `unexpected=[]`; loss matches saved audit |
| encoding change vs R2 163 | L1 `0.9623`, L1+L2 `0.99970`, L1+L2+L3 `1.0`; 0/9922 all-three same |
| `frag_loss` / `frag_weight` at 501/750/1000 | `0.42458/0.00002`, `0.42296/0.005`, `0.42418/0.010` |

## Paired result and decomposition

| comparison | hits | Recall@10 difference | percentage points | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| vs R2 163 | 2449 vs 2550 | `-0.004077183917326019` | `-0.40772` | 392 / 493 |
| vs R2 123 | 2449 vs 2566 | `-0.004723074438882605` | `-0.47231` | 656 / 773 |

First failure L1/L2/L3/full SID: `12231/8364/977/186`; conditional L2|L1
`0.33307`, L3|L2 `0.76610`, full|L3 `0.94188`. L1 mean/median rank `41.23/19`,
rank<20 share `0.50828`. Zero-hit shares L1/L2/L3/full SID: `0.49374/0.83138/0.87082/0.87833`.
The L1 first-failure count did decrease by 87 versus R2 163 (12,231 vs 12,318), but the
overall recall was lower; this is an observation, not a causal claim.

Target-y quantile groups (low/mid/high): L1 survival `0.5172/0.5773/0.4230`, R@10
`0.05384/0.19909/0.04219`. L1 within-code y variance is `0.81827` versus reference
`0.81583`.

## Closing checks

1. Production code implemented: yes; 34 tests and real entry PASS.
2. Required training executed: four-rank 1000-epoch Stage2, 150-epoch Stage3; logs/artifacts retained.
3. Frozen protocol respected: four ranks, batch 4096, seed 42, beam 20, no early stop,
   no retune, no multi-seed.
4. Infrastructure boundary: no admission threshold or asset changed; the top-level path
   fixes are recorded in `results/research/issue479/INFRA.md`.
5. Unfinished work: none in this issue; the negative result is retained for the next
   scheduled mechanism decision.

## Provenance and R2 closure

The initial direct-launcher checkpoint had no embedded immutable-run provenance, so R2
archival was refused. `tools/issue252/rebind_top_level_run.py` rebound the same weights into
`_runs/stage2_rebind_b4560d5a2808/TIGER_2018_graphfrag_rq/` with an explicit
`run_id`/`source_tree`/provenance payload, rebuilt the export manifest and archive binding,
and Stage4 re-audited `PASS/archive_ready=true`. The five-piece archive was uploaded and
verified at `r2:genrec/194/`; the ledger key is in
`results/research/issue139/r2_ledger.json`. No retraining, re-export or weight change was
performed.
