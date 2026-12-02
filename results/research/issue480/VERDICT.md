# Issue #480 verdict

## Status

**COMPLETED — negative scientific result; full Stage2 -> Stage3 -> Stage4 chain.**

`TIGER_2018_graphbone_rq` replaces only the L1 KMeans initialization with connected
backbone/anchor centers. Stage3 `test_R@10` is `0.09833683190699176`, below the issue
threshold `0.1035846923946391`, below R2 163 `0.10293880187308252`, and below R2 123
`0.1035846923946391`. The mechanism is not adopted.

## Acceptance table

| # | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | baseline copy + L1 skeleton/anchor mechanism | 35 tests pass; 256 centers; 0 duplicates; six skeleton properties verified | `stage2_RQ-VAE/TIGER_2018_graphbone_rq/`, `results/research/issue480/PROVENANCE.json`, `init_evidence.json` | PASS |
| 2 | four-rank, 1024/rank, global 4096, 1000 epochs, seed 42 | four ranks; logs show 1000 epochs; final in-memory collision `0.033864` | `results/stage2_RQ-VAE/TIGER_2018_graphbone_rq/logs/` | PASS |
| 3 | SID collision/occupancy/gate | SID `d539223c...0340`; collision `0.0339649`; occupancy 256/256/256; gate `allow=true` | `item_sids.json`, `stage2_metrics/`, `sid_quality.json` | PASS |
| 4 | Stage3 150 epochs, seed 42, beam 20, same-run trace | 150/150; world 4; R@5 `0.07791054416276441`; R@10 `0.09833683190699176`; 24,772 rows | `results/stage3_T5Train/TIGER_2018_graphbone_rq/logs/Amazon_2018_Instruments/Dec-02-2026_17-21-12/` | PASS (protocol), negative metric |
| 5 | Stage4 audit | `PASS`, `archive_ready=true`, `issues=[]` | `results/research/issue480/stage4_audit.json`; report `audit_20261202T062959Z.json` | PASS |
| 6 | paired/layered report | paired −114 hits vs R2 163 and −130 vs R2 123; full report in analysis | `results/research/issue480/stage3_analysis.json` | PASS |

## Paired result

| comparison | hits | Recall@10 difference | percentage points | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| vs R2 163 | 2436 vs 2550 | `-0.00460196996609076` | `-0.46020` | 415 / 529 |
| vs R2 123 | 2436 vs 2566 | `-0.005247860487647346` | `-0.52479` | 632 / 762 |

First-failure shares: L1 `0.50727`, L2 `0.32222`, L3 `0.04194`, full SID `0.00622`.
Conditional survival: L2|L1 `0.34606`, L3|L2 `0.75402`, full|L3 `0.95165`.
L1 margin: mean rank `43.48`, median `20`, `rank<20` share `0.49463`, mean `L1_gap`
`-226.11`. SID P/N/ER: `0.0958744 / 0.00620464 / 15.45205`.

## Mechanism and evidence

The full-data smoke receipt has 6 backbone codes, 224 `no_backbone` codes, 256 centers and
0 duplicate pairs. The formal run has the same main magnitudes; 89 in-memory SID rows were
rewritten by the checkpoint export check, and the final table has `tokens_match=true`.

The result refutes H4 (this L1 initialization improves Recall over GraphCoord). It does not
prove that L1 initialization is irrelevant: the intervention changed only 6 of 256 clusters,
and the frozen graph/KMeans partition leaves 224 codes without a backbone. H3 (L1 true
ranking is actionable) remains uncertain rather than promoted.

## Closing checks

1. Production code implemented: yes, real entry and 35 candidate tests.
2. Required tests/training executed: yes; logs, exit codes and artifacts retained.
3. Frozen protocol: four ranks, 1000 Stage2 epochs, 150 Stage3 epochs, seed 42, beam 20,
   no early stop, no retune, no multi-seed.
4. Infrastructure boundary: no admission threshold or asset changed; the two top-level
   path fixes are recorded in `results/research/issue479/INFRA.md`.
5. Unfinished work: none in this issue; the negative result is retained for the next
   scheduled mechanism decision.
