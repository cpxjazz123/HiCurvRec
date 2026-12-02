# Issue #479 run log

All paths are repository-relative. Timestamps are host local time on 2026-12-02.

## Code acceptance

| command | result |
|---|---|
| `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphhub_rq/tests -q` | 36 passed |
| `python3.9 stage2_RQ-VAE/TIGER_2018_graphhub_rq/scripts/init_evidence.py` | mode `parent_aggregate`, 25 splits, 256 centers, 0 duplicate pairs |
| `python3.9 stage2_RQ-VAE/TIGER_2018_graphhub_rq/scripts/loss_invariance.py` | finite gradients; `grad_norm_sum=0.315123...` |
| `torchrun --nproc_per_node=4 .../scripts/ddp_smoke.py` | `DDP_OK world=4 loss=0.03797792` |
| `tools.research.stage2.checks.run_all(...)` | entry PASS, behavior_graph NOT_APPLICABLE, admissible true |

## Stage2 formal run

Command: `tools.research.stage2.launcher.launch(entry, result_dir, log_name="train_migrated.log")`.

| item | value |
|---|---|
| log | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/logs/train_migrated.log` |
| metrics | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/logs/training_metrics.jsonl` |
| ranks | 4 (cuda:0..3) |
| per-rank batch | 1024 |
| gradient accumulation | 1 |
| global batch | 4096 |
| epochs | 1000 |
| seed | 42 |
| wall time | 47.421 s (`train_end`) |
| final collision (in-memory) | `0.035174360008062844` |
| final raw unique triples | `9573 / 9922` |
| occupancy | L1 251, L2 256, L3 256 |
| init receipt | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/graphhub_init.json` |
| checkpoint | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/rqvae_best.pth` |

The formal init receipt (`graphhub_init.json`) records 28 eligible codes, 24 fiedler and 4
structureless splits, 256 centers and 0 duplicate pairs. Its center hash is
`4dad6831e8cd775d41854b0755f1335e612690c585d54108c08e43b298a60394`.

## SID export and gate

The in-memory table and a fresh checkpoint load differed on 84 of 9922 items. The framework
export check rewrote the formal table from the checkpoint and kept
`item_sids.trainer.json`. The rewritten table is the one used below.

| item | value |
|---|---|
| formal SID | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/item_sids.json` |
| final SID sha256 | `82a92031fc8c181fe65f3da1fd897ed1e500982903c20510900f2b836051510d` |
| export manifest | `results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/export_manifest.json` |
| export check | `tokens_match=true`, `original_differing_items=84` |
| L3 collision | `0.035375932271719424` |
| occupancy | 251 / 256 / 256 |
| P (L1 positive hit rate) | `0.10556273211690619` |
| N (L1 negative hit probability) | `0.006335707880896964` |
| L1 Hard ER | `16.661552915845824` |
| layer record | `.../stage2_metrics/82a92031fc8c181fe65f3da1fd897ed1e500982903c20510900f2b836051510d.json` |
| SID quality | `allow=true`; collision `0.0354`, quant error `0.1051`, effective rank `9.0803`; two warnings only |

The quality gate was rerun with the 2018 embeddings and the checkpoint; the two warnings are
outside the hard collision condition and are retained in `sid_quality.json`.

## Stage3 actual run

Started with the framework Stage3 entry at `2026-12-02T16:41:24` (variant
`TIGER_2018_graphhub_rq`, mode `ddp`, pid `844341`). The generation is
`results/stage3_T5Train/TIGER_2018_graphhub_rq/logs/Amazon_2018_Instruments/Dec-02-2026_16-44-55`.

| item | value |
|---|---|
| completed epochs | 150 / 150 |
| world size | 4 |
| batch | 1024 per rank, global 4096 |
| seed | 42 |
| beam | 20 |
| n_eval | 24772 |
| test_R@5 | `0.08198772808009043` |
| test_R@10 | `0.10132407556919103` |
| test_NDCG@5 | `0.06865282181878392` |
| test_NDCG@10 | `0.07487711526164732` |
| wall time | 469.981 s |
| prediction trace | `decode_trace.npz`, `decode_trace_table.csv`, `decode_trace_table.meta.json` |
| trace rows | 24772; 0 rank mismatches in merge receipt |

The Stage3 result is below the issue threshold `0.1035846923946391` by `0.002260616825448078`
and below R2 163 (`0.10293880187308252`) by `0.0016147263038914922` (40 fewer hits on the
same 24,772 rows; 429 candidate-only hits, 469 reference-only hits). This is a negative
experiment result, not a protocol failure.

## Stage4 and archive

`tools.stage4.audit` over the generation returned `PASS`, `archive_ready=true`, no issues.
The run's Stage2 source/checkpoint/SID/export hashes are in
`results/stage2_RQ-VAE/TIGER_2018_graphhub_rq/archive_binding.json`; the Stage3
`test_final.json` carries its path and SHA. The audit report is
`results/research/stage4/audits/audit_20261202T055557Z.json` and the issue copy is
`results/research/issue479/stage4_audit.json`.

## Paired decomposition and SID diagnostics

`results/research/issue479/stage3_analysis.json` records:

| quantity | value |
|---|---|
| candidate hits | 2510 |
| reference hits | 2550 |
| paired hit difference | -40 (-0.16147263038914905 percentage points) |
| candidate Recall@10 | 0.10132407556919103 |
| threshold difference | -0.002260616825448078 |
| R2 163 difference | -0.0016147263038914922 |
| first failure L1 / L2 / L3 / full SID | 12347 / 8189 / 1028 / 164 rows |
| first failure share L1 / L2 / L3 / full SID | 0.49843 / 0.33057 / 0.04150 / 0.00662 |
| conditional L2 given L1 | 0.34093 |
| conditional L3 given L2 | 0.75732 |
| full SID given L3 | 0.94888 |
| zero-hit share L1 / L2 / L3 / full SID | 0.49843 / 0.82900 / 0.87050 / 0.87712 |
| P / N / ER | 0.10556273211690619 / 0.006335707880896964 / 16.661552915845824 |

The result does not show a gain over GraphCoord; the parent-group split changed the L2
initialization but the measured recall is lower. The evidence is retained rather than
retrained or tuned: one seed, one formal run, no ablation.
