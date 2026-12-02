# Issue #480 run log

## Code acceptance

| command | result |
|---|---|
| `pytest stage2_RQ-VAE/TIGER_2018_graphbone_rq/tests -q` | 35 passed |
| `scripts/loss_invariance.py` | loss, quantization and coordinate losses bit-equal; gradient norms equal |
| `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4 loss=0.03829299 centers=8` |
| `checks.run_all(...)` | entry PASS; behavior_graph NOT_APPLICABLE; admissible true |
| full-data smoke init | `init_evidence.json`: 256 centers, 6 backbone, 224 no_backbone, 0 duplicates |

The smoke entry ran one epoch and exported a SID; its checkpoint/SID are in
`results/stage2_RQ-VAE/_conformance/TIGER_2018_graphbone_rq/`.

## Stage2 formal run

Command:
`tools.research.stage2.launcher.launch(stage2_RQ-VAE/TIGER_2018_graphbone_rq/train_rqvae.py, results/stage2_RQ-VAE/TIGER_2018_graphbone_rq)`.

The first launch returned without training because the copied baseline returned from
torchrun child ranks before `main()`; that produced no artifacts. The entry was fixed and
the formal run restarted.

| item | value |
|---|---|
| logs | `results/stage2_RQ-VAE/TIGER_2018_graphbone_rq/logs/` |
| ranks | 4 (cuda:0..3) |
| per-rank / global batch | 1024 / 4096 |
| epochs | 1000 |
| final in-memory collision | `0.033864` |
| occupancy | 256 / 256 / 256 |
| init receipt | `graphbone_init.json`: 256 centers, 6 backbone, 224 no_backbone, 0 duplicates |
| final SID SHA | `d539223c03e21bf56d9571886af9d766b8f2f28ecc72b47d820e1b8a43137000` |
| export drift | 89 items; checkpoint-reproduced table, `tokens_match=true` |
| final collision | `0.03396492642612381` |
| P / N / ER | `0.09587437429355725` / `0.006204637988438669` / `15.452049655790313` |
| SID gate | `allow=true`; quant error `0.1079`; effective rank `9.3725` |

## Stage3 actual run

Generation: `results/stage3_T5Train/TIGER_2018_graphbone_rq/logs/Amazon_2018_Instruments/Dec-02-2026_17-21-12`.

| item | value |
|---|---|
| completed epochs | 150 / 150 |
| world / batch / seed / beam | 4 / 1024 per rank (global 4096) / 42 / 20 |
| n_eval | 24772 |
| test_R@5 | `0.07791054416276441` |
| test_R@10 | `0.09833683190699176` |
| test_NDCG@5 | `0.06587351268311557` |
| test_NDCG@10 | `0.07247171336519223` |
| wall time | 463.626 s |
| trace | `decode_trace.npz`, `decode_trace_table.csv`, `decode_trace_table.meta.json` |

The result is below threshold `0.1035846923946391` by `-0.005247860487647346`, below
R2 163 by `-0.00460196996609076` (114 fewer hits), and below R2 123 by 130 hits.

## Stage4 and report

`tools.stage4.audit` returned `PASS`, `archive_ready=true`, no issues for this generation;
the audit report is `results/research/stage4/audits/audit_20261202T062959Z.json` and the
issue copy is `results/research/issue480/stage4_audit.json`. The archive binding is on the
Stage2 result and `test_final.json` carries its hash. `stage3_analysis.json` records the
paired comparisons, first-failure decomposition, conditional survival and L1 margin. The
result is a completed negative experiment; no retune or rerun is permitted.
