# TIGER_2018_base_rq Stage3 run

- Variant: `TIGER_2018_base_rq`
- Stage2 run: `stage2_44f3b441e874431c920aaeef9c9e64be`
- SID: `779dc3014aaa6422f51802f75305a390095edb5c19d8bb7a61e41e307adf1092`
- Launcher: `stage3_start` at git commit `dcadcf5c05b2b77e65274610a99ea95d1ce96620`
- Protocol: 4-card DDP (`ddp4`), per-process batch 1024, global batch 4096, 150 epochs, seed 42, beam 20, deterministic, count-only, compile off
- Run dir: `results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Dec-16-2026_13-40-15`

| metric | value |
|---|---:|
| n_eval | 24,772 |
| test recall@5 | 0.07649765864685935 |
| test recall@10 | 0.09466332956563862 |
| test ndcg@5 | 0.06460717727512241 |
| test ndcg@10 | 0.07048383710804915 |
| layer_hits.full | 2,345 |
| layer_hits.L1 | 15,389 |
| layer_hits.L2 | 4,655 |
| layer_hits.L3 | 3,181 |

- `stage3_checkpoint_sha256`: `a4e17e3775ca2dd4a3940b18df0f10bf5028124dd8536527cf7e545f014ec5ba`
- `stage3_trainer_sha256`: `c7b4e0d3cb170d9322a680d2874ea1f382a6e031dad724626cb3f651b5d32eca`
- SID quality: collision `0.104515` passed (< 0.40); diagnostic warnings only: quant_error `0.0280` below band [0.035, 0.100], effective_rank `8.57` above 8.0.
- Layer record: `results/stage2_RQ-VAE/TIGER_2018_base_rq/stage2_metrics/779dc3014aaa6422f51802f75305a390095edb5c19d8bb7a61e41e307adf1092.json`
- Archive binding SHA-256: `702168299a98b5423e17eef012b1bd75abeffe97af944a13d15c6219ea5fc7e4`

## Repeat run (2026-12-16)

Second `stage3_start` run at git commit `b948e5b55bca8b28b3dd31a6a8dd2810215d5ede`
(run dir `Dec-16-2026_14-01-20`) reproduced identical results:
`test_recall@10 = 0.09466332956563862`, `test_recall@5 = 0.07649765864685935`,
`test_ndcg@10 = 0.07048383710804915`, `layer_hits.full = 2345`,
epoch-loss sequence identical, and checkpoint SHA-256
`a4e17e3775ca2dd4a3940b18df0f10bf5028124dd8536527cf7e545f014ec5ba` identical.
Only run-dir paths and timestamp/wall-time fields differ. See `REPEAT_COMPARE.json`.
