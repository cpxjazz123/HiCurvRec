# Issue #1015 报告:RQ-OPQ 全量重跑(Stage2 + Stage3)

日期:2026-12-10。ARM `TIGER_2018_rqopq_rq`;候选提交 `514fc0d7ee37`;配置 SHA-256
`b401e967386cdd1768c927137e0018fe2870121d8f87454c2327b49533b3de5a`(与 `config/train_config.json`
逐字节一致);未改机制代码、配置、seed;未做 Stage4、未上传 R2。

## 1. Stage2(1000 epoch,单卡,global batch 4096)
- run_id `stage2_c782732c36d54d2da7a04d523b12472c`;status `completed`,epoch 1000,wall 97.1 s。
- 确定性门禁:passed(2×10 epoch probe)。
- SID `item_sids.json` SHA-256 `1596382866ab611ffee2ba1a98982be0a87e8fe0059db31eb7e154ff7797e02b`。
- 层占用:L1 243 / L2 6,222 / L3 9,006;L3 collision `1 - 9006/9922 = 0.092320`(< 0.4 闸门)。
- 正交误差:`max |R^T R - I| = 3.298140733853927e-07`(OPQ 旋转矩阵,double)。
- 导出:训练期 `raw_unique=9005`(collision 0.092421);最终按 checkpoint 重写 37 项;
  `export_manifest.json`:`differing_items=0`、`same_l1=same_l3=1.0`、`tokens_match=true`。
  `item_sids.trainer.json` 与 `sids_for_hgrec.npy` 逐位一致,37 项差异即上述重写,不是重载错误。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq/stage2_metrics/<sid_sha>.json`。

## 2. Stage3(150 epoch、beam 20、seed 42、单卡 batch 1024 / infer 512)
生成目录 `results/stage3_T5Train/TIGER_2018_rqopq_rq/logs/Amazon_2018_Instruments/Dec-10-2026_13-41-16/`。

| 指标 | 值 |
|---|---|
| n_eval | 24,772 |
| test_recall@5 | 0.061158 |
| **test_recall@10** | **0.073833** |
| test_ndcg@5 | 0.052545 |
| test_ndcg@10 | 0.056605 |
| stage3_world_size / completed_epochs | 1 / 150 |
| stage3_checkpoint_sha256 | `700c4e8eaa1d26b84fc5798cdccafdb9915e36805b4cd3ac3f40f5b524164877` |
| SID SHA-256 | `1596382866ab611ffee2ba1a98982be0a87e8fe0059db31eb7e154ff7797e02b` |

同轮 in-test trace:`decode_trace.npz` 24,772 行,`hit` 求和 1,829(= 0.073833),`rank_mismatches=0`;
beam 20、infer batch 512、checkpoint/SID SHA 与 `test_final.json` 一致。未做 Stage4、未上传 R2。

## 3. 三列对照
| 来源 | test_R@10 | 相对基线 |
|---|---|---|
| legacy RQ-OPQ | 0.063580 | -0.006820 |
| 新基线 | 0.070400 | 0 |
| 本次重跑 | **0.073833** | **+0.003433** |

本次重跑高于新基线 0.003433、高于 legacy 0.010253;单次运行、无调参、无多种子。
