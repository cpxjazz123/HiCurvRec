# Issue #1020 报告:MME-SID 全量重跑(Stage2 + Stage3)

日期:2026-12-10。ARM `TIGER_2018_mmesid_rq`;候选提交 `5bf6b3499eb9`;配置 SHA-256
`610c8e11793264fc7e3151322f5b3cd387f42e3177467c89d84a93a40eb05b5d`(与 `config/train_config.json`
逐字节一致);未改机制代码/配置/seed;未做 Stage4、未上传 R2。

## 1. Stage2(1000 epoch,单卡,global batch 4096)
- run_id `stage2_0a397980d6f14845acbe52b5c4de4eb1`;status `completed`,epoch 1000,wall 316.4 s。
- 确定性门禁:passed(2×10 epoch probe)。
- SID `item_sids.json` SHA-256 `b2466a4b53a5f86b05ad2d9a674a7f1db4c102e5ddb03d9dbe94541687a80f6b`。
- 层占用:L1 164 / L2 5,125 / L3 9,557;L3 collision `1 - 9557/9922 = 0.036787`(< 0.4 闸门)。
- 训练末值:loss `0.095636`,recon `0.004190`,mme_mmd_main `0.002071`,mme_mmd_collab `0.002120`,
  mme_quant `0.039838`,mme_align `4.322598`;训练期 `raw_unique=9556`(collision 0.036888)。
- 导出:checkpoint 重写 57 项;`export_manifest.json`:`differing_items=0`、`same_l1=same_l3=1.0`、
  `tokens_match=true`;`item_sids.trainer.json` 与 `sids_for_hgrec.npy` 逐位一致,57 项差异即上述重写。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq/stage2_metrics/<sid_sha>.json`。

## 2. Stage3(150 epoch、beam 20、seed 42、单卡 batch 1024 / infer 512)
生成目录 `results/stage3_T5Train/TIGER_2018_mmesid_rq/logs/Amazon_2018_Instruments/Dec-10-2026_15-09-46/`。

| 指标 | 值 |
|---|---|
| n_eval | 24,772 |
| test_recall@5 | 0.062450 |
| **test_recall@10** | **0.074762** |
| test_ndcg@5 | 0.054333 |
| test_ndcg@10 | 0.058273 |
| stage3_world_size / completed_epochs | 1 / 150 |
| stage3_checkpoint_sha256 | `73909b33b5dbb2580e056d0fdf4b17e34362630e4f4eb426a3e080d1ffac169f` |
| SID SHA-256 | `b2466a4b53a5f86b05ad2d9a674a7f1db4c102e5ddb03d9dbe94541687a80f6b` |

同轮 in-test trace:`decode_trace.npz` 24,772 行,`hit` 求和 1,852(= 0.074762),`rank_mismatches=0`;
beam 20、infer batch 512、checkpoint/SID SHA 与 `test_final.json` 一致。未做 Stage4、未上传 R2。

## 3. 三列对照
| 来源 | test_R@10 | 差值 |
|---|---|---|
| legacy MME-SID | 0.088326 | 本次 -0.013564 |
| 新基线 | 0.070400 | 本次 +0.004362 |
| 本次重跑 | **0.074762** | — |

本次高于新基线 0.004362,低于 legacy 0.013564;单次运行、无调参、无多种子。
