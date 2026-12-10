# Issue #1022 报告:DRQ-VAE+CL 全量重跑(Stage2 + Stage3)

日期:2026-12-10。ARM `TIGER_2018_drqcl_rq`;候选提交 `4ed7404f66e1`;配置 SHA-256
`e73512ec3db9d4a46c6734d57c42831416cc1723b938f385379eee06def866d3`(与 `config/train_config.json`
逐字节一致);未改机制代码/配置/seed;未做 Stage4、未上传 R2。

## 1. Stage2(1000 epoch,单卡,global batch 4096)
- run_id `stage2_7b89bbe3ae9e466181c133da00734fed`;status `completed`,epoch 1000,wall 2468.2 s。
- 确定性门禁:passed(2×10 epoch probe)。
- SID `item_sids.json` SHA-256 `6a6d975ba6faa1ae228bc514d52dcb79210824930b912a97e1814223cc192987`。
- 层占用:L1 256 / L2 4,632 / L3 9,028;L3 collision `1 - 9028/9922 = 0.090103`(< 0.4 闸门)。
- 训练末值:训练期 `raw_unique=9027`(collision 0.090204);DRQ 诊断见指标记录
  (L1 used 256 / perplexity 76.52 / K_eff 5.51)。
- 导出:checkpoint 重写 7 项;`export_manifest.json`:`differing_items=0`、`same_l1=same_l3=1.0`、
  `tokens_match=true`;`item_sids.trainer.json` 与 `sids_for_hgrec.npy` 逐位一致,7 项差异即上述重写。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq/stage2_metrics/<sid_sha>.json`。

## 2. Stage3(150 epoch、beam 20、seed 42、单卡 batch 1024 / infer 512)
生成目录 `results/stage3_T5Train/TIGER_2018_drqcl_rq/logs/Amazon_2018_Instruments/Dec-10-2026_18-58-58/`;
trainer SHA 全程 `c7b4e0d3cb17…`(provenance 通过)。

| 指标 | 值 |
|---|---|
| n_eval | 24,772 |
| test_recall@5 | 0.053326 |
| **test_recall@10** | **0.063782** |
| test_ndcg@5 | 0.045772 |
| test_ndcg@10 | 0.049159 |
| stage3_world_size / completed_epochs | 1 / 150 |
| stage3_checkpoint_sha256 | `d6ef28f71a18a7a5703033a5f76cf921d38219b9088b0b177e256a306ce814b9` |
| SID SHA-256 | `6a6d975ba6faa1ae228bc514d52dcb79210824930b912a97e1814223cc192987` |

同轮 in-test trace:24,772 行,`hit` 求和 1,580(= 0.063782),`rank_mismatches=0`;未做 Stage4、未上传 R2。

## 3. 三列对照
| 来源 | test_R@10 | 差值 |
|---|---|---|
| legacy DRQ-VAE+CL | 0.060350 | 本次 +0.003432 |
| 新基线 | 0.070400 | 本次 -0.006618 |
| 本次重跑 | **0.063782** | — |

本次低于新基线 0.006618、高于 legacy 0.003432;单次运行、无调参、无多种子。
