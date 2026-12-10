# Issue #1023 报告:LETTER 全量重跑(Stage2 + Stage3)

日期:2026-12-10。ARM `TIGER_2018_letter5_rq`;候选提交 `189143ec0e68`;配置 SHA-256
`065134ee84335be4b4e73aa1b127a0b341add6f13f93078c7bda58a7f0be18ae`(与 `config/train_config.json`
逐字节一致);未改机制代码/配置/seed;未做 Stage4、未上传 R2。

## 1. Stage2(1000 epoch,单卡,global batch 1024)
- run_id `stage2_80a8549ee68144ebb20e421814c092b0`;status `completed`,epoch 1000,wall 1237.7 s。
- 确定性门禁:passed(2×10 epoch probe)。
- SID `item_sids.json` SHA-256 `3ea8584f71c0622cf7c51ef02f6327adb7546d43fabb693c3daaf278dd02d4d4`。
- 层占用:L1 54 / L2 3,097 / L3 9,440;L3 collision `1 - 9440/9922 = 0.048579`(< 0.4 闸门)。
- 训练末值:训练期 `raw_unique=9442`(collision 0.048377)。
- 导出:checkpoint 重写 79 项;`export_manifest.json`:`differing_items=0`、`same_l1=same_l3=1.0`、
  `tokens_match=true`;`item_sids.trainer.json` 与 `sids_for_hgrec.npy` 逐位一致,79 项差异即上述重写。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq/stage2_metrics/<sid_sha>.json`。

## 2. Stage3(150 epoch、beam 20、seed 42、单卡 batch 1024 / infer 512)
(待完成。)

## 3. 三列对照
| 来源 | test_R@10 |
|---|---|
| legacy LETTER | 0.068787 |
| 新基线 | 0.070400 |
| 本次重跑 | 待填 |
