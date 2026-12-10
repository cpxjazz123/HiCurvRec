# Issue #1021 报告:AdaSID 全量重跑(Stage2 + Stage3)

日期:2026-12-10。ARM `TIGER_2018_adasid_rq`;候选提交 `0f4ac531e5fd`;配置 SHA-256
`1c5731f603b07a40a7991d724ce64c231d1c306723d9610b9db6fc983e2a3fd4`(与 `config/train_config.json`
逐字节一致);未改机制代码/配置/seed;未做 Stage4、未上传 R2。

## 1. Stage2(1000 epoch,单卡,global batch 4096)
- run_id `stage2_26d1a158505144f5a16af1e38593d253`;status `completed`,epoch 1000,wall 160.7 s。
- 确定性门禁:passed(2×10 epoch probe)。
- SID `item_sids.json` SHA-256 `941c93d7e48d39345cab3ad3791d701183b0b5db3149acdbd86d452de3647b4c`。
- 层占用:L1 63 / L2 4,601 / L3 9,457;L3 collision `1 - 9457/9922 = 0.046866`(< 0.4 闸门)。
- 训练末值:loss `6.118250`,recon `0.000126`,adasid_l_col `0.0`,adasid_l_cf `4.706110`,
  adasid_pairs `229,628.9`,gate_mean `0.848826`,strengthening_mean `1.999969`,tau `0.999586`,
  lambda_col `0.050393`,lambda_cf `0.249896`;训练期 `raw_unique=9453`(collision 0.047269)。
- 导出:checkpoint 重写 117 项;`export_manifest.json`:`differing_items=0`、`same_l1=same_l3=1.0`、
  `tokens_match=true`;`item_sids.trainer.json` 与 `sids_for_hgrec.npy` 逐位一致,117 项差异即上述重写。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq/stage2_metrics/<sid_sha>.json`。

## 2. Stage3(150 epoch、beam 20、seed 42、单卡 batch 1024 / infer 512)
(待 final test 完成后填写。)

## 3. 三列对照
| 来源 | test_R@10 |
|---|---|
| legacy AdaSID | 0.074399 |
| 新基线 | 0.070400 |
| 本次重跑 | 待填 |
