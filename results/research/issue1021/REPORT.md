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
### 2.1 第一次尝试:被外部 trainer 变更判无效
- 目录 `Dec-10-2026_16-16-12`:150 epoch 与 final test 均跑完,但 provenance 检查失败:
  `ValueError: Stage2 input or Stage3 trainer provenance changed during execution`。
- 诊断:`drift={}`(Stage2 SID/checkpoint/archive_binding 未变);
  trainer SHA `59a6f06d24ae…` → `c7b4e0d3cb17…`。
- 原因:运行期间外部进程修改了 `stage3_T5Train/train_HG-Rec.py`(16:53:38,来自 #1019 的 7 行
  `normalize_test_flags` 改动)。该代际的指标无效,不采用。

### 2.2 恢复重跑(trainer 稳定在 `c7b4e0d3cb17…`)
生成目录 `results/stage3_T5Train/TIGER_2018_adasid_rq/logs/Amazon_2018_Instruments/Dec-10-2026_17-07-55/`;
确定性门禁 passed,provenance 通过,未改机制/配置/seed。

| 指标 | 值 |
|---|---|
| n_eval | 24,772 |
| test_recall@5 | 0.056354 |
| **test_recall@10** | **0.066163** |
| test_ndcg@5 | 0.048950 |
| test_ndcg@10 | 0.052113 |
| stage3_world_size / completed_epochs | 1 / 150 |
| stage3_checkpoint_sha256 | `0b07dafc2b57de371ca0e089167c75dc17a7615e4e1c876788d38d4851030a98` |
| SID SHA-256 | `941c93d7e48d39345cab3ad3791d701183b0b5db3149acdbd86d452de3647b4c` |

同轮 in-test trace:24,772 行,`hit` 求和 1,639(= 0.066163),`rank_mismatches=0`;未做 Stage4、未上传 R2。

## 3. 三列对照
| 来源 | test_R@10 | 差值 |
|---|---|---|
| legacy AdaSID | 0.074399 | 本次 -0.008236 |
| 新基线 | 0.070400 | 本次 -0.004237 |
| 本次重跑 | **0.066163** | — |

本次低于新基线 0.004237、低于 legacy 0.008236;单次有效运行、无调参、无多种子。
