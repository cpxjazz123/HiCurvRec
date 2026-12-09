# Issue #1007 QuaSID 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_quasid2_rq`;锁定提交 `355c698b77e7f6dc1c02c9cc8c5c042041734b85`;config SHA-256 `3bfe52a3ba52071ae08028effbd6f6897920ee3210a33ab0a862c5992fb328dd`(字节未变)。未做 Stage4/R2。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_1295d06d26ec43b8a4c49824eacb6ebf`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- `train_end`:`final_collision=0.085366`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`240383ec86ce83ec8f706aaea110717735fd5e54574fe4b230f40f23f4a9e7f8`** |
| checkpoint SHA-256 | `86873ad6be32af1b3fe759cbc2aba6f08c8cbfc5a8e6750a1c8bcdbf71e90486` |
| export manifest | `tokens_match=true`,`differing_items=0`(重载差异 0) |
| 三码 collision | **0.085265** |
| 逐层占用 | **`[256, 256, 256]`** |
| 四码唯一 | 9,922 |

## 2. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_quasid2_rq/logs/Amazon_2018_Instruments/Dec-10-2026_09-22-09`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `3144743e35d0b24b587ad9e01799b0e353f4169dc1e35a9491be281ba8d636c2`;SID SHA `240383ec…`。
- SID 质量门禁:collision 0.0853 < 0.40 通过;quant_error 0.1038、effective_rank 10.87 仅告警。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.066648** | 0.069797 | **-0.003149** | **-0.003752** |
| test_R@5 | 0.054780 | — | — | — |
| test_NDCG@5 | 0.047889 | — | — | — |
| test_NDCG@10 | 0.051708 | — | — | — |

判定:低于确定性单卡基线 `0.0704`(-0.003752),也低于 legacy `0.069797`(-0.003149)。如实记录。

## 3. 边界

- 未改机制代码/配置字节/seed,未调参;单次重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
