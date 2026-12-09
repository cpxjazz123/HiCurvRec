# Issue #1001 HG-Rec 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_hgrec3_rq`;锁定提交 `f92f176746f4122b2ef5a19c4635814fe0c8e09a`;config SHA-256 `ccf6e4c5f203b8bf8cda0914d37bb7208e4d9d337f081282fd2b14bcd332ac88`(字节未变)。未做 Stage4/R2。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_df4d941da4dd41368a9d6dfd135bd8c4`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`config_sha256=ccf6e4c5f203…`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支;全局 batch 4096)。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`c0e9e413f75c6b46b8c2810f7198bcbd349add262a6dc1dc28e9894d36c7075f`** |
| checkpoint SHA-256 | `3213cd4b81f25a3aaeea4c30e104bf986779a2047b2879418e6833efa4f5c16e` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| 三码 collision | **0.191292** |
| 逐层占用 | **`[64, 128, 256]`**(具名码本例外,与 Issue 描述一致) |
| 四码唯一 | 9,922 |

## 2. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_hgrec3_rq/logs/Amazon_2018_Instruments/Dec-10-2026_06-33-14`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `1fd04372bf4b887233525bd7faa8728c65d04f6041b3ad81bd7b2aa163bd5e83`;SID SHA `c0e9e413…`。
- SID 质量门禁:collision 0.1913 < 0.40 通过;quant_error 0.0581 在带内;effective_rank 12.75 仅告警(>8)。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.070321** | 0.090182 | **-0.019861** | **-0.000079** |
| test_R@5 | 0.058857 | — | — | — |
| test_NDCG@5 | 0.050874 | — | — | — |
| test_NDCG@10 | 0.054525 | — | — | — |

判定:与确定性单卡基线基本持平(低 0.000079),明显低于 legacy `0.090182`(-0.019861)。如实记录。

## 3. 边界

- 未改机制代码/配置字节/seed,未调参;单次重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
