# Issue #1003 Guided SID 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_guided_rq`;锁定提交 `fa5de95cef0e3a3bff6b0539271b15c4af9be04a`;config SHA-256 `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`(字节未变)。未做 Stage4/R2。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_c7690a3e37734b7d84b6b11b78b1658b`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`72d7c4dffd3b7b64b648df26cea18327788ec1592552e9a1f850243ff64f96ca`** |
| checkpoint SHA-256 | `bf978f14632e8769d52d26034723c876fcbfe12866266862ff0f4793281d0b9c` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| 三码 collision | **0.122858** |
| 逐层占用 | **`[256, 129, 185]`** |
| 四码唯一 | 9,922 |
| guided L1 强制比例 | **1.0**(9,922/9,922 与冻结属性桶一致) |

## 2. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_guided_rq/logs/Amazon_2018_Instruments/Dec-10-2026_07-39-24`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `19860944f168d5c8bd613ad12e9adc2e79f9cad77105540daff24f4b39aac0f5`;SID SHA `72d7c4df…`。
- SID 质量门禁:collision 0.1229 < 0.40 通过;quant_error 1.115、effective_rank 19.89 仅告警。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.067173** | 0.070442 | **-0.003270** | **-0.003227** |
| test_R@5 | 0.056192 | — | — | — |
| test_NDCG@5 | 0.048708 | — | — | — |
| test_NDCG@10 | 0.052258 | — | — | — |

判定:低于确定性单卡基线 `0.0704`(-0.003227),也低于 legacy `0.070442`(-0.003270)。如实记录。

## 3. 边界

- 未改机制代码/配置字节/seed,未调参;单次重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
