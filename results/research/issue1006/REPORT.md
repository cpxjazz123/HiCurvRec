# Issue #1006 CoST 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_cost3_rq`;锁定提交 `03abb8a65be09116bb695a80aad442a9669ba7b7`(含 L0 usage 正则);config SHA-256 `74e8de6146ca7ceac093280a9a4fab21012258dd11a73312068309db1254dc7b`(字节未变)。未做 Stage4/R2。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_ce9487b6273d4265bea3c9a0dd1880eb`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- `train_end`:`final_collision=0.0`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`130b83da876c90a2b27942726df8dfbb0cea84c0f7015cb064702e4636226f8f`** |
| checkpoint SHA-256 | `09e3208f4fbee99120488bdeebaf6be6b9bd5e8d9ef85958036a45f11b21a1e4` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| 三码 collision | **0.0** |
| 逐层占用(含 L0) | **`[64, 64, 64]`**(码本 64×64×64) |
| 四码唯一 | 9,922 |

## 2. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_cost3_rq/logs/Amazon_2018_Instruments/Dec-10-2026_08-46-25`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `30c756090fbf0a283b0b60a539d6b7f2d51360e98bfbab9ff2286b580f74a53d`;SID SHA `130b83da…`。
- SID 质量门禁:collision 0.0 < 0.40 通过;quant_error 0.253、effective_rank 9.49 仅告警。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.086751** | 0.092080 | **-0.005329** | **+0.016351** |
| test_R@5 | 0.073309 | — | — | — |
| test_NDCG@5 | 0.064282 | — | — | — |
| test_NDCG@10 | 0.068624 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.016351),低于 legacy `0.092080`(-0.005329)。

## 3. 边界

- 未改机制代码/配置字节/seed,未调参;单次重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
