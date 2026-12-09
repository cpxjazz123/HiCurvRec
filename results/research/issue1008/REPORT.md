# Issue #1008 GRIT-VQ 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_grit3_rq`;锁定提交 `c7546a17a522829a6702e0df2c3c954bff8986e4`;config SHA-256 `1dd94f90251c33e1fcae6509e464b023d4750d2f87ec287b52610403e3b33a18`(字节未变)。未做 Stage4/R2。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_77d5b763cd6348389b8f2d0f88278cda`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- `train_end`:`final_collision=0.191494`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`3f8b95639c4a2b5271555a1d49decc0e3bfbfd3fec2b8c2b1bf278b4fd53ecaf`** |
| checkpoint SHA-256 | `7751f0dce3523ecabe8a9641d8c0913a9c5a6a5282640967f9303aeccc328870` |
| export manifest | `tokens_match=true`,`differing_items=0`(重载差异 0) |
| 三码 collision | **0.191594** |
| 逐层占用 | **`[244, 252, 256]`** |
| 四码唯一 | 9,922 |

## 2. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_grit3_rq/logs/Amazon_2018_Instruments/Dec-10-2026_09-56-30`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `54f5934dfd30d91aeb887cfdb196df0f123ca60925c433a8f10965c17f8bacf2`;SID SHA `3f8b9563…`。
- SID 质量门禁:collision 0.1916 < 0.40 通过;quant_error 2.881 仅告警;effective_rank 5.64(≤8)。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.082755** | 0.080615 | **+0.002140** | **+0.012355** |
| test_R@5 | 0.068303 | — | — | — |
| test_NDCG@5 | 0.058488 | — | — | — |
| test_NDCG@10 | 0.063117 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.012355),也高于 legacy `0.080615`(+0.002140)。

## 3. 边界

- 未改机制代码/配置字节/seed,未调参;单次重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
