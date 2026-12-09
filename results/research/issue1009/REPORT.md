# Issue #1009 HypRQ-VAE 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_hyprq_rq`;锁定提交 `18c85ea1cb5ce26aa4846364086058e05fe18698`;config SHA-256 `1fe4e379f07aa843d15be75e16cac39df775e36d3bcd4947360f65dcfef70a1d`(字节未变)。未做 Stage4/R2。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_b8c5a9110e984e4797542d72ecba7820`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- `train_end`:`final_collision=0.095344`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`4728fdfabbee1422303e114b8c4cb80e003b03294049397ac1080976b06a0f71`** |
| checkpoint SHA-256 | `7234931fd6b43f98fa7a8077699f128ede6845a57bd255b7deec237d927e4045` |
| export manifest | `tokens_match=true`,`differing_items=0`(重载差异 0) |
| 三码 collision | **0.095444** |
| 逐层占用 | **`[234, 256, 256]`** |
| 四码唯一 | 9,922 |

## 2. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_hyprq_rq/logs/Amazon_2018_Instruments/Dec-10-2026_10-33-01`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `73371c6984adbfa4b12c55af2014506005842430621975975e0cb89828d0a9b1`;SID SHA `4728fdfa…`。
- SID 质量门禁:collision 0.0954 < 0.40 通过;quant_error 0.0529 在带内;effective_rank 13.24 仅告警。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.068787** | 0.065800 | **+0.002987** | **-0.001613** |
| test_R@5 | 0.057323 | — | — | — |
| test_NDCG@5 | 0.049826 | — | — | — |
| test_NDCG@10 | 0.053509 | — | — | — |

判定:高于 legacy `0.065800`(+0.002987),低于确定性单卡基线 `0.0704`(-0.001613)。如实记录。

## 3. 边界

- 未改机制代码/配置字节/seed,未调参;单次重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
