# Issue #1002 DRQ / base DRQ-VAE 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_drqk_rq`;锁定提交 `9d372b450b7fc854327b63b0c46a88afcb332df2`(树内无 `config/train_config.json`,常量固化在 `train_rqvae.py`;以该提交与 source digest 锁定)。未做 Stage4/R2。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_7886fe21526f4ec0a5be0b02ca96ae65`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- 训练期最后 `ckpt_saved`:`collision=0.9844789`,`raw_unique=154`(pre-refit 坍缩状态)。

### pre/post-refit(机制终点)

| 阶段 | collision | 说明 |
|---|---:|---|
| pre-refit(epoch 1000 checkpoint 记录) | **0.984479** | raw_unique 154/9,922 |
| post-refit(导出 SID) | **0.100786** | 9,922 四码唯一;逐层占用 `[256,256,256]` |

- pre-refit 的逐层占用未落盘(checkpoint 只记 collision/raw_unique),因此不虚构;post-refit 占用由导出 SID 直接计算。
- 终点残差 KMeans refit 报告(`checkpoint["drq"]`):三层各 256 中心;`residual_norm_mean` 0.17226/0.13640/0.11365;`seed=42`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`cc050d834da47062443fcb5dd064454d1aa189318903a8c1301f84d7ffb19e72`** |
| checkpoint SHA-256 | `428493676cc5cfd92df120060f970b97020c0da4d328422edb6484292b6733aa` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| 导出三码 collision | **0.100786** |
| 逐层占用(post-refit) | **`[256, 256, 256]`** |

## 2. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_drqk_rq/logs/Amazon_2018_Instruments/Dec-10-2026_07-06-40`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `7e19ae6f175d0de438e0af9b6c45c45c9b6c12484be3d388cec285aa1781911d`;SID SHA `cc050d83…`。
- SID 质量门禁:collision 0.1008 < 0.40 通过;quant_error 0.1137 仅告警(>0.10);effective_rank 4.96(≤8)。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.079404** | 0.070886 | **+0.008518** | **+0.009004** |
| test_R@5 | 0.065760 | — | — | — |
| test_NDCG@5 | 0.056307 | — | — | — |
| test_NDCG@10 | 0.060684 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.009004),也高于 legacy `0.070886`(+0.008518)。

## 3. 边界

- 未改机制代码/常量/seed,未调参;单次重跑。
- 未做 Stage4、未做 R2、未写额外审计/归档产物。
