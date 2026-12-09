# Issue #1005 R3-VAE 全量重跑报告(Stage2 完成,Stage3 被 SID 硬门槛拒绝)

日期:2026-12-10。ARM `TIGER_2018_r3_rq`;锁定提交 `88030874d03f2cdf2a7b36a16ca51d83aeebc6e7`(树内无 `config/train_config.json`,常量固化在 `train_rqvae.py`;以该提交与 source digest 锁定)。未做 Stage4/R2,未绕过门禁。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_cab702e063da4f36bd819a13571e7186`;`status=completed`,`exit_code=0`;completion receipt 存在。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- `train_end`:`final_collision=0.8391453`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`2b9a0f0623943cb4ab1a3fc5702111aab2f01abc6f09b218f888a999b1a1505c`** |
| checkpoint SHA-256 | `5df25e59f246188373902fb1d07daa7eec0b38b89a7645198573d7d6ccd29d7e` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| 三码 collision | **0.838843** |
| 逐层占用 | **`[55, 67, 68]`** |
| 四码唯一 | 9,922(第四项为碰撞计数器) |

这是已知的 R3-VAE 坍缩形态(#874 已记录),本次在确定性单卡框架下复现。

## 2. Stage3:硬门槛拒绝(未绕过)

`mcp__stage3_start` 返回:

```json
{
  "started": false,
  "refused": "SID quality gate: three-level collision 0.838843 is not below 0.40: 83.9% of the items share an SID with another item",
  "sid_quality": {"allow": false, "collision": 0.8388429752066116}
}
```

- 未使用 `--waive-collision`,未手工开跑;无 Stage3 指标,未做 Stage4/R2。

## 3. 对照值(仅披露,本次无 Stage3 新值)

| 项 | 值 |
|---|---|
| legacy test_R@10(waived collision 下) | 0.075367 |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(Stage3 被 `collision < 0.40` 拒绝) |

## 4. 结论

- Stage2 按锁定提交与 1000 epoch 单次完成,确定性门禁通过;SID 三码坍缩到 `[55,67,68]` 占用、collision 0.838843。
- Stage3 硬门槛按规则拒绝;记录 `refused` 原文与 `sid_quality`,不 waiver、不绕过,完成后关闭。
- 未改机制代码/常量/seed,未调参。
