# Issue #1000 QINCo 全量重跑报告(Stage2 完成,Stage3 被 SID 硬门槛拒绝)

日期:2026-12-10。ARM `TIGER_2018_qinco3_rq`;候选提交 `b46f744492ca2d9f541395da2764d4ea09d5b391`(含 #941 的 guard→warning 修复);config SHA-256 `61525686d2c9f97673cd430a67d2a4e10b4f7bdf92918aa9bd9ef56a944865a6`。未做 Stage4/R2,未绕过任何门禁。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_f90c52408e09456383ef92be4f9ad4c4`;`status=completed`/完成证据 `train_end`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`config_sha256=61525686d2c9…`,`batch_size_per_rank=1024`,`total_batch_size=1024`(单卡分支;历史 legacy 为四卡 4×1024,口径差异如实记录)。
- `train_end`:`final_collision=0.9984882`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`495036c476db0cfca160968f1c0f503fd7a20730e0f1df5598f2c38168c466cb`** |
| checkpoint SHA-256 | `904e4e206065c5609c6a4a7f411cd57a8783c8ce163cd6525efc9cd257b746e9` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| 三码 collision | **0.998488**(9,907 个商品与其它商品共享三码) |
| 逐层占用 | **`[3, 5, 15]`** |
| 四码唯一 | 9,922(第四项为碰撞计数器) |

这是已知的严重码本坍缩形态(#941 记录过 `collision ≈ 0.998`),本次在确定性单卡框架下复现了同一结果。

## 2. Stage3:硬门槛拒绝(未绕过)

`mcp__stage3_start` 返回:

```json
{
  "started": false,
  "refused": "SID quality gate: three-level collision 0.998488 is not below 0.40: 99.8% of the items share an SID with another item",
  "sid_quality": {"allow": false, "collision": 0.9984882080225761}
}
```

- 未使用 `--waive-collision`,未手工开跑。
- 无 Stage3 指标(`test_R@10`/R@5/NDCG 均不产生),未做 Stage4/R2。

## 3. 对照值(仅披露,本次无 Stage3 新值)

| 项 | 值 |
|---|---|
| legacy test_R@10(waived collision 下) | 0.079162 |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(Stage3 被 `collision < 0.40` 拒绝) |

## 4. 结论

- Stage2 按锁定提交与 1000 epoch 单次完成,确定性门禁通过;SID 三码坍缩到 `[3,5,15]` 占用、collision 0.998488。
- Stage3 硬门槛按规则拒绝;按 Issue 要求记录 `refused` 原文与 `sid_quality`,不绕过、不 waiver,完成后关闭。
- 未改机制代码/配置/seed,未调参。
