# Issue #1011 SDQ-VAE 全量重跑报告(Stage2 完成,Stage3 被导出后 SID 硬门槛拒绝)

日期:2026-12-10。ARM `TIGER_2018_sdq_rq`;锁定提交 `b1ee5c60c3aa0d7f45332dd25783dd42e19eb6cf`;config SHA-256 `0ba76151c6e3e0cb6b60fca435313bcff70cac836a913efc2c13b352c07671af`(字节未变)。未做 Stage4/R2,未绕过门禁。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_28ecfeed141345ed897cf142d89f4d4f`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- trainer `train_end`:`final_collision=0.405463`,`unique_after_extend=9,922`。

### SID:trainer 表 vs 框架导出表

框架的 export gate 在 Stage3 前以 checkpoint 复算并 **rewrite** 了 SID(框架拥有导出,不是绕过):

| 表 | SHA-256 | collision | 逐层占用 |
|---|---|---:|---|
| trainer 导出(`item_sids.trainer.json`) | `90e7f9270210c1cc251e5ad70ef8cb52532c021897a37607d93d9c8cb414cd8c` | 0.405463 | `[156, 98, 256]` |
| 框架导出(`item_sids.json`,Stage3 实际读取) | **`9e70fcb77e8774b551eb8ac0270dc3df1d80211649c15ff701e60f7d410a2897`** | **0.478734** | **`[91, 97, 218]`** |

- export manifest:`tokens_match=true`,`original_differing_items=9,822/9,922`,`rewritten_from_checkpoint=true`。
- checkpoint SHA-256:`b5985f545685e9e5e0de89f13761b251af7773afedcacf121cd0417a2be90335`。
- 该 9,822 项的 checkpoint/trainer 不一致本身是重要记录:它使框架导出的 SID 与训练期 SID 在 collision 上也不同(trade-off 与旧版 0.4278 的坍缩形态一致,但口径必须按 Stage3 实读表报告)。

## 2. Stage3:硬门槛拒绝(未绕过)

`mcp__stage3_start` 返回:

```json
{
  "started": false,
  "refused": "SID quality gate: three-level collision 0.478734 is not below 0.40: 47.9% of the items share an SID with another item",
  "sid_quality": {"allow": false, "collision": 0.47873412618423705}
}
```

- 未使用 `--waive-collision`,未手工开跑;无 Stage3 指标,未做 Stage4/R2。

## 3. 对照值(仅披露,本次无 Stage3 新值)

| 项 | 值 |
|---|---|
| legacy test_R@10 | 无(旧 v2 哨兵 100-epoch collision 0.4278 > 0.40,未跑正式 Stage3) |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(Stage3 被 `collision < 0.40` 拒绝) |

## 4. 结论

- Stage2 按锁定提交与 1000 epoch 单次完成,确定性门禁通过。
- trainer 表 collision 0.405463;框架以 checkpoint 复算后改写为 0.478734(9,822 项不同),Stage3 按改写后的表拒绝,如实记录两个口径。
- 不 waiver、不绕过;未改机制代码/配置字节/seed。
