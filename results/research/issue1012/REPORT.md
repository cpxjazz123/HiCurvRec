# Issue #1012 SimVQ / SimRQ 全量重跑报告(Stage2 完成,Stage3 被 SID 硬门槛拒绝)

日期:2026-12-10。ARM `TIGER_2018_simrq_rq`;锁定提交 `3a1005b63d2e0d5350c911c594e69dd98b170e50`;config SHA-256 `097d30545718b82ae8367a4de22f66295c06c50e72b4391a523fdebc725654cc`(字节未变)。未做 Stage4/R2,未绕过门禁。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_f9e0c1f9f9a54a3e8833f49ae53b29b7`;`train_end` 完成,最后 epoch 1000。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`(记录在 state;该 run 的 `completion_receipt.json` 未落盘,worker 已退出,证据以 `train_end` + export manifest + state gate 为准)。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- `train_end`:`final_collision=0.9996976`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`c6f607d7bdfc541437ecca082b272975010448a47723f3cd765fe6b4faa257a0`** |
| checkpoint SHA-256 | `4f85e7beb55b51812b5403360787f122605253e4a2355b94dd48399ecef46441` |
| export manifest | `tokens_match=true`,`differing_items=0`,`rewritten_from_checkpoint=false`(重载差异 0) |
| 三码 collision | **0.999698** |
| 逐层占用 | **`[1, 1, 3]`** |
| 四码唯一 | 9,922(第四项为碰撞计数器) |

该结果与旧 v2 哨兵的严重坍缩形态一致(collision 0.9999、active `[1,1,1]`);1000 epoch 后仍为 `[1,1,3]`。

## 2. Stage3:硬门槛拒绝(未绕过)

`mcp__stage3_start` 返回:

```json
{
  "started": false,
  "refused": "SID quality gate: three-level collision 0.999698 is not below 0.40: 100.0% of the items share an SID with another item",
  "sid_quality": {"allow": false, "collision": 0.9996976416045152}
}
```

- 未使用 `--waive-collision`,未手工开跑;无 Stage3 指标,未做 Stage4/R2。

## 3. 对照值(仅披露,本次无 Stage3 新值)

| 项 | 值 |
|---|---|
| legacy test_R@10 | 无(旧 v2 哨兵 100-epoch collision 0.9999、active `[1,1,1]`,坍缩终止) |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(Stage3 被 `collision < 0.40` 拒绝) |

## 4. 结论

- Stage2 按锁定提交与 1000 epoch 单次完成,确定性门禁通过。
- SID 三码坍缩到 `[1,1,3]` 占用、collision 0.999698;Stage3 硬门槛按规则拒绝,记录 `refused` 原文与 `sid_quality`,不 waiver、不绕过。
- 未改机制代码/配置字节/seed,未调参。
