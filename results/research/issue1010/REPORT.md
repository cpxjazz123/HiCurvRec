# Issue #1010 GHRQ-VAE 全量重跑报告(Stage2 完成,Stage3 被 SID 硬门槛拒绝)

日期:2026-12-10。ARM `TIGER_2018_geohrq_rq`;锁定提交 `8255c648d9848ad7893d0bdc846d3ca50b5caf29`;config SHA-256 `17e040af9d4a0c0926c96699b4c476f14ed18943ef159192aeda0bcefc3ebadb`(字节未变)。未做 Stage4/R2,未绕过门禁。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_26455c2e7e634192b67ca66072cc7088`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`batch_size_per_rank=4096`,`total_batch_size=4096`(单卡分支)。
- `train_end`:`final_collision=0.4776255`,`unique_after_extend=9,922`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`ca21d40e3e5a35857eb6973c9972c8509c751c1724b0e1189f5e0c7217a3cf67`** |
| checkpoint SHA-256 | `23d04bda0993df15f46fcbe61e97696f948897bc5b4601ecdd2ac83cd3b8f9b2` |
| export manifest | `tokens_match=true`,`differing_items=0`(重载差异 0) |
| 三码 collision | **0.477827** |
| 逐层占用 | **`[7, 69, 174]`** |
| 四码唯一 | 9,922(第四项为碰撞计数器) |

该机制旧版 100-epoch 哨兵 collision ≈ 0.985(active `[4,10,18]`);本次 1000 epoch 后仍坍缩,`[7,69,174]`、0.4778,超过 Stage3 硬门槛。

## 2. Stage3:硬门槛拒绝(未绕过)

`mcp__stage3_start` 返回:

```json
{
  "started": false,
  "refused": "SID quality gate: three-level collision 0.477827 is not below 0.40: 47.8% of the items share an SID with another item",
  "sid_quality": {"allow": false, "collision": 0.47782705099778267}
}
```

- 未使用 `--waive-collision`,未手工开跑;无 Stage3 指标,未做 Stage4/R2。

## 3. 对照值(仅披露,本次无 Stage3 新值)

| 项 | 值 |
|---|---|
| legacy test_R@10 | 无(旧 v2 哨兵阶段坍缩终止) |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(Stage3 被 `collision < 0.40` 拒绝) |

## 4. 结论

- Stage2 按锁定提交与 1000 epoch 单次完成,确定性门禁通过;SID 三码坍缩到 `[7,69,174]` 占用、collision 0.477827。
- Stage3 硬门槛按规则拒绝;记录 `refused` 原文与 `sid_quality`,不 waiver、不绕过,完成后关闭。
- 未改机制代码/配置字节/seed,未调参。
