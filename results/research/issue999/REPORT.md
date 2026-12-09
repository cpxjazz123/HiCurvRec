# Issue #999 Rotation Trick 全量重跑报告(Stage2 完成,Stage3 被 SID 硬门槛拒绝)

日期:2026-12-10。ARM `TIGER_2018_rot2_rq`;锁定提交 `1252e20cece8`;config SHA-256 `c3a17a03d7c7082e60430697f9e3c64d54491e24f3209ee64992cc557c2be6ba`(字节未变)。未做 Stage4/R2,未绕过任何门禁。

## 1. Stage2(MCP,1000 epoch)

- run `stage2_7a146fc3b8e64ca7983b96bdcf18d827`;`status=completed`,`exit_code=0`。
- 确定性门禁:`status=passed`,`compare={first_batch_sha:true, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- `train_start`:`epochs=1000`,`config_sha256=c3a17a03d7c7…`,`batch_size_per_rank=256`,`total_batch_size=256`(该树单卡分支常量 `SINGLE_CARD_BATCH=256`;历史 legacy 为四卡 4×256,此处如实记录口径差异)。
- 训练耗时 `total_wall_time_s=518.776`。

### SID 记录

| 项 | 值 |
|---|---|
| SID SHA-256 | **`6b80157f7e56f76fec8954ad7abc177d12a2fe8c4f3959903f1b5ad3aa63ffdf`** |
| checkpoint SHA-256 | `967b3030325196cc881c1c3e2d0c8990af64980d4e3473481242c35e2e0b476a` |
| export manifest | `tokens_match=true`,`differing_items=0` |
| trainer final collision | 0.463717(raw_unique 5,321/9,922) |
| 导出三码 collision | **0.463616** |
| 逐层占用 | **`[21, 167, 244]`** |
| 四码唯一 | 9,922 |

## 2. Stage3:硬门槛拒绝(未绕过)

`mcp__stage3_start` 返回:

```json
{
  "started": false,
  "refused": "SID quality gate: three-level collision 0.463616 is not below 0.40: 46.4% of the items share an SID with another item",
  "sid_quality": {"allow": false, "collision": 0.463616206409998}
}
```

- 未使用 `--waive-collision`(那是 owner 显式越权口径,本 Issue 不允许)。
- 无 `item_sids` 可进入 Stage3,因此没有新的 `test_R@10`/R@5/NDCG;未启动 Stage3,未做 Stage4/R2。

## 3. 对照值(仅披露,本次无 Stage3 新值)

| 项 | 值 |
|---|---|
| legacy test_R@10 | 0.070039 |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(Stage3 被 `collision < 0.40` 拒绝) |

## 4. 结论

- Stage2 按锁定版本与 1000 epoch 单次完成,确定性门禁通过。
- 导出 SID 的一级占用仅 21/256,三码 collision 0.4636,超过 Stage3 硬门槛 0.40;按 Issue 规则记录拒绝原因并关闭,**未绕过**。
- 未改机制代码/配置字节/seed,未调参;单次重跑。
