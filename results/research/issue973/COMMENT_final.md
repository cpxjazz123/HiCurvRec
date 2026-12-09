## #973 完成:base_rq 单卡校准(PASS),并修正 Issue 前提

| Run | hits | R@10 | R@5 | SID sha | 守卫 | Stage4 | R2 |
|---|---|---:|---|---|---|---|---|
| R1 | 2029 | `0.0819070` | `0.0687066` | `27659308` | OK | PASS | `r2:genrec/486/` |
| R2 | 1662 | `0.0670919` | `0.0561521` | `96ef3bd3` | OK | PASS | `r2:genrec/487/` |
| R3 | 1801 | `0.0727031` | `0.0603908` | `900f98ce` | OK | PASS | `r2:genrec/488/` |

- 范围 **min 1662 / median 1801 / max 2029**,span **367**;
- **`baseline_ref_single(base_rq) = 2029`**;**`S_single(base_rq) = 2059`**;
- **协议核对**:历史 2,093 的归档 `train_start` 是 `world_size=1`、`batch_size_per_rank=4096`、
  `total_batch_size=4096` —— 历史本来就是**单卡 micro 4096**,Issue 背景的"四卡"前提不成立。
  本轮因此采用与历史完全一致的单卡 4096×1;副本只改 `ARM_NAME`,训练代码零改动。
- 历史 2,093 高于三次最高 2,029(+64),但三次 span 367 远大于 +30;不能据此声称系统差异。
- 三次 SID 准入均 `allow=true`(collision `0.0791–0.0824`;rank 告警 11.86–11.98),容量守卫均 OK;
  Stage4 三次 PASS;R2 `486/487/488`。
- 证据:`results/research/issue973/`。关闭 #973。
