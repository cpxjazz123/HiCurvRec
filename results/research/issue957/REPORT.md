# Issue #957 REPORT — graphffl 冻结欧氏基线单卡校准(3 次)

## 结果(单卡,global 4096)

| Run | hits | R@10 | SID sha | L1_unique | prefix2 coll | triple coll | er | 守卫 | Stage4 | R2 |
|---|---:|---|---|---:|---:|---:|---:|---|---|---|
| R1 | 2049 | `0.0827144` | `82bb2996` | 237 | `0.432272` | `0.076194` | `0.979238` | OK | PASS | `r2:genrec/477/` |
| R2 | 1925 | `0.0777087` | `93dc3718` | 244 | `0.429147` | `0.072163` | `0.979641` | OK | PASS | `r2:genrec/478/` |
| R3 | 1766 | `0.0712902` | `18b7eb0e` | 241 | `0.431062` | `0.076900` | `0.977827` | OK | PASS | `r2:genrec/480/` |

- 范围 **min 1766 / median 1925 / max 2049**,span **283**;
- **`baseline_ref_single(graphffl) = 2049`**,**`S_single(graphffl) = 2079`**;
- 四卡历史只披露:#700 `2,279.00`、v23 `2,292`、#683 `2,321`、#498 `2,304`。

## 口径

- `world_size=1`,micro-batch 1024,grad accumulation 4 → global 4096,1000 epochs,seed 42,KMeans `random_state=42`;
- Stage3 单卡 150 epochs、beam 20、同轮 trace;target `35653c73…` 与冻结 `#498` 声明一致,代码/输入/target 未改。

## 判定含义

- 三次最高值 2,049 作为 `baseline_ref_single`;后续 ffl 候选用 2,079(`max+30`)判定;
- **风险单列**:三次 span 283,大于 +30 的判定余量。`S_single` 只是 Issue 规定的口径,不能当作统计显著性阈值;
- 单卡最高 2,049 比四卡 2,279 低 230,必须标注口径差异。

## 验证

- 执行副本全量 `39 passed`(含累积等价测试);
- 三次 Stage4 均 PASS(`archive_ready=true, issues=[]`);R2 `477/478/480`;
- 第一次派发在 epoch 801 因客户端中断被终止(`exited_incomplete`,无产物),已记录为执行缺陷并重新派发;
  最终三次均为完整 1000 epochs、exit 0。
