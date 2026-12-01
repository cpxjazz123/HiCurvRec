# Issue #420 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 生产 rank 收据 | 实际 test 生成 | train_HG-Rec identity write | PASS |
| rank0 manifest | 四 rank+分片 SHA | manifest builder | PASS |
| 调用 merge-only | 不 replay | subprocess merge entry | PASS |
| 目标交叉校验 | target_item/sid | decode_trace strict | PASS |
| 空 run/跨目录 | 拒绝 | merge checks | PASS |
| 实际协议 | 四 rank/1024/4096/150/42/20 | identity fields + log | PASS |
| 失败收据 | 解析/缺字段 | merge wrapper | PASS |
| 合成 fixture | 生产记录函数可合并 | tests | PASS |

Implementation-only; no new training/analysis.
