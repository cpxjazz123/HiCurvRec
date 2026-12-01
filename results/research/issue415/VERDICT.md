# Issue #415 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| merge-only 入口 | 直接调用 write_trace_from_shards | `merge_existing_trace.py` | PASS |
| 不加载模型 | 无 generate/traced_search/main | import-only + shard merge | PASS |
| 四 rank | 精确 rank0..3 | validation | PASS |
| 行完整/唯一 | duplicates/missing rejected | synthetic tests | PASS |
| 排名一致 | target/item_rank | 0 mismatches on real fixture | PASS |
| checkpoint/config/SID | 绑定 SHA | receipt fields | PASS |
| recall 对账 | test_final | equal | PASS |
| 失败收据 | 具体错误 | bridge no-shards receipt | PASS |
| #414 表述 | 不写完整协议 PASS | Correction appended | PASS |

No training, seed, ablation or test rerun.

## Correction (Issue #418, appended)

The earlier graphclin merge demonstrated row/rank alignment only; the shards do not carry the
now-required identity manifest, so that artifact is evidence-limited and is not a completed
same-run archive by the #418 contract. No new result is inferred from it.
