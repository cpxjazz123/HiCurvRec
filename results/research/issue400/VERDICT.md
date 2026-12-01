# Issue #400 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 按边权分配 | 3:1 -> 0.375/0.125 | test pass | PASS |
| 总质量 | 1.0 | test pass | PASS |
| 同权退化 | 0.25/0.25 | test pass | PASS |
| 排序/平局 | weight desc, item_id | test pass | PASS |
| 不等权手算 W1 | star W1=0.25 | test pass | PASS |
| 重建目标 | 更新 metadata/指纹 | real graph binary; same sha `b25b625b...` | PASS |
| 旧运行 | 保留真实版本 | R2 170 + old target copy | PASS |

The real frozen undirected graph is binary (all weights 1), so the corrected allocation is mathematically
identical to uniform on this graph. The defect was in the support rule, not the observed target; the target
SHA is unchanged and #397/R2 170 remains valid. Metadata now records the exact probability rule.
