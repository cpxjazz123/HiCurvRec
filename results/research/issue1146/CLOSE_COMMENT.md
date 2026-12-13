## Issue #1146 completed - `CEILING_PASS`

Zero-training, inference-only beam-20 export with the frozen Phase 1
checkpoint/SID.

| item | value |
|---|---|
| checkpoint | `e9d01a7f...` |
| SID | `221404d6...` |
| candidate dump | `8f475f4a...` |
| rows / beam | 24,772 / 20 |
| hits@10 (strict) | **2,136** |
| hits@20 (all slots) | 2,673 |
| headroom (all slots) | 537 |
| hits@20 (beam only) | 2,657 |
| headroom (beam only) | **521** |

Self-checks: exact `hits@10=2,136`, exact row/target alignment with the Phase 1
eval, checkpoint/SID/dump pins recorded. The 12,743 rows with fallback
`score=null` slots are excluded from the reported gate; the beam-only ceiling
still passes both conditions.

`CEILING_PASS`; next step is **#1147**, the separate signed-`F_orth` Borda
rerank comparison issue. No Stage2/SID/Stage3 training, no Stage4, no replay, no tuning, no SID or
target change.
