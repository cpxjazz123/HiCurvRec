# Issue #414 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 基线复制 | 本地 GraphCoord 逐文件 | yes | PASS |
| bridge_load | 半径二/Tarjan/端点孤立 | hand-graph tests | PASS |
| 训练集合 | train-only, mapped | 9892 sorted ids | PASS |
| L2 权重 | 1+bridge_load, KMeans42 | init receipt | PASS |
| 仅 L2 | L1/L3 normal | code/tests | PASS |
| 重载/指纹 | bridge target/weights/codebook | bridge_init.json | PASS |
| Stage2 | 4 ranks/4096/seed42 | completion receipt | PASS |
| 准入 | collision <0.4 | 0.034166 | PASS |
| Stage3 | frozen protocol | R@10 0.0931697 | PASS (negative) |
| 归档 | five artifacts | decode trace replay refused 989 rows; not uploaded | GAP |

The bridge initialization is implemented and formally trained, but the Stage3 result is negative.
The missing R2 archive is an evidence gap reported to the task owner, not hidden as success.

## Correction (Issue #415, appended)

The Stage3 R@10 above is a repository-reported metric from `test_final.json`, not a full
protocol PASS: the same-run decode-trace shards are absent for this generation, so no merged
decode trace and no four-rank trace/config/checkpoint reconciliation exists. #414's archive gap
remains; no evidence is promoted to a complete Stage3 result.
