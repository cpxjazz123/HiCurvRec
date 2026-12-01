# Issue #411 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| smoke_pending | 与 pending worker 一致 | status tool returns smoke_pending, run_id, worker_alive | PASS |
| running | 真实进程 | state running while child live | PASS |
| completed | train_end/artifacts | run 96d... receipt status completed | PASS |
| failed | 真实错误 | worker records failed/exit code | PASS (code path) |
| 唯一 run_id 绑定 | source/logs/metrics | receipt fields + state | PASS |
| 四卡/4096/seed | 真实约定 | receipt world_size=4, global 4096; source digest | PASS |
| 重复提交 | 活跃 run 拒绝 | duplicate start refused | PASS |
| 无日志不通过 | 无结论 | receipt requires train_end+artifacts | PASS |
| 旧 #410 文案 | 追加更正保留旧档 | Correction sections appended | PASS |

No analysis/Stage3 delivery is claimed. R2 182/183 remain historical.
