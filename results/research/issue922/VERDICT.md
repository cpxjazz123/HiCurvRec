# Issue #922 VERDICT

**负结果(流程合规)。** K_geo v33 单卡 global 4096 完成 Stage2(1000 epochs)、Stage3
(150 epochs,同轮 trace)、Stage4 `PASS` 与 R2 六件套;`test_R@10 = 0.0714516`,
hits `1,770 / 24,772`,低于 v28 `2,573` 与 `#501` `2,451`,更低于 `#579` `2,610`。
按 Issue 判定规则:≤2,573 → 记录负结果/无提升,回第一段设计 v34,不锁定统一公式,
不进入横向迁移。

| 验收 | 结果 |
|---|---|
| Stage2 单卡 global 4096 | PASS:`world_size=1, accum=4, global_batch=4096`,日志可复算 |
| SID 指标 | PASS:SID sha、三层碰撞、占用、P/N/C、`l1_hard_er`、entropy、核权齐全 |
| SID 准入 | PASS(`allow=true`;collision 0.0379;quant 0.0918;rank 8.15 warning) |
| Stage3 单卡 | PASS:150 epochs、beam 20、同轮 trace、`rank_mismatches=0` |
| Stage4 | PASS:`archive_ready=true`,`issues=[]` |
| R2 | PASS:六件套上传 `r2:genrec/446/`(54 文件),记入 `r2_ledger.json` |
| 报告 | PASS:配对差/行级互换/首失/条件/零命中/核分布齐全 |
| 禁止项 | PASS:未改核心机制;无双核/模体分支/`#604`;无 beh;未重复运行 |
| 缺陷 | 记录 `completion_receipt.world_size=4` 报告字段错误(不影响训练与产物) |
