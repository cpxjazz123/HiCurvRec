## 验收清单冻结(#905 第二段全链)

- Issue body sha256: `c3c7426bf5ed88f35b4c0897a441e0e57490d65d2e6fc2ecf030234520d77b23`;锁定 SHA `45a7ad236f`。
- `INFRA_MODE = FROZEN`;单次完整 Stage2(1000 epochs)+ Stage3(150 epochs),无消融/调参/多种子。
- 目标坐标 sha `58fc9996…`,kernel `min 0.3441 / q50 1.0 / max 1.6813 / mean 0.94247`(第一段冻结)。
- 对照基线:2,451 / v22 2,497 / v27 2,537 / v28 2,573 / v29 2,402 / #604 2,611 / #579 2,610 / base_rq 2,093 / R2 163 2,550 / R2 123 2,566。

C1 目标核对;C2 Stage2 4 卡+SID 指标;C3 准入;`C4` Stage3 4 卡 150 epochs+in-test trace;
C5 Stage4 PASS/archive_ready/issues=[]+R2;C6 24,772 行对照;C7 锁 SHA/协议/无 replay。
