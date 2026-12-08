## 验收清单冻结(#909 第二段全链)

- Issue body sha256: `b89c9fc7e4950ef4d589796e05da8250cdab7513c6c9bf28a300c6bca08a52bb`;锁定 SHA `0f5fd134d3`。
- `INFRA_MODE = FROZEN`;单次完整 Stage2(1000 epochs)+ Stage3(150 epochs),无消融/调参/多种子。
- 目标坐标 sha `61718b9f…`,kernel `min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151`(第一段冻结)。
- 对照基线:graphm4 基线 2,306 / v20 2,372 / #663 2,404 / base_rq 2,093 / R2 163 2,550 / R2 123 2,566。

C1 目标核对;C2 Stage2 4 卡+SID 指标;C3 准入;C4 Stage3 4 卡 150 epochs+in-test trace;
C5 Stage4 PASS/archive_ready/issues=[]+R2;C6 24,772 行对照;C7 锁 SHA/协议/无 replay。
