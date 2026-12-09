# Issue #975 VERDICT

**PASS**。

| 项 | 值 |
|---|---|
| Phase A(2×10 epoch) | SID/checkpoint/loss **逐位一致** |
| Phase B Stage2 SID | **`29ba4396` ×3**(修复前三次不同) |
| Phase B Stage3 hits | **1,744 ×3**,span **0** |
| Stage3 checkpoint | **`b5e6d415…` ×3** |
| Stage4 / R2 | 三次 PASS / `492` `493` `494` |
| 运行时代价 | Stage3 ~52 min vs ~28–31 min(≈1.8×) |
| model/*.py | 零 diff |

对照 #973(span 367、SID 三次不同):SID 差异与 hits span 均已消除。残余仅 Stage2 checkpoint 的
权重末位差异,不影响 SID/Stage3 指标,已在 `DIVERGENCE.md` 登记。
