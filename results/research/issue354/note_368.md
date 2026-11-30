准入审计证据：**无豁免时入口在训练前拒绝**——对 QINCo2 的 SID（sha abdc7d8d…）调用 `stage3_start`（不带 `waive_collision`）返回 `refused: SID quality gate: three-level collision 0.999798 is not below 0.40`，未启动任何训练。

带豁免的三次运行（R3/rot2/qinco2）与 GRIT（bb31f569…）均为 `collision_gate_waived=true`、`allow` 由 waiver 短路，`sid_quality` 保留实测碰撞与 quant_error/effective_rank（rank 1.0）。它们记为越闸测量，不入通过集；launch 响应记录了 SID 路径与 stage2 run id，可逐一对应日志。
