# Issue #975 RUN LOG

- issue: #975;body sha256 `da373e818c5bd3d6a2495a6a6ccd99b09037d3d38e7f10a5d804acdf47c7ef59`
- INFRA_MODE BUILD;允许 3 次冻结基线复跑。

## Phase A(2×10 epoch,诊断)

| 步骤 | 日志 | 结果 |
|---|---|---|
| 初始两次 | `PHASE_A_RUN1/2.log`(旧) | 不逐位,epoch-1 loss 差 `6.7e-8` |
| 定位 | `DIVERGENCE.md` | cuBLAS workspace、KMeans 种子、OpenMP 归约 |
| 修复后两次 | `PHASE_A_RUN1/2.log`,`PHASE_A_COMPARE.json` | **SID/checkpoint/loss 逐位一致** |

## Phase B(3×1000 epoch + Stage3)

| run | stage2 run_id | SID sha256 | checkpoint sha256 |
|---|---|---|---|
| R1 | `stage2_a14434f49c6944a4acf987887547c9a4` | `29ba4396…` | `809c35e3…` |
| R2 | `stage2_36226f2409df4bf9b2e289a57a89e6fd` | `29ba4396…` | `9e203395…` |
| R3 | `stage2_92c336d84924448a8760aa96abc579ce` | `29ba4396…` | `1d95c327…` |

- 修复前 v1 三次 SID:`9555ae8f / 4eb7e01a / b56bac81`(各不相同);
- 修复后三次 SID **逐位一致**;checkpoint 仍不同(权重末位残余),详见 `DIVERGENCE.md` §3;
- Stage3 以 per-arm `DETERMINISTIC` 标记启动(FAST/compile 关闭、严格 deterministic):
  - R1 `Dec-09-2026_20-01-45`:1,744 hits,R@10 `0.07040207`,ckpt `b5e6d415…`,Stage4 PASS,R2 `492`;
  - R2 `Dec-09-2026_20-53-20`:1,744 hits,R@10 `0.07040207`,ckpt `b5e6d415…`,Stage4 PASS,R2 `493`;
  - R1 与 R2 的 test_final/checkpoint **逐位一致**;
  - R3 运行中,三代际比较见 `PHASE_B_STAGE3.json`。
