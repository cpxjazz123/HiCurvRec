## #975 完成:PASS — base_rq 确定性修复,三次 SID 与指标逐位一致

- **根因与修复**(`model/*.py` 零 diff):
  1. `CUBLAS_WORKSPACE_CONFIG=:4096:8` 必须在 `import torch` 前设置;
  2. `model/layers.py` 的 `KMeans(n_init="auto")` 无 `random_state` → 在校准树内绑定固定
     `random_state=SEED, n_init=1, algorithm="lloyd"`;
  3. sklearn KMeans 的 OpenMP 归约跨进程不逐位 → 入口 `OMP/OPENBLAS/MKL_NUM_THREADS=1` +
     `KMeans.fit` 外包 `threadpoolctl.threadpool_limits(1)`(对 MCP worker 预导入 torch 的场景仍生效)。
- **Phase A**(2×10 epoch):SID `8bdbffcc…`、checkpoint `01b994c7…`、loss `59695675…` 两次**逐位一致**。
- **Phase B Stage2**(3×1000 epoch):修复前 v1 三次 SID `9555ae8f/4eb7e01a/b56bac81`;
  修复后三次 **`29ba4396…` 逐位一致**。checkpoint 字节仍不同(权重末位残留,不影响 SID)。
- **Phase B Stage3**(3×150 epoch,确定性模式):
  - 三次 **1,744 hits**,R@10 `0.07040207`,R@5 `0.05804941`,NDCG@10 `0.05418853`,
    checkpoint `b5e6d415…` —— **全部逐位一致,span 0**;
  - Stage4 三次 PASS;R2 `492/493/494`;对照 #973 的 span 367,差异已消除。
- **运行时代价**:确定性 Stage3 ~52 min/次(compile 关闭),对照 `FAST=True+compile` ~28–31 min,约 **1.8×**。
- **可复用入口**:Stage2 树 `TIGER_2018_base_rq_deterministic_calib_rq`;Stage3 通过 per-arm
  `results/stage3_T5Train/<arm>/DETERMINISTIC` 标记(或 `GENREC_DETERMINISTIC=1`)进入确定性模式。
- 审计/分叉/残余来源见 `DETERMINISM_AUDIT.md`、`DIVERGENCE.md`、`REPORT.md`;受保护面测试 35 passed。
