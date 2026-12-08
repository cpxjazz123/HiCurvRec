# Issue #932 CONTRACT — K_geo v30 caps 幂律缩放(禁训)

- Issue: #932(body sha256 `b1a202dd…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v30_rq`
- 机制:保持 v28/v29 的 `score/weighted_adjacency` 不变,仅 caps:
  - `x = g / G_REF`,`G_REF=0.40509366091111926`;
  - `cap_1 = 1 + x^p·(2.0−1)`,`cap_2 = 1 + x^p·(2.5−1)`,`p=1.315`(固定先验);
  - `x=1`(wedge)→ caps `2.0/2.5`;`g=0`/`Σ|c|=0 → caps=1 → K≡1` 与
    `graphm4.build_arrays` 逐位相等。
- 目标构造沿用 v28 管线;硬约束同 v28/v29;容量守卫沿用。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 零差异 | `COPY_MANIFEST.json` |
| C2 | v30 实现 + 目标构造 | 无回归 | `geokernel_v30_m4.py` |
| C3 | 零曲率逐位 = `graphm4.build_arrays` | 逐位 | pytest |
| C4 | wedge caps 复现 2.0/2.5 | `<1e-6` | pytest |
| C5 | m4 核范围对齐 v20 1.248× | 偏差 ≤5% | `MEASUREMENT.json` |
| C6 | caps 单调、`x→0` 连续 | 必过 | pytest |
| C7 | 正定有界、去自环、gradcheck、零权重、同度 | 全过 | pytest |
| C8 | 变异 ≥5 全检出 | ≥5/5 | pytest |
| C9 | 容量守卫沿用 | 回归通过 | pytest |
| C10 | CPU gloo world=4 + 单卡 CUDA | 退出 0 | 日志 |
| C11 | 报告 g/x/p/caps/K/范围/K<1、v20/v29/v28 对比、wedge 复现 | 齐全 | `MEASUREMENT.json` |
| C12 | 禁 Stage2/SID/Stage3/Stage4 | 无启动 | RUN_LOG |
