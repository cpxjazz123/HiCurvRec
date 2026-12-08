# Issue #933 CONTRACT — K_geo v31 caps 幂律 p=2.0(禁训)

- Issue: #933(body sha256 `140bb376…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v31_rq`
- 机制:与 v30 相同,仅固定先验 `p=2.0`;`cap_1=1+x^p`,`cap_2=1+1.5x^p`,`x=g/G_REF`。
- 目标构造沿用 v28;硬约束同 v30;容量守卫沿用。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 零差异 | `COPY_MANIFEST.json` |
| C2 | v31 实现 + 目标构造 | 无回归 | `geokernel_v31_m4.py` |
| C3 | 零曲率逐位 = `graphm4.build_arrays` | 逐位 | pytest |
| C4 | wedge caps 复现 2.0/2.5 | `<1e-6` | pytest |
| C5 | m4 核范围对齐 v20 1.24801× | 偏差 ≤5% | `MEASUREMENT.json` |
| C6 | caps 单调、`x→0` 连续 | 必过 | pytest |
| C7 | 正定有界、去自环、gradcheck、零权重、同度 | 全过 | pytest |
| C8 | 变异 ≥5 全检出 | ≥5/5 | pytest |
| C9 | 容量守卫 | 回归通过 | pytest |
| C10 | CPU gloo world=4 + 单卡 CUDA | 退出 0 | 日志 |
| C11 | 报告 x/p/caps/K/范围/K<1、v20/v30 对比、wedge 复现 | 齐全 | `MEASUREMENT.json` |
| C12 | 禁 Stage2/SID/Stage3/Stage4 | 无启动 | RUN_LOG |
