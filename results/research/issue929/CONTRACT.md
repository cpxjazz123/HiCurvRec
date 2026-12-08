# Issue #929 CONTRACT — K_geo v29 gain-adaptive caps(禁训)

- Issue: #929(body sha256 `ee4c0086…`)
- INFRA_MODE: **FROZEN**;训练: **否**
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v29_rq`
- 机制:保持 v28 结构,仅 caps 随标定 gain 缩放:
  - `cap_1 = 1 + a·g`,`a=(2.0−1)/0.40509366091111926`;
  - `cap_2 = 1 + b·g`,`b=(2.5−1)/0.40509366091111926`;
  - `g` = 该模体 issue553 标定 gain(m4 `0.116375…`;wedge 复现用 `0.405093…`)。
- `g=0` 或 `Σ|c|=0 → caps=1 → K≡1` 且与 `graphm4.build_arrays` 逐位相等。
- 目标构造沿用 v28 管线;硬约束同 v28(有界、零对角、对称、无自环、纯流形、
  `model/*.py` 零改动、无双核/模体分支/`#604`)。
- 容量守卫沿用 `l1_guard_capacity.py`。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 零差异 | `COPY_MANIFEST.json` |
| C2 | v29 实现 + 目标构造 | 无回归 | `geokernel_v29_m4.py` |
| C3 | 零曲率逐位 = `graphm4.build_arrays` | 逐位 | pytest |
| C4 | wedge 复现 `cap_1=2.0`、`cap_2=2.5` | `<1e-6` | pytest |
| C5 | caps 随 g 单调、`g→0` 连续 | 必过 | pytest |
| C6 | 正定有界、去自环、gradcheck、零权重、同度 | 全过 | pytest |
| C7 | 变异 ≥5 全检出 | ≥5/5 | pytest |
| C8 | 容量守卫沿用 | 回归通过 | pytest |
| C9 | CPU gloo world=4 + 单卡 CUDA | 退出 0 | 日志 |
| C10 | 报告 m4 g/caps/K/范围/K<1、wedge 复现、v28/v20 对比 | 齐全 | `MEASUREMENT.json` |
| C11 | 禁 Stage2/SID/Stage3/Stage4 | 无启动 | RUN_LOG |
