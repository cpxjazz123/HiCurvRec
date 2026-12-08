# Issue #927 CONTRACT — graphm4 迁移 K_geo v28(禁训)+ 容量感知 L1 守卫

- Issue: #927(body sha256 `0ed1a502…`)
- INFRA_MODE: **FROZEN**
- 训练: **否**。只实施 + 单测/smoke,严禁 Stage2/SID 准入/Stage3/Stage4。
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq`
- 机制:**原样移植 v28 核**(`score/caps/amplitude/kernel_value/weighted_adjacency`),
  `c/g` 仅来自 graphm4 的 issue553 标定(全正曲率);目标构造沿用 v28 管线。
- 目标构造零曲率/零增益 → `graphm4.build_arrays` 逐位相等。
- 容量感知 L1 守卫:`L1_norm=(L1−(1−K/N))/(K/N)`,`K=256,N=9922`;
  `L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE;训练后统计检查。
- 硬约束:无模体分支/双核/`#604` 特化/`beh`;`model/*.py` 零改动。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 零差异 | `COPY_MANIFEST.json` |
| C2 | 原样 v28 核 + 目标构造 | 无改动 | `geokernel_v28_m4.py` diff |
| C3 | 零曲率逐位 = `graphm4.build_arrays` | 逐位 | pytest |
| C4 | 正定有界、去自环、gradcheck、零权重、同度 | 全过 | pytest |
| C5 | 变异 ≥5 全检出 | ≥5/5 | pytest |
| C6 | 容量守卫:v28/v35 回归 OK,单码坍塌 COLLAPSE | 必过 | pytest |
| C7 | CPU gloo world=4 + 单卡 CUDA | 退出 0 | 日志 |
| C8 | 报告 K 分布/守卫回归/负组为空 | 齐全 | `MEASUREMENT.json` |
| C9 | 禁 Stage2/SID/Stage3/Stage4 | 无启动 | RUN_LOG |
