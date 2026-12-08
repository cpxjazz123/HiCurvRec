# Issue #923 CONTRACT — K_geo v34 机制实施(禁训)

- Issue: #923(body sha256 `394c0e3a…`)
- INFRA_MODE: **FROZEN**
- 训练: **否**。只验收实现与单测,严禁 Stage2/SID 准入/Stage3/Stage4。
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v34_rq`
- 机制:`K = exp(L · tanh(g·Ŝ / L))`,`Ŝ = S / RMS_edges(S)`,
  `S = Σ_j w_j sign(c_j) exp(-(d_j/σ_j)^2)`,`w_j=|c_j|/Σ|c|`,
  `L = log(K_MAX)`,`K_MAX = 1.706`(v28 已跑通核权上界,固定先验),
  `g = G_PRIOR = 1.0`(固定先验)。
- 目标构造:沿用 #918 管线(motif adjacency → 核权 → 零对角扩散 → rank-32 SVD → 标准化)。
- L1 守卫:训练后报告检查 `L1_collapse = L1_collision > 0.5`;为真标记 collapse /
  不计入机制判定。**不修改训练核心逻辑**。
- 硬约束:`g=0` 或 `Σ|c|=0 → K≡1` 且与 `graphwedge.build_arrays` 逐位相等;
  `K∈[1/K_MAX,K_MAX]`;零对角、对称、无自环;纯流形曲率;`model/*.py` 零改动;
  无模体分支、无 `K_-*K_+`、无 `#604` 特化。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 零差异 | `COPY_MANIFEST.json` |
| C2 | v34 实现 + 目标构造 | 无回归 | `geokernel_v34_wedge.py` |
| C3 | 零曲率 `K≡1` + 欧氏逐位 | 逐位 | pytest |
| C4 | 饱和界 `K∈[1/K_MAX,K_MAX]`、`g→0` 连续、正负两侧 | 全过 | pytest |
| C5 | 正定有界、去自环、gradcheck、零权重、同度拓扑 | 全过 | pytest |
| C6 | 变异 ≥5 全检出 | ≥5/5 | pytest |
| C7 | L1 守卫:合成 L1 collision >0.5 → collapse | 必判 | pytest |
| C8 | CPU gloo DDP world=4 + 单卡 CUDA smoke | 退出 0 | 日志 |
| C9 | 报告 RMS/Ŝ/K/动态范围/`K<1` 占比/K_max 依据/v28,v33 对比/预测 | 齐全 | `MEASUREMENT.json` |
| C10 | 禁 Stage2/SID/Stage3/Stage4 | 无启动 | RUN_LOG |
