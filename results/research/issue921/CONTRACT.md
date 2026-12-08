# Issue #921 CONTRACT — K_geo v33 机制实施(禁训)

- Issue: #921(body sha256 `f13b0668…`)
- INFRA_MODE: **FROZEN**(Issue 未授权新建/修改 Infra)
- 训练: **否**。只验收实现与单测,严禁 Stage2/SID 准入/Stage3/Stage4。
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v33_rq`
- 机制:`K = exp(clip(g·Ŝ,-50,50))`,`Ŝ = S / RMS_edges(S)`,
  `S = Σ_j w_j sign(c_j) φ_j(d_j)`,`w_j=|c_j|/(Σ|c|+ε)`,
  `φ_j(d)=exp(-(d/σ_j)^2)`,`σ_j` 取冻结 issue572 `block_scales`;
  `g = g_prior = 1.0`(固定先验,不按 test 调)。
- 目标构造:沿用 #918 已验证管线(motif adjacency → 核权 → 零对角扩散 → rank-32 SVD →
  标准化),不再改归一化。
- 硬约束:`g=0` 或 `Σ|c|=0 → K≡1` 且与 `graphwedge.build_arrays` 逐位相等;`K>0` 有界
  (`|g·Ŝ|` clamp);零对角、对称、无自环;纯流形曲率;`model/*.py` 零改动;无模体分支、
  无 `K_-*K_+`、无 `#604` 特化。

## 验收清单

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 复制清单/逐文件 SHA/机制 diff/`model` 零 diff | 零差异 | 源树 | `COPY_MANIFEST.json` |
| C2 | v33 实现 + 目标构造 | 无回归 | 冻结标定+图 | `geokernel_v33_wedge.py` |
| C3 | 零曲率 `K≡1` 且欧氏 `build_arrays` 逐位 | 逐位 | 合成+真实 | pytest |
| C4 | 全正/混合符号、正定有界、去自环、gradcheck、零权重、同度拓扑 | 全过 | 合成+真实 | pytest |
| C5 | 变异 ≥5 全检出 | ≥5/5 | 合成 | pytest |
| C6 | CPU gloo DDP world=4 + 单卡 CUDA smoke | 退出 0 | — | 日志 |
| C7 | 报告 `RMS(S)`/`Ŝ` 分位/`K` 分布/动态范围/`K<1`/`K>1` 占比 + `g_prior` 依据 | 齐全 | 真实图 | `MEASUREMENT.json`,`REPORT.md` |
| C8 | 动态范围建议 ≥3.0× | 记录 | 真实图 | `MEASUREMENT.json` |
| C9 | 严禁 Stage2/SID/Stage3/Stage4 | 无启动 | — | RUN_LOG |
