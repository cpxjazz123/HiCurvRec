# Issue #924 CONTRACT — K_geo v35 机制实施(禁训)

- Issue: #924(body sha256 `423d36d1…`)
- INFRA_MODE: **FROZEN**
- 训练: **否**。只验收实现与单测,严禁 Stage2/SID 准入/Stage3/Stage4。
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v35_rq`
- 机制:
  - `P={j:c_j>0}`,`N={j:c_j<0}`;`w_j=|c_j|/Σ_{j∈group}|c_j|`(组内归一化);
  - `S_P=Σ_P w_j φ_j`,`S_N=Σ_N w_j φ_j`,`φ_j=exp(-(d_j/σ_j)^2)`;
  - `S = S_P/RMS_edges(S_P) − S_N/RMS_edges(S_N)`;空组项取 0;
  - `K = exp(L·tanh(g·S/L))`,`L=log(1.706)`,`K_MAX=1.706`,`g=1.0`。
- 目标构造沿用 #918 管线;硬约束同 v34(零曲率逐位 `K≡1`、有界、零对角、对称、
  纯流形、`model/*.py` 零改动、无双核/模体分支/`#604`)。
- L1 守卫沿用 `l1_guard.py`(`L1_collision>0.5` → collapse)。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | 复制/SHA/机制 diff/`model` 零 diff | 零差异 | `COPY_MANIFEST.json` |
| C2 | v35 实现 + 目标构造 | 无回归 | `geokernel_v35_wedge.py` |
| C3 | 零曲率 `K≡1` + 欧氏逐位 | 逐位 | pytest |
| C4 | 双侧合成图:`S` 出现负值且 `K<1` 边存在 | 必须 | pytest |
| C5 | 真实 `graphwedge` 上 `K<1` 占比 >0 | >0 | `MEASUREMENT.json` + pytest |
| C6 | 饱和界、正定有界、去自环、gradcheck、零权重、同度 | 全过 | pytest |
| C7 | 变异 ≥5 全检出 | ≥5/5 | pytest |
| C8 | L1 守卫 | 沿用并验证 | pytest |
| C9 | CPU gloo world=4 + 单卡 CUDA | 退出 0 | 日志 |
| C10 | 报告 RMS_P/RMS_N/S 分位/K/动态范围/占比/空组/对比 | 齐全 | `MEASUREMENT.json` |
| C11 | 禁 Stage2/SID/Stage3/Stage4 | 无启动 | RUN_LOG |
