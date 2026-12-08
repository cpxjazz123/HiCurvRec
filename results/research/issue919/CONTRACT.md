# Issue #919 CONTRACT — K_geo v32 机制实施(禁训)

- Issue: #919(body sha256 `9a28fb29…`)
- INFRA_MODE: **FROZEN**(Issue 未授权新建/修改 Infra;只复制候选树并实现机制)
- 训练: **否**。本 Issue 只验收实现与单测,严禁 Stage2/SID/Stage3/Stage4。
- 复制源:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`
- 新树:`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v32_rq`
- 机制:单一有符号曲率指数核 `K_geo = exp(g·S)`,
  `S = Σ_j w_j·sign(c_j)·φ(d_j;σ_j)`,`w_j=|c_j|/(Σ|c|+ε)`,
  `φ(d;σ)=exp(-(d/σ)^2)`(归一化 RBF,φ(0)=1,远处→0),`σ_j` 取冻结 issue572
  `block_scales`,`g` 取冻结 `_load_gain()=0.40509366091111926`(zero-vs-adaptive log-distortion)。
- 目标构造:沿用 #918 已验证管线(motif adjacency → 核权 → 零对角扩散 → rank-32 SVD →
  标准化),不改归一化。
- 硬约束:`g=0` 或 `Σ|c|=0 → K≡1` 且与 `graphwedge.build_arrays` 逐位相等;`K>0` 有界
  (`|S|≤1`,clamp;`K∈[e^{-g},e^{g}]`);零对角、对称、无自环;纯流形曲率;`model/*.py`
  逐字节一致;无模体分支、无 `K_-*K_+`、无 `#604` 特化。
- 冻结输入:`assets/behavior_graph_2018/undirected.npz` sha `21307d05…`,
  `train.parquet` sha `GC.TRAIN_SHA256`(运行时由 `graphcoord.verify_input` 复核)。

## 验收清单

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 复制清单/逐文件 SHA/机制 diff/`model/*.py` 零 diff | 零差异 | 源树 | `COPY_MANIFEST.json` |
| C2 | v32 核与目标构造 | 实现且无回归 | 冻结标定+图 | `geokernel_v32_wedge.py` |
| C3 | 零曲率 `K≡1` 且与欧氏 `build_arrays` 逐位相等 | `<1e-12`/逐位 | 小图+真实图 | pytest |
| C4 | 全正/混合符号、正定有界、零对角/对称、gradcheck、零权重、同度拓扑 | 全过 | 合成+真实 | pytest |
| C5 | 机制变异 ≥5 全检出 | ≥5/5 | 合成 | pytest |
| C6 | CPU gloo DDP world=4 + 单卡 CUDA smoke | 退出 0 | — | 日志 |
| C7 | 核权 min/q50/max/mean 与 v28 对比、目标坐标与 v28 差异 | 记录 | 真实图 | `REPORT.md` |
| C8 | 严禁 Stage2/SID/Stage3/Stage4 | 无启动 | — | RUN_LOG |
