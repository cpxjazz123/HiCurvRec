## #921 第一段完成 — K_geo v33 RMS 归一化有符号指数核

**实现:** 从 `graphcoord/TIGER_2018_graphwedge_rq` 复制到
`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v33_rq`;`model/*.py` 4/4 逐字节一致。
`K=exp(clip(g·Ŝ,-50,50))`,`Ŝ=S/RMS_edges(S)`,
`S=Σ_j w_j sign(c_j) exp(-(d_j/σ_j)^2)`,`w_j=|c_j|/Σ|c|`,`σ_j` 取冻结 issue572
`block_scales`;`g=G_PRIOR=1.0`(固定先验,未按 test 调)。零曲率/零增益 `K≡1` 且与
`graphwedge.build_arrays` 逐位相等;目标构造沿用 #918 未改。

**动态范围报告(9,913 valid items,230,728 motif edges):**
- `RMS(S)=0.465544`;`Ŝ` min/q25/q50/q75/max = `0.13939/0.77138/0.93001/1.12175/1.83775`;
- `K` min/q50/max/mean = `1.14957/2.53453/6.28240/2.72182`;
- **动态范围 `5.465×`**(≥3.0,且高于 v28 的 `4.079×`);
- `K<1` / `K>1` 占比 = **`0.000 / 1.000`**:冻结标定下 `S` 全正(负曲率块权重
  `0.14184` < 正曲率 `0.85816`),RMS 是正缩放不能产生收缩边;按要求量化记录,
  未调参、未改 `w_j`;
- 目标 sha `a91aca5c…`,digest `c9cbb301…`;vs v28 Procrustes `0.72125`。

**验证:** 机制+变异 **19 passed**(5 变异全检出);全量 **55 passed**;
CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue921/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / PYTEST_RED / PYTEST_KERNEL / BUILD_TARGET / MEASUREMENT / PYTEST_FULL /
DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
