## #919 第一段完成 — K_geo v32 单一有符号曲率指数核

**实现:** 从 `graphcoord/TIGER_2018_graphwedge_rq` 复制到
`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v32_rq`;`model/*.py` 4/4 逐字节一致。
核为 `K=exp(clip(g·S,-50,50))`,`S=Σ_j w_j sign(c_j) exp(-(d_j/σ_j)^2)`,
`w_j=|c_j|/Σ|c|`,`σ_j` 取冻结 issue572 `block_scales`,`g=_load_gain()=0.40509366091111926`。
零曲率/零增益 `K≡1` 且与 `graphwedge.build_arrays` **逐位相等**;目标构造沿用 #918 管线未改。

**目标:** `1b066541…`(digest `b44c4e6f…`),valid 9,913;核权
`1.02664 / 1.19171 / 1.41422 / 1.20078`(min/q50/max/mean);vs v28 Procrustes `0.67779`。

**如实记录动态范围不足:** 冻结标定下 `S∈[0.06489,0.85556]` 全正,
`K∈[1.0266,1.4142]`,动态范围 `1.378×`,低于 v28 的 `4.079×`,且没有 `<1` 的收缩边;
单负曲率块权重 `0.14184` < 正曲率块合计 `0.85816`。达到 v28 / #579 动态范围
分别需 `g=1.778 / 7.10`(`g` 是标定/可学习标量,不受 `|S|≤1` 约束)。
按要求只记录上界分析,**未按 test 调参**,未引入双核/模体分支/拟合映射。

**验证:** 机制+变异 **19 passed**(5 变异全检出);全量 **55 passed**;
CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue919/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / PYTEST_RED / PYTEST_KERNEL / BUILD_TARGET / MEASUREMENT / PYTEST_FULL /
DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
