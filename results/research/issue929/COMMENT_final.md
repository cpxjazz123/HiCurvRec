## #929 第一段完成 — K_geo v29 gain-adaptive caps(graphm4)

**实现:** 从 `graphcoord/TIGER_2018_graphm4_rq` 复制到
`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v29_rq`;`model/*.py` 4/4 逐字节一致。
保持 v28 的 `score/weighted_adjacency` 不变,仅 caps 随标定 gain 缩放:
`cap_1=1+(2−1)/G_REF·g`,`cap_2=1+(2.5−1)/G_REF·g`,
`G_REF=0.40509366091111926`。零曲率/零增益 `K≡1` 且与 `graphm4.build_arrays`
逐位相等;目标构造沿用 v28 管线。

**caps / 核权(9,754 valid,786,506 edges):**
- m4 `g=0.116375` → `cap_1=1.287280`、`cap_2=1.430920`;
- `K` min/q50/max/mean `0.846633/1.000000/1.156954/1.008172`;
- 动态范围 **`1.3665×`**(v28 m4 `1.5794×`,v20 `1.2480×`);`K<1`/`K>1` = `0.5/0.5`;
- **wedge 复现:** `g=0.40509366091111926` 下 `cap_1=2.0`、`cap_2=2.5`,误差 `0.0 <1e-6`;
- 目标 sha `fbe0a71c…`,digest `71286a2c…`;vs v28 坐标 Procrustes `0.02862`。

**验证:** 机制+变异+守卫 **27 passed**(5 变异全检出);全量 **65 passed**;
CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue929/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / PYTEST_RED / PYTEST_KERNEL / BUILD_TARGET / MEASUREMENT /
PYTEST_FULL / DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
