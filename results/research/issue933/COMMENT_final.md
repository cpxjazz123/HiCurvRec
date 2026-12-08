## #933 第一段完成 — K_geo v31 caps 幂律 p=2.0(graphm4)

**实现:** 从 `graphcoord/TIGER_2018_graphm4_rq` 复制到
`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v31_rq`;`model/*.py` 4/4 逐字节一致。
保持 v30 公式与核结构不变,仅固定先验 `p=2.0`:
`cap_1=1+x^p`,`cap_2=1+1.5·x^p`,`x=g/G_REF`,`G_REF=0.40509366091111926`。
零曲率/零增益 `K≡1` 且与 `graphm4.build_arrays` 逐位相等;目标构造沿用 v28。

**caps/核权(9,754 valid,786,506 edges):**
- m4 `x=0.287280`,`x²=0.082530` → caps `1.082530 / 1.123795`;
- `K` min/q50/max/mean `0.877411/1.000000/1.132548/1.007110`;
- 动态范围 **`1.290784×`**,相对 v20 `1.248012×` 偏差 **`3.43% ≤5%`**(授权门满足);
- `K<1`/`K>1` = `0.5/0.5`;
- **wedge 复现:** `x=1` → caps `2.0/2.5`,误差 `0.0 <1e-6`;
- 目标 sha `91581e57…`,digest `07ff5317…`;vs v30 坐标 Procrustes `0.021927`。

**验证:** 机制+变异+守卫 **28 passed**(5 变异全检出);全量 **66 passed**;
CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue933/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / PYTEST_RED / PYTEST_KERNEL / BUILD_TARGET / MEASUREMENT /
PYTEST_FULL / DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
