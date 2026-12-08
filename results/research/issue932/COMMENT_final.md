## #932 第一段完成 — K_geo v30 caps 幂律缩放(graphm4)

**实现:** 从 `graphcoord/TIGER_2018_graphm4_rq` 复制到
`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v30_rq`;`model/*.py` 4/4 逐字节一致。
保持 v28 的 `score/weighted_adjacency` 不变,仅 caps:
`cap_1=1+x^p`,`cap_2=1+1.5·x^p`,`x=g/G_REF`,`G_REF=0.40509366091111926`,`p=1.315`。
零曲率/零增益 `K≡1` 且与 `graphm4.build_arrays` 逐位相等;目标构造沿用 v28。

**caps/核权(9,754 valid,786,506 edges):**
- m4 `x=0.287280`,`x^p=0.193942` → caps `1.193942 / 1.290913`;
- `K` min/q50/max/mean `0.860520/1.000000/1.145994/1.007659`;
- 动态范围 **`1.33175×`**;`K<1`/`K>1` = `0.5/0.5`;
- **wedge 复现:** `x=1` → caps `2.0/2.5`,误差 `0.0 <1e-6`;
- 目标 sha `ebcc9475…`,digest `c2ea630e…`;vs v29 坐标 Procrustes `0.007853`。

**范围门(重要):** `1.33175×` 相对 v20 `1.24801×` 偏差 **`6.71%`**,
**未达 Issue 的 ≤5% 第二段授权条件**。caps 家族在 `caps=1`(`p→∞`)为 `1.26091×`
(+1.03%),`p=2.0` 为 `1.29078×`(+3.43%);但 `p=1.315` 是固定先验,**未按 test 调整**。
按 Issue 关闭条件(实现+单测/smoke+报告)本 Issue 可关闭;第二段是否签发由白盒审计裁定。

**验证:** 机制+变异+守卫 **28 passed**(5 变异全检出);全量 **66 passed**;
CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue932/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / PYTEST_RED / PYTEST_KERNEL / BUILD_TARGET / MEASUREMENT /
PYTEST_FULL / DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
