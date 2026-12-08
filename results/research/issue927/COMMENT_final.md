## #927 完成 — graphm4 迁移 K_geo v28 + 容量感知 L1 守卫

**迁移状态:** `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq` 在 #906/#909 已存在
(v28 核 + issue553 标定 + issue906 目标),本次**复用而不重建**,避免破坏既有实现;
已核验 `score/caps/amplitude/kernel_value/weighted_adjacency` 五个函数与归档 graphwedge
v28 **逐字节相同**,`model/*.py` 4/4 一致。目标 sha `61718b9f…`,valid 9,754。

**核权(graphm4):** curvatures 全正 `0.06045/0.30880/0.06943/0.51511`,
`negative_mass=0`(负组为空,预期);gain `0.116375`;
`K` min/q50/max/mean `0.792879/1.000000/1.252257/1.015103`,范围 `1.579×`,
`K<1`/`K>1` = `0.5000/0.5000`。对照 graphwedge v28 范围 `4.079×`。

**容量感知 L1 守卫:** `L1_norm=(L1−(1−K/N))/(K/N)`,`K=256,N=9922`;
`L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE。
回归:v28 wedge(#901,2,573) `L1_norm=0.03906` → **OK**;v35 `0.03125` → **OK**;
单码坍塌 `L1_norm=0.9961` → **COLLAPSE**。旧 `L1>0.5` 会把两者误判的问题已修复(D1)。

**验证:** 全量 **65 passed**(含守卫 8 + 变异 5,5/5 检出);CPU gloo
`DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。预存身份测试的已归档 wedge 路径已修正。
未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue927/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / MEASUREMENT / PYTEST_RED / PYTEST_GUARD / PYTEST_FULL /
DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
