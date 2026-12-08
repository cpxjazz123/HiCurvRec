## #924 第一段完成 — K_geo v35 符号分组 RMS 平衡双侧核

**实现:** 从 `graphcoord/TIGER_2018_graphwedge_rq` 复制到
`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v35_rq`;`model/*.py` 4/4 逐字节一致。
按曲率符号分组:`S=S_P/RMS_edges(S_P)−S_N/RMS_edges(S_N)`,
`K=exp(L·tanh(g·S/L))`,`L=log(1.706)`,`K_MAX=1.706`,`g=1.0`。零曲率/零增益
`K≡1` 且与 `graphwedge.build_arrays` 逐位相等;目标构造沿用 #918 未改。

**双侧/范围报告(9,913 valid items,230,728 edges):**
- 负组 `[0]`、正组 `[1,2,3]`;`RMS(S_P)=0.542581`、`RMS(S_N)=0.008350`;
- `S` min/q01/q50/q99/max = `−78.15197 / −0.41330 / 0.92171 / 1.71679 / 1.83745`;
- `K` min/q50/max/mean = `0.58617 / 1.65089 / 1.70413 / 1.62244`;
- 动态范围 **`2.90724×`**;`K<1` / `K>1` = **`0.01304 / 0.98696`**
  (**3,008 条收缩边**),满足“真实图上 K<1 占比 >0”;
- 空负组退化已测(该项取 0、`S≥0`);`S` 极端负值来自小 RMS_N,饱和下取到
  `K=0.58617`,已在报告量化;
- 目标 sha `ce8d44e8…`,digest `1aaf4114…`;vs v28 Procrustes `0.68293`,
  vs v34 `0.01831`。

**验证:** 机制+变异+守卫 **25 passed**(5 变异全检出);全量 **61 passed**;
CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4。
L1 守卫沿用 `l1_guard.py`(`L1_collision>0.5` → collapse)。

证据:`results/research/issue924/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / PYTEST_RED / PYTEST_KERNEL / BUILD_TARGET / MEASUREMENT /
PYTEST_FULL / DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
