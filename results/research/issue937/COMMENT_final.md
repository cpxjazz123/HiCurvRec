## #937 第一段完成 — graphm4 K_geo v32(v20 形状登记,禁训)

**根因(白盒诊断):** v28–v31 与 v20 的差距不是 caps 强度,而是核形状:
- score 权重:v20 `abs=0, norm=0.5, local=1.0`;v31 `abs=0.558828, norm=0.5, local=0.5`;
- amplitude:v20 `tanh(z)`;v31 中位数标准化 + caps 压缩(median 强制 0);
- 标定输入完全相同(issue553,sha `b04467a7…`,curvatures/gain/sigmas 一致);
- v31 与 v20 目标 Procrustes `0.048501`,核 Pearson `0.953`。

**v32 实现:** 从 `graphcoord/TIGER_2018_graphm4_rq` 复制 17→26(16 恰同、1 修改、9 新增);
`model/*.py` 4/4 逐字节一致;`zero_diag.py`/`curvdiff_m4.py` 与 v20 快照逐字节一致。
恢复 v20 m4 形状:权重 `0/0.5/1.0`,`amplitude=tanh(z)`。

**对齐结果:**
- 核 K min/q50/max/mean `0.890155/0.993614/1.110925/0.997690`(**与 v20 逐位相同**);
- 范围 `1.248012×`,enhanced/damped `46.02%/53.98%`(等于 v20);
- **目标 Procrustes vs v20 `0.004349` < 0.05**(v31 `0.048501`);
- 目标 sha `c95e9ba9…`,digest `b99f91be…`,valid 9,754,edges 786,506;
- 坐标残差仅来自 `graphcoord.py` 代际(`mu` max `9.34e-5`,`sd` max `1.30e-6`)。

**验证:** 机制+变异+守卫 28 passed;全量 **66 passed**;CPU gloo `DDP_OK world=4`;
单卡 CUDA `CUDA_OK`(A100)。零曲率/`g=0` 与 `graphm4.build_arrays` 逐位相等;未启动
Stage2/SID/Stage3/Stage4,未训练。

证据:`results/research/issue937/`(V20_VS_V31.md / JSON、CONTRACT、COPY_MANIFEST、
TREE_SHA256SUMS、MECHANISM_DIFF、DIAGNOSE、BUILD_TARGET、PYTEST_*、DDP_GLOO、CUDA_SMOKE、
REPORT、VERDICT)。
