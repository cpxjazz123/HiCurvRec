## #955 第一段完成 — graphrecip v36:隔离并对齐 v23 的 k=64 目标坐标系(禁训)

**诊断:** v23 与冻结 k=32 的 top-32 谱数值相同(top5
`1.383743/1.290457/1.277575/1.276850/1.252023`),但 rank 4–31 是 **28 维近退化组**
(相对间隙全部 <1%);k=32 `svds` 的组内基任意旋转,v23 用 **k=64 + `DEGENERATE_RTOL=0.01`**
规范化后截断得到固定基。因此 k=32 目标 vs v23 Procrustes **0.932412**,k=64 规范化后
**1.13e-13**。

**v36 实现:** 从 `graphcoord/TIGER_2018_graphrecip_rq` 复制(16→26:15 恰同、1 修改、10 新增);
`model/*.py` 4/4 逐字节一致;`graphcoord.py` 与冻结基线逐字节相同(`1bed2b3f…`);
**未保留任何已关闭候选文件**。新增 `k64_coords.py`(k=64 + 退化子空间规范化的目标构造),
核沿用 v35/v23 形状。

**对齐结果:**
- valid/edges `2,052 / 7,156` 与 v23 相同,top5 谱相同;
- raw 最大差 `4.24e-13`,**Procrustes(v36, v23) = `1.13e-13` < 0.05**;
- 目标 sha `aa6e5925…`,digest `2bc00334…`(digest 绑定标量元数据,故与 v23 不同)。

**零曲率:** `g=0` 路径使用 k=64 `build_arrays`(`DEGENERATE_RTOL=0.01`),与 v36 builder
逐位相等(含 `content_digest`);与 v23 的 k=64 build 在 float32 精度内一致
(独立 SVD 运行的逐位相等不可达,最大差 `4.24e-13`,已记录)。

**验证:** 29 机制+变异+守卫(6 变异)、全量 **64 passed**;CPU gloo `DDP_OK world=4`;
单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4,未训练。

**第二段预登记:** 零曲率参考已改为 k=64,第二段必须先跑 **k=64 欧氏基线对照**,
不得直接使用冻结 k=32 的 `S_single=2,122`。

证据:`results/research/issue955/`(RECIP_K32_VS_K64.md、CONTRACT、HYPOTHESES、COPY_MANIFEST、
TREE_SHA256SUMS、MECHANISM_DIFF、BUILD_TARGET、PYTEST_*、DDP_GLOO、CUDA_SMOKE、REPORT、VERDICT)。
