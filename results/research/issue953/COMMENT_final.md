## #953 第一段完成 — graphrecip K_geo v35(白盒对齐 v23,禁训)

**白盒诊断:** recip 标定 anisotropy `0.5159` → `w=1`,v23 与 v32 shell 的权重同为
`0/0.5/1.0`、amplitude 同为 `tanh(z)`;唯一差异是 `alpha≈7.6e-8` 的 alpha-gated centering 与
signed/unsigned local 混合。

**v35 实现:** 从 `graphcoord/TIGER_2018_graphrecip_rq` 复制(16→25:15 恰同、1 修改、9 新增);
`model/*.py` 4/4 逐字节一致;`graphcoord.py` 与冻结基线逐字节相同(`1bed2b3f…`);
**未从 v23/任何已关闭候选复制文件**(`closed_candidate_files_retained=[]`)。
混合曲率距离与零对角目标构建为独立实现(`curvdiff_recip.py`、`zero_diag.py`)。

**核对齐:**
- K min/q50/max/mean `0.6260791744829406 / 0.9770542301170859 / 1.5967196492790272 / 1.070624342168408`
  (**与 v23 identity 逐位相同**);
- 范围 `2.550348×`,enhanced `47.79%`;valid `2,052`,edges `7,156`(与 v23 相同);
- 零曲率 `K≡1`,目标与冻结 `graphrecip.build_arrays` 逐位相等(含 `content_digest`)。

**目标差异(如实记录):** v35 目标 sha `213d8d59…`,digest `80620d7d…`;
**Procrustes(v35, v23) = `0.932412`**。原因:`graphcoord` 代际(v23 k=64 退化子空间规范化 vs
冻结 k=32;recip 有效子图仅 2,052 节点)。按 issue 要求冻结 `graphcoord` 不为对齐替换,
这是允许的 lineage 差异(<0.05 不可达,已解释)。

**验证:** 28 机制+变异+守卫(6 变异)、全量 **63 passed**;CPU gloo `DDP_OK world=4`;
单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4,未训练。

证据:`results/research/issue953/`(V23_VS_V32_RECIP.md、CONTRACT、HYPOTHESES、COPY_MANIFEST、
TREE_SHA256SUMS、MECHANISM_DIFF、BUILD_TARGET、PYTEST_*、DDP_GLOO、CUDA_SMOKE、REPORT、VERDICT)。
