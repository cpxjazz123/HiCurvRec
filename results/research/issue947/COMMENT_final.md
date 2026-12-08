## #947 第一段完成 — graphm3 K_geo v33(白盒对齐 v23,禁训)

**根因(白盒诊断):** m3 标定下 anisotropy `0.153799 < 0.265`,v23 与 v32 shell 都取 `w=0`,
权重完全相同(`2.0/0.5/0.2`)。唯一形状差异是 v23 的 **alpha-gated centering**:
- v23 `z_bal = z - alpha*q50(z)`;m3 `alpha=0` → **不居中**;
- v32 shell 无条件 `z_bal = z - q50(z)`;中位偏移 `-0.100362`;
- 核 Pearson `0.999868`;K 中位数 v23 `0.990926` vs shell `1.0`。

**v33 实现:** 从 `graphcoord/TIGER_2018_graphm3_rq` 复制(17→26:16 恰同、2 修改、9 新增);
`model/*.py` 4/4 逐字节一致;`curvdiff_m3.py`/`zero_diag.py` 与 v23 快照逐字节一致。
`graphcoord.py` 按 v23 快照复制(带 `DEGENERATE_RTOL=0.01`),这是目标对齐的必要条件:
用当前复制源构建时 m3 退化子空间使 Procrustes 达 `0.353003`,换 v23 版本后降到 `2.9e-14`。

**对齐结果:**
- 核 K min/q50/max/mean `0.697489/0.990926/1.165267/0.981180`(**与 v23 identity 逐位相同**);
- 范围 `1.670659×`,enhanced/damped `47.61%/52.39%`(等于 v23);
- **目标 Procrustes(v33, v23) = `2.9e-14` < 0.05**;
- 目标 sha `2ba339f3…`,digest `789fe5d7…`,valid `7,852`,motif edges `146,894`。

**验证:** 机制+变异+守卫 **29 passed**(6 变异);全量 **70 passed**;CPU gloo `DDP_OK world=4`;
单卡 CUDA `CUDA_OK`(A100)。零曲率/`g=0` 与 `graphm3.build_arrays` 逐位相等;
未启动 Stage2/SID/Stage3/Stage4,未训练。

证据:`results/research/issue947/`(V23_VS_V32_M3.md / JSON、CONTRACT、HYPOTHESES、
COPY_MANIFEST、TREE_SHA256SUMS、MECHANISM_DIFF、DIAGNOSE、BUILD_TARGET、PYTEST_*、
DDP_GLOO、CUDA_SMOKE、REPORT、VERDICT)。
