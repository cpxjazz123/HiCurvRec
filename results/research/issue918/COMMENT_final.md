## #918 第一段完成 — K_geo v31 实施 + 目标构造白盒诊断

**判定:第一段 PASS(诊断结论为否定)。** v28 与 #579 的目标构造链路逐步骤一致:
把 #579 的权重喂进 v28 管线可复现 #579 目标(残差 `3e-11`),v28 自身目标复现 `1.8e-15`。
因此 v28 vs #579 的坐标差 `0.5719`(sign-aligned)/ `0.5638`(Procrustes)**完全来自 #579 的
被禁止双核权重**(`K_- * K_+`,`beta_-=0.6374`,`beta_+=0.2677`),不是构造偏差。

- #749 的 `0.281` 是 v4 场景(权重与 #579 近乎逐点相等)下 stock `svds` 退化子空间的任意旋转;
  规范化后与 #579 的差反而 `0.280→0.316`,故不可作为对齐手段。
- v31 按 Issue fallback 保留 v28 核与构造(逐字节一致),不做模体分支/双核;目标坐标与 v28
  **逐位相等**(sha `8aaeb221…`,digest `b734d85a…`,valid 9,913;核权 `0.41830/1.0/1.70621/0.95098`)。
- 单测:机制+变异 **18 passed**(5 变异全检出),全量 **54 passed**;CPU gloo `DDP_OK world=4`;
  单卡 CUDA `CUDA_OK`(A100)。`model/*.py` 4/4 逐字节一致。
- **未满足的期望**:v31 vs #579 实测 `0.5719`,未达到「显著小于 0.281」。原因如上;要缩小只能引入
  被禁止的双核或 v4 式拟合映射(#749 已证明匹配边缘也追不回命中)。目标对齐留待后续核侧提案。

证据:`results/research/issue918/`(TARGET_DIFF / DIAGNOSIS / STABILITY / COPY_MANIFEST /
TREE_SHA256SUMS / MECHANISM_DIFF / BUILD_TARGET / TARGET_COMPARE / PYTEST_* / DDP_GLOO / CUDA_SMOKE)。
