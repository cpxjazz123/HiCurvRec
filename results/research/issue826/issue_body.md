## 背景与前置事实（承接 #786 / #788 / #797 / #818 / #822 / #823）

- **五模体基线门禁均已过线**：`graphwedge v11 = 2,569`（`+118`）、`graphm4 v11 = 2,340`（`+34`）、`graphm3 v13 = 2,344`（`+42.67`）、`graphrecip v18 = 2,313`（`+78.67`）、`graphffl v18 = 2,306`（`+27`，但较 `#774 v9` `2,437` 低 `131`）。
- **`#823`（`v19`，禁训）已给出明确负诊断结论**：
  - 单纯在幅值映射端修补低端 cap / 混合 `tanh`（`v19` 仅将 `ffl` vs `#774` Procrustes 从 `0.0583` 微降至 `0.0538`、`K_min` `0.687 → 0.698`）**无法在不破坏 `graphm3`（Procrustes 跳至 `0.348`）的前提下显著逼近 `v9`（`2,437`）**（H13 REFUTED）；
  - 根因：`v18`-vs-`v9` 的差距主要来自 **score 组成**（`2.0·s_abs + 0.5·s_global + 0.2·s_local` vs `v9` `0.5·s_global + 1.0·s_local`），而非幅值 cap；将完整 `v9 tanh` 放到 `v18` score 上反而使 FFL Procrustes 恶化至 `0.0672`。
  - 因此**不对 `v19` 授权消耗算力实跑**，直接依据 `#823` 结论推进针对 **score 组成** 的 `K_geo v20`（Part 1，禁训）。

## 本轮严格边界（Part 1：前置诊断 + 机制实施，严禁训练）

- **严禁运行 Stage2 正式训练、SID 导出/准入、Stage3、Stage4 或 R2 上传**。
- **复制起点强制规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或任何已关闭候选目录复制）；`model/*.py` 必须与复制源逐字节一致。

## 硬约束与 `K_geo v20` 设计要求

1. **纯流形曲率驱动、无模体分支、无查表**：
   - 严禁模体分支、严禁 `.npz` 查表、严禁 `K_- * K_+` 双核重写、严禁 `+1` 正交头、严禁用图曲率推导或初始化 `c`。
   - 围绕 **score 组成（`s_abs` 与 `s_local` 权重）** 设计纯流形曲率驱动的连续解析 transition（利用流形曲率各向异性 `a(c) = std(|c|)/mean(|c|)` 及其连续光滑门控，在 `m3` 近似各向同性区 `a ≈ 0.154` 保持 `2.0·s_abs + 0.2·s_local` 平衡核，而在高各向异性区如 `ffl` `a ≈ 0.291` 与 `m4` `a ≈ 0.790` 平滑切换 score 组成与 `tanh` 映射至 `0.5·s_global + 1.0·s_local` 区间），在前置探针诊断 `DIAGNOSIS.md` 中定量核验：
     - **`graphwedge`（1/5）**：`Procrustes < 0.05` vs `v11 #786`；
     - **`graphm4`（2/5）**：`Procrustes < 0.05` vs `v11 #788`；
     - **`graphm3`（3/5）**：`Procrustes < 0.05` vs `v13 #797`（严防 `0.348` 崩坏）；
     - **`graphrecip`（4/5）**：`Procrustes < 0.05` vs `v18 #818`；
     - **`graphffl`（5/5）**：真正把 score 组成迁移到靠近 `#774 v9`（目标 `Procrustes < 0.03` 且 `K_min > 0.78`，不再停留在 `0.054–0.058`）。
   - 若诊断确认不存在满足所有五模体 `< 0.05` 且无任何拟合过渡常数的纯解析函数，需在 `DIAGNOSIS.md` 中如实定量给出帕累托边界并明确记录不可兼得证明，严禁伪造或硬凑。
2. **零曲率严格退化与连续性**：`‖c‖ == 0` 或 `g == 0` 时严格 `K ≡ 1` 且 `build_target` 走 `GF.build_arrays` 逐位等价分支；`c → 0` 与 `g → 0+` 连续收敛至 `1`。
3. **有向建图与结构不变式**：`K > 0` 有限，显式 `setdiag(0)` 去自环，保序 CSR 赋权（不重排），有向不对称性完整保留。

## 验收清单（Part 1，缺一不可）

1. **前置诊断报告（`results/research/issue<N>/DIAGNOSIS.md`）**：
   - 定量对比 `v20` vs `v18` / `v19` / `#774 (v9)`（`graphffl`）及前四模体冻结参考的核权分布、Pearson/Spearman 与 `RANK=32` SVD Procrustes 残差。
2. **目录、SHA 与零改动校验**：
   - 登记基线 Git SHA、复制清单、逐文件 SHA-256、机制 diff；核验 `model/*.py` 与 `graphcoord/TIGER_2018_graphffl_rq/model/*.py` 零 diff。
3. **目标构建、单测与冒烟**：
   - 构建 `graphffl_geokernel_v20_coords.npz` 与 `identity.json`、`target_identity.json`；
   - 全量 `pytest` 通过（含零曲率 `K≡1` 逐位等价、`c→0` 连续性、全正/混合符号兼容、去自环、同度拓扑对照、未排序 CSR 保序赋权回归、`curvdiff` `gradcheck` 非零、零权重等价及五模体无分支一致性单测）；
   - 真实 `world_size=4` DDP smoke 通过；
   - 写入 `results/research/issue<N>/` 并关闭本 Issue，等待下一轮白盒审计后再行决策是否授权实跑。

