## 背景与前置事实（承接 #826 / #788 / #818 / #822）

- `#826`（`K_geo v20` on `graphffl`，commit `eb34def6db`）在 Part 1 白盒诊断中证实了 **score 组成假设**：
  - 采用单调连续曲率各向异性门控 `w = clip((a - 0.265) / 0.02, 0, 1)`（`a = std(|c|) / mean(|c|)`），**无模体分支、无查表、无 `K_- * K_+`、无 `+1` 正交头**；
  - `graphwedge`（`a=0.251, w=0`）保真 `v11 #786`（Procrustes `0.0435 < 0.05`）；
  - `graphm3`（`a=0.154, w=0`）保真 `v13 #797`（Procrustes `0.0081 < 0.05`）；
  - `graphrecip`（`a=0.516, w=1`）保真 `v18 #818`（Procrustes `0.0000 < 0.05`）；
  - `graphffl`（`a=0.291, w=1`）与 `#774 v9`（`2,437`）**逐位一致**（`sha e2db5b28…`, Procrustes `0.0000`, `K_min 0.820345`）。
- 唯一产生分歧的是 `graphm4`（`a=0.789, w=1`）：相对 `v11 #788`（`2,340`）Procrustes 为 `0.1831`。但需注意：**`v20`（`w=1` 即 `0.5·s_global + 1.0·s_local + tanh`）从未在 `graphm4` 上实施或评估过**（`graphm4` 上 `v11` `2,340` 自身尚低于 `v5` `2,368` 与 `#663` `2,404`）。
- 为回答 `#826` 遗留的决策问题（`v20` 切换到 `w=1` 后在 `graphm4` 上的真实目标几何质量与是否可作为五模体统一核），按两段式规则先启动 **`graphm4` `K_geo v20` Part 1（机制实施 + 白盒诊断，严禁启动训练）**。

## 本轮严格边界（Part 1：机制实施 + 诊断，严禁训练）

- **严禁运行 Stage2 正式训练、SID 导出/准入、Stage3、Stage4 或 R2 上传**。
- **复制起点强制规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq/` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或任何已关闭候选目录复制）；`model/*.py` 必须与复制源逐字节一致。

## 实施与诊断要求

1. **原封不动移植 `K_geo v20` 公式**：
   - 使用与 `#826`（`geokernel_v20_ffl.py`）完全一致的 `K_geo v20` 公式与常数（`TRANSITION_LOW=0.265`, `TRANSITION_WIDTH=0.02` 等），绑定 `graphm4` 冻结标定（`results/research/issue553/motif_m4_curvdiff_coords.npz` 与 `curvdiff_stats.json`）及 `GM4` 邻接矩阵；严禁修改或针对 `m4` 重拟合任何参数。
2. **硬性数学约束核验**：
   - `‖c‖ == 0` 或 `g == 0` 时严格 `K ≡ 1` 且 `build_target` 走 `GM4.build_arrays` 逐位等价分支；`c → 0` 与 `g → 0+` 连续收敛至 `1`；正定有界、零对角对称（`(out - out.T).nnz == 0`）；无模体分支、无查表、`model/*.py` 零 diff。
3. **`graphm4` 白盒诊断（`results/research/issue<N>/DIAGNOSIS.md`）**：
   - 定量对比 `v20(m4)`（`w=1`）与 `v11(m4)`（`2,340`）、`v5(m4)`（`2,368`）、`#553 curvdiff`（`2,313`）的核分布（`min/q25/q50/q75/max/mean/enhanced_share`）、`RANK=32` SVD 奇异值谱/有效秩与 Procrustes 残差，评估 `v20` 在 `m4` 是否健康可用（而非盲目要求对齐 `v11`）。
4. **单测与 DDP 冒烟**：
   - 全量 `pytest` 通过（含零曲率等价、`c→0` 连续性、全正/混合符号兼容、去自环、同度拓扑对照、`curvdiff` `gradcheck` 非零、零权重等价及五模体无分支一致性）；
   - 真实 `world_size=4` DDP smoke 通过；
   - 写入 `results/research/issue<N>/` 并关闭本 Issue，等待下一轮白盒审计后再决定是否授权 `graphm4 v20` 实跑。

