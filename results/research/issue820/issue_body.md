## 背景与前置事实（承接 #786 / #788 / #797 / #818）

至此，**四个无向模体已全部以统一无查表公式通过门禁**：
- **`graphwedge`（1/5）**：`K_geo v11 #786` **`2,569`**（`+118` vs `2,451`，Stage4 PASS，R2 `408`）；
- **`graphm4`（2/5）**：`K_geo v11 #788` **`2,340`**（`+34` vs `2,306`，Stage4 PASS，R2 `409`）；
- **`graphm3`（3/5）**：`K_geo v13 #797` **`2,344`**（`+42.67` vs `2,301.33`，Stage4 PASS，R2 `413`）；
- **`graphrecip`（4/5）**：`K_geo v18 #818`（锁定 SHA `c6efe6e8d4`）已完成干净 Stage2/3/4 全链实跑（4-card DDP `per-rank=1024 / global=4096`，`rank_mismatches=0`，Stage4 `PASS`，R2 `r2:genrec/421/`）：
  - **`hits@10 = 2,313 / 24,772`**（`test_R@10 = 0.09337155`，`NDCG@10 = 0.06865492`）；
  - 较 `#719` 均值（`2,234.33`）**`+78.67`**（`PASS`），较 Stage-1 `#729`（`2,282`）**`+31`**，较 `v9 #772`（`2,266`）**`+47`**，较 `v16 #809`（`2,234`）`+79`。

依据既定路线（`graphwedge → graphm4 → graphm3 → graphrecip` 全部通过后评估 `graphffl` 有向扩展），现启动 **`graphffl`（5/5，有向）第一段：机制实施（严禁启动训练）**。

## 本轮严格边界（Part 1：机制实施，严禁训练）

- **严禁运行 Stage2 正式训练、SID 导出/准入、Stage3、Stage4 或 R2 上传**。
- **复制起点强制规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或任何已关闭候选目录整目录复制）；`model/*.py` 必须与复制源逐字节一致。

## 机制迁移规范（零手调 `K_geo v18` 评估 `graphffl` 有向图）

使用与 `#815`/`#818` 完全一致的零手调纯解析 `K_geo v18` 公式，绑定 `graphffl` 冻结有向流形标定（参见 `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq/` 既有冻结标定输入与有向 FFL 邻接矩阵，`curvatures ≈ [0.6000, 0.3752, 0.6018, 0.2942]`, `gain ≈ 0.19803`, `valid = 6,883`, `directed = true`），**严禁重拟合参数、严禁模体特异分支、严禁 `.npz` 查表**：

- `z = 2.0 * (1 - gate) * s_abs + 0.5 * s_global + (0.2 + 0.8 * gate) * s_local_signed`
- `alpha = clip(rho * exp(-(rho - 1)^2), 0, 1)`，`gate = 1 - exp(-max(rho - 1, 0)^2)`（在 `graphffl` 全正曲率下 `rho = 0`，自然退化为 `alpha = 0, gate = 0`）
- `amp_bal = (1 - gate) * f_bal(z - q50) + gate * tanh(z)`，`cap = WEDGE_GAIN_REF / g`
- `K = exp(g_eff * ((1 - alpha) * amp_bal + alpha * m_asym))`

注意：
1. 保持有向 FFL 邻接的去自环与原始 CSR 存储顺序赋权（严禁在计算 `blocks` 后对副本 `sort_indices()`）；
2. 若有向图建库流程与 `#773/#774` 一致需保留有向非对称权重矩阵构造，请清晰写明并在 `DIAGNOSIS.md` 中对比 `v18`（`f_bal`, `cap = g_wedge / g`）与 `#773/#774`（`v9 tanh`, `2,437`）的核权分布与 `RANK=32` SVD Procrustes 残差。

## 验收清单（Part 1，缺一不可）

1. **基线与校验登记**：记录基线 Git SHA、复制清单、逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 与 `graphcoord/TIGER_2018_graphffl_rq/model/*.py` 零 diff。
2. **硬性数学约束核验**：
   - **零曲率严格退化**：`sum(|c|) == 0` 或 `g == 0` 时 `K ≡ 1`（误差 `<1e-12`），且 `build_target` 显式走 `graphffl` 冻结欧氏 `build_arrays` 逐位等价分支；
   - **连续性与通用性**：`c → 0` 与 `g → 0+` 连续收敛至 `1`；兼容全正与混合符号曲率；无模体分支、无 `K_- * K_+`、无 `+1` 正交头、无查表；
   - **有向建图不变式**：`K > 0` 有限，显式 `setdiag(0)` 去自环，保序 CSR 赋权无错位，有向非对称特征保留。
3. **目标构建与单测 / 冒烟**：
   - 构建 `results/research/issue<N>/graphffl_geokernel_v18_coords.npz` 与 `identity.json`、`target_identity.json`，记录 `K` 分布统计与五模体统一一致性对照；
   - 通过全量 `pytest`（含零曲率等价、`c→0` 连续性、全正/混合符号兼容、去自环、同度拓扑对照、未排序 CSR 赋权回归、`curvdiff` 曲率参数 `gradcheck` 非零、零权重等价）及真实 `world_size=4` DDP smoke；
   - 将诊断与校验结果写入 `results/research/issue<N>/` 并关闭本 Issue，等待下一轮白盒审计通过后再行授权 Stage2/3/4 实跑。

