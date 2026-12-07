## 背景与前置事实（承接 #786 / #788 / #797 / #809 / #812）

- **`graphwedge`（1/5）**：`K_geo v11 #786` **`2,569`**（`+118` vs `2,451`，Stage4 PASS，R2 `408`）；
- **`graphm4`（2/5）**：`K_geo v11 #788` **`2,340`**（`+34` vs `2,306`，Stage4 PASS，R2 `409`）；
- **`graphm3`（3/5）**：`K_geo v13 #797` **`2,344`**（`+42.67` vs `2,301.33`，Stage4 PASS，R2 `413`）；
- **`graphrecip`（4/5）**：
  - `K_geo v16 #809`（保留 `0.5·s_global`，`alpha=0.07502`）取得 `hits@10 = 2,234`（`enrichment=2.3989` bits，`L2|L1=0.37111`），仅差 `#719` 门禁（`2,234.33`）`-0.33`；
  - `K_geo v17 #812`（锁定 SHA `5139c87844`）将 `norm_weight` 退火至 `7.29e-9`（去掉了 `0.5·s_global`），虽 Stage4 `PASS`（R2 `r2:genrec/420/`），但 **`enrichment` 从 `2.3989` bits 骤降至 `0.9941` bits（`-59%`）**，`hits@10` 跌至 **`2,120`**（`-114` vs `v16`，`-146` vs `v9 #772` `2,266`），证伪了“去掉 `s_global` 有益”的假设（H4 REFUTED）。

## 核心诊断线索（`v16` + `v17` 交叉对照的确定结论）

1. **`0.5·s_global` 是 `graphrecip` 前缀富集度的必要稳定项**：去掉 `0.5·s_global` 直接导致 `v17` 的 SID 富集度从 `2.3989` bits 跌至 `0.9941` bits、L1 首失升至 `13,218`、召回下跌 `114` 命中。
2. **仅保留 `v17` 的 `alpha = clip(rho * exp(-(rho - 1)^2), 0, 1)` 并恢复常数 `norm_weight = 0.5`**：
   - `#810` 自身对照组诊断已测得：当 `norm_weight = 0.5` 且 `alpha = 7.65e-8` 时，`graphrecip` 核场与 `v9 #772`（`2,266`，`+31.67` over `2,234.33`）达到 **Pearson `1.0000`**、目标 **Procrustes `2.15e-8`**（既消除了 `v16` 的 `7.5%` 非对称包络泄漏，又完整保留了 `0.5·s_global` 的 `2.40 bits` 富集度稳定项，且相对 `v17` 有 `Procrustes = 0.8193` 的实质目标跃迁）；
   - 同时 `graphwedge`（`rho=1, alpha=1`）、`graphm3`（`rho=0, alpha=0`）、`graphm4`（`rho=0, alpha=0`）仍与参考场保持 `Procrustes < 0.05`（零回归）。

## 本轮严格边界（Part 1：前置诊断 + 机制实施，严禁训练）

- **严禁运行 Stage2 正式训练、SID 导出/准入、Stage3、Stage4 或 R2 上传**。
- **复制起点强制规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq/` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或任何已关闭候选目录复制）；`model/*.py` 必须与复制源逐字节一致。

## 硬约束与 `K_geo v18` 设计要求

1. **纯流形曲率驱动、无模体分支、无查表、无新增拟合常数**：
   - 严禁模体分支、严禁 `.npz` 查表、严禁 `K_- * K_+` 双核重写、严禁 `+1` 正交头、严禁用图曲率推导或初始化 `c`。
   - 保持 `alpha = clip(rho * exp(-(rho - 1)^2), 0, 1)`、`gate = 1 - exp(-max(rho - 1, 0)^2)`、`abs_weight = 2.0 * (1 - gate)`、`lw = 0.2 + 0.8 * gate`，并将 **`norm_weight` 恢复为常数 `0.5`**（在 `DIAGNOSIS.md` 定量核验四模体保真与相对 `v17` / `v16` / `v9` 的核场与 `RANK=32` 目标残差）：
     - **`graphwedge`（1/5）**：`Procrustes < 0.05` vs `v11 #786`；
     - **`graphm3`（3/5）**：`Procrustes < 0.05` vs `v13 #797`；
     - **`graphm4`（2/5）**：`Procrustes < 0.05` vs `v11 #788`；
     - **`graphrecip`（4/5）**：消除 `v16` 的 `7.5%` 残余衰减并恢复 `0.5·s_global`，目标对齐 `v9 #772`（`Procrustes < 0.01`, `Pearson > 0.9999`）。
2. **零曲率严格退化与连续性**：`‖c‖ == 0` 或 `g == 0` 时严格 `K ≡ 1` 且 `build_target` 走 `GR.build_arrays` 逐位等价分支；`c → 0` 与 `g → 0+` 连续收敛至 `1`。
3. **结构不变式**：`K > 0` 有界有限，显式零对角对称化（`(out - out.T).nnz == 0`），按原始 CSR 存储顺序赋权。

## 验收清单（Part 1，缺一不可）

1. **前置诊断报告（`results/research/issue<N>/DIAGNOSIS.md`）**：
   - 定量对比 `v18` vs `v17` / `v16` / `v9`（`graphrecip`）及 `v11`/`v13`（`graphwedge`/`graphm4`/`graphm3`）的核权分布、Pearson/Spearman 及 `RANK=32` SVD Procrustes 残差。
2. **目录、SHA 与零改动校验**：
   - 登记基线 Git SHA、复制清单、逐文件 SHA-256、机制 diff；核验 `model/*.py` 与 `graphcoord/TIGER_2018_graphrecip_rq/model/*.py` 零 diff。
3. **目标构建、单测与冒烟**：
   - 构建 `graphrecip_geokernel_v18_coords.npz` 与 `identity.json`、`target_identity.json`；
   - 全量 `pytest` 通过（含零曲率 `K≡1` 逐位等价、`c→0` 连续性、全正/混合符号兼容、去自环、同度拓扑对照、未排序 CSR 赋权回归、`curvdiff` `gradcheck` 非零、零权重等价及四模体无分支一致性单测）；
   - 真实 `world_size=4` DDP smoke 通过；
   - 写入 `results/research/issue<N>/` 并关闭本 Issue，等待下一轮白盒审计后再行授权 Stage2/3/4 实跑。

