## 任务定位（两段式工作流 — 第一段：迁移实施与离线诊断，严禁启动 Stage2/3 训练）

#836（`graphwedge K_geo v22` 完整 Stage2/3/4 实跑）已完成并关闭：
- Stage2/C3/Stage3/Stage4/R2 全链 `PASS`（`r2:genrec/428/`），独立 replay `reduction_match=true`、`sid_chain=PASS`；
- Stage3 取得 `2,497 / 24,772`（`R@10 = 0.100799`），较冻结 `#501`（`2,451`）`+46`，较 `v21 #832`（`2,466`）`+31`，并取得楔形家族最优 `L3|L2 = 0.722599` 与最低 `l1_hard_er = 15.3925`；
- 结合 `#830`（合法前沿诊断）与 `#834`（`v22` 目标坐标以 `2.24e-10` Procrustes 残差还原 `v11`，且对 `m4/m3/ffl` `alpha=0` 逐位一致于 `v20`、`recip` 最大核差仅 `2.04e-8`），`K_geo v22` 已确立为三条硬性约束下**不可再通过核函数局部调参突破的最终统一公式**（与 `#579` 残余差距系被禁 `K_- * K_+` 双核边级重分配所致）。

据此锁定最终零手调统一公式 `K_geo v22` 并推进横向迁移：
- `graphm4` 已在 `#828` 完成 `K_geo v20` 完整实跑（`2,372` hits，`+66` vs `#495`，Stage4 `PASS`，R2 `425`），且 `v22` 在 `graphm4` 上 `alpha=0` 逐位一致于 `v20`；
- 顺次推进 **`graphm3`（3/5）**：目前 `graphm3` 最近实跑仍停留在旧版 `K_geo v13 #797`（`2,344` hits），尚未按最终统一公式 `K_geo v22` 完成迁移实施与评估。

本 Issue 为 **第一段：机制实施（严禁启动 Stage2/3/4 训练）**。

---

## 1. 实施与离线诊断任务（无训练、零手调）

1. **零手调端口移植 `K_geo v22` 至 `graphm3`**
   - 保持 `K_geo v22`（`#834` 过审公式与全部常数，含 `w = (1-alpha)*c/sum|c| + alpha*|c|/sum|c|`）完全不变，仅重绑 `graphm3` 的冻结校准与无向三元闭合邻接矩阵；
   - 严禁针对 `graphm3` 调节任何公式常数、分支或超参数。
2. **离线健康与目标诊断**
   - 对比 `graphm3 K_geo v22` 与 `baseline_ref`（`#653` `2,301.33`）、Stage-1 `#579`（`2,366`）、`v7 #763`（`2,377`）及 `K_geo v13 #797`（`2,344`）的核权分布（min/q25/q50/q75/max/mean/enhanced_share）、Procrustes 残差、`RANK=32` 有效秩及前 5 奇异值；
   - 核验 `alpha` 值（预期 `alpha=0`，与 `v20` 公式逐位一致）及目标与冻结图/item hash 绑定一致性。

---

## 2. 硬性约束与路径规范（必须严格遵守）

1. **三条硬性数学约束**：
   - **零曲率严格退化**：当全零曲率（$\sum_j |c_j| = 0$ 或 $g = 0$）时，显式返回 $K_{\mathrm{geo}} \equiv 1$，与冻结欧氏基线逐位等价；
   - **纯流形曲率驱动**：`c` 与 `g` 仅来自流形标定或可学习流形参数，严禁用图曲率推导或初始化 `c`；
   - **正定性与通用性**：$K_{\mathrm{geo}} > 0$ 且有界有限，显式零对角对称化；禁止模体分支、禁止查表、禁止双核重写（$K_- \cdot K_+$）、禁止 `+1` 模体特化头；`model/*.py` 零改动。
2. **目录与复制起点**：
   - 必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` 逐文件复制创建新候选目录 `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v22_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或已关闭候选复制）；
   - 严禁修改 `tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）。
3. **绝对禁训**：
   - **严禁在本 Issue 内启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**。

---

## 3. 第一段标准验收清单

1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA（正确绑定 `graphm3` 的 `ITEMS_SHA256` 与 `METADATA_SHA256`）；核验 `model/*.py` 与源树逐字节一致（零 diff）；
2. 写入 `DIAGNOSIS.md`/`DIAGNOSIS.json`，定量给出 `graphm3 K_geo v22` 核权、谱、与 `v13` / `#579` / `v7` 的 Procrustes 对比及 `alpha=0` 隔离验证；
3. 通过全量 pytest（零曲率 `K≡1` 误差 `<1e-12` 且与欧氏 `build_arrays` 逐位相等、`c→0` 连续、全正/混合符号兼容、入口去自环、同度拓扑对照、未排序 CSR、`curvdiff` 曲率参数 `gradcheck` 非零、零权重等价、无模体分支/无查表/无 `K_- * K_+`）；
4. 通过真实 `world_size=4` DDP smoke（4 ranks gloo，finite/nonzero grad）及至少一条红证变异捕获；
5. 所有证据与目标文件写入 `results/research/issue<编号>/`，完成后即关闭本 Issue 等待下一轮白盒审查。

