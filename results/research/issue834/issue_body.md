## 任务定位（两段式工作流 — 第一段：前置诊断 + 机制实施，严禁启动 Stage2/3 训练）

#832（`graphwedge K_geo v21` 完整 Stage2/3/4 实跑）已完成并关闭：
- Stage2/C3/Stage3/Stage4/R2 全链 `PASS`（`r2:genrec/427/`），独立 replay `reduction_match=true`、`sid_chain=PASS`。
- 但 Stage3 仅拿到 `2,466 / 24,772`（`R@10 = 0.099548`）：虽然高于冻结欧氏基线 `#501`（`2,451`，`+15`），却**比合法单核 `v11 #786`（`2,569`）倒退 `103` hits**，也低于 `v5 #751`（`2,541`，`-75`）、`R2 163`（`2,550`，`-84`）、`#579`（`2,610`，`-144`）与 `#604`（`2,611`，`-145`）。
- 关键事实：`v11 #786`（`2,569`）本身并未采用被禁的 `K_- * K_+` 双核重写，却比 `v21` 高出 `103` hits；这说明仅 `0.04347` 的 Procrustes 差异（`v21` vs `v11`）背后存在影响 Stage2 量化（`v21` `quant_error=0.13167`, `effective_rank=11.5568`, `l1_hard_er=19.1359`）与 Stage3 L1/L2 判别力（`v21` 第一失误 L1 `12,434` vs `v11` `12,191`）的关键机制差异，不能归因于 `K_- * K_+`。

本 Issue 为 **第一段：机制诊断与实施（严禁启动 Stage2/3/4 训练）**。

---

## 1. 核心诊断与改进任务（无训练）

1. **白盒根因诊断（`v11 #786` `2,569` vs `v21 #832` `2,466`）**
   - 逐行对比 `geokernel_v11`（`#785/#786`）与 `geokernel_v21_wedge`（`#830/#832`）在 `graphwedge` 校准下的全部公式细节差异（`s_local` 符号/绝对值、`s_abs`/`s_global` 权重、幅度包络、核权局部排序、与流形方向的一致性等）；
   - 定量定位为何 `0.04347` 的坐标 Procrustes 差异在 Stage2 造成量化误差/有效秩变化以及 Stage3 103 hits 落差（例如哪些边集/局部邻域被反转或削弱、对扩散图谱/低频-高频分量的影响）。
2. **提出并实施统一公式 `K_geo v22`**
   - 在**同一套零手调统一公式**下修复导致 `graphwedge` 相对 `v11` 倒退 `103` hits 的机制缺陷，使 `graphwedge` 恢复并尽可能超越 `v11`（`2,569`）、进一步逼近 `#579`（`2,610`）；
   - 同时离线验证该统一公式在其余四类模体（`graphm4`、`graphm3`、`graphrecip`、`graphffl`）上的兼容性与目标保真度（检查相对 `v20` 冻结目标的 Procrustes 残差与核权分布，确保不破坏 `graphm4 #828` `2,372`、`graphrecip #818` `2,313`、`graphffl v20 #826` 等已建立增益）。

---

## 2. 硬性约束与路径规范（必须严格遵守）

1. **三条硬性数学约束**：
   - **零曲率严格退化**：当全零曲率（$\sum_j |c_j| = 0$ 或 $g = 0$）时，显式返回 $K_{\mathrm{geo}} \equiv 1$，与冻结欧氏基线逐位等价；
   - **纯流形曲率驱动**：`c` 与 `g` 仅来自流形标定或可学习流形参数，严禁用图曲率（Forman/Ollivier-Ricci/度数/三角闭合度/Jaccard 重叠阻尼等）推导或初始化 `c`；
   - **正定性与通用性**：$K_{\mathrm{geo}} > 0$ 且有界有限，显式零对角对称化；**禁止模体分支、禁止退回双核代数重写（$K_- \cdot K_+$）、禁止依赖 `#604` 模体特化头或只对有负曲率才生效的机制**；`model/*.py` 零改动。
2. **目录与复制起点**：
   - 必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制创建新候选目录 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或已关闭候选复制）；
   - 严禁修改 `tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）。
3. **绝对禁训**：
   - **严禁在本 Issue 内启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**。

---

## 3. 第一段标准验收清单

1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA（注意绑定 `GW.ITEMS_SHA256` 避免 `WedgeTarget` 校验失配）；核验 `model/*.py` 与源树逐字节一致（零 diff）；
2. 写入 `DIAGNOSIS.md`/`DIAGNOSIS.json`，定量给出 `v11` vs `v21` 机制差异与导致 `-103` hits 退化的根因定位，以及 `v22` 在五类模体上的离线目标/保真度对比；
3. 写清 `K_geo v22` 完整公式、纯流形 `c` 参数化、零曲率严格退化与正定有界性；
4. 通过全量 pytest（零曲率 `K≡1` 误差 `<1e-12` 且与欧氏 `build_arrays` 逐位相等、`c→0` 连续、全正/混合符号兼容、入口去自环、同度拓扑对照、未排序 CSR、`curvdiff` 曲率参数 `gradcheck` 非零、零权重等价、五模体隔离/兼容性、无模体分支/无查表/无 `K_- * K_+`）；
5. 通过真实 `world_size=4` DDP smoke（4 ranks gloo，finite/nonzero grad）及至少一条红证变异捕获；
6. 所有证据与目标文件写入 `results/research/issue<编号>/`，完成后即关闭本 Issue 等待下一轮白盒审查。

