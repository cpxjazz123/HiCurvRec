## 任务定位（两段式工作流 — 第一段：迁移实施与离线诊断，严禁启动 Stage2/3 训练）

#840（`graphm3 K_geo v23` 完整 Stage2/3/4 实跑）已完成并关闭：
- Stage2/C3（无告警 `allow=true`）/Stage3/Stage4/R2 全链 `PASS`（`r2:genrec/431/`），独立 replay `reduction_match=true`、`sid_chain=PASS`；
- Stage3 取得 **`2,414 / 24,772`**（`R@10 = 0.097449`），相对冻结欧氏基线 `#653` 均值（`2,301.33`）**`+112.67`**，相对 `v13 #797`（`2,344`）**`+70`**，相对 `v7 #763`（`2,377`）**`+37`**，相对 Stage-1 `#579`（`2,366`）**`+48`**，相对 `v22 #838`（`2,254`）**`+160`**，创 `graphm3` 单核家族最优记录。

至此，最终零手调五模体统一公式 **`K_geo v23`** 已在前三个无向模体上得到充分验证：
- `graphwedge`（1/5）：`K_geo v22 #836 = 2,497`（`v23` 在 `alpha=1` 上逐位不变；`v11 #786 = 2,569`）；
- `graphm4`（2/5）：`K_geo v20 #828 = 2,372`（`v23` 走 `w=1 tanh(z)`，核权与 `v20` 逐位一致）；
- `graphm3`（3/5）：`K_geo v23 #840 = 2,414`（超越 Stage-1 `#579`）；

顺次推进 **`graphrecip`（4/5）**：此前 `graphrecip` 实跑停留在 `K_geo v18 #818`（`2,313`，R2 `421`），尚未按最终锁定统一公式 `K_geo v23` 完成正式迁移实施与隔离核验。

本 Issue 为 **第一段：机制实施（严禁启动 Stage2/3/4 训练）**。

---

## 1. 实施与离线诊断任务（无训练、零手调）

1. **零手调端口移植 `K_geo v23` 至 `graphrecip`**
   - 保持 `K_geo v23`（`#839` 过审公式与全部常数，含 `z_bal = z - alpha * q50(z)` 与 `w_k = (1-alpha)*c_k/sum|c| + alpha*|c_k|/sum|c|`）完全不变，仅重绑 `graphrecip` 的冻结校准与无向互惠邻接矩阵；
   - 严禁针对 `graphrecip` 调节任何公式常数、分支或超参数。
2. **离线健康与目标诊断**
   - 对比 `graphrecip K_geo v23` 与 `K_geo v18 #818`（`2,313`）、`baseline_ref`（`#719` `2,234.33`）及 Stage-1 `#729`（`2,282`）的核权分布（min/q25/q50/q75/max/mean/enhanced_share）、Procrustes 残差、`RANK=32` 有效秩及前 5 奇异值；
   - 定量核验 `alpha`（预期 `~7.649e-8`）、`w`（预期 `1.0`）、`gate`（预期 `1.0`）以及 `v23` 相对 `v18`/`v20` 目标的逐位/数值差异，确认与历史 `v18` 实跑目标的保真度与一致性。

---

## 2. 硬性约束与路径规范（必须严格遵守）

1. **三条硬性数学约束**：
   - **零曲率严格退化**：当全零曲率（$\sum_j |c_j| = 0$ 或 $g = 0$）时，显式返回 $K_{\mathrm{geo}} \equiv 1$，与冻结欧氏基线逐位等价；
   - **纯流形曲率驱动**：`c` 与 `g` 仅来自流形标定或可学习流形参数，严禁用图曲率推导或初始化 `c`；
   - **正定性与通用性**：$K_{\mathrm{geo}} > 0$ 且有界有限，显式零对角对称化；禁止模体分支、禁止查表、禁止双核重写（$K_- \cdot K_+$）、禁止 `+1` 模体特化头；`model/*.py` 零改动。
2. **目录与复制起点**：
   - 必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` 逐文件复制创建新候选目录 `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或已关闭候选复制）；
   - 严禁修改 `tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）。
3. **绝对禁训**：
   - **严禁在本 Issue 内启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**。

---

## 3. 第一段标准验收清单

1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA（正确绑定 `graphrecip` 的 `ITEMS_SHA256` 与 `METADATA_SHA256`）；核验 `model/*.py` 与源树逐字节一致（零 diff）；
2. 写入 `DIAGNOSIS.md`/`DIAGNOSIS.json`，定量给出 `graphrecip K_geo v23` 核权、谱、与 `v18` / `v20` / `#729` 的 Procrustes 对比及 `alpha`/`w`/`gate` 隔离验证；
3. 通过全量 pytest（零曲率 `K≡1` 误差 `<1e-12` 且与欧氏 `build_arrays` 逐位相等、`c→0` 连续、全正/混合符号兼容、入口去自环、同度拓扑对照、未排序 CSR、`curvdiff` 曲率参数 `gradcheck` 非零、零权重等价、无模体分支/无查表/无 `K_- * K_+`）；
4. 通过真实 `world_size=4` DDP smoke（4 ranks gloo，finite/nonzero grad）及至少一条红证变异捕获；
5. 所有证据与目标文件写入 `results/research/issue<编号>/`，完成后即关闭本 Issue 等待下一轮白盒审查。

