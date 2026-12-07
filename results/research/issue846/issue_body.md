## 任务定位（两段式工作流 — 第一段：迁移实施与离线诊断，严禁启动 Stage2/3 训练）

#844（`graphrecip K_geo v23` 完整 Stage2/3/4 实跑）已完成并关闭：
- Stage2/C3（无告警 `allow=true`）/Stage3/Stage4/R2 全链 `PASS`（`r2:genrec/432/`），独立 replay `reduction_match=true`、`sid_chain=PASS`；
- Stage3 取得 `2,289 / 24,772`（`R@10 = 0.092403`），相对冻结基线 `#719` 均值（`2,234.33`）**`+54.67`**，相对 `v9 #772`（`2,266`）`+23`，相对 Stage-1 `#729`（`2,282`）`+7`。

至此，全部 4 个无向模体（`graphwedge` `v22 #836 = 2,497`、`graphm4` `v20 #828 = 2,372`、`graphm3` `v23 #840 = 2,414`、`graphrecip` `v23 #844 = 2,289`）均已完成 `K_geo v23` 统一公式体系下的全链实跑与正增益验证。现在按战略路线推进最后一个模体——**`graphffl`（5/5，有向前馈环扩展）**的最终统一公式 `K_geo v23` 迁移对齐。

本 Issue 为 **第一段：机制实施（严禁启动 Stage2/3/4 训练）**。

---

## 1. 实施与离线诊断任务（无训练、零手调）

1. **零手调端口移植 `K_geo v23` 至 `graphffl`**
   - 保持 `K_geo v23`（`#839` 过审公式与全部常数，含 `z_bal = z - alpha * q50(z)` 与 `w_k = (1-alpha)*c_k/sum|c| + alpha*|c_k|/sum|c|`）完全不变，仅重绑 `graphffl` 的冻结校准与有向 FFL 邻接构建；
   - 严禁针对 `graphffl` 调节任何公式常数、分支或超参数。
2. **离线健康与目标诊断**
   - 对比 `graphffl K_geo v23` 与 `#774 v9`（`2,437`）、`K_geo v20 #826`（`w=1 tanh(z)`，此前与 `#774 v9` bit-identical）、`K_geo v18 #822`（`2,306`）、`baseline_ref`（`#700` `2,279.00`）及 Stage-1 `#683`（`2,321`）的核权分布（min/q25/q50/q75/max/mean/enhanced_share）、Procrustes 残差、`RANK=32` 有效秩及前 5 奇异值；
   - 定量核验 `alpha=0`、`w=1` 下 `v23` 相对 `v20 #826` 与 `#774 v9` 的核权/目标一致度（核对 `tanh(z)` 分支中心化无关性，确认是否完全保留 `v20`/`#774 v9` 目标）。

---

## 2. 硬性约束与路径规范（必须严格遵守）

1. **三条硬性数学约束**：
   - **零曲率严格退化**：当全零曲率（$\sum_j |c_j| = 0$ 或 $g = 0$）时，显式返回 $K_{\mathrm{geo}} \equiv 1$，与冻结欧氏基线逐位等价；
   - **纯流形曲率驱动**：`c` 与 `g` 仅来自流形标定或可学习流形参数，严禁用图曲率推导或初始化 `c`；
   - **正定性与通用性**：$K_{\mathrm{geo}} > 0$ 且有界有限，显式零对角对称化（或对应有向算子规范，无自环）；禁止模体分支、禁止查表、禁止双核重写（$K_- \cdot K_+$）、禁止 `+1` 模体特化头；`model/*.py` 零改动。
2. **目录与复制起点**：
   - 必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` 逐文件复制创建新候选目录 `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/`（严禁从 `_archive/`、`graphcoord_curvature/` 或已关闭候选复制）；
   - 严禁修改 `tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）。
3. **绝对禁训**：
   - **严禁在本 Issue 内启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**。

---

## 3. 第一段标准验收清单

1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA（正确绑定 `graphffl` 的 `ITEMS_SHA256`、`METADATA_SHA256` 及对应图/训练 hash）；核验 `model/*.py` 与源树逐字节一致（零 diff）；
2. 写入 `DIAGNOSIS.md`/`DIAGNOSIS.json`，定量给出 `graphffl K_geo v23` 核权、谱、与 `v20 #826` / `#774 v9` / `v18 #822` / `#683` 的 Procrustes 对比及 `alpha=0`、`w=1` 隔离验证；
3. 通过全量 pytest（零曲率 `K≡1` 误差 `<1e-12` 且与欧氏 `build_arrays` 逐位相等、`c→0` 连续、全正/混合符号兼容、入口去自环、同度拓扑对照、未排序 CSR、`curvdiff` 曲率参数 `gradcheck` 非零、零权重等价、无模体分支/无查表/无 `K_- * K_+`）；
4. 通过真实 `world_size=4` DDP smoke（4 ranks gloo，finite/nonzero grad）及至少一条红证变异捕获；
5. 所有证据与目标文件写入 `results/research/issue<编号>/`，完成后即关闭本 Issue 等待下一轮白盒审查。

