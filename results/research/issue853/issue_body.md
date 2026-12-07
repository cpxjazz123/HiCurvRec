## 任务定位（两段式工作流 — 第一段：RQ-VAE 对齐侧诊断 + 机制实施，严禁启动 Stage2/3 训练）

#849（`K_geo v24` 第一段诊断，禁训）已完成并关闭：
- 离线诊断定量证伪了核构建/扩散算子层的全部五条假说（`H1` 单一 `SECOND_ORDER`、`H2` 行/单侧归一化、`H3` 谱白化、`H4` 目标可分性预测 L1 首失、`H5` 合法算子空间能治 L1），确认 `K_geo v23` 在当前核构建与扩散算子空间下已达三条硬性约束内的帕累托前沿；
- 至此，**全部五类模体已在同一套零手调 `K_geo v23` 统一公式下完成完整 Stage2/3/4 实跑与 R2 归档**：
  - `graphwedge`: `v22 #836 = 2,497`（`+46` vs `#501`，R2 `428`；`v23` 逐位一致）
  - `graphm4`: `v20 #828 = 2,372`（`+66` vs `#495`，R2 `425`；`v23` 逐位一致）
  - `graphm3`: `v23 #840 = 2,414`（`+112.67` vs `#653`，`+48` vs `#579`，R2 `431`）
  - `graphrecip`: `v23 #844 = 2,289`（`+54.67` vs `#719`，`+7` vs `#729`，R2 `432`）
  - `graphffl`: `v23 #848 = 2,292`（`+13.00` vs `#700`，R2 `433`）

注意：`#849` 仅排除了**核权重与扩散目标构建侧**（`geokernel_v23_*.py`）的改进空间，尚未对 **`train_rqvae.py` 侧的图监督对齐与量化层机制**做过系统白盒诊断。

本 Issue 为 **第一段：RQ-VAE 对齐侧机制诊断与实施（严禁启动 Stage2/3/4 训练）**。

---

## 1. 诊断与实施任务（无训练）

1. **白盒审计 `train_rqvae.py` 侧的 L1 瓶颈根因（五模体横向对比）**
   - 检查五模体 `v23` 候选目录中 `train_rqvae.py` 的图坐标对齐损失（`graph_coordinate_loss` / `build_readout` / `GRAPH_WEIGHT_MAX` / `RAMP_START_EPOCH` / `curvdiff` 曲率正则）与 Stage2 码本指标（`l1_hard_er`、`P/N/C`、`L1/L2/L3` collision、`quant_error`）的关系；
   - 重点诊断为何五模体普遍呈现“深层 `L3|L2` 很强（`0.70–0.81`），但 L1 首失偏高（`12,292–13,600`）”——检验编码器输出 `z_e` vs 量化后 `z_q` / `L1` 残差分支上的图监督梯度配比是否存在系统性失衡，以及在不改动 `model/*.py`（零 diff）的前提下，是否存在纯流形/对齐侧的合法改进机制（`K_geo v25`）。
2. **候选实施或论文级汇总收口**
   - **若发现有理论与梯度依据的合法改进**（不违背三条硬约束、`model/*.py` 零 diff、且对五模体无模体分支）：从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 复制创建 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v25_rq/`，完成实现与全部 pytest / 4-rank DDP smoke；
   - **若离线梯度/对齐诊断同样给出负结论**（确认现行 `train_rqvae.py` 对齐机制已无法在不违背约束/不改 `model/*.py` 下进一步改善 L1）：则产出定量负结论表，并同步整理**五模体 `K_geo v23` 论文级统一汇总表**（含 5 个最终臂的精确目录、Git SHA、目标 SHA、SID SHA、Stage2/3 全部核心指标、Stage4 审计编号、R2 目录与配对检验汇总）。

---

## 2. 硬性约束与路径规范（必须严格遵守）

1. **三条硬性数学约束**：
   - **零曲率严格退化**：当全零曲率（$\sum_j |c_j| = 0$ 或 $g = 0$）时，显式返回 $K_{\mathrm{geo}} \equiv 1$，与冻结欧氏基线逐位等价；
   - **纯流形曲率驱动**：`c` 与 `g` 仅来自流形标定或可学习流形参数，严禁用图曲率推导或初始化 `c`；
   - **正定性与通用性**：$K_{\mathrm{geo}} > 0$ 且有界有限，显式零对角对称化；**禁止模体分支、禁止查表、禁止双核重写（$K_- \cdot K_+$）、禁止 `+1` 模体特化头**；`model/*.py` 零改动。
2. **目录与复制起点**：
   - 如新建候选目录，必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制至 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v25_rq/`；
   - 严禁修改 `tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）。
3. **绝对禁训**：
   - **严禁在本 Issue 内启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**。

---

## 3. 第一段标准验收清单

1. 写入 `DIAGNOSIS.md`/`DIAGNOSIS.json`，定量给出 `train_rqvae.py` 侧梯度/对齐诊断结论及五模体 `v23` 完整汇总数据；
2. 如产出 `v25` 候选：登记基线 Git SHA、逐文件 SHA-256、核验 `model/*.py` 零 diff，通过全量 pytest（含零曲率 `K≡1`、混合/全正兼容、去自环、同度拓扑、`gradcheck`、零权重、无模体分支/无查表/无 `K_- * K_+`）及 4-rank gloo DDP smoke 与红证捕获；
3. 所有证据写入 `results/research/issue<编号>/`，完成后即关闭本 Issue 等待下一轮白盒审查。

