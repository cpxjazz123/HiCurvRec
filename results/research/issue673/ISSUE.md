#673 【图结构监督迭代】graphm3 专家机制：三角形 2-单纯形曲率驱动的单纯复形扩散坐标（SimplicialCurvDiffusionRQ），目标 S(m3) ≥ 2,397
state=OPEN created=2026-12-05T12:39:18Z

## 背景：新路线第 1 个专家机制（m3）

按新三阶段路线，先做逐模体专家机制。现有 v2 在 m3 只有 `2,301`，低于专家门槛 S(m3)=`2,397`（`baseline_ref=2,367` 复跑最高值 +30；单次 `2,468` 仅披露），说明「全局双尺度核 + Jaccard 阻尼」没有利用到 K3 的关键结构。

m3 的欧氏 `audit_loss` 只有 `0.0452`，说明成对图扩散已经拟合得很好；继续在边上调核很难再涨。K3 的本质信息在**闭合三角形这个 2-单纯形（面）**上，而成对扩散只用了边。本专家机制直接针对这一点。

## 机制设计：SimplicialCurvDiffusionRQ

1. **2-单纯形复形**：从 m3 模体图枚举所有三角形（3-团）作为 2-单纯形面集 `T`；边集 `E` 保持不变。
2. **离散曲率权重**：对每条边 `e=(u,v)`，取三角计数 `t_e`（正曲率/闭合度的离散代理），归一化为 `w_T(e)=t_e/max(t)`；对每个面 `σ`，取组合曲率 `κ_σ = 1 - deg(σ)/6`（或等价的角亏），只用于面的权重，不引入可学习参数。
3. **双通道扩散**：
   - 边通道：冻结 m3 的成对扩散矩阵 `P_E`（与 `graphm3.build_arrays` 完全一致）；
   - 面通道：由面-节点关联矩阵 `H` 构造超图随机游走 `P_T = D_v^{-1} H W_T D_e^{-1} H^T`；
   - 组合：`P(λ) = (1-λ) P_E + λ P_T`，对称化后做与冻结管线相同的 rank-32 谱嵌入/归一化，得到 32 维坐标。
4. **λ 的确定（不得用 test 调参）**：`λ = clamp(mean local clustering coefficient of the training motif graph, 0, 1)`，由训练图结构一次性计算并登记；不扫描、不按 Recall 选择。
5. **零曲率严格退化**：`λ=0` 时必须与冻结 m3 target 逐位一致（raw/coords/mu/sd/valid/item_ids/content_digest）。这是硬性单测。
6. **为什么预期在 m3 有增益**：K3 中同三角形的商品共享闭合面结构；面通道把「同面」信号显式加入坐标，弥补成对扩散对高阶闭合结构的欠表达；这是模体特有假设，不是通用性声明。

## 实现与单测

- 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphm3_simplicialcurv_rq`；登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入数据来源与 SHA-256；`model/*.py` 必须与基线逐字节一致。
- 单测必须包含：
  - `λ=0` 端到端等价（逐位一致，误差 0）；
  - 面通道构造正确性（对称、非负、无自环；`H` 的关联关系与三角形枚举一致）；
  - 曲率权重 `w_T` 有界、`κ_σ` 有限；
  - 零权重/零面退化（无三角形时 `P_T` 为空且 `P(λ)=P_E`）；
  - 同度拓扑对照（构造同度但不同三角形数的图，验证面通道确实区分）；
  - 梯度通路（编码器梯度非零）与真实 `world_size=4` DDP smoke；
  - 数值稳定（谱嵌入无 NaN/Inf，范数裁剪生效）。

## Stage2

- 四卡、单机 DDP、每卡一 rank、真实 `world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`；留存四 rank 日志与真实 batch/world 证据；
- 导出 SID 并给出：SID SHA-256、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`（非 null）、`entropy_bits`；
- 额外审计量：`λ`、三角形数、`w_T` 分位数、面通道占比、`P(λ)` 与 `P_E` 的谱差异、坐标与冻结 m3 target 的相对偏差。

## SID 准入

- 跑既有准入闸门并给出 `allow` 与各项数值；被拒绝即停止，不得进入 Stage3。

## Stage3

- T5 同一架构、四卡、150 epochs、seed 42、beam 20；正式 test 只用**同一次运行**采集的逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。

## Stage4

- 必须通过 `tools/stage4` 审计：`verdict=PASS`、`archive_ready=true`、`issues=[]`；完成 R2 归档登记。

## 报告与 S(m3) 判定

- 同一 24,772 条测试行报告 Recall@10、相对 `baseline_ref(m3)=2,367`、S(m3)=`2,397`、单次 `#488=2,468`、`base_rq`（2,093）、`R2 163`（2,550）、`R2 123`（2,566）的配对差与行级互换；
- 报告 L1/L2/L3/完整 SID 首失分解、条件 L2|L1 与 L3|L2、`er = p_share_pos / p_share_neg`、逐层零命中行占比；
- **判定**：零缺陷且 `≥ 2,397` → 该专家通过，下一步进入下一模体（ffl）；零缺陷但 `< 2,397` → 记录失败，在 **m3** 上继续迭代下一个专家机制（先审后进），不得跳到别的模体。

## 硬禁止

- 不得使用 `beh` 行为正负配对监督（含改名/辅助项/混合回用）；
- 不得从任何已关闭候选或归档目录复制起点；必须从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` 复制；不得修改冻结基线目录与 `model/*.py`；
- 不得用 test 指标调 `λ` 或任何超参；不得做重复运行、多随机种子、置换组或消融组（专家机制允许在报告中标注“专家假设”，但不得写死单一固定曲率作为通用声明）。

