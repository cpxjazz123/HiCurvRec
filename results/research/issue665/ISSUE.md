## 背景

阶段二第 1 站 `graphm4` 已完成并通过：

- `#663`：v2 机制零手改迁移到 4-环，β=0 时 target 数组与 `graphm4.build_arrays` 逐位一致（零曲率等价成立）；
- `m4` 基核 `min/max/mean = 1.01179/1.05848/1.03334`，`beta_minus=0`、`beta_plus=0.059946`，φ mean `0.034977`；
- Stage2 `stage2_a11de57175f94d33bc3e3bb55e5cd13b`（collision `0.0328563`，`l1_hard_er 14.1044`），Stage3 **2,404 / 24,772**，相对 4-环欧氏基线 `#495`（2,306）**+98**，Stage4 PASS，R2 `r2:genrec/354/`。

本轮进入阶段二第 2 站：有向传递三角 FFL 模体 `graphffl`。

- 基线：`#498` / R2 205 / 覆盖率 74.90% / Recall@10 `0.09300823510414985` = **2,304 命中**；
- 冻结基线 `graphffl.build_arrays` 使用的模体邻接已是**对称矩阵**（`A_FFL = W_FFL + W_FFL^T`，见 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/graphffl.py:6`），因此 v2 核的对称性要求可直接满足，不需要额外的有向/无向近似。

---

## 硬性前提

- **起点必须逐文件复制自 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`**；严禁从 `_archive/`、`#647`、`#648`、`#663` 或任何已关闭候选/归档目录复制。
- 落盘 `stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq`（不得放进 `graphcoord/`）。
- 机制与超参**零手改**：仅更换模体目标、FFL 标定、路径绑定；不得针对 FFL 调参或改阻尼公式。
- 迁移后先做**端到端零曲率/φ=0 等价校验**：β=0 时 target 数组（raw/coords/mu/sd/valid/item_ids/content_digest）必须与 `graphffl.build_arrays` 逐项一致；不等价先按实现缺陷修复，不得据此判定阶段二结果。

---

## 完整六段验收

1. **实现与单测**
   - 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq`，登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入数据来源与 SHA-256；
   - 将 `#647`/`#648` 的 v2 数学（双尺度球面核 + `(1-φ)` Jaccard 阻尼 + 自环清零）原样移植；`model/*.py` 与 FFL 冻结基线逐字节一致；
   - 明确说明有向 FFL 如何落到对称 `A_FFL` 上、Jaccard 自环/对称化处理，确认无普通全图扩散坐标残留；
   - 单测：FFL 上 `phi=0 ⇒ K_sph^{damp,v2} ≡ K_sph^{FFL base}`（误差 <1e-12）；`phi>0 ⇒ 1 ≤ K < K_base` 严格单调；自环清零且 φ∈[0,1]；真实图核审计 `min/max/mean ≤` 对应 FFL 双尺度基核；零曲率退化（β=0 ⇒ 权重≡1）；几何恒等式/数值稳定性；同度拓扑对照；梯度通路（含 `gradcheck`）与零权重等价；真实 `world_size=4` DDP smoke；
   - 端到端零曲率等价回归（见上）。

2. **Stage2**
   - 四卡、单机 DDP、每卡一 rank、真实 `world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans `random_state=42`；留存四 rank 日志与真实 batch/world 证据；
   - 导出 SID 并给出 SID SHA-256、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`（非 null）、`entropy_bits`，以及 FFL 的 `beta_minus`/`beta_plus`、`curvatures`、φ 分位数（Q10/Q50/Q90/mean）、`kernel_hyp`/`kernel_sph`/`kernel_weight` 的 min/max/mean。

3. **SID 准入**
   - 跑既有准入闸门并给出 `allow` 与各项数值；被拒绝即停止，不得进入 Stage3。

4. **Stage3**
   - T5 同一架构、四卡、150 epochs、seed 42、beam 20；正式 test 只用**同一次运行**采集的逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。

5. **Stage4**
   - 必须通过 `tools/stage4` 审计：`verdict=PASS`、`archive_ready=true`、`issues=[]`，完成 R2 归档登记。

6. **报告与阶段二判定**
   - 同一 24,772 条测试行报告 Recall@10、相对 FFL 欧氏基线 `#498`（2,304，R2 205）、`base_rq`（2,093）、`R2 163`（2,550）、`R2 123`（2,566），以及 `#647`（A 2,578）/`#648`（m3 2,301）/`#663`（m4 2,404）的配对差与行级互换；
   - 报告 L1/L2/L3/完整 SID 首失分解、条件 L2|L1 与 L3|L2、`er = p_share_pos / p_share_neg`、逐层零命中行占比；
   - 单独报告 FFL 上机制实际生效分支（`beta_minus`/`beta_plus`/φ 分布）与端到端等价校验结论；
   - **判定**：确认零实现缺陷且 `≥ 2,304` 记为该模体不劣于欧氏基线；`> 2,304` 记为正增益；`< 2,304` 判定该模体未获普遍增益并如实记录（不得改机制掩盖）。完成后汇总阶段二两个模体的结果。

---

## 硬禁止
- 不得使用 `beh` 行为正负配对监督（含改名/辅助项/混合回用）；
- 不得退化为写死单一固定曲率；必须保留纯模体图扩散坐标；
- 不得从任何已关闭候选或归档目录复制起点；不得修改冻结基线目录与 `model/*.py`；
- 不做重复运行、多随机种子、置换组、消融组或重训参照。

