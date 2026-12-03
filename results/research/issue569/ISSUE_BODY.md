## 阶段一 · 闸门 A 正式通关 → 解锁阶段一 · 闸门 B（`graphm3` 不回退校验）

`#567`（`MultiScaleCurvKernelRQ` on `graphwedge`，`R2 254`）经规则 B 逐行白盒代码审计确认**零实现缺陷（PASS）**，且在 24,772 条测试行上取得 **`2,500` 命中（Recall@10 = `0.100920`、`+49` vs `#501 graphwedge` `2,451`、`+30` vs `#565`）**，大幅超越阶段一闸门 A 通关线（`≥ 2,481` / `≥ +30`）。

按两阶段双闸门研究路线，现正式进入**阶段一 · 闸门 B（低欧氏失真模体不回退校验）**：
- **靶标模体**：无向三角形闭合模体 **`graphm3`**（欧氏基线 `#488`，`R2 197`，`audit_loss = 0.0452` 为所有模体中欧氏失真最低，Recall@10 = `0.09962861295010496` / **`2,468` 命中**）。
- **零手改迁移硬要求**：**保持 `#567` `MultiScaleCurvKernelRQ` 的全部通用机制、数学公式与超参协议 100% 不变（零手改、零调参）**：
  1. 在 `graphm3` 纯模体图上运行完全相同的尺度不变 `curvdiff.build_arrays` 自适应标定 `graphm3` 自身的 4×8 乘积曲率 $c^*_{\text{m3}}$ 与流形嵌入 $Y^*_{\text{m3}}$（绝不硬编码曲率，也绝不复用 `graphwedge` 曲率）；
  2. 使用完全相同的自适应双尺度（`Q50 + Q25`）曲率测地扩散核：
     $$K_{uv}(c^*_{\text{m3}}) = \frac{1}{2}\exp\!\left(-\tau \cdot \frac{D_{c^*_{\text{m3}}}^2(u, v)}{2 \sigma_{\text{coarse}}^2}\right) + \frac{1}{2}\exp\!\left(-\tau \cdot \frac{D_{c^*_{\text{m3}}}^2(u, v)}{2 \sigma_{\text{fine}}^2}\right)$$
     其中 $\tau = \max_k |c^*_{\text{m3}, k}|$，$\sigma_{\text{coarse}} = \text{quantile}_{0.50}$、$\sigma_{\text{fine}} = \text{quantile}_{0.25}$；
  3. 仅重加权 `graphm3` 非零边后，按与 `#488` 完全同口径的对称归一化扩散算子、截断 SVD（rank 32）与标准化生成目标坐标，通过 `target_identity.json` sidecar 绑定。
- **阶段一 · 闸门 B 通关线**：零实现缺陷且 Test R@10 **无负效果（`≥ 2,468` 命中，相对 `#488 graphm3` Δ `≥ 0`）**。一旦通过闸门 B，将正式解锁**阶段二（其余跨模体普遍性验证：`graphm4`、`graphffl`）**。

---

## 路径规范与硬禁止红线
- **复制起点**：必须直接从 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`）逐文件复制；严禁从 `baseline/TIGER_2018_graphcoord_rq` 或 `graphwedge` 目录复制。
- **候选目录**：必须放置于 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphm3_mscurvkernel_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphm3_mscurvkernel_rq`），不要放在 `stage2_RQ-VAE/graphcoord/` 下。
- **硬禁止**：严禁使用原 `beh` 行为正负配对监督；严禁写死单一固定曲率；必须完全移除普通全图共现扩散坐标；严禁修改任何既有基线目录；不做重复运行/多种子/消融/置换/重训参照。

---

## 完整六段验收链路（全部完成方可关闭）

1. **实现与单测**：
   - 登记基线 `#488` Git SHA、复制清单与逐文件哈希（`PROVENANCE.json`）、冻结输入数据 SHA；保持 `model/`、`graphcoord.py`、`graphm3.py` 与 `#488` 字节一致，携带 `target_identity.json` sidecar。
   - 单测覆盖：零曲率退化等价（$c^* = 0 \implies K_{uv} \equiv 1$ 与 `#488` 等价 `< 1e-6`）、双尺度核性质（`Q25 <= Q50`、边权 `(0, 1]`、对称正定）、几何恒等式与数值稳定性、`curvdiff` 曲率标定梯度非零（`gradcheck < 1e-5`）、同度拓扑对照、零权重等价、Mutation 测试、真实 `world_size=4` DDP smoke。
2. **Stage2**：四卡单机 DDP、`world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`。导出 SID 并报告 SID SHA、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`、`quant_error`、`effective_rank`、`graphm3` 自适应标定曲率 $c^*_{\text{m3}}$、$\tau$、$\sigma_{\text{coarse}}$、$\sigma_{\text{fine}}$ 与核权重分布。
3. **SID 准入**：跑既有准入闸门并给出 `allow=true` 与全部数值；被拒绝即停止，不得进入 Stage3。
4. **Stage3**：T5 同一架构、四卡、150 epochs、seed 42、beam 20；同一次运行采集逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：通过 `tools/stage4` 审计，`verdict=PASS`、`archive_ready=true`、`issues=[]`。
6. **报告与阶段一闸门 B 判定**：
   - 同一 24,772 条测试行上报告 Recall@10 相对 **`#488 graphm3`（`2,468`）**、`#551 curvdiff_m3_v2`（`2,289`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）的配对差与行级互换；
   - 报告 L1/L2/L3/4th 首失分解、条件 `L2|L1` 与 `L3|L2`、`er = p_share_pos / p_share_neg`、逐层零命中行占比，并对比 `graphwedge` 与 `graphm3` 自适应演化曲率差异；
   - **阶段一闸门 B 判定**：零实现缺陷且 `≥ 2,468` 命中（无负效果）→ 阶段一双闸门全部通关，正式解锁阶段二（`graphm4` / `graphffl`）。

