## 背景与问题诊断（`#569` 阶段一闸门 B 白盒审计与双模体因果对照）

`#569`（`MultiScaleCurvKernelRQ` 零手改迁移至低欧氏失真模体 `graphm3`，`R2 256`）已完成全部六段验收并经规则 B 逐行白盒代码审计确认**零实现缺陷（PASS）**。但在 24,772 条测试行上取得 `2,361` 命中（`−107` vs `#488 graphm3` 欧氏基线 `2,468`），未能通过阶段一闸门 B（要求 `≥ 2,468` 无负效果）。按双闸门规则，退回主战场 `graphwedge` 迭代更本质的通用自适应曲率机制。

**将 `#567`（`graphwedge` `+49`）与 `#569`（`graphm3` `−107`）放在同一张显微镜下，第一性原理根因暴露无遗**：

| 模体 | 欧氏 `audit_loss` | 自适应标定曲率 $c^*$ | 相对 `c=0` 非欧氏失真增益 $g$ | `#567/#569` 门控 $\tau = \max_k |c_k^*|$ | 最小边权 `min(K)` | Stage3 命中 (Δ) | 分层表现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`graphwedge`** | `0.2122`（极高） | `[-0.319, +0.622, +0.661, +0.645]`（**含负曲率**） | **`40.5%`** | `0.6609` | `0.146` | **`2,500` (`+49`)** | L1 `−333`、L2 `−192` |
| **`graphm3`** | `0.0452`（最低） | `[+0.592, +0.543, +0.511, +0.381]`（**4/4 全正球面**） | **`16.1%`** | **`0.5917`** | **`0.011`**（砍掉 99%！） | `2,361` (`−107`) | **L3 赢 `−156`**，但 L1 `+72` / L2 `+197` |

**根因（离散 Ricci 流符号失配）**：
- `#567/#569` 使用无符号门控 $\tau = \max_k |c_k^*|$ 对所有模体一律施加**单向高斯衰减剪枝核** $\exp(-\tau D^2/(2\sigma^2))$；
- 在含负曲率的开放桥接图 `graphwedge` 上，剪枝跨簇桥边大获成功（`+49`）；
- 但在**全正球面曲率**且原本已高度稀疏闭合的 `graphm3` 上，无符号高斯衰减核把跨社区三角形连接边暴砍至 `0.011`（砍掉 99%），把图切碎成孤岛，伤了 L1/L2 连通性（`l1_hard_er` 从 `13.44` 掉到 `12.45`），即使 L3 赢了 `−156` 仍总计回退 `−107`。
- 按黎曼离散 Ricci 流定律（$\frac{dw}{dt} = -\kappa w$）：**负曲率方向应剪枝解耦跨簇桥边（权重 $\le 1$），而正曲率方向应有界凝聚强化紧密闭合团（权重 $\ge 1$，永不砍断弱连接）！**

---

## 核心机制设计：`RicciSignedKernelRQ`（有符号黎曼 Ricci 曲率双核扩散坐标）

设计**处处连续、零硬编码模体分支、100% 通用自适应且严格零曲率退化**的有符号曲率测地扩散核，将负曲率剪枝与正曲率有界凝聚在统一公式中解耦融合：

1. **步骤一：尺度不变模体自适应曲率标定**：
   - 复用零缺陷 `curvdiff.build_arrays` 对当前模体自动标定 4×8 乘积曲率 $c^* \in (-0.8, +0.8)^4$、流形嵌入 $Y^*$ 以及留出集相对非欧氏失真增益率：
     $$g = \max\!\left(0,\; \frac{L_{c=0} - L_{c^*}}{L_{c=0}}\right) \in [0, 1)$$
     （其中 $L_{c=0}$ 与 $L_{c^*}$ 为 `curvdiff` 已有留出审计量，绝不写死固定曲率，跨模体零手改）。
2. **步骤二：有符号双通道曲率测地核**：
   定义两个关于 $c^*$ 连续的符号门控（$c_{\max} = 0.8$ 为既有曲率上界）：
   - **负曲率剪枝门控**：$\beta_- = \min\!\big(c_{\max},\; 2 \cdot \max_k \max(0, -c_k^*)\big)$
   - **正曲率凝聚门控**：$\beta_+ = g \cdot \max_k \max(0, c_k^*)$

   对纯模体非零边 $(u, v) \in E$，记完整 32 维乘积测地距离为 $D_{c^*}(u,v)$（其边分位数 $\sigma_{50}, \sigma_{25}$），正曲率块（$c_k^* > 0$）测地距离为 $D_+(u,v) = \sqrt{\sum_{k:c_k^*>0} d_k^2(u,v)}$（若无正曲率块则 $D_+ \equiv 0$，其边分位数 $\sigma_{+,50}, \sigma_{+,25}$）：
   $$K_{uv}^{(\text{hyp})} = \frac{1}{2}\exp\!\left(-\beta_- \cdot \frac{D_{c^*}^2(u, v)}{2 \sigma_{50}^2}\right) + \frac{1}{2}\exp\!\left(-\beta_- \cdot \frac{D_{c^*}^2(u, v)}{2 \sigma_{25}^2}\right) \in (0, 1]$$
   $$K_{uv}^{(\text{sph})} = 1 + \beta_+ \cdot \left[\frac{1}{2}\exp\!\left(-\frac{D_+^2(u, v)}{2 \sigma_{+,50}^2}\right) + \frac{1}{2}\exp\!\left(-\frac{D_+^2(u, v)}{2 \sigma_{+,25}^2}\right)\right] \in [1,\; 1 + \beta_+]$$
   $$W_{uv}^{(\text{ricci})} = W_{uv}^{(\text{motif})} \cdot K_{uv}^{(\text{hyp})} \cdot K_{uv}^{(\text{sph})}$$

   **核心几何性质验证**：
   - **严格零曲率退化**：当 $c^* = 0$ 时，$\beta_- = 0 \implies K^{(\text{hyp})} \equiv 1$，$\beta_+ = 0 \implies K^{(\text{sph})} \equiv 1$，$W^{(\text{ricci})} \equiv W^{(\text{motif})}$，100% 逐位退化等价于对应欧氏模体基线；
   - **混合曲率模体（如 `graphwedge`）**：$\beta_- = 0.6374$（完整继承 `#567` 的双尺度桥边剪枝红利），同时叠加 $\beta_+ = 0.2677$ 的正曲率团内凝聚，进一步拉大团内/桥边对比度；
   - **全正球面模体（如 `graphm3`）**：$\beta_- = 0 \implies K^{(\text{hyp})} \equiv 1$（**零剪枝，永不把跨团边砍碎到 `0.011`！**），仅施加 $\beta_+ = 0.0952$ 的温和有界正曲率凝聚（所有边权严格位于 `[1.000, 1.095]`），100% 保住 L1/L2 全局连通性同时获取正曲率团内增益！
3. **步骤三：同口径谱扩散与零坍塌 Stage2**：
   - 对 $W^{(\text{ricci})}$ 执行与 `#501` 完全同口径的对称归一化扩散、截断 SVD（rank 32）与标准化；`model/`、`graphcoord.py`、`graphwedge.py` 与 `#501` 100% 字节一致，通过 `target_identity.json` sidecar 绑定。

---

## 路径规范与硬禁止红线
- **复制起点**：必须直接从 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）逐文件复制；严禁从 `baseline/TIGER_2018_graphcoord_rq` 复制。
- **候选目录**：必须放置于 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_rq`），不要放在 `stage2_RQ-VAE/graphcoord/` 下。
- **硬禁止**：严禁使用原 `beh` 行为正负配对监督；严禁写死单一固定曲率；必须完全移除普通全图共现扩散坐标；严禁修改任何既有基线目录；不做重复运行/多种子/消融/置换/重训参照。

---

## 完整六段验收链路（全部完成方可关闭）

1. **实现与单测**：
   - 登记基线 `#501` Git SHA、复制清单与逐文件哈希（`PROVENANCE.json`）、冻结输入数据 SHA；保持 `model/`、`graphcoord.py`、`graphwedge.py` 与基线字节一致，携带 `target_identity.json` sidecar。
   - 单测覆盖：
     - **零曲率严格退化单测**：$c^* = 0 \implies \beta_- = \beta_+ = 0 \implies K \equiv 1$ 且目标坐标与 `#501` 完全等价（`< 1e-6`）；
     - **有符号 Ricci 双核单测**：验证纯正曲率输入下 $\beta_- = 0$ 且边权严格位于 `[1.0, 1 + beta_+]`（永不小于 1）；混合曲率输入下负曲率块减权、正曲率块增权；边界与数值稳定无 NaN/下溢；
     - 几何恒等式、`curvdiff` 曲率标定梯度非零（`gradcheck < 1e-5`）、同度拓扑对照、零权重等价、Mutation 测试、真实 `world_size=4` DDP smoke。
2. **Stage2**：四卡单机 DDP、`world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`。导出 SID 并报告 SID SHA、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`、`quant_error`、`effective_rank`、标定曲率 $c^*$、$g$、$\beta_-$、$\beta_+$ 及 `K_hyp` / `K_sph` / 总核权重分布。
3. **SID 准入**：跑既有准入闸门并给出 `allow=true` 与全部数值；被拒绝即停止，不得进入 Stage3。
4. **Stage3**：T5 同一架构、四卡、150 epochs、seed 42、beam 20；同一次运行采集逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：通过 `tools/stage4` 审计，`verdict=PASS`、`archive_ready=true`、`issues=[]`。
6. **报告与阶段一闸门 A 判定**：
   - 同一 24,772 条测试行上报告 Recall@10 相对 `#501 graphwedge`（`2,451`）、`#567`（`2,500`）、`#565`（`2,470`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）的配对差与行级互换；
   - 报告 L1/L2/L3/4th 首失分解、条件 `L2|L1` 与 `L3|L2`、`er = p_share_pos / p_share_neg`、逐层零命中行占比及有符号 Ricci 核审计量；
   - **阶段一闸门 A 通关线**：零实现缺陷且 Test R@10 `≥ 2,481`（相对 `graphwedge` 至少 `+30` 命中）。通关后立即零手改迁至 `graphm3` 复验阶段一闸门 B（`≥ 2,468` 无负效果）。

