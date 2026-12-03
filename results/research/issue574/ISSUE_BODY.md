## 背景与问题诊断（`#572` 规则 B 白盒审计 + `graphwedge` 反超 `R2 123` + `graphm3` Spearman 铁证）

`#572`（`a060a6c894`）彻底修复了 `#570` 的 2 处数学实现缺陷，经规则 B 逐行白盒代码审计确认**零实现缺陷（PASS）**：
- **`graphwedge v2`（闸门 A）再创新高：`2,573` 命中（Recall@10 = `0.103867`，Recall@5 = `0.083643`）**，相对 `#501 graphwedge`（`2,451`）暴涨 **`+122` 条命中**，相对 `#570` 再涨 `+10`，**反超全图欧氏主参照 `R2 163`（`2,550`）`+23` 条、反超单卡行为监督对照 `R2 123`（`2,566`）`+7` 条！**
- **`graphm3 v2`（闸门 B）**：修 bug 后暴涨 `+114`（`2,173 → 2,287`），但仍低于 `#488 graphm3` 欧氏基线（`2,468`）`−181` 条，未通过阶段一闸门 B。

**深度对比 `curvdiff_stats.json` 与 `curvdiff_m3_stats.json` 揭示的第一性原理铁证**：

| 模体 | 欧氏 `c=0` 留出 Spearman $\rho(c=0)$ | 自适应曲率 $c^*$ 留出 Spearman $\rho(c^*)$ | **相对排序误差缩减率 $g_{\text{rank}} = \max\!\big(0, \frac{\rho(c^*)-\rho(c=0)}{1-\rho(c=0)}\big)$** | Stage3 结果 (vs 欧氏基线) |
| :--- | :---: | :---: | :---: | :---: |
| **`graphwedge`** | `0.919170` | **`0.955869`** (`+0.03670`) | **`0.4540`（削减 45.4% 排序误差！）** | **`2,573` (`+122`)** |
| **`graphm3`** | **`0.971700`** | `0.969347` (`−0.00235`) | **`0.0000`（弯曲流形排序保真度反不如欧氏！）** | `2,287` (`−181`) |

**物理本质**：
- 推荐检索本质是 **Top-K 排序任务**。在欧氏失真最低的闭合三角模体 `graphm3` 上，平直欧氏空间（$c = 0$）的留出距离排序相关性已高达 `0.97170`，而全正球面曲率为了压低绝对对数残差轻微压扁了远距分布，反而使排序相关性下降至 `0.96935`（$\Delta\rho < 0$）；
- 真正的**通用自适应曲率表征空间机制（$\mathcal{M}_c$ 覆盖负曲率 $c<0$、平直欧氏 $c=0$、正曲率 $c>0$）**必须将平直欧氏 $c=0$ 作为平等的一等几何状态：当非欧氏流形未能降低留出距离排序误差（$g_{\text{rank}} = 0$）时，机制应**自动、连续、光滑地退化回平直欧氏分支 $c_{\text{eff}} = 0$**，绝不能对欧氏已最优的模体强行施加破坏中尺度谱排序的核扰动！

---

## 核心机制设计：`RankGatedRicciRQ`（排序保真度自适应门控有符号 Ricci 双核）

在 `#572` 零缺陷 `RicciSignedKernelRQ` 基础上，仅增加一道**纯无量纲、处处连续、零硬编码模体、零人工阈值的排序保真度自适应曲率激活律**：

1. **步骤一：尺度不变模体自适应曲率标定与排序保真度审计**：
   - 运行零缺陷 `curvdiff.build_arrays` 对当前模体自动标定 4×8 乘积曲率 $c^* \in (-0.8, +0.8)^4$、流形嵌入 $Y^*$，并直接读取其留出集审计量 $L_{c=0}, L_{c^*}$ 与 $\rho_{\text{spearman}}(c=0), \rho_{\text{spearman}}(c^*)$；
   - 计算**相对排序误差缩减率**与**相对对数失真缩减率**：
     $$g_{\text{rank}} = \max\!\left(0,\; \frac{\rho_{\text{spearman}}(c^*) - \rho_{\text{spearman}}(c=0)}{1 - \rho_{\text{spearman}}(c=0)}\right) \in [0, 1),\qquad g_{\text{dist}} = \max\!\left(0,\; \frac{L_{c=0} - L_{c^*}}{L_{c=0}}\right) \in [0, 1)$$
2. **步骤二：排序保真度连续自适应曲率激活**：
   $$c_{\text{eff}} = \min\!\left(1.0,\; 2 \cdot g_{\text{rank}}\right) \cdot c^*$$
   将其直接送入 `#572` 零缺陷的有符号黎曼 Ricci 双核：
   $$\beta_- = \min\!\big(c_{\max},\; 2 \cdot \max_k \max(0, -c_{\text{eff}, k})\big),\qquad \beta_+ = g_{\text{dist}} \cdot \max_k \max(0, c_{\text{eff}, k})$$
   - 负曲率剪枝核（指数含 $\beta_-$）：$K_{uv}^{(\text{hyp})} = \frac{1}{2}\exp\!\left(-\beta_- \frac{D_{c^*}^2}{2\sigma_{50}^2}\right) + \frac{1}{2}\exp\!\left(-\beta_- \frac{D_{c^*}^2}{2\sigma_{25}^2}\right)$（$\beta_- = 0 \implies K^{(\text{hyp})} \equiv 1$）；
   - 正曲率凝聚核（指数不含 $\beta_+$，$D_+ = \sqrt{\sum_{k:c_k^*>0} d_k^2}$）：$K_{uv}^{(\text{sph})} = 1 + \beta_+ \cdot \left[\frac{1}{2}\exp\!\left(-\frac{D_+^2}{2\sigma_{+,50}^2}\right) + \frac{1}{2}\exp\!\left(-\frac{D_+^2}{2\sigma_{+,25}^2}\right)\right]$（$\beta_+ = 0 \implies K^{(\text{sph})} \equiv 1$）；
   - 重加权邻接矩阵：$W_{uv}^{(\text{rank-ricci})} = W_{uv}^{(\text{motif})} \cdot K_{uv}^{(\text{hyp})} \cdot K_{uv}^{(\text{sph})}$。

**核心跨模体自适应性质**：
- **在 `graphwedge`（高欧氏失真，$g_{\text{rank}} = 0.4540$）**：$\min(1, 2g_{\text{rank}}) = 0.9080$，自动高强度激活有符号双核（$\beta_- = 0.5788,\; \beta_+ = 0.2431$），完整保留 `#572` 冲破 `2,550+` 的巨大正向增益；
- **在 `graphm3`（欧氏排序已最优，$g_{\text{rank}} = 0$）**：自动连续退化至 $c_{\text{eff}} = 0 \implies \beta_- = \beta_+ = 0 \implies W^{(\text{rank-ricci})} \equiv W^{(\text{motif})}$，平直欧氏分支精准接管，彻底消除对闭合团中尺度谱的破坏；
- **在未来 `graphm4` / `graphffl`**：完全由各模体自身留出集排序误差缩减率 $g_{\text{rank}}$ 连续自适应调节（零手改、绝不写死固定曲率）。

---

## 路径规范与双闸门执行顺序
- **第一步（阶段一 · 闸门 A：`graphwedge`）**：
  - 复制起点：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）
  - 独立候选目录：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_rankricci_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_rankricci_rq`）
  - 完整六段验收，通关门槛：`≥ 2,481`（`≥ +30` vs `#501 graphwedge` `2,451`）。
- **第二步（阶段一 · 闸门 B：`graphm3`，仅当第一步通关 `≥ 2,481` 后执行，零手改）**：
  - 复制起点：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`）
  - 独立候选目录：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphm3_rankricci_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphm3_rankricci_rq`）
  - 完整独立运行 Stage2（四卡 DDP 4096）→ SID 准入 → Stage3（四卡 T5 beam 20）→ Stage4 `PASS` → 报告（不得跳过或复用 `#488` 旧 SID），通关门槛：`≥ 2,468`（相对 `#488 graphm3` 无负效果）。
- **硬禁止**：严禁使用 `beh` 行为监督；严禁写死固定曲率；完全移除普通全图扩散坐标；严禁修改既有基线目录；不做重复运行/多种子/消融/置换/重训参照。

---

## 完整六段验收链路（全部完成方可关闭）

1. **实现与单测**：
   - 登记基线 Git SHA、复制清单与逐文件哈希（`PROVENANCE.json`）、冻结输入 SHA；保持 `model/`、`graphcoord.py`、模体文件与对应基线字节一致，携带 `target_identity.json` sidecar。
   - 单测覆盖：
     - **零曲率 & 零排序增益退化单测**：验证 $c^*=0$ 或 $\rho(c^*) \le \rho(c=0)$ 时 $g_{\text{rank}} = 0 \implies c_{\text{eff}} = 0 \implies K \equiv 1$ 且目标与欧氏基线严格等价（`< 1e-6`）；
     - **连续性单测**：验证 $g_{\text{rank}} \in [0, 1)$ 变化时 $c_{\text{eff}} = \min(1, 2g_{\text{rank}}) c^*$ 处处连续无跳变；
     - 保留 `#572` 全部两项修复回归单测（4/4 正曲率 `d_pos == full` 恒等单测 + `K_sph` 指数不含 `beta_plus` 解析单测）、几何恒等式、`gradcheck < 1e-5`、同度拓扑对照、零权重等价、Mutation 测试、真实 `world_size=4` DDP smoke。
2. **Stage2**：四卡单机 DDP、`world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`。导出 SID 并报告 SID SHA、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`、`quant_error`、`effective_rank` 以及 $c^*$、$g_{\text{rank}}$、$g_{\text{dist}}$、$c_{\text{eff}}$、$\beta_-$、$\beta_+$ 与核权重分布。
3. **SID 准入**：跑既有准入闸门并给出 `allow=true` 与全部数值；被拒绝即停止。
4. **Stage3**：T5 同一架构、四卡、150 epochs、seed 42、beam 20；同一次运行采集逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：通过 `tools/stage4` 审计，`verdict=PASS`、`archive_ready=true`、`issues=[]`。
6. **报告与阶段一双闸门判定**：
   - 同一 24,772 测试行上报告 Recall@10 相对对应欧氏模体基线、`#572`、`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）的配对差与行级互换、L1/L2/L3/4th 首失分解、条件 `L2|L1` 与 `L3|L2`、`er` 及曲率核审计量；
   - 若同时通过阶段一闸门 A（`graphwedge ≥ 2,481`）与闸门 B（`graphm3 ≥ 2,468`），下一轮正式解锁**阶段二**（零手改迁至 `graphm4`、`graphffl` 验证跨模体普遍性）。

