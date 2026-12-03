## 背景与问题诊断（基于 `#550 → #555 → #558 → #560` 四代实验的因果铁证）

`#560`（`HierCurvPrefixRQ`，`R2 251`）已完成全部六段验收并经逐行白盒代码审计确认**零实现缺陷（PASS）**。回顾 `#550 → #555 → #558 → #560` 在同一 24,772 条测试行上的单调演化轨迹：

| 候选 | 核心机制 | Test R@10 | 命中数 | Δ vs `graphwedge` | L1 首失 | L2 首失 | L3 首失 | `L2\|L1` | `L3\|L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#501 graphwedge` | 欧氏基线 | `0.098942` | 2,451 | `0` | 12,807 | **7,965** | 887 | **0.3343** | 0.7783 |
| `#550 CurvDiffWedgeRQ` | 离线曲率目标 + 欧氏读出 | `0.099023` | **2,453** | **`+2`** | — | — | — | — | **0.8644** |
| `#555 CurvAlignDiffRQ` | 离线曲率目标 + 测地读出 | `0.095995` | 2,378 | `−73` | 12,335 | 8,939 | 525 | 0.2813 | 0.8499 |
| `#558 IsoGeoAlignRQ` | + 块 RMS 尺度锁 | `0.093533` | 2,317 | `−134` | **12,044** | 9,140 | 598 | 0.2819 | 0.8333 |
| `#560 HierCurvPrefixRQ` | + 三层前缀 `s1/s2/s3` 测地监督 | `0.090505` | 2,242 | `−209` | 12,285 | 9,031 | **512** | 0.2768 | 0.8519 |

**第一性原理根因**：
- `#555 → #558 → #560` 反复证明：**仅仅在外部读出头 `head(q)` 上施加非欧氏测地监督，而 RQ-VAE 内部的 3 层残差量化器仍沿用纯欧氏 L2 选码与欧氏线性减法 `r_{l+1} = r_l - q_l`**，会在中尺度 **L2** 产生不可调和的几何撕裂（L1 粗粒度扇区与 L3 极小局部切空间都能获益，唯独 L2 中尺度受曲率非线性扭曲最剧烈，始终比欧氏基线多失 ~1,000+ 条）。
- 因此必须放弃“外部读出头继续加测地 loss”的路线，**将通用自适应混合曲率乘积流形直接内生化到 RQ-VAE 量化器内部的选码距离与 Möbius 测地残差递推中**。

---

## 核心机制设计：`CurvQuantRQ`（内生自适应乘积常曲率残差量化）

在 `stage2_RQ-VAE/TIGER_2018_graphwedge_curvquant_rq` 中，将 32 维潜空间切分为 4 个 8 维块 $z = (z^{(1)}, z^{(2)}, z^{(3)}, z^{(4)})$，配备 **4 个可学习有符号曲率参数**：
$$c_k = c_{\max} \tanh(\alpha_k),\qquad k \in \{1,2,3,4\},\quad c_{\max} = 0.8,\quad \alpha_k^{(0)} = 0$$
同时覆盖负曲率双曲（$c_k < 0$）、平直欧氏（$c_k = 0$）与正曲率球面（$c_k > 0$），**绝不写死固定曲率**，初始化 $\alpha_k = 0$ 时 100% 严格等价于 `#501 graphwedge` 欧氏基线。

1. **逐块流形测地选码距离（直接修复 L2 中尺度选码错位）**：
   在每层 $\ell \in \{1, 2, 3\}$，设当前残差 $r_\ell \in \mathbb{R}^{32}$ 与码本 $E_\ell \in \mathbb{R}^{256 \times 32}$，以当前块 RMS 尺度 $s_k$ 做无量纲归一化后，计算 4 块乘积常曲率流形精确测地距离平方和：
   $$d_c^2(r_\ell, e_j) = \sum_{k=1}^{4} s_k^2 \cdot d_{c_k}^2\!\left(\exp_0^{c_k}(r_\ell^{(k)} / s_k),\; \exp_0^{c_k}(e_j^{(k)} / s_k)\right)$$
   选取最近码字 $j^* = \arg\min_j d_c^2(r_\ell, e_j)$。当 $c_k \to 0$ 时，$d_c^2(r_\ell, e_j) \equiv \|r_\ell - e_j\|_2^2$。
2. **Möbius 测地残差递推（消除 L1→L2 欧氏减法几何错位）**：
   $$r_{\ell+1}^{(k)} = s_k \cdot \log_0^{c_k}\!\left(\left(-\exp_0^{c_k}(e_{j^*}^{(k)} / s_k)\right) \oplus_{c_k} \exp_0^{c_k}(r_\ell^{(k)} / s_k)\right)$$
   当 $c_k \to 0$ 时严格退化为 $r_{\ell+1} = r_\ell - e_{j^*}$。量化输出与直通估计（STE）保持与 `#501` 一致的单位梯度尺度，避免码本坍塌。
3. **测地量化/承诺损失 + 端到端曲率演化**：
   - 量化损失采用同流形测地距离平方 $d_c^2(\text{sg}[r_\ell], e_{j^*}) + \beta\, d_c^2(r_\ell, \text{sg}[e_{j^*}])$；
   - 图扩散坐标监督直接复用 `#501 graphwedge` 冻结纯模体扩散坐标目标（与 `#501` 完全同目标，零两张皮），曲率参数 $\alpha_k$ 由量化测地损失与重建/图监督损失共同端到端优化（DDP 自动同步）。
4. **KMeans 初始化与数值稳定**：
   - 首轮 KMeans（`random_state=42`）在 $\alpha_k = 0$（欧氏等价态）完成初始化，确保起点平稳无坍塌；
   - 严格采用全可微 `torch.sqrt(c.abs().clamp_min(1e-24))` 与 Poincaré 球安全半径裁剪，杜绝 NaN/梯度截断。

---

## 路径规范与硬禁止红线
- **复制起点**：必须直接从 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）逐文件复制；严禁从 `baseline/TIGER_2018_graphcoord_rq` 复制。
- **候选目录**：必须放置于 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_curvquant_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_curvquant_rq`），不要放在 `stage2_RQ-VAE/graphcoord/` 下。
- **硬禁止**：严禁使用原 `beh` 行为正负配对监督；严禁写死单一固定曲率；必须完全移除普通全图共现扩散坐标；严禁修改任何既有基线目录；不做重复运行/多种子/消融/置换/重训参照。

---

## 完整六段验收链路（全部完成方可关闭）

1. **实现与单测**：
   - 登记基线 `#501` Git SHA、复制清单与逐文件哈希（`PROVENANCE.json`）、冻结输入数据 SHA；保持 `graphcoord.py`、`graphwedge.py` 与基线字节一致。
   - 单测覆盖：
     - **零曲率严格退化单测**：$\alpha = 0$ 时前向量化、选码索引、残差递推与量化损失与 `#501` 欧氏基线数值等价（`< 1e-6`）；
     - **几何恒等式与数值稳定性单测**：负/零/正三支连续性、测地距离对称/非负/三角不等式、边界范数防溢出；
     - **梯度通路单测**：验证编码器、3 层码本、读出头与 **4 个曲率参数 $\alpha_k$** 均有非零有限梯度（`gradcheck < 1e-5`），零权重等价测试；
     - 同度拓扑对照单测、Mutation 测试、真实 `world_size=4` DDP smoke（含 `alpha` 跨 rank 同步一致校验 `alpha_max_rank_diff == 0`）。
2. **Stage2**：四卡单机 DDP、`world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`。导出 SID 并报告 SID SHA、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`、`quant_error`、`effective_rank` 以及最终演化出的 4 块曲率 $c^*$ 与演化轨迹。
3. **SID 准入**：跑既有准入闸门并给出 `allow=true` 与全部数值；被拒绝即停止，不得进入 Stage3。
4. **Stage3**：T5 同一架构、四卡、150 epochs、seed 42、beam 20；同一次运行采集逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：通过 `tools/stage4` 审计，`verdict=PASS`、`archive_ready=true`、`issues=[]`。
6. **报告与阶段一闸门 A 判定**：
   - 同一 24,772 条测试行上报告 Recall@10 相对 `#501 graphwedge`（`2,451`）、`#560`（`2,242`）、`#558`（`2,317`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）的配对差与行级互换；
   - 报告 L1/L2/L3/4th 首失分解、条件 `L2|L1` 与 `L3|L2`、`er = p_share_pos / p_share_neg`、逐层零命中行占比及曲率演化审计量；
   - **阶段一闸门 A 通关线**：零实现缺陷且 Test R@10 `≥ 2,481`（相对 `graphwedge` 至少 `+30` 命中）。达标后立即零手改解锁阶段一闸门 B（`graphm3 ≥ 2,468` 无负效果）。

