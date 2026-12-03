## 背景与问题诊断（`#565 CurvKernelRQ` 规则 B 白盒审计与 `+19` 分层突破分析）

`#565`（`CurvKernelRQ`，`R2 253`）已完成全部六段验收并经逐行白盒代码审计确认**零实现缺陷（PASS）**，且取得了迄今最大的正向突破——**`2,470` 命中（`+19` vs `#501 graphwedge` `2,451`，`+17` vs `#550` `2,453`）**，距离阶段一闸门 A（`≥ 2,481`）**仅差 11 条命中**！

其与 `#501 graphwedge` 欧氏基线在同一 24,772 条测试行上的分层首失对比揭示了极其清晰的改进靶点：

| 候选 | Test R@10 | 命中数 | Δ vs `graphwedge` | L1 首失 | L2 首失 | L3 首失 | 4th 首失 | `L2\|L1` | `L3\|L2` | `l1_hard_er` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#501 graphwedge`（欧氏基线） | `0.098942` | 2,451 | `0` | 12,807 | 7,965 | **887** | **662** | 0.3343 | **0.7783** | 16.38 |
| **`#565 CurvKernelRQ`（单尺度核）** | **`0.099709`** | **`2,470`** | **`+19`** | **`12,481` (`−326`)** | **`7,751` (`−214`)** | `1,286` (`+399`) | `784` (`+122`) | **`0.3694` (`+3.51 pp`)** | `0.7167` (`−6.16 pp`) | **`18.95`** |

**第一性原理根因**：
1. `#565` 彻底打穿了前四代卡死我们的 L2 瓶颈，**L1（`−326`）与 L2（`−214`）合计净赢 `+540` 条命中**，`L2|L1` 反超欧氏基线 `+3.51 pp`；
2. 唯一吞噬红利、导致总分停在 `2,470`（距 `2,481` 仅差 11 条）的是 **L3 局部细粒度失血（`+399`，`L3|L2` 掉 `6.16 pp`）**；
3. 原因在于 `#565` 使用了**单尺度粗带宽高斯核**（$\sigma = \text{median}(D_{c^*})$）：它在全局/中尺度强力衰减跨簇桥边（净化 L1/L2），但在局部团内部（L3 尺度）将近邻边权压平到 `0.65–0.98` 的平坦平台，平滑掉了局部细粒度拓扑差异。

---

## 核心机制设计：`MultiScaleCurvKernelRQ`（多尺度曲率测地核扩散坐标）

在 `#565` 零坍塌、零手改跨模体通用框架上，将单尺度粗带宽高斯核升级为**自适应双尺度（粗 `Q50` + 细 `Q25`）曲率测地扩散核**：
$$K_{uv}(c^*) = \frac{1}{2}\exp\!\left(-\tau \cdot \frac{D_{c^*}^2(u, v)}{2 \sigma_{\text{coarse}}^2}\right) + \frac{1}{2}\exp\!\left(-\tau \cdot \frac{D_{c^*}^2(u, v)}{2 \sigma_{\text{fine}}^2}\right)$$
$$W_{uv}^{(\text{ms-curv})} = W_{uv}^{(\text{motif})} \cdot K_{uv}(c^*)$$
其中：
- 曲率 $c^* \in (-0.8, +0.8)^4$ 与流形嵌入 $Y^*$ 仍由尺度不变 `curvdiff` 对当前模体图自适应标定（**绝不写死固定曲率**，跨模体零手改）；
- 曲率门控 $\tau = \max_{k \in \{1..4\}} |c_k^*|$；
- $\sigma_{\text{coarse}} = \text{quantile}_{0.50}\big((u,v)\in E,\, D_{c^*}(u,v)\big)$（保住 `#565` 的 L1/L2 全局与中尺度净化）；
- $\sigma_{\text{fine}} = \text{quantile}_{0.25}\big((u,v)\in E,\, D_{c^*}(u,v)\big)$（在局部团内部以更高分辨率拉开近邻与次近邻的测地距离差异，直接恢复并强化 L3 细粒度区分度）；
- **严格零曲率退化**：当 $c^* = 0$ 时，$\tau = 0 \implies K_{uv}(0) = \frac{1}{2}(1 + 1) \equiv 1 \implies W^{(\text{ms-curv})} \equiv W^{(\text{motif})}$，100% 逐位退化等价于 `#501` 欧氏模体基线！
- 随后对 $W^{(\text{ms-curv})}$ 执行与 `#501 / #565` 完全同口径的对称归一化扩散算子、截断 SVD（rank 32）与标准化；`model/`、`graphcoord.py`、`graphwedge.py` 与 `#501` 保持 100% 字节一致，通过 `target_identity.json` sidecar 绑定目标。

---

## 路径规范与硬禁止红线
- **复制起点**：必须直接从 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）逐文件复制；严禁从 `baseline/TIGER_2018_graphcoord_rq` 复制。
- **候选目录**：必须放置于 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_mscurvkernel_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_mscurvkernel_rq`），不要放在 `stage2_RQ-VAE/graphcoord/` 下。
- **硬禁止**：严禁使用原 `beh` 行为正负配对监督；严禁写死单一固定曲率；必须完全移除普通全图共现扩散坐标；严禁修改任何既有基线目录；不做重复运行/多种子/消融/置换/重训参照。

---

## 完整六段验收链路（全部完成方可关闭）

1. **实现与单测**：
   - 登记基线 `#501` Git SHA、复制清单与逐文件哈希（`PROVENANCE.json`）、冻结输入数据 SHA；保持 `model/`、`graphcoord.py`、`graphwedge.py` 与基线字节一致，携带 `target_identity.json` sidecar。
   - 单测覆盖：
     - **零曲率严格退化单测**：$c^* = 0 \implies \tau = 0 \implies K_{uv} \equiv 1$ 且目标坐标与 `#501` 完全等价（`< 1e-6`）；
     - **多尺度核单测**：验证 $\sigma_{\text{fine}} \le \sigma_{\text{coarse}}$、双尺度核严格位于 `(0, 1]` 且在局部短边区间梯度显著陡于单尺度 `Q50` 核；
     - 几何恒等式与数值稳定性单测、曲率标定梯度非零验证（`gradcheck < 1e-5`）、同度拓扑对照单测、零权重等价测试、Mutation 测试、真实 `world_size=4` DDP smoke。
2. **Stage2**：四卡单机 DDP、`world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`。导出 SID 并报告 SID SHA、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`、`quant_error`、`effective_rank`、标定曲率 $c^*$、$\tau$、$\sigma_{\text{coarse}}$、$\sigma_{\text{fine}}$ 与核权重分布。
3. **SID 准入**：跑既有准入闸门并给出 `allow=true` 与全部数值；被拒绝即停止，不得进入 Stage3。
4. **Stage3**：T5 同一架构、四卡、150 epochs、seed 42、beam 20；同一次运行采集逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：通过 `tools/stage4` 审计，`verdict=PASS`、`archive_ready=true`、`issues=[]`。
6. **报告与阶段一闸门 A 判定**：
   - 同一 24,772 条测试行上报告 Recall@10 相对 `#501 graphwedge`（`2,451`）、`#565`（`2,470`）、`#550`（`2,453`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）的配对差与行级互换；
   - 报告 L1/L2/L3/4th 首失分解、条件 `L2|L1` 与 `L3|L2`、`er = p_share_pos / p_share_neg`、逐层零命中行占比及多尺度曲率核审计量；
   - **阶段一闸门 A 通关线**：零实现缺陷且 Test R@10 `≥ 2,481`（相对 `graphwedge` 至少 `+30` 命中）。达标后立即零手改解锁阶段一闸门 B（`graphm3 ≥ 2,468` 无负效果）。

