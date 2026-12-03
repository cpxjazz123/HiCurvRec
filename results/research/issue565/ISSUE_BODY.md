## 背景与问题诊断（`#564 GeoQuantRQ` 规则 B 白盒审计与路线收敛）

`#564`（`GeoQuantRQ`，`9e7a8b6ddc`）经规则 B 逐行白盒审计确认**零实现缺陷（PASS）**：44 项单测全过、四卡 `token_consistent=True`、100 epoch 零曲率线性退火与冻结 $c^*$ 严格按设计执行；但在 Stage2 中仍出现正反馈数值膨胀（`training loss = 151,513.83`、`quant_error = 458.55`、`effective_rank = 1.0000`、碰撞 `0.8539`、L1 仅 2 码字），被强制 SID 准入闸门拦截并停止。

**全局因果收敛**：
- `#562` 与 `#564` 共同证伪了将 Möbius `exp → mobius_add → log` 残差递推硬塞进 RQ-VAE 量化器内部的路线（在正/负混合曲率下，残差范数与 `block_rms` 尺度形成正反馈雪崩）；
- `#555 / #558 / #560` 证伪了仅在外部读出头强加非欧氏测地损失的路线（内部欧氏 L2 残差与外部非线性测地读出在中尺度撕裂）；
- 反观 **`#550 CurvDiffWedgeRQ`** 仍是迄今唯一在 `graphwedge` 上取得正增益（`2,453`，`+2`）且 100% 稳定的候选，但其仅拿到 `+2` 的根本原因在于：**直接把原始流形切空间坐标 `Y` 当作欧氏回归目标，导致欧氏帧留出失真从流形原始 `0.004835` 反弹近 9 倍至 `0.0423`，丢掉了绝大部分曲率几何红利**。

---

## 核心机制设计：`CurvKernelRQ`（自适应乘积曲率测地核扩散坐标）

用谱图论与黎曼几何的标准无损桥梁——**自适应曲率测地扩散核（Curvature-Adapted Geodesic Diffusion Kernel）**——将自适应混合曲率乘积流形 $\prod_{k=1}^4 \mathcal{M}_{c_k^*}$ 的测地几何无损编码进欧氏 RQ-VAE 的 L1/L2/L3 全谱层次，同时 100% 避免切空间反弹、L2 撕裂与量化器坍塌：

1. **步骤一：尺度不变模体自适应曲率标定（通用自适应，绝不写死固定曲率）**：
   - 复用 `#550` 零缺陷的 `curvdiff.build_arrays`，在纯模体图扩散距离上最小化尺度不变对数失真 $\text{Huber}(\log(\gamma D_c / d_{\text{diff}}))$，自动学出当前模体的 4×8 乘积常曲率 $c^* \in (-0.8, +0.8)^4$ 与流形嵌入 $Y^*$（对 `graphwedge` 自动得出混合曲率 `[-0.3187, +0.6222, +0.6609, +0.6451]`；未来迁移 `graphm3/graphm4/graphffl` 时零手改自动标定）。
2. **步骤二：曲率驱动测地核重加权模体图扩散算子（严格零曲率退化）**：
   - 仅对纯模体邻接矩阵 $W^{(\text{motif})}$ 的非零边 $(u, v)$ 计算自适应乘积流形精确测地距离 $D_{c^*}(u, v)$，取非零边测地距离的中位数 $\sigma = \text{median}_{(u,v) \in E}(D_{c^*}(u,v))$；
   - 定义曲率幅值门控 $\tau = \max_{k \in \{1..4\}} |c_k^*|$，构造曲率重加权模体邻接矩阵：
     $$W_{uv}^{(\text{curv})} = W_{uv}^{(\text{motif})} \cdot \exp\!\left(-\tau \cdot \frac{D_{c^*}^2(u, v)}{2 \sigma^2}\right)$$
   - **严格零曲率退化**：当 $c^* = 0$ 时，$\tau = 0 \implies W_{uv}^{(\text{curv})} \equiv W_{uv}^{(\text{motif})}$，100% 逐位退化等价于 `#501` 欧氏模体基线！
   - **物理意义**：在负曲率桥接方向（$D_{c^*}$ 大）指数衰减跨簇噪声桥边，在正曲率闭合团方向（$D_{c^*}$ 小）强化局部团内连通性；随后对 $W^{(\text{curv})}$ 执行与 `#501` 完全同口径的对称归一化扩散算子、截断 SVD（rank 32）与标准化，生成欧氏 RQ-VAE 天然线性可加的 32 维测地核扩散坐标 $Y_{\text{kernel}}$。
3. **步骤三：极简零坍塌 Stage2 训练**：
   - RQ-VAE 模型架构（`model/`）、欧氏残差量化与欧氏读出头与 `#501` 100% 字节一致，通过 `target_identity.json` sidecar 绑定 `Y_kernel` 目标（保持 `graphcoord.py` 与基线字节一致），彻底杜绝量化器坍塌与 L2 几何撕裂。

---

## 路径规范与硬禁止红线
- **复制起点**：必须直接从 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）逐文件复制；严禁从 `baseline/TIGER_2018_graphcoord_rq` 复制。
- **候选目录**：必须放置于 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_curvkernel_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_curvkernel_rq`），不要放在 `stage2_RQ-VAE/graphcoord/` 下。
- **硬禁止**：严禁使用原 `beh` 行为正负配对监督；严禁写死单一固定曲率；必须完全移除普通全图共现扩散坐标；严禁修改任何既有基线目录；不做重复运行/多种子/消融/置换/重训参照。

---

## 完整六段验收链路（全部完成方可关闭）

1. **实现与单测**：
   - 登记基线 `#501` Git SHA、复制清单与逐文件哈希（`PROVENANCE.json`）、冻结输入数据 SHA；保持 `model/`、`graphcoord.py`、`graphwedge.py` 与基线字节一致，携带 `target_identity.json` sidecar。
   - 单测覆盖：
     - **零曲率严格退化单测**：$c^* = 0 \implies \tau = 0 \implies W^{(\text{curv})} \equiv W^{(\text{motif})}$ 且 $Y_{\text{kernel}}$ 与 `#501` 欧氏基线完全等价（`< 1e-6`）；
     - 几何恒等式与数值稳定性单测（负/零/正曲率连续性、测地距离对称/非负/三角不等式、边权严格正且无 NaN/下溢）；
     - 曲率标定梯度非零验证（`gradcheck < 1e-5`）、同度拓扑对照单测、零权重等价测试、Mutation 测试、真实 `world_size=4` DDP smoke。
2. **Stage2**：四卡单机 DDP、`world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`。导出 SID 并报告 SID SHA、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`、`quant_error`、`effective_rank`、标定曲率 $c^*$、核门控 $\tau$ 与边权分布统计。
3. **SID 准入**：跑既有准入闸门并给出 `allow=true` 与全部数值；被拒绝即停止，不得进入 Stage3。
4. **Stage3**：T5 同一架构、四卡、150 epochs、seed 42、beam 20；同一次运行采集逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：通过 `tools/stage4` 审计，`verdict=PASS`、`archive_ready=true`、`issues=[]`。
6. **报告与阶段一闸门 A 判定**：
   - 同一 24,772 条测试行上报告 Recall@10 相对 `#501 graphwedge`（`2,451`）、`#550`（`2,453`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）的配对差与行级互换；
   - 报告 L1/L2/L3/4th 首失分解、条件 `L2|L1` 与 `L3|L2`、`er = p_share_pos / p_share_neg`、逐层零命中行占比及曲率核审计量；
   - **阶段一闸门 A 通关线**：零实现缺陷且 Test R@10 `≥ 2,481`（相对 `graphwedge` 至少 `+30` 命中）。达标后立即零手改解锁阶段一闸门 B（`graphm3 ≥ 2,468` 无负效果）。

