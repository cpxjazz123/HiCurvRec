## 背景与 `#555` 强制审计诊断

### 1. `#555`（`CurvAlignDiffRQ`）规则 B 白盒审计与结案摘要
对刚归档关闭的 `#555`（commit `52ecc777aa` / `587638c990` / `05395e1436`，R2 `248`）完成逐行白盒代码与产物审计，**确认零实现缺陷并结案**：
- `stage2_RQ-VAE/TIGER_2018_graphwedge_curvalign_rq` 与 `#501 graphwedge` 基线 7 个核心文件 100% 字节一致；`geodesic_coordinate_loss` 忠实复用全可微 `curvdiff.manifold_distance`，56 项单测 + 四卡 gloo smoke + `export differing_items=0` + Stage4 `audit_20261203T080123Z.json`（`verdict=PASS`、`archive_ready=true`、`issues=[]`）全过。
- **单次正式运行结果（24,772 测试行，vs 欧氏开楔基线 `#501 graphwedge` `2,451`）**：
  - `Test R@10 = 0.09599548`（`2,378` 命中，`−73` vs `graphwedge`，未达阶段一闸门 A `≥ 2,481`）。
  - **极其震撼的分层真相**：`#555` 在 **L1（`12,335` vs `12,807`，暴赢 `−472` 首失！）、L3（`525` vs `887`，暴赢 `−362` 首失、`L3|L2 = 0.8499`！）、4th-code（`595` vs `662`，暴赢 `−67`！）三层全面打败欧氏基线（三层合计净赢 `+901` 条）**，却唯独在 **L2 首失暴增 `+974`（`8,939` vs `7,965`，`L2|L1` 跌至 `0.2813`）**。
  - **物理元凶直指 SID gate 警告**：`#555` 的 **`quant_error` 飙升至 `0.106375`（超过 `0.100` 警戒线，而 `#501` 与 `#550` 均为 `~0.060`）**，且 **`effective_rank` 膨胀至 `10.4785`（远高于正常的 `~4.1`）**！原因在于 `geodesic_coordinate_loss` 对 `head(q)` 没有任何半径/尺度约束，双曲块（`c_0 = -0.3187`）的 `atanh` 测地梯度将潜向量范数与有效秩剧烈撑爆，导致 256 码字的 L2 码本无法跟上高秩残差。

---

## 核心机制设计：`IsoGeoAlignRQ`（乘积常曲率流形扩散嵌入 × 块尺度锁定同流形测地读出对齐）

### 1. 精准根治 `quant_error` / `effective_rank` 膨胀，锁住 L1 + L3 + 4th-code 三层全胜并救回 L2
在 `#555` 经验证零缺陷的 `CurvAlignDiffRQ` 基础上，仅对 `geodesic_coordinate_loss` 做一处极简、第一性原理级的尺度锁定改进（保持 `Encoder`、`RQLayer`、L3 Sinkhorn、`Decoder` 与刚性线性 `head = nn.Linear(32, 32)` 100% 欧氏纯净不变）：

1. **块 RMS 尺度锁定（切断径向撑爆梯度，锁死 `quant_error ≈ 0.060`）**：
   - 令 $\hat{y} = \text{head}(q) \in \mathbb{R}^{B \times 32}$，对有效样本按 4 块 8 维计算当前批预测的动态块 RMS 尺度：
     $$\hat{s}_k = \sqrt{\operatorname{mean}_{i \in \mathcal{V}_{\text{batch}}}\!\left(\frac{\|\hat{y}_i^{(k)}\|_2^2}{8}\right) + 10^{-12}} \qquad (k = 0,1,2,3)$$
   - 将预测投影至与目标切空间完全一致的块尺度壳层 $\hat{y}_{\text{iso}}^{(k)} = \hat{y}^{(k)} \cdot \dfrac{s_k^*}{\hat{s}_k}$（在 `eval` / 审计时使用全量有效样本的块 RMS），再输入全可微同流形测地距离：
     $$\mathcal{L}_{\text{isogeo}}(\text{head}, q, Y^*; \mathbf{c}^*, \mathbf{s}^*) = \text{weight} \cdot \mathbb{E}_{i \in \mathcal{V}}\!\left[\ell_{\text{Huber},\,\delta=1.0}\!\left(\frac{D_{\mathbf{c}^*}(\hat{y}_{\text{iso}, i},\, y_i^*;\, \mathbf{s}^*)}{\sqrt{32}}\right)\right]$$
   - **几何效果**：
     - `head(q)` 绝无法靠撑大/撑小 `quantized` 的范数来迎合双曲/球面测地距离，从根源上把 `quant_error` 压回 `~0.060`、`effective_rank` 压回 `~4.1` 健康区，彻底保住 L2 码本的 `L2|L1` 划分能力；
     - 梯度 100% 纯化为流形上的角度与局部拓扑对齐，完整保留 `#555` 已经实证的 **L1（−472）、L3（−362）、4th-code（−67）三层全胜**！
     - 当 $\mathbf{c}^* = \mathbf{0}, \mathbf{s}^* = \mathbf{1}$ 时，严格退化为块尺度对齐的欧氏 $\ell_2$ Huber 回归，零硬编码曲率，可一行不改直接迁移至 `graphm3`（闸门 B）及 `graphm4`/`graphffl`（阶段二）。

### 2. 路径、冻结合约与评估红线
- **复制起点（阶段一闸门 A 规范）**：直接从 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）逐文件复制；**严禁改动基线目录，严禁从 `TIGER_2018_graphm3_rq` 或 `baseline/TIGER_2018_graphcoord_rq` 复制**。
- **新候选目录**：独立置于 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_isogeoalign_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_isogeoalign_rq`），不可置于 `stage2_RQ-VAE/graphcoord/` 下。
- **基线纯净度与 sidecar 声明**：`model/` 全部文件、`graphcoord.py`、`graphwedge.py` 与 `#501 graphwedge` **100% 字节一致**；通过 `target_identity.json` sidecar 声明目标文件（复用 `#550`/`#555` 同源确定性构建的 `motif_wedge_isogeoalign_coords.npz` 及其 `sha256`、`content_digest`、`rule_id`）。
- **评估口径**：严格单次正式运行（四卡 DDP 有效 global batch 4096，1000 epochs，seed 42，同一 24,772 测试行），直接对比欧氏开楔基线 `#501 graphwedge`（`0.098942` / `2,451` 命中）；不做重复运行、多种子、消融、置换或重训基线，不讨论噪声/方差/置信区间。

---

## 完整六段验收清单（必须全部通过方可关闭）

### 段 1：实现、Gradcheck 单测、Mutation 与四卡 DDP Smoke
- [ ] 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphwedge_isogeoalign_rq`，提交 `PROVENANCE.json`（登记基线 Git SHA、逐文件哈希、diff 清单与冻结输入 SHA）。
- [ ] 确认 `model/`、`graphcoord.py`、`graphwedge.py` 与 `#501` 100% 字节一致；新增 `curvdiff.py`（含 `iso_geodesic_coordinate_loss`）与 `target_identity.json` sidecar，并在 `train_rqvae.py` 接入（训练与终点审计均使用 `iso_geodesic_coordinate_loss`）。
- [ ] 全部单测通过：
  - `torch.autograd.gradcheck` 校验 `iso_geodesic_coordinate_loss` 对 `head(q)` 与 `q` 在负/零/正曲率下梯度误差 `< 1e-5`；
  - **径向缩放不变性单测**：将 `head(q)` 任意正标量缩放（如 `×0.1` 或 `×10.0`），`iso_geodesic_coordinate_loss` 值精确不变（证明彻底切断径向撑爆梯度）；
  - 零曲率退化等价、几何恒等式（对称/非负/原点保距/三角不等式）、一般两点 $C^1$ 连续、极端大输入无 NaN/Inf、合成树/球符号探针、同度拓扑对照、梯度通路与零权重等价测试。
- [ ] Mutation 测试与四卡 gloo `scripts/ddp_smoke.py` 通过（确认 `HEAD_MOVED=True`、`ENC_MOVED=True`、`head_diff=0`）。

### 段 2：Stage2 四卡 DDP 正式训练（全局 Batch 4096）
- [ ] 四张 GPU、真实 `world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans `random_state=42`，留下四 rank 日志与真实 batch/world 证据。
- [ ] 导出 SID 并给出 SID SHA256、`export_check differing_items == 0`、三层碰撞率、逐层码字占用、max collision bucket、**`quant_error` 与 `effective_rank`（重点验证是否从 `#555` 的 `0.1064 / 10.48` 回落至 `~0.060 / ~4.1` 健康区）**、P/N/C、`l1_hard_er`、测地 `audit_loss`、`audit_swap_delta`、`head_max_rank_diff == 0`。

### 段 3：SID 准入闸门
- [ ] 执行既有 SID 准入闸门，给出 `allow` 与全部量化指标；若拒绝即刻停止，严禁绕过进入 Stage3。

### 段 4：Stage3 四卡 T5 正式训练与同次 Beam=20 评测
- [ ] T5 同一架构、四卡、150 epochs、seed 42、beam 20；正式 test 仅用**同一次运行**采集逐步 beam（禁止 replay），产出 `predictions/`、`decode_trace.npz`（`rank_mismatches=0`）、`decode_trace_table.csv`、`meta.json` 与 `stage3_analysis.json`。

### 段 5：Stage4 独立审计与归档
- [ ] 通过 `tools/stage4` 审计并产出 `verdict=PASS`、`archive_ready=true`、`issues=[]`，完整归档至 R2 并登记台账。

### 段 6：结案报告与阶段一双闸门分流判定
- [ ] 提交 `VERDICT.md` 与 `RUN_LOG.md`，报告同一 24,772 测试行上的 Recall@10、相对核心对照 **`#501 graphwedge`（`0.098942` / `2,451` 命中）** 及 `#550`（`2,453`）、`#555`（`2,378`）、`#488 graphm3`（`2,468`）、`base_rq`（`0.084491` / `2,093`）、`R2 163`（`0.102939` / `2,550`）、`R2 123`（`0.103585` / `2,566`）的配对差与行级互换、L1/L2/L3/4th-code 首失分解（对齐 `reference_summary.graphwedge`：`L1=12,807, L2=7,965, L3=887, 4th=662, L2|L1=0.3343, L3|L2=0.7783`）、条件存活率、逐层零命中占比与 `er`。
- [ ] **阶段一双闸门分流判据**：
  - 若零实现缺陷且 `graphwedge` 命中 **`≥ 2,481`（`≥ +30` 命中，通过闸门 A）** → 保持完全相同机制与超参（零手改）立即进入**阶段一闸门 B**（迁至 `graphm3` 校验 `≥ 2,468` 无负效果）；
  - 若同时通过闸门 A 与闸门 B → 正式进入阶段二，零手改迁移至 `graphm4` / `graphffl` 验证普遍正向增益。

