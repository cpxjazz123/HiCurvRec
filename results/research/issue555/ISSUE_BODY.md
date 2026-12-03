## 背景与阶段一双闸门定位

### 1. `#553`（`CurvDiffM4`）规则 B 强制审计与三模体联合诊断
对刚归档关闭的 `#553`（commit `65a78c71ce` / `2e65a68ee0` / `5f3c8daf17`，R2 `246`）完成逐行白盒代码与产物审计，**确认零实现缺陷并结案**：
- `stage2_RQ-VAE/TIGER_2018_graphm4_curvdiff_rq` 与 `#495 graphm4` 基线 8 个核心文件（`graphcoord.py`、`graphcoord_reference.py`、`graphm4.py`、`graphm4_reference.py`、`model/`）100% 字节一致；`curvdiff.py` 与 `#550` 仅差 9 行（模体导入与目标身份常量）；Stage4 `audit_20261203T072214Z.json` 报告 `verdict=PASS`、`archive_ready=true`、`issues=[]`。
- Stage3 正式结果：`Test R@10 = 0.09337155`（`2,313` 命中，**`+7` vs 欧氏 `graphm4` `2,306`**，行级互换 `+460 / −453`；`L2|L1 +1.61 pp`、`L3|L2 +4.46 pp`、`full|L3 +0.64 pp`，但 L1 首失 `+1,171` 抵消了绝大部分收益）。

将 `#550`（`graphwedge`）、`#553`（`graphm4`）、`#551`（`graphm3`）三份零缺陷结果并排对照，暴露出**100% 一致的唯一核心瓶颈**：
- **奇迹**：三类模体在**原始常曲率乘积流形空间**的留出全谱扩散距离失真 **3/3 全部严格击败 `c=0` 纯欧氏精炼**（`graphwedge`: `0.0048 < 0.0081`；`graphm4`: `0.0067 < 0.0076`；`graphm3`: `0.0070 < 0.0083`），且 Stage3 的 **`L3|L2` 条件存活率 3/3 全部大幅跃升**（`+8.62 pp` / `+4.46 pp` / `+3.29 pp`）。
- **唯一致命瓶颈（两张皮断层）**：离线嵌入是在**乘积常曲率测地距离 $D_{\mathbf{c}^*}(u,v)$** 下学出的，但进 Stage2 RQ-VAE 时却直接把切空间坐标 $Y^*$ 喂给了**平直欧氏 `Huber(W q, Y*)`**——在欧氏切空间帧下失真瞬间反弹 **8–11 倍**（`0.0048 → 0.0423`、`0.0067 → 0.0560`、`0.0070 → 0.0785`），直接导致三类模体的 **L1 首失全部恶化**（`+372` / `+1,171` / `+118`），吃掉了绝大部分 L3 红利。

### 2. 按最新阶段一双闸门标准退回 `graphwedge` 主战场攻坚
因 `#550`（`+2`）未达**阶段一闸门 A（`graphwedge ≥ 2,481`，即 `≥ +30` 命中）**且 `#551`（`−179`）未达**阶段一闸门 B（`graphm3 ≥ 2,468`，无负效果）**，现正式退回阶段一 `graphwedge` 主战场，直击「切空间欧氏读出两张皮」根因，立项 **`CurvAlignDiffRQ`**。

---

## 核心机制设计：`CurvAlignDiffRQ`（乘积常曲率流形模体扩散空间 × 同流形 $\mathbf{c}^*$ 自洽测地读出对齐）

### 1. 端到端几何自洽定义（彻底消灭 8–11× 切空间欧氏失真反弹）
1. **阶段 A — 纯模体自适应常曲率乘积流形嵌入（直接复用 `#550` 经 `gradcheck` 验明零缺陷的 `curvdiff.py`）**：
   - 仅基于 `graphwedge.py` 的纯诱导开楔 2-hop 归一化扩散矩阵 $G = S + 0.5 S^2$（覆盖 `99.9093%`，完全不含普通全图与 `beh` 对比信号），学出 4×8 常曲率乘积流形原点切空间坐标 $Y^* \in \mathbb{R}^{N \times 32}$、自适应有符号曲率 $\mathbf{c}^* \in (-1, +1)^4$ 与动态 4 块 RMS 尺度 $\mathbf{s}^* \in \mathbb{R}_+^4$（将 `raw = Y*`、`curvatures = c*`、`block_scales = s*` 完整持久化入目标 `.npz` 文件，**不再用欧氏切空间帧替代流形度规**）。
2. **阶段 B — Stage2 同流形 $\mathbf{c}^*$ 精确测地读出损失（零两张皮、保留纯净欧氏 RQ-VAE 底盘）**：
   - `Encoder`、`RQLayer`（含 `VQLayer`、L1/L2 欧氏 argmin、L3 Sinkhorn、KMeans `random_state=42`、原装 STE）、`Decoder`、刚性线性读出头 `head = nn.Linear(32, 32)`（零非线性头吞曲率、零 `prefix` 监督）**100% 保持原装欧氏纯净不变**；
   - 令 $\hat{y}_i = \text{head}(q_i) \in T_0 \mathcal{M}_{\mathbf{c}^*}$ 为三层硬量化总向量 $q_i = q_{i,1} + q_{i,2} + q_{i,3}$ 在**同一原点切空间**的线性预测；
   - 将原欧氏 `Huber(\hat{y}_i - y_i^*)` 替换为**与离线嵌入共享同一个全可微 `curvdiff.manifold_distance` 的常曲率乘积流形测地 Huber 损失**：
     $$\mathcal{L}_{\text{geo}}(\text{head}, q, Y^*; \mathbf{c}^*, \mathbf{s}^*) = \text{weight} \cdot \mathbb{E}_{i \in \mathcal{V}}\!\left[\ell_{\text{Huber},\,\delta=1.0}\!\left(\frac{D_{\mathbf{c}^*}(\hat{y}_i,\, y_i^*;\, \mathbf{s}^*)}{\sqrt{32}}\right)\right]$$
   - **关键几何性质**：
     1. **彻底消除两张皮**：RQ-VAE 刚性读出头直接对齐**原始乘积流形上失真仅 `0.0048`（比 `c=0` 低 40.5%）的精确测地几何**，完全绕过失真反弹 9×（`0.0423`）的欧氏切空间帧；
     2. **零曲率严格平滑退化**：当 $\mathbf{c}^* = \mathbf{0}$ 且 $\mathbf{s}^* = \mathbf{1}$ 时，$D_0(\hat{y}_i, y_i^*) \equiv \|\hat{y}_i - y_i^*\|_2$，精确退化为欧氏 $\ell_2$ Huber 回归；
     3. **数值与梯度稳健**：$\mathbf{c}^*$ 与 $\mathbf{s}^*$ 在 Stage2 中作为冻结几何度规传入（由纯模体扩散几何唯一锚定，绝不被 768d 文本 MSE 绑架），`D_c` 经 `gradcheck` 验明对 $\hat{y}_i$ 全路径平滑可微、无奇点、天然 `export_check differing_items == 0`。

### 2. 路径、冻结合约与评估红线
- **复制起点（阶段一闸门 A 规范）**：直接从 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）逐文件复制；**严禁改动基线目录，严禁从 `TIGER_2018_graphm3_rq` 或 `baseline/TIGER_2018_graphcoord_rq` 复制**。
- **新候选目录**：独立置于 `/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_curvalign_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_curvalign_rq`），不可置于 `stage2_RQ-VAE/graphcoord/` 下。
- **基线纯净度与 sidecar 声明**：`model/` 全部文件、`graphcoord.py`、`graphwedge.py` 与 `#501 graphwedge` **100% 字节一致**；通过 `target_identity.json` sidecar 声明新目标文件（`results/research/issue555/motif_wedge_curvalign_coords.npz` 及其 `sha256`、`content_digest`、`rule_id`）。
- **评估口径**：严格单次正式运行（四卡 DDP 有效 global batch 4096，1000 epochs，seed 42，同一 24,772 测试行），直接对比欧氏开楔基线 `#501 graphwedge`（`0.098942` / `2,451` 命中）；不做重复运行、多种子、消融、置换或重训基线，不讨论噪声/方差/置信区间。

---

## 完整六段验收清单（必须全部通过方可关闭）

### 段 1：实现、Gradcheck 单测、Mutation 与四卡 DDP Smoke
- [ ] 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphwedge_curvalign_rq`，提交 `PROVENANCE.json`（登记基线 Git SHA、逐文件哈希、diff 清单与冻结输入 SHA）。
- [ ] 确认 `model/`、`graphcoord.py`、`graphwedge.py` 与 `#501` 100% 字节一致；新增 `curvdiff.py`（复用 `#550` 零缺陷全可微几何与 `geodesic_coordinate_loss`）与 `target_identity.json` sidecar，并在 `train_rqvae.py` 接入 `geodesic_coordinate_loss`（以目标文件中的 `raw`、`curvatures`、`block_scales` 计算测地 Huber 损失与测地 `audit_loss` / `audit_swap_delta`）。
- [ ] 全部单测通过：
  - `torch.autograd.gradcheck` 校验 `geodesic_coordinate_loss` 对 `head(q)` 与 `q` 在负/零/正曲率下梯度误差 `< 1e-5`；
  - 零曲率退化等价（`c = 0, s = 1` 时 `geodesic_coordinate_loss` 精确退化为欧氏 $\ell_2$ Huber 损失）；
  - 测地距离对称/非负/原点保距/三角不等式、一般两点 $C^1$ 连续、极端大输入无 NaN/Inf、合成树/球符号探针、同度拓扑对照、梯度通路与零权重等价测试。
- [ ] Mutation 测试与四卡 gloo `scripts/ddp_smoke.py` 通过（确认 `HEAD_MOVED=True`、`ENC_MOVED=True`、`head_diff=0`）。

### 段 2：Stage2 四卡 DDP 正式训练（全局 Batch 4096）
- [ ] 四张 GPU、真实 `world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans `random_state=42`，留下四 rank 日志与真实 batch/world 证据。
- [ ] 导出 SID 并给出 SID SHA256、`export_check differing_items == 0`、三层碰撞率、逐层码字占用、max collision bucket、`quant_error`、P/N/C、`l1_hard_er`、测地 `audit_loss`、`audit_swap_delta`、`head_max_rank_diff == 0`，以及流形曲率 $\mathbf{c}^*$、块尺度 $\mathbf{s}^*$ 与留出测地失真审计量。

### 段 3：SID 准入闸门
- [ ] 执行既有 SID 准入闸门，给出 `allow` 与全部量化指标；若拒绝即刻停止，严禁绕过进入 Stage3。

### 段 4：Stage3 四卡 T5 正式训练与同次 Beam=20 评测
- [ ] T5 同一架构、四卡、150 epochs、seed 42、beam 20；正式 test 仅用**同一次运行**采集逐步 beam（禁止 replay），产出 `predictions/`、`decode_trace.npz`（`rank_mismatches=0`）、`decode_trace_table.csv`、`meta.json` 与 `stage3_analysis.json`。

### 段 5：Stage4 独立审计与归档
- [ ] 通过 `tools/stage4` 审计并产出 `verdict=PASS`、`archive_ready=true`、`issues=[]`，完整归档至 R2 并登记台账。

### 段 6：结案报告与阶段一双闸门分流判定
- [ ] 提交 `VERDICT.md` 与 `RUN_LOG.md`，报告同一 24,772 测试行上的 Recall@10、相对核心对照 **`#501 graphwedge`（`0.098942` / `2,451` 命中）** 及 `#550`（`2,453`）、`#488 graphm3`（`2,468`）、`base_rq`（`0.084491` / `2,093`）、`R2 163`（`0.102939` / `2,550`）、`R2 123`（`0.103585` / `2,566`）的配对差与行级互换、L1/L2/L3/4th-code 首失分解（严格对齐 `reference_summary.graphwedge`：`L1=12,807, L2=7,965, L3=887, 4th=662, L2|L1=0.3343, L3|L2=0.7783`）、条件存活率、逐层零命中占比与 `er`。
- [ ] **阶段一双闸门分流判据**：
  - 若零实现缺陷且 `graphwedge` 命中 **`≥ 2,481`（`≥ +30` 命中，通过闸门 A）** → 保持完全相同机制与超参（零手改），立即进入**阶段一闸门 B**，迁移至欧氏失真最低的 `graphm3` 校验无负效果（`≥ 2,468`）；
  - 若同时通过闸门 A 与闸门 B → 正式进入阶段二，零手改迁移至 `graphm4` / `graphffl` 验证普遍正向增益。

