## 背景：#921 第一段零缺陷、动态范围 5.465×，授权实跑

- 实现：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v33_rq`，从 `graphcoord/TIGER_2018_graphwedge_rq` 复制；`model/*.py` 4/4 逐字节一致。
- 核：`K=exp(clip(g·Ŝ,-50,50))`，`Ŝ=S/RMS_edges(S)`，`S=Σ_j w_j sign(c_j) exp(-(d_j/σ_j)^2)`，`g=G_PRIOR=1.0`（固定先验，非 test 调参）。
- 冻结标定实测：`RMS(S)=0.465544`；`K` min/q50/max/mean `1.14957 / 2.53453 / 6.28240 / 2.72182`；动态范围 **5.465×**（≥3.0，高于 v28 的 4.079×）。
- 限制（如实记录）：`K<1` 占比 **0.000**（冻结标定下 S 全正，负曲率块权重 0.14184 < 正曲率 0.85816）；本轮实际检验的是“增强型有符号指数核”，不是双侧收缩/增强；报告中必须写明。
- 验证：19 项机制+变异（5/5）、55 全量、CPU gloo `world_size=4`、单卡 CUDA smoke。
- **锁定实施 SHA：`c1cb2bb74022`**（`f6dbc0e8707f` 仅记录 push/close，不含机制代码）。禁止修改核心机制逻辑。

## 授权范围（单卡政策）

### 1. Stage2
- 单卡、`world_size=1`、micro-batch 1024、**gradient accumulation 4** → effective global batch **4096**；1000 epochs、seed 42、KMeans `random_state=42`。
- 若当前 trainer 不支持 `accum>1`：只允许增加梯度累积 plumbing（不改核心机制、不改 `model/*.py`、不改核公式），记录逐行 diff；若仍不可行，退而用 micro-batch 4096 × accum 1（需确认显存），并在报告中写明实际 global batch。
- 产出：单卡日志、SID SHA-256、三层碰撞率、逐层占用、P/N/C、`l1_hard_er`（非 null）、`entropy_bits`、核权 min/q50/max/mean。

### 2. SID 准入
- 跑既有准入闸门，给出 `allow` 与数值；拒绝即停，不得进入 Stage3。

### 3. Stage3
- 单卡、`per-rank=1024`（生成 batch 不进指标）、T5 同架构 150 epochs、seed 42、beam 20；同一次运行逐步 beam，禁止 replay。
- 产出：`archive_binding` / `stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。

### 4. Stage4
- `tools/stage4`：`verdict=PASS`、`archive_ready=true`、`issues=[]`；完成 R2 归档。

### 5. 报告
- 同 24,772 行 Recall@10，配对差与行级互换，L1/L2/L3/full-SID 首失，条件 L2|L1 与 L3|L2，`er`，逐层零命中占比；
- 对照：`baseline_ref=2,451`、`v28 #901=2,573`、`#579=2,610`、`#604=2,611`、`base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 单独报告核权分布与 `K<1` 占比，说明本轮只检验增强型分支。

## 判定

- 零缺陷 + 流程合规：
  - 若 `≥2,610` → 追平 `#579`，可锁定为 graphwedge 统一公式并进入横向迁移；
  - 若 `2,573 < hits < 2,610` → 高于 v28，继续在 v33 基础上迭代（第一段 v34）；
  - 若 `≤2,573` → 记录负结果/无提升，回到第一段设计 v34；
- 若存在训练/流程缺陷（batch 错配、缺绑定、单卡降级未记录）→ 新建修复实跑 Issue。

## 硬禁止

- 不得修改锁定 SHA 的核心机制代码；不得引入双核 `K_-*K_+`、模体分支、`#604` 特化头；
- 不得用图曲率推导/初始化 `c`；不得使用 `beh`；不得重复运行、多 seed、置换/消融；
- 不得在报告中把单卡 `global≠4096` 的结果与四卡 `global=4096` 直接比较而不标注口径。
