## 背景：#933 第一段零缺陷，m4 核范围 1.2908×（偏离 v20 3.43%，过 ≤5% 门）

- 实现：`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v31_rq`，从 `graphcoord/TIGER_2018_graphm4_rq` 复制；`model/*.py` 4/4 逐字节一致。
- 机制：保持 v30 公式，固定先验 `p=2.0`；`cap_1=1+x²`、`cap_2=1+1.5·x²`、`x=g/G_REF`。
- m4：`x=0.287280`、`x²=0.082530` → caps `1.082530/1.123795`；`K` min/q50/max/mean `0.877411/1.000000/1.132548/1.007110`；范围 **1.290784×**（v20 1.248012×，偏差 **3.43%**）；`K<1`/`K>1` 各 50%。
- wedge：`x=1` → caps `2.0/2.5`，误差 **0.0**。
- 验证：28 项机制+变异+守卫、66 全量、CPU gloo `world=4`、单卡 CUDA smoke。
- **锁定实施 SHA：`ca3fd65d43ab`**（`2e8ecf81cfae` 仅记录）。禁止修改核心机制逻辑。

## 授权范围（单卡政策）

### 1. Stage2
- 单卡、`world_size=1`、micro-batch 1024、**gradient accumulation 4** → effective global batch **4096**；1000 epochs、seed 42、KMeans `random_state=42`。
- 若 trainer 不支持 accum：只加梯度累积 plumbing（不改核心机制/`model/*.py`/核公式），记录 diff；或退用 micro-batch 4096 × accum 1（需确认显存），报告中写明实际 global batch。
- 产出：单卡日志、SID SHA、**L1/L2/L3 collision、L1_unique**、逐层占用、P/N/C、`l1_hard_er`、entropy、核权分布。
- **容量感知守卫**：`L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE，不计入机制结果；否则 OK。

### 2. SID 准入
- 跑既有准入闸门给出 `allow` 与数值；拒绝即停。

### 3. Stage3
- 单卡、`per-rank=1024`、T5 150 epochs、seed 42、beam 20；同一次运行 trace，禁止 replay。
- 产出：`archive_binding`/`stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。

### 4. Stage4
- `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 归档。

### 5. 报告
- 同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中占比；
- 对照 `baseline_ref(graphm4)=2,306`、`v20 #828=2,372`、`#663=2,404`、`v28 #928=1,824`、`v29 #930=1,940`、`base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告核权分布、`K<1` 占比、L1_norm 与守卫判定。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥2,404` → 超过 graphm4 现有最好（#663），v31 迁移成功；
  - `2,372–2,404` → 高于 v20，记录为部分提升；
  - `≤2,372` → 记录负结果/无提升，下一步继续分析 m4 的核强度；
- 守卫 COLLAPSE → 不计入机制判定，先修稳定性；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得重复运行、多 seed、置换/消融。
