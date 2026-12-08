## 背景：#927 第一段零缺陷，graphm4 v28 迁移与容量感知守卫就绪

- 候选：`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq`（#906/#909 已存在，本次复用不重建）；`score/caps/amplitude/kernel_value/weighted_adjacency` 与 graphwedge v28 **逐字节相同**；`model/*.py` 4/4 一致。
- 标定：`graphm4` 曲率全正 `0.06045/0.30880/0.06943/0.51511`，`negative_mass=0`；`gain=0.116375`；`K` min/q50/max/mean `0.792879/1.000000/1.252257/1.015103`，范围 `1.579×`，`K<1`/`K>1` = `0.5/0.5`。
- 守卫：`L1_norm=(L1−(1−K/N))/(K/N)`；v28 wedge `0.03906` → OK，v35 `0.03125` → OK，单码 `0.9961` → COLLAPSE；D1 已修复。
- 验证：65 全量、5/5 变异、CPU gloo `world=4`、单卡 CUDA smoke。
- **锁定：候选 `0f5fd134d3`；守卫/验证 `f23e049ca390`**（`b938f4221f22` 仅记录）。禁止修改核心机制逻辑。

## 授权范围（单卡政策）

### 1. Stage2
- 单卡、`world_size=1`、micro-batch 1024、**gradient accumulation 4** → effective global batch **4096**；1000 epochs、seed 42、KMeans `random_state=42`。
- 若 trainer 不支持 accum：只加梯度累积 plumbing（不改核心机制/`model/*.py`/核公式），记录 diff；或退用 micro-batch 4096 × accum 1（需确认显存），报告中写明实际 global batch。
- 产出：单卡日志、SID SHA、**L1/L2/L3 collision、L1_unique**、逐层占用、P/N/C、`l1_hard_er`、entropy、核权分布。
- **容量感知守卫**：`L1_norm>0.5` 或 `L1_unique<0.5K` → `COLLAPSE`，不计入机制结果；否则 `OK`。

### 2. SID 准入
- 跑既有准入闸门给出 `allow` 与数值；拒绝即停。

### 3. Stage3
- 单卡、`per-rank=1024`、T5 150 epochs、seed 42、beam 20；同一次运行 trace，禁止 replay。
- 产出：`archive_binding`/`stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。

### 4. Stage4
- `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 归档。

### 5. 报告
- 同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中占比；
- 对照 `baseline_ref(graphm4)=2,306`、`v20 #828=2,372`、`#663=2,404`、`base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告核权分布、`K<1` 占比、L1_norm 与守卫判定。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥2,404` → 超过 graphm4 现有最好（#663），记为 v28 迁移成功；
  - `2,372–2,404` → 高于 v20，记录为部分提升；
  - `≤2,372` → 记录负结果/无提升，下一步分析 graphm4 的 v28 迁移问题；
- 守卫 COLLAPSE → 不计入机制判定，先修稳定性；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得重复运行、多 seed、置换/消融。
