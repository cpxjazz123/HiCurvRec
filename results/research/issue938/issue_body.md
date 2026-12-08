## 背景：#937 第一段零缺陷，v32 精确复现 v20 的目标/核形状

**白盒诊断根因**：v28–v31 与 v20 的差距不是 caps 强度，而是**核形状**：

| 项 | v20 `#828` | v31 |
|---|---|---|
| score 权重 (abs/norm/local) | `0 / 0.5 / 1.0` | `0.558828 / 0.5 / 0.5` |
| amplitude | `tanh(z)` | 中位数标准化 + caps 压缩 |

**v32 实现**：从 `graphcoord/TIGER_2018_graphm4_rq` 复制到 `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v32_rq`；恢复 v20 形状（权重 0/0.5/1.0、amplitude=tanh(z)）；`model/*.py` 4/4 一致；`zero_diag.py`/`curvdiff_m4.py` 与 v20 快照逐字节相同。

**对齐结果**：
- 核 K min/q50/max/mean `0.890155/0.993614/1.110925/0.997690`（**与 v20 逐位相同**）；
- 范围 `1.248012×`；enhanced/damped `46.02%/53.98%`（等于 v20）；
- 目标 Procrustes vs v20 **0.004349 < 0.05**（v31 0.048501）；
- 目标 sha `c95e9ba9…`，digest `b99f91be…`，valid 9,754，edges 786,506；
- 坐标残差仅来自 `graphcoord.py` 代际（`mu` max 9.34e-5、`sd` max 1.30e-6）。

**验证**：28 项机制+变异+守卫、66 全量、CPU gloo `world=4`、单卡 CUDA smoke；零曲率逐位等价。
- **锁定实施 SHA：`be3c56b6f99b`**（`e901bb811f98` 仅记录）。禁止修改核心机制逻辑。

## 授权范围（单卡政策）

### 1. Stage2
- 单卡、`world_size=1`、micro-batch 1024、**gradient accumulation 4** → effective global batch **4096**；1000 epochs、seed 42、KMeans `random_state=42`。
- 若 trainer 不支持 accum：只加梯度累积 plumbing（不改核心机制/`model/*.py`/核公式），记录 diff；或退用 micro-batch 4096 × accum 1（需确认显存），报告中写明实际 global batch。
- 产出：单卡日志、SID SHA、**L1/L2/L3 collision、L1_unique**、逐层占用、P/N/C、`l1_hard_er`、entropy、核权分布。
- **容量感知守卫**：`L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE；否则 OK。

### 2. SID 准入
- 跑既有准入闸门给出 `allow` 与数值；拒绝即停。

### 3. Stage3
- 单卡、`per-rank=1024`、T5 150 epochs、seed 42、beam 20；同一次运行 trace，禁止 replay。
- 产出：`archive_binding`/`stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。

### 4. Stage4
- `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 归档。

### 5. 报告
- 同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中占比；
- 对照 `baseline_ref(graphm4)=2,306`、`v20 #828=2,372`、`#663=2,404`、`v28 #928=1,824`、`v29 #930=1,940`、`v31 #934=1,925`、`base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告核权分布、`K<1` 占比、L1_norm 与守卫判定。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥2,372` → v32 复现 v20 水平（迁移成功），继续 graphm3；
  - `≥2,404` → 超过 graphm4 现有最好（#663），记为正增益；
  - `<2,372` → 记录负结果，说明迁移复现失败，需继续诊断；
- 守卫 COLLAPSE → 不计入机制判定，先修稳定性；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得重复运行、多 seed、置换/消融。
