## 背景：#924 第一段零缺陷，双侧恢复（K<1 占比 1.304%），授权实跑

- 实现：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v35_rq`，从 `graphcoord/TIGER_2018_graphwedge_rq` 复制；`model/*.py` 4/4 逐字节一致。
- 核：`S=S_P/RMS_edges(S_P) − S_N/RMS_edges(S_N)`，`K=exp(L·tanh(g·S/L))`，`L=log(1.706)`，`K_MAX=1.706`，`g=1.0`。
- 实测（9,913 valid / 230,728 edges）：负组 `[0]`、正组 `[1,2,3]`；`RMS(S_P)=0.542581`、`RMS(S_N)=0.008350`；`S` min/q50/max `−78.15 / 0.922 / 1.837`；`K` min/q50/max/mean `0.58617 / 1.65089 / 1.70413 / 1.62244`；范围 **2.907×**；`K<1` 占比 **1.304%**（3,008 条收缩边）。
- 验证：25 项机制+变异+守卫、61 全量、CPU gloo `world_size=4`、单卡 CUDA smoke；L1 守卫沿用（`L1>0.5` → collapse）。
- **锁定实施 SHA：`f300cdbc1b33`**（`6c551ad14af8` 仅记录 push/close）。禁止修改核心机制逻辑。

## 授权范围（单卡政策）

### 1. Stage2
- 单卡、`world_size=1`、micro-batch 1024、**gradient accumulation 4** → effective global batch **4096**；1000 epochs、seed 42、KMeans `random_state=42`。
- 若 trainer 不支持 accum：只加梯度累积 plumbing（不改核心机制/`model/*.py`/核公式），记录 diff；或退用 micro-batch 4096 × accum 1（需确认显存），报告中写明实际 global batch。
- 产出：单卡日志、SID SHA、**L1/L2/L3 collision**、逐层占用、P/N/C、`l1_hard_er`、entropy、核权 min/q50/max/mean。
- **L1 守卫**：若 `L1 collision > 0.5` → 标记 `COLLAPSE` / `counts_for_mechanism=false`，停止后续判定（可继续跑完 Stage3 作记录，但不得计为机制结果）。

### 2. SID 准入
- 跑既有准入闸门给出 `allow` 与数值；拒绝即停。

### 3. Stage3
- 单卡、`per-rank=1024`、T5 150 epochs、seed 42、beam 20；同一次运行 trace，禁止 replay。
- 产出：`archive_binding`/`stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。

### 4. Stage4
- `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 归档。

### 5. 报告
- 同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中占比；
- 对照 `baseline_ref=2,451`、`v28 #901=2,573`、`#579=2,610`、`#604=2,611`、`base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告核权分布、`K<1` 占比、L1 collision 与守卫判定。

## 判定

- 零缺陷 + 未触发 L1 collapse：
  - `≥2,610` → 追平 #579，锁定统一公式并恢复横向迁移；
  - `2,573 < hits < 2,610` → 高于 v28，继续 v36（第一段）；
  - `≤2,573` → 记录负结果，回第一段设计 v36；
- 若触发 L1 collapse → 记录 collapse，不进入机制判定，v36 需先解决稳定性。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核 `K_-*K_+`、模体分支、`#604` 特化、图曲率、`beh`；
- 不得重复运行、多 seed、置换/消融；
- 不得把单卡 `global≠4096` 与四卡 `global=4096` 直接比较而不标注口径。
