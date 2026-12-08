## 背景：#953 第一段零缺陷，v35 复现 v23 的 recip 核形状

**形状诊断（#953）**：recip 标定 anisotropy `0.5159` → `w=1`；v23 与 v32 shell 的权重同为 `0/0.5/1.0`、amplitude 同为 `tanh(z)`；唯一差异是 `alpha≈7.6e-8` 的 alpha-gated centering 与 signed/unsigned local 混合。

**v35 实现**：从 `graphcoord/TIGER_2018_graphrecip_rq` 复制到 `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v35_rq`；`model/*.py` 4/4 一致；`graphcoord.py` 与冻结基线逐字节相同（`1bed2b3f…`）；`closed_candidate_files_retained=[]`。
- 核 K min/q50/max/mean `0.626079/0.977054/1.596720/1.070624`，**与 v23 identity 逐位相同**；
- 范围 2.550348×，enhanced 47.79%；valid 2,052、edges 7,156（与 v23 相同）；
- 零曲率 `K≡1`，目标与冻结 `graphrecip.build_arrays` 逐位相等（含 `content_digest`）。

**已记录的 lineage 差异**：v35 目标 vs v23 的 Procrustes **0.932412**，原因是冻结 `graphcoord`（k=32）与 v23 代际（k=64 退化子空间规范化）不同；按规则不为对齐替换 `graphcoord`，`<0.05` 不可达已解释。

- 验证：28 机制+变异+守卫（6 变异）、63 全量、CPU gloo `world=4`、单卡 CUDA smoke。
- **锁定实施 SHA：`95b1d62c96dc`**（`4b509d80cbaf` 仅记录）。禁止修改核心机制逻辑。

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
- 对照 **单卡参照 `baseline_ref_single=2,092`、`S_single=2,122`**；四卡 v23 `2,289`/`#729 2,282`/`#500 2,132` 只披露；
- `base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告核权分布、`K<1` 占比、L1_norm 与守卫判定；并说明目标 lineage 差异（0.932）对结果的可能影响。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥2,122`（S_single）→ graphrecip v35 单卡达标，最后评估 graphffl；
  - `2,092–2,122` → 高于 baseline_ref_single 但未过 S，记录为部分提升；
  - `<2,092` → 负结果，继续诊断；
- 守卫 COLLAPSE → 不计入机制判定，先修稳定性；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得从 v23/任何已关闭候选复制文件；
- 不得重复运行、多 seed、置换/消融。
