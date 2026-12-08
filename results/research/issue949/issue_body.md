## 背景：#948 实施修复零缺陷，零曲率对冻结基线逐位等价

- 候选：`stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v33_rq`，从 `graphcoord/TIGER_2018_graphm3_rq` 复制；`model/*.py` 4/4 逐字节一致。
- `graphcoord.py` 已从冻结基线**逐字节恢复**（sha `f29fb0be…`，`graphcoord_zero_diff=true`）；v23 版本已移除，`v23_framework_files_retained=[]`。
- 只保留 v23 核形状：alpha-gated centering `z_bal = z − alpha·q50(z)`；m3 `alpha=0` → 不居中；权重 `2.0/0.5/0.2`、amplitude/caps/gain 与 v28/v32 公式一致。
- 零曲率：`K≡1`，与冻结 `graphm3.build_arrays` **逐位相等**（raw/coords/mu/sd/valid/item_ids/content_digest）。
- 目标：sha `3aab7c28…`、digest `b92e47a6…`、valid 7,852、edges 146,894；核统计与 v23 逐位相同（`0.697489/0.990926/1.165267/0.981180`，范围 1.670659×）。
- 与 v23 的目标 Procrustes `0.353003`（冻结 graphcoord 的退化子空间旋转，允许的 lineage 差异，已记录）。
- 验证：74 passed（含 alpha=0 不居中、alpha>0 居中、alpha=0 核值与 v23 一致、零曲率含 digest）、CPU gloo `world=4`、单卡 CUDA smoke。
- **锁定实施 SHA：`2a28155e07d1`**（`1e1249e20414` 仅记录）。禁止修改核心机制逻辑。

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
- 对照 **单卡参照 `baseline_ref_single=1,872`、`S_single=1,902`**；四卡历史 `2,301.33`/`#488 2,468`/v23 `2,414`/`#579 2,366` 只披露；
- `base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告核权分布、`K<1` 占比、L1_norm 与守卫判定。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥1,902`（S_single）→ graphm3 v33 单卡达标，继续 graphrecip；
  - `1,872–1,902` → 高于 baseline_ref_single 但未过 S，记录为部分提升，继续分析；
  - `<1,872` → 负结果，继续诊断；
- 守卫 COLLAPSE → 不计入机制判定，先修稳定性；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得从 v23/任何已关闭候选复制文件；
- 不得重复运行、多 seed、置换/消融。
