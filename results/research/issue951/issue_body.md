## 背景：#950 第一段零缺陷，L2 缺口诊断明确，授权实跑

**L2 诊断（#950）**：L2 缺口不是容量/分配——v33 与 v23 的 L2 码本都是 **256/256 全用**，prefix2 collision `0.429651` vs `0.429752`，triple `0.073272` vs `0.079016`；真正差距是条件存活 **`L2|L1 0.307381` vs v23 `0.345032`**，支持“L2 累计嵌入缺直接监督”。

**v34 实现**：从 `graphcoord/TIGER_2018_graphm3_rq` 复制到 `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v34_rq`；`model/*.py` 4/4 逐字节一致；`graphcoord.py` 与冻结基线逐字节相同（`f29fb0be…`）。
- `L = L_final + λ2 · g · L_L2`，`L_L2 = graph_coordinate_loss(head, quantized_L2, target)`；
- `λ2 = 0.02`（= 冻结 `GRAPH_WEIGHT_MAX`，可推导，不按 test 调）；`g = 0.16092168717454267`（identity gain）；`quantized_L2` 为前两层累计量化嵌入。
- 零曲率：`g=0` → 门控项精确为 0，`loss + term` 与 loss **逐位相等**；目标与冻结 `graphm3.build_arrays` 逐位相等（含 `content_digest`）。
- 梯度：`∂(λ2·g·L_L2)/∂g = λ2·L_L2 ≠ 0`。
- 目标 sha `3aab7c28…`、digest `b92e47a6…`、valid 7,852、edges 146,894（与 v33 相同）。
- 验证：87 全量、6 个 L2 变异全检出、CPU gloo `world=4`、单卡 CUDA smoke。
- **锁定实施 SHA：`c2b4f9462dde`**（`bf9b49de51ee` 仅记录）。禁止修改核心机制逻辑。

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
- 对照 **单卡参照 `baseline_ref_single=1,872`、`S_single=1,902`**；v33 `1,888`；四卡 v23 `2,414`/`#488 2,468`/`#579 2,366` 只披露；
- `base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告 L2 条件存活是否提升（对照 v33 的 0.3074）、核权分布、L1_norm 与守卫判定。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥1,902`（S_single）→ graphm3 v34 单卡达标，继续 graphrecip（先建单卡参照）；
  - `1,888–1,902` → 高于 v33 但未过 S，记录为部分提升；
  - `<1,888` → 负结果，继续诊断；
- 守卫 COLLAPSE → 不计入机制判定，先修稳定性；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得从 v23/任何已关闭候选复制文件；
- 不得重复运行、多 seed、置换/消融。
