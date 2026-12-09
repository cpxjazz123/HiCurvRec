## 背景：#967 第一段零缺陷，v38 已就绪

- 候选：`stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v38_rq`，从冻结 `graphcoord/TIGER_2018_graphffl_rq` 逐文件复制；`model/*.py` 4/4、`graphffl.py`、`graphcoord.py`、`graphcoord_reference.py` 逐字节一致；未从 v37/#683/v23/_archive/任何已关闭候选复制文件。
- 目标：与 v37 完全相同（sha `f118c226…`，digest `ab0bdd02…`）；**Procrustes vs v37 `1.463e-15`（raw 最大差 0.0），vs v23 `6.344e-05`**；valid/edges/asym `6,883 / 71,310 / 135,104`；核 min/q50/max `0.820345/0.949840/1.195005`，mean `0.965694`，`K<1` 占比 `0.589370`。
- 机制：`L = L_final + λ2 · g · L_L2`，λ2=`0.02`，g=`0.19803038547465807`（固定，不学习），`L_L2` 为 L1+L2 累积量化前缀到曲率目标的 Huber 损失；有效权重 `0.003960607709493`。
- 零曲率 `g=0`：与冻结 `graphffl.build_arrays` 逐位相等（含 `content_digest`）；aux 严格为零且参数梯度逐位中性。`g>0` 时 aux = `0.02·g·L_L2`，encoder/head 梯度非零。
- 验证：全量 **61 passed**、8/8 变异、CPU gloo `world=4`、单卡 CUDA、容量守卫 3 passed。
- **锁定实施 SHA：`da6e3f5c93dd`**（`59432cbf7646` 仅记录 `PROGRESS.json`）。禁止修改核心机制逻辑。

## 授权范围（单卡政策）

### 1. Stage2
- 单卡、`world_size=1`、micro-batch 1024、**gradient accumulation 4** → effective global batch **4096**；1000 epochs、seed 42、KMeans `random_state=42`。
- 若 trainer 不支持 accum：只加梯度累积 plumbing（照 `#964` 的 `ADAPTER_DIFF`，不改核心机制/`model/*.py`/核公式/L2 公式），记录 diff；报告中写明实际 global batch。
- 产出：单卡日志、SID SHA、L1/L2/L3 collision、`L1_unique`、逐层占用、P/N/C、`l1_hard_er`、entropy、核权分布、L2 gate/loss 统计。
- **容量感知守卫**：`L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE；否则 OK。

### 2. SID 准入
- 跑既有准入闸门给出 `allow` 与数值；拒绝即停。

### 3. Stage3
- 单卡、`per-rank=1024`、T5 150 epochs、seed 42、beam 20；同一次运行 trace，禁止 replay。
- 产出：`archive_binding`/`stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。

### 4. Stage4
- `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 归档。

### 5. 报告
- 同 24,772 行 Recall@10、配对差与行级互换：对照 **v37 1,855**（直接前驱）、单卡基线 R1 `2,049`/R2 `1,925`/R3 `1,766`；
- L1/L2/L3/full-SID 首失、条件 `L2|L1` 与 `L3|L2`、`er`、逐层零命中占比；
- 核权分布、`K<1` 占比、`L1_norm`、守卫判定；
- 对照 `baseline_ref_single=2,049`、`S_single=2,079`；四卡 `#683 2,321`/v23 `2,292`/`#498 2,304`/`#700 2,279.00` 只披露；
- `base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 标注单卡基线 span **283** 与 `+30` 判定余量的关系。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥2,079`（S_single）→ v38 单卡达标，汇总 5 模体单卡结论；
  - `2,049–2,079` → 高于 baseline_ref_single 但未过 S，记录为部分提升；
  - `<2,049` → 负结果，记录并决定下一步（不在本 Issue 预授权下一次运行）。
- 守卫 COLLAPSE → 不计入机制判定；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得从 `#683`/v23/任何已关闭候选复制文件；
- 不得重复运行、多 seed、置换/消融。
