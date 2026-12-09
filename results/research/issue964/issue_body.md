## 背景：#962 第一段零缺陷，v37 已对齐 v23 的 ffl 有向核形状

- 候选：`stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v37_rq`，从冻结 `graphcoord/TIGER_2018_graphffl_rq` 逐文件复制；`model/*.py`、`graphffl.py`、`graphcoord.py` 逐字节一致；未从 `#683`/v23/任何已关闭候选复制文件。
- 形状：v23 有向核（有向 FFL 边按曲率核重加权，保留 CSR 存序与不对称，再 `D^-1/2` + `S+0.5S²` + SVD32）。
- 目标 sha `f118c226…`，valid/edges `6,883 / 71,310`，非对称边 `135,104`；核 min/q50/max `0.820345/0.949840/1.195005`，mean `0.965694`，enhanced `0.410630`。
- **Procrustes vs v23 = 6.344e-05（<0.05）**；vs 冻结 `#498` 1.326（设计使然）；vs `#683` 嵌入 0.995。
- `#683` 的 2,321 来自训练期可学习 `alpha,c` 混合，无静态目标可对齐；统一解析核不可复刻，已在 `FFL_SHAPE_DIAGNOSIS.md` §3 记录。
- 零曲率 `g=0` 与冻结 `graphffl.build_arrays` 逐位相等（含 `content_digest`）。
- 验证：55 全量、6/6 变异、CPU gloo `world=4`、单卡 CUDA、容量守卫 4 项。
- **锁定实施 SHA：`24b1703a33ee`**（`31b80b9d8584` 仅记录）。禁止修改核心机制逻辑。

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
- 对照 **单卡参照 `baseline_ref_single=2,049`、`S_single=2,079`**；四卡 `#683 2,321`/v23 `2,292`/`#498 2,304` 只披露；v23 同 target 四卡曾见 2,437/2,292（运行差异），一并披露；
- `base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- 报告核权分布、`K<1` 占比、L1_norm 与守卫判定；标注单卡基线 span 283。

## 判定

- 零缺陷 + 守卫 OK：
  - `≥2,079`（S_single）→ graphffl v37 单卡达标，5 模体单卡结论汇总；
  - `2,049–2,079` → 高于 baseline_ref_single 但未过 S，记录为部分提升；
  - `<2,049` → 负结果，继续诊断；
- 守卫 COLLAPSE → 不计入机制判定；
- 单卡 `global≠4096` 必须在报告中标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得从 `#683`/v23/任何已关闭候选复制文件；
- 不得重复运行、多 seed、置换/消融。
