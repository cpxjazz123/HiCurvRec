## 背景：缺少纯 TIGER base_rq 的单卡参照

当前仓库只有**四卡**纯 TIGER `base_rq` 的正式结果：**2,093 hits / R@10 `0.084491`**（`n_eval=24,772`、150 epochs、beam 20、seed 42；`#869` 的 `base_rq` 行）。现有的单卡基线都是**各模体的冻结欧氏基线**（m4 1,945、m3 1,872、recip k32 2,092 / k64 2,225、ffl 2,049），它们各自使用不同的模体目标，**不能当作纯 TIGER 基线**。

本 Issue 的目标：在单卡上重跑纯 TIGER `TIGER_2018_base_rq` 3 次，建立 `baseline_ref_single(base_rq)` 与 `S_single(base_rq)`，用于今后单卡口径下与纯 TIGER 的比较，并量化四卡→单卡的系统差距。

## 对象与协议匹配（关键）

- 对象：`stage2_RQ-VAE/baseline/TIGER_2018_base_rq`（冻结纯 TIGER RQ-VAE，无图目标）。
- **先核对历史 2,093 的 Stage2 world size / global batch**：从归档的 `train_start` / `archive_binding` / 训练日志读取，不得猜。
  - 若历史是四卡 `per-rank 4096 × 4 = 16,384`：单卡用 `micro-batch 1024 × accum 16`（或 `4096 × accum 4`，需确认显存）→ **global 16,384**；
  - 若历史是 `global 4,096`：单卡用 `micro-batch 1024 × accum 4` → **global 4,096**；
  - 报告中必须写明实际 global batch 与匹配依据。
- 1000 epochs、seed 42、KMeans `random_state=42` 不变。
- 若当前 trainer 不支持 accum：只加梯度累积 plumbing（不改模型/损失/机制），记录 `ADAPTER_DIFF`，并把 `SINGLE_CARD_BATCH` 固定到匹配值。

## 隔离与代码规范

- 从 `stage2_RQ-VAE/baseline/TIGER_2018_base_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_base_rq_singlecard_calib_rq`，**不覆盖四卡 `TIGER_2018_base_rq` 的结果目录**。
- `model/*.py` 与冻结基线逐字节一致；除 ARM 名称、路径、单卡/累积 plumbing 外不改任何代码；登记基线 Git SHA、逐文件 SHA-256、冻结输入 SHA。

## 运行范围（本 Issue 直接授权全链）

- **Stage2**：单卡、1000 epochs、seed 42、KMeans 42；产出日志、SID SHA、L1/L2/L3 collision、`L1_unique`、`L1_norm`、逐层占用、P/N/C、`l1_hard_er`。
- **SID 准入**：跑既有闸门给出 `allow` 与数值；拒绝即停。
- **Stage3**：单卡、`per-rank=1024`（生成 batch 不影响指标）、T5 150 epochs、seed 42、beam 20、同一次运行 trace；产出 `archive_binding`/`stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。
- **Stage4**：`verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 归档。
- 重跑 **3 次**（同配置、不改 seed）；例外仅限本 Issue、仅限冻结基线、仅 3 次。

## 产出与判定

1. 三次的 hits、R@10、R@5、NDCG@10、SID SHA、三层 collision、L1_unique/L1_norm、Stage4、R2；
2. 单卡范围 `min/median/max`，并单列四卡 `2,093` / R@10 `0.084491`（仅披露）；
3. **`baseline_ref_single(base_rq) = 三次最高值`**；**`S_single(base_rq) = 最高值 + 30`**；
4. 后续纯 TIGER 或跨模体比较若引用本基线，必须同时标注协议与 span。

## 边界

- 不改机制、不做多 seed（仅 3 次基线复跑）、不重训候选、不 replay；
- 复跑结果只用于建立单卡参照，不用于挑选对候选有利的数字；
- 单卡与四卡口径差异在报告中标注；训练主机证据不可直接访问时，按归档与日志如实记录。

## 备注

- 这是第五个单卡基线校准（m4 `#940`、m3 `#943`、recip `#952`、ffl `#957`、纯 TIGER 本 Issue）。
- 现有单卡模体基线仅作背景披露，不能替代纯 TIGER `base_rq`。
