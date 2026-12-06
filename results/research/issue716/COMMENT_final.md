## #716 完成：#715 的 v2 全链已在 `stage2_845268a3e2e749958b4f7bb1bc067771` / `Dec-06-2026_11-37-00` 跑完

本 Issue 要求“把已实现的 v2 候选跑完并判定”。全链证据如下；**未重新复制树、未改机制、未重复训练**。

### 1. 单测与 DDP

- `python3.9 -m pytest tests -q` → **52 passed**（`tests/test_geodesic_v2.py`、`test_mutation.py`、`test_trainer_wiring.py` 等全部测试）。
- 7 个源码变异全部被检出（`MUTATIONS.md`）。
- `python3.9 -m torch.distributed.run --nproc_per_node=4 --master_port=29517 scripts/ddp_geodesic_smoke_v2.py`
  → **`DDP_OK world=4 loss=3.18736696 coord=1.53181255 c=-0.099519`**，`c` 在 DDP step 后移动，负分支被调用。
- `c=0` 控制分支的值与 head 梯度逐位等于冻结 recip `graph_coordinate_loss`；`∂d_c²/∂c` 在 0 非零；`c_init=-0.1` 处 `c_grad` 非零。

### 2. Stage2

- run `stage2_845268a3e2e749958b4f7bb1bc067771`，1000/1000，四卡 DDP，seed 42，exit 0；源码快照 `results/stage2_RQ-VAE/_runs/<run>/.../src`。
- SID SHA-256 `53c919c925e943f33ed395c6acea1b80f738c876308dfe7feb635da9097cd6ff`。
- L3 collision **0.0546261**；`l1_hard_er` **7.167609**；`er = p_share_pos / p_share_neg = 7.167609`。
- entropy L1/L2/L3 **6.4831 / 11.4029 / 13.1432** bits；occupancy **196 / 231 / 256**；distinct L2 **4,178**；trigrams **9,380**。
- 逐 epoch `c` / `c_grad` / 分支：2000 次 train 记录；激活段 500 epochs（501–1000）：
  - `c` **-0.1 → +0.0864860**，epoch 575 过零；
  - `c_grad` 非零 **500/500**（min 1.82e-6，max 0.5841，median 0.0637），`c_grad==0` 连续 epoch **0**；
  - 分支调用 **正 5,112 / 负 888 / 零 0**（负分支 epoch 501–574，74 个 epoch）。
- 逐 epoch 证据：`results/research/issue715/activation_summary.json` 与 run 的 `logs/training_metrics.jsonl`。

### 3. SID 准入

`stage3_start` 准入：`allow=true`，collision **0.0546261 < 0.40**；quant error 0.5666（诊断警告）、effective rank 3.91（诊断警告）。硬门槛通过。

### 4. Stage3（同一次运行）

- generation `results/stage3_T5Train/TIGER_2018_graphrecip_signedgeo_v2_rq/logs/Amazon_2018_Instruments/Dec-06-2026_11-37-00`；
- 150/150 epochs，4 ranks，seed 42，beam 20；`predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`、`test_final.json` 均为该 generation 产物；无 replay。

### 5. Stage4 / R2

- `stage4_audit`（arm/generation 限定）：**PASS**，`archive_ready=true`，`issues=[]`（`results/research/stage4/audits/audit_20261206T005028Z.json`）。
- R2：**`r2:genrec/375/`**，50 files，六件套齐全。

### 6. 报告与 S(recip) 判定

| 对照 | hits | Δ |
|---|---:|---:|
| 本候选 | **2,115** | — |
| S(recip) | 2,162 | **−47** |
| baseline_ref(recip) | 2,132 | **−17** |
| #710 | 2,105 | **+10** |
| base_rq | 2,093 | **+22** |
| R2 163 | 2,550 | **−435** |
| R2 123 | 2,566 | **−451** |

- R@10 **0.0853786533**（24,772 行）。配对行级互换：baseline 367 gained / 384 lost；base_rq 723 / 701；R2 163 302 / 737；R2 123 512 / 963。
- 首失：L1 8,486 / L2 11,667 / L3 1,639 / full SID 865；条件 L2|L1 **0.28362**、L3|L2 **0.64516**、hit|L3 **0.70973**；零命中行占比 L1 **0.34256**、L2 **0.47098**、L3 **0.06616**、full **0.03492**。
- `c` 轨迹、`c_grad`、正/负/零分支占比见上；`c` 全程可学、负分支真实调用、无零梯度缺陷。

**判定**：零实现缺陷 + `c` 全程可学 + 分支激活，但 **2,115 < 2,162**。按 #715 §7 的“c 正常学习但 <2,162”分支记录负结果；不调参、不重跑、不多 seed、不做消融。完整证据在 `results/research/issue715/`，提交 `f6a0f32a8`。本 Issue 的六段验收已由该次运行全部覆盖，故关闭。
