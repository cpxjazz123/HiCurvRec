# Issue #960 — PAT v2 对齐版单次完整 Stage2 / Stage3 实跑

日期：2026-12-09。固定 ARM：`TIGER_2018_pat_rq`，候选提交 `88fea060b56f`，
子树 `a5f3a067f9bb`，配置 SHA256 `8fb1f135e1ef`。

## 1. Stage2（单次完整 1000 epoch）

- 入口：`stage2_start reproduce/TIGER_2018_pat_rq`；run_id
  `stage2_6d2ae99f390744708f238149ef41d471`；单卡 `world_size=1`，
  per-process/global batch 4096，seed 42，per-batch step（3 步/epoch，3000 步）。
- 结果目录：`results/stage2_RQ-VAE/_runs/stage2_6d2ae99f390744708f238149ef41d471/TIGER_2018_pat_rq/result`。
- 末端指标（epoch 1000）：triple collision `0.08557`（9073/9922 唯一），
  checkpoint 上报 collision `0.08567`；逐层活跃码 `[256, 253, 256]`。
- 流行度加权 token 熵 `[5.1218, 4.7769, 5.3901]`；top-20% share `[0.5291, 0.6686, 0.3838]`。
- checkpoint 重载：对框架从 checkpoint 重导出的 `item_sids.json` 差异 **0/9922**；
  训练进程内导出的原表有 16 项差异，`export_manifest.json` 记录
  `original_differing_items=16`、`rewritten_from_checkpoint=true`、`same_l1=same_l3=1.0`。
- SID 质量门：collision `0.08557 < 0.40`，quant_error `0.05025`，effective rank `13.67`
  （warning：>8.0）。
- 手动分层记录：`results/stage2_RQ-VAE/TIGER_2018_pat_rq/stage2_metrics/
  b636817a5cb3…json`（L1 distinct 256，L1 hard ER 0.9832，L2 prefix 5879，
  trigrams 9073，conditional G3 5.569 bits，refinement gain 2.371 bits）。

## 2. Stage3（冻结 150 epoch）

- 入口：`stage3_start .../result/item_sids.json`；generation
  `results/stage3_T5Train/TIGER_2018_pat_rq/logs/Amazon_2018_Instruments/Dec-09-2026_12-50-44`。
- 固定协议：150 epoch、beam 20、seed 42、单卡 `world_size=1`、
  train batch 1024/进程、infer batch 512、global train batch 1024；无 early stop。
- 最终测试（`n_eval=24772`）：

| 指标 | 值 |
|---|---|
| test_R@10 | **0.0746407** |
| test_R@5 | 0.0627725 |
| test_NDCG@10 | 0.0581537 |
| test_NDCG@5 | 0.0543437 |

- `test_final.json`：SID sha256 `b636817a5cb3…`，Stage2 checkpoint sha256
  `e4b0e99288ed…`，Stage3 checkpoint sha256 `741aa4681692…`，trainer sha256
  `83618216de76…`，`stage3_completed_epochs=150`。
- 同轮 trace：`decode_trace.npz` 24,772 行 + `decode_trace_shards/rank0.npz` +
  `decode_trace_manifest.json` + `decode_trace_table.csv`。
- 判定：R@10 `0.07464 > 0.065`（§25 采纳线），低于冻结基线 `0.1036`；
  按一次运行定论，不重跑、不调参。

## 3. Stage4 与 R2

- `stage4_audit --arm TIGER_2018_pat_rq`：**PASS**，`archive_ready=true`，0 issue；
  报告 `results/research/issue960/stage4_audit.json（原始副本同时在 stage4/audits/）`。
- R2 六件套已归档到 `genrec/479/`（台账 `results/research/issue139/r2_ledger.json`）：
  - `TIGER_2018_pat_rq/`（Stage2 源码 + `stage2_source.tar.gz` sha256 `ee09f3ec8dae…`）
  - `item_sids.json` sha256 `b636817a5cb3…`
  - `rqvae_best.pth` sha256 `e4b0e99288ed…`
  - `recall.json` sha256 `9756e251d8ce…`
  - `decode_trace.npz` sha256 `9cae084af445…`
  - `decode_trace_table.csv` sha256 `59bdd8a492e1…`

## 4. 风险与口径

- λ/τ/K_c/s_l 为论文未披露项的 adaptation 假设，未调参。
- Level-1 top-20% token share 0.6686（Stage2 末端）；Stage2 首轮哨兵曾坍缩，已记录于 #959。
- Stage3 单卡 batch 1024、infer 512、global 1024；与四卡 global 4096 口径的差异如实记录。
- Stage2 训练进程内导出的原 SID 与 checkpoint 重导出有 16 项差异；框架导出闸门已按
  checkpoint 重导出（`rewritten_from_checkpoint=true`），重载差异 0/9922。
- `stage2_start` completion receipt 的 `world_size` 字段写 4，但 metrics `train_start`
  与 native log 均为 `world_size=1`、batch 4096；以 metrics/log 为准。
