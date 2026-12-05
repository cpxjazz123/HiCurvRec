# Issue #680 — LETTER 复用 #679 Stage2,按冻结快照补跑 Stage3

## 身份核对

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq/` |
| 候选源码 | `0f15a6b132d890ce6c62005133274e704be55b4a` |
| 配置 SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| Stage2 run | `stage2_7aec1b0671b94031ae361625af25422d`(未重跑) |
| SID SHA-256 | `001f90a96ab651b9fb04d02d2a2da249c6172025f6fb7119be5d9513ac935a22` |
| 冻结 trainer | 快照 `9956a50d6d8dc8f9af4ec979250c6e892f02f33e` / `stage3_T5Train/train_HG-Rec.py` |
| trainer SHA-256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`(实测一致) |

数据冻结为 Amazon-2018 Instruments;`train/valid/test` 由 trainer 内置路径读取,未改划分。

## Stage3 实跑

- 运行方式:从 git 快照 `9956a50d` 提取完整 `stage3_T5Train/` 到仓库内单层临时目录(使 trainer 的 `SCRIPT_DIR.parent` 正确解析 Stage2 相对路径),wrapper 仅设置 `CODE_PATH`/`RQVAE_VARIANT`/`LOG_PATH`/`SAVE_PATH`,调用冻结 `main()`;未修改快照源码。
- 协议:`world_size=1`、`train batch=4096`、`infer=512`、`150 epochs`、`seed 42`、`beam 20`、`NO_EVAL=True`、`SKIP_TEST=False`;`train_start` 记录 `batch_size=4096`、`infer_size=512`、`global_train_batch=4096`。
- generation:`Dec-06-2026_02-06-01`;150/150 epochs,总墙钟 1190.94 s。

| 指标 | 值 |
|---|---|
| n_eval | 24772 |
| test_R@5 | 0.06580009688357823 |
| **test_R@10** | **0.0782334894235427** |
| test_NDCG@5 | 0.057257527534451166 |
| test_NDCG@10 | 0.061240480368959294 |

R@10 `0.078233 > 0.065` 采纳线,低于冻结基线 `0.1036`。#679 的 `Dec-06-2026_01-15-27`(batch 1024)保留为协议漂移记录,不替代本次。

## 证据

- `test_final.json`、`training_metrics.jsonl`、`HG_Rec.log`、checkpoint 在 `results/stage3_T5Train/TIGER_2018_letter5_rq/{logs,ckpt}/Amazon_2018_Instruments/Dec-06-2026_02-06-01/`。
- decode trace 由 `results/research/issue139/decode_trace.py` 对该 generation 只读重放生成:rank mismatches 0,r10 复现 `0.0782334894235427`;随后按 §6b 六件套归档 **r2:genrec/362/**。
- 同一 SID 的 #679 generation 归档在 **r2:genrec/364/**(R@10 0.069756),两代际保留在各自编号;`upload_stage3.py` 现按 generation 区分 ledger key,并在上传前持锁预留编号,避免并发上传覆盖/编号冲突。
- 未调参、未换机制、未按指标重跑,未重跑 Stage2。
