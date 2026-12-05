# Issue #694 — QuaSID 对齐版完整 Stage2 / Stage3 实跑

固定候选：`stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq`，提交 `14b8b754df2e4a06310f34b7f3a167261367b016`，配置 SHA-256 `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`。

## Stage2

| 项 | 实际值 |
|---|---|
| Run ID | `stage2_f70ca377edd8424499b9ff5b2bfe5e57` |
| 启动/完成 | 2026-12-06 06:40 → 06:42；`train_end`，exit 0 |
| 布局 | single-gpu（可见 1 卡），train batch 4096/进程，1000 epochs，seed 42 |
| 源码 | 快照 `results/stage2_RQ-VAE/_runs/stage2_f70ca377edd8424499b9ff5b2bfe5e57/TIGER_2018_quasid2_rq/src`；运行 `source_digest` `1d4de4d017781eb7714038413c4aed1caf46d5a7be28297830ad806adb0b80f3`；审计口径（不含 tests）`a0da6d961421d10332c2e056b16265bc8e154672d439b570938db3574d641253` |
| 配置 | `config/train_config.json` SHA-256 `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| 训练输入 | `results/stage0_build_parquet_2018/train.parquet` SHA-256 `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`（131,837 行） |
| 验证输入 | `results/stage0_build_parquet_2018/valid.parquet` SHA-256 `c6d90d58435f0eac148ce88588de80557becaa8c6413859a67eed0a7c7d7180d` |
| 最终 collision | **0.0613787543**（932 raw 唯一三码 / 9,922；`raw_unique 9313`） |
| SID 行宽 | raw 3 码；最终 4 码（三语义码 + `768 +` 组内序号） |
| 最终唯一 | 9,922 / 9,922（L4 collision 0） |
| 逐层码字占用 | L1 256、L2 256、L3 256 |
| 分层 | L1 distinct 256；L2 prefix 6,207；L3 triple 9,313；L1 Hard ER 11.5193；L1 正/负前缀命中 0.06919 / 0.0060065；L3 refinement gain 0.852845 bits；conditional G3 **MISSING**（旧定义实现已删除，不填 0） |
| 产物 SHA-256 | `rqvae_best.pth` `cdd0a7036375971a25ce8d54cf385c9653ed71f6a7d49b36770623fe069d7ee0`；`item_sids.json` `b710becdd84b49430e21eb2f468ac58c13f38d58ac81f89bf0a7e9560afe2fe3`；`sids_for_hgrec.npy` `706a78142ca5b1e0dd1021f64ff41b9092e0c2e9841c5a53c0e4ca105401253f`；`export_manifest.json` `cddb3d1785e4ac3cb0ee45c9f96efcba5364d6ddbf47c94ec4ceaf28a6ab70b6`；`archive_binding.json` `033f5dcc83c3f49a7dab0965950f1884321c3ba452d3d7bce53f501dc3f8c7fb` |
| 导出校正 | export gate 从 checkpoint 重导，修正 22 个商品；原始 SID SHA `9f1d150b9bddea25bc939031da21254cbd2f3d0a80a246a893d94d33f0a8f340` → 最终 `b710becd…`；`same_l1=1.0`、`same_l3=1.0`、`tokens_match=true` |
| 分层记录 | `results/stage2_RQ-VAE/TIGER_2018_quasid2_rq/stage2_metrics/b710becdd84b49430e21eb2f468ac58c13f38d58ac81f89bf0a7e9560afe2fe3.json`，SHA-256 `b37b4d7eb667bf0a23e9f99b8f8c2ed999f45efcf83900ae40e4df79317a77af` |
| 证据 | `completion_receipt.json`、`logs/training_metrics.jsonl`、`logs/train_migrated.log`、`logs/_stage3_launcher.log`（Stage3） |

## Stage3

- 只使用上述最终 `item_sids.json`，同一 Stage2 run；没有复用旧版 SID。
- 启动：`stage3_start`，2026-12-06 06:47（本机仅 1 卡，trainer 自带 single-gpu 分支），generation `Dec-06-2026_06-49-31`；协议检查 `NUM_EPOCHS=150`、`NO_EVAL=True`、`SKIP_TEST=False`、`SEED=42`、`BEAM_SIZE=20` 全部一致。
- SID 质量：collision 0.06138 < 0.40（允许）；诊断 quant_error 0.13637、effective_rank 11.7536 告警记录；不可越闸。
- 状态：运行中（epoch 1 于 06:49 开始；129 batches/epoch）。结果与最终指标在本文件追加。

## 约束

未调参、未更换机制、未复用旧 SID；只使用上述固定提交、配置、2018 冻结划分与 Sentence-T5 输入。
