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
| 最终 collision | **0.0613787543**（9,313 raw 唯一三码 / 9,922；`raw_unique 9313`） |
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
- **首次 `stage3_start` 尝试作废**：2026-12-06 06:47 启动的 generation `Dec-06-2026_06-49-31` 使用当前工作树 trainer（SHA `83618216…`，batch 1024），与 Issue 固定的 trainer `a0780aa6…`、train batch 4096 不符；在 epoch 21 前停止，该 generation 不作为本次结果。
- **正式冻结运行**：`tools/stage3/frozen_run.py`（该 arm 的冻结执行入口）使用快照 `results/research/issue424/runs/TIGER_2018_quasid2_rq/stage3_T5Train`；frozen commit `06223995cf812874905126f63330a48afaa2933d`，trainer SHA-256 `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`（与 Issue 所述 `9956a50d` 快照的该文件同哈希）。manifest 已绑定本次 Stage2 SID/checkpoint。
- Generation：`Dec-06-2026_06-58-13`；2026-12-06 06:58 → 07:16（1071 s）。
- 实际协议：single-gpu，world_size=1，train batch 4096/进程（global 4096），infer 512，150 epochs，seed 42，beam 20；`test_final.json` 的 `stage3_input_config` 与 manifest 逐项一致。
- SID：SHA-256 `b710becdd84b49430e21eb2f468ac58c13f38d58ac81f89bf0a7e9560afe2fe3`；Stage2 checkpoint `cdd0a7036375971a25ce8d54cf385c9653ed71f6a7d49b36770623fe069d7ee0`。
- **test（n_eval 24,772）**：Recall@10 **0.0961973**，Recall@5 0.0789197，NDCG@10 0.0735108，NDCG@5 0.0679437。
- Stage3 checkpoint `results/stage3_T5Train/TIGER_2018_quasid2_rq/ckpt/Amazon_2018_Instruments/Dec-06-2026_06-58-13/HG_Rec_best.pth`，SHA-256 `9b2efcbd8236ea09aa8b82d99ff38e9a68a46c396b0762a705943083f9dc73a2`。
- 证据 SHA-256：`test_final.json` `f245e6310d54a4681ac1227db1c76771bcd2a04ff7920a9ef1eef50c79c637f4`；`training_metrics.jsonl` `a7fef46d6f8b5bcc12d3a18ca9315de5abcc102b372e11ca733b402827e82a9d`；`HG_Rec.log` `2fe8c1e83cadfb0dc76b5f21409f1faf21a4a6189baf05810fde1a49e1cd6588`。
- 结果高于本实验采纳线 0.065，低于冻结基线 0.1036；按十机制口径只作实验记录，不改变 ALIGNED 判定。

### 2026-12-06 #694：QuaSID 对齐版完整 Stage2/Stage3

- Stage2：`stage2_f70ca377edd8424499b9ff5b2bfe5e57`，固定提交 `14b8b754`、配置 `00ed04f4…`，single-gpu 1000 epochs、batch 4096；最终 SID SHA `b710becd…`，raw 3 码 / final 4 码，9,922/9,922 唯一，L3 collision 0.06138，逐层占用 256/256/256；export gate 从 checkpoint 修正 22 个商品。
- Stage3：首次 `stage3_start` 的当前 trainer（batch 1024）与 Issue 固定 snapshot 不符，已停止且不作结果；改用 `tools/stage3/frozen_run.py` 的冻结 trainer `a0780aa6…`，generation `Dec-06-2026_06-58-13`，world 1、batch 4096、infer 512、150 epochs、seed 42、beam 20。
- Test（n=24,772）：R@10 **0.0961973**、R@5 0.0789197、NDCG@10 0.0735108、NDCG@5 0.0679437；高于 0.065 采纳线，低于基线 0.1036。记录 `results/research/issue694/REPORT.md`。

## 约束

未调参、未更换机制、未复用旧 SID；只使用上述固定提交、配置、2018 冻结划分与 Sentence-T5 输入。
