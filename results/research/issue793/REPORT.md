# Issue #793 — AdaSID 对齐版正式 Stage2 + Stage3

## 固定身份

- ARM：`stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq`
- Candidate commit（Issue 指定）：`a6a8ad7bd6c8ba8fde0ced15d6746cf67bd1747e`
- 实现提交：`57d75ad79b8817858abe7bad2ae22cb161c1f2e4`
- 配置：`config/train_config.json` SHA-256 `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- 对齐：`results/research/issue354/mechanism_evidence/TIGER_2018_adasid_rq/alignment/57d75ad79b88__00ed04f4b50e__issue790.json`（ALIGNED）

## Stage2（正式）

- Run ID：`stage2_07d47d29ef1d47b8b6db663e7783eb67`
- 结果目录：`results/stage2_RQ-VAE/_runs/stage2_07d47d29ef1d47b8b6db663e7783eb67/TIGER_2018_adasid_rq/result`
- 训练：1000 epochs，global batch 4096，seed 42，单卡 transcription（1 visible A100）
- final collision：`0.181515823422697`（8,121 / 9,922 raw unique；低于 0.4 入场线）
- checkpoint SHA-256：`f8ef8e035fd56e372b1e71c28972e33236e35ebf6190614866ad3a1c32d3e56c`
- SID npy SHA-256：`c3cbba21b5c37ce2eaca94b65c12377fce9d1263f8eab1e00424feb98f109d82`
- item_sids.json SHA-256：`9bee2c3f3eb2f4ca61b1ac1785237d0ac4a24f36d38018566b61b8b62db8b353`
- 重载一致性：`differing_items=0`（使用 trainer 的 `float32_matmul_precision=high` TF32 口径；默认 highest 口径会翻转 31 个近 tie 码，已记录为口径差异）
- 逐层占用：L1 67/256（max share 0.08637，entropy 5.3155）；L2 217/256（0.02056，7.5052）；L3 256/256（0.00655，7.9662）

机制诊断：正式训练全程 `adasid_l_col=0`，`gate_mean` 从约 0.97 到 0.945；语义门控几乎放松全部 pair，碰撞项未激活。该结果按 Issue 记录，不修改机制、不重跑。

## Stage3（冻结协议）

- 冻结 snapshot：`results/research/issue424/runs/TIGER_2018_adasid_rq`，commit `06223995cf812874905126f63330a48afaa2933d`，trainer SHA `a0780aa6...`
- SID：上述正式 Stage2 `item_sids.json`
- 协议：world_size 1、train batch 4096、infer 512、150 epochs、seed 42、beam 20
- 第一次运行：`logs/Amazon_2018_Instruments/Dec-07-2026_13-02-05`，150 epochs 训练完成，final test 阶段触发
  `ValueError: Stage2 input or Stage3 trainer provenance changed during execution`，原因是运行期间为
  issue139 归档补写了 `archive_binding.json`，Stage2 目录哈希随之变化。该次没有 `test_final.json`，
  结果作废；`STAGE3.log` 保留为失败证据。
- 正式重跑：`logs/Amazon_2018_Instruments/Dec-07-2026_13-28-25`，输入稳定后重新训练 150 epochs，final test 完成。
- 结果：`test_R@5 = 0.06705150976909414`，`test_R@10 = 0.07988858388503149`，
  `test_NDCG@5 = 0.05840278471088265`，`test_NDCG@10 = 0.06255362489777332`，`n_eval = 24772`。
- 判定：`test_R@10 = 0.07989 > 0.065`，通过 Issue 采纳线；SID 仍为
  `9bee2c3f3eb2f4ca61b1ac1785237d0ac4a24f36d38018566b61b8b62db8b353`。
- 证据：`STAGE3.json`（test/test_final/training_metrics/checkpoint SHA-256 与终端事件），
  `STAGE3_RETRY.log`（完整 stdout/stderr）。

## 归档与 Stage4

- R2 编号：`r2:genrec/412/`，key `TIGER_2018_adasid_rq/9bee2c3f3eb2@Amazon_2018_Instruments__Dec-07-2026_13-28-25`。
- 六件套：`TIGER_2018_adasid_rq/`（`stage2_source.tar.gz`＋源码）、`item_sids.json`
  `9bee2c3f…`、`rqvae_best.pth` `f8ef8e03…`、`recall.json` `f3c4c582…`、
  `decode_trace.npz` `30a312c4…`、`decode_trace_table.csv` `0df8ffd5…`；`stage2_source.tar.gz`
  `10abfb8b…`。逐文件 sha256 在 `results/research/issue139/r2_ledger.json` 的 `412` 项。
- Stage4 audit：`results/research/stage4/audits/audit_20261207T030052Z.json`，`PASS`，
  `archive_ready=true`。
- 说明：冻结 #424 trainer 早于 Stage4 的 `stage3_checkpoint_sha256` 字段与 shard writer。
  `finalize_stage3_trace.py` 只从 `decode_trace.npz`（`rank_mismatches=0`）派生
  `decode_trace_shards/rank0.npz`、`rank0.identity.json` 与 `decode_trace_manifest.json`，
  并写入由 checkpoint 直接计算的 `stage3_checkpoint_sha256`；不改变任何指标或排名。R2 已按
  更新后的 `test_final.json` 重传同一编号 `412`。
