# Issue #1014 报告:DIGER 全量重跑(修复 warm-fork CUDA 冲突后)

日期:2026-12-10。ARM `TIGER_2018_diger_rq`;本次未改机制代码、配置、seed;未做 Stage4、未做 R2。

## 1. 根因
- `GENREC_DETERMINISTIC=1` 下,`tools/research/determinism/sitecustomize.py` 在子进程 import torch 时调用
  `torch.cuda.is_available()` / `manual_seed_all()`。Stage2/Stage3 的常驻 warm daemon 在父进程 import torch,
  于是父进程先持有 CUDA 上下文;daemon `fork()` 出的训练子进程首次 `torch.cuda.set_device(0)` /
  `torch.cuda.is_bf16_supported()` 命中 PyTorch 的 forked-subprocess 防护:
  `RuntimeError: Cannot re-initialize CUDA in forked subprocess`。
- 重启 daemon 100% 复现(Stage2 DIGER 两次:`stage2_75b8eae5fbdd...`、`stage2_ef42f8236175...`;
  Stage3 两次)。这是框架缺陷,不是 DIGER 机制问题。

## 2. 修复(不改任何机制树)
- `sitecustomize.py`:`GENREC_WARM_DAEMON=1` 时跳过 CUDA 探测与 `manual_seed_all`,保留 CPU/Torch 严格确定性
  (strict algorithms、cudnn/TF32、KMeans、DataLoader generator);CUDA 播种由训练入口在 fork 后自行完成。
- Stage2:`launcher.warm_daemon_env()` 给常驻 daemon 加 `GENREC_WARM_DAEMON=1`。
- Stage3:生成的 harness 用 `_stage3_daemon_env(mode)` 启动常驻 daemon,同样加该标记。
- 语义保持 fail-closed:确定性门禁、Phase A、MCP 拒绝路径均未改变。

## 3. 回归证据
| 检查 | 结果 |
|---|---|
| 新测试 `tools/research/stage2/tests/test_warm_daemon_cuda_bootstrap.py` | 3 passed |
| `tools/research/stage2/tests/test_warm_daemon.py` + `tools/genrec-mcp/tests/test_deterministic_mcp.py` | 8 passed |
| `tools/genrec-mcp/tests/test_determinism_gate.py` | 17 passed |
| 同一 daemon 连续 warm fork:base_rq + DIGER x4 各 1 epoch | 5/5 PASS(collision 0.036585 / 0.040415) |
| Stage3 2x2-epoch 确定性门禁 | passed(epoch_loss_sha 与 checkpoint_sha 两次一致) |

提交:`12eda4f26`(Stage2 + bootstrap)、`81dfe9e41`(Stage3 harness)。

## 4. DIGER Stage2(1000 epoch,单卡,global batch 4096)
- run_id `stage2_e123574b2c2e4c77bbdac62de64ca811`;status `completed`,epoch 1000。
- SID `item_sids.json` SHA-256 `bcc77243657b37dd76d4c1222941d2f008749ff6e99056a1ff5dd5d93e53f2f4`。
- 层占用:L1 180 / L2 3,106 / L3 8,211;L3 collision `1 - 8211/9922 = 0.172445`(< 0.4 闸门)。
- 导出:训练期 `raw_unique=8059`(collision 0.187765),最终按 checkpoint 重写 2,496 项;
  `export_manifest.json` 记录 `differing_items=0`、`same_l1=1.0`、`same_l3=1.0`、`tokens_match=true`;
  `sids_for_hgrec.npy` 对应重写前的 `item_sids.trainer.json`,差异即上述重写,不是重载错误。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq/stage2_metrics/<sid_sha>.json`。

## 5. DIGER Stage3(150 epoch、beam 20、seed 42、单卡、per-rank 1024 / infer 512)
生成目录 `results/stage3_T5Train/TIGER_2018_diger_rq/logs/Amazon_2018_Instruments/Dec-10-2026_12-34-03/`。

| 指标 | 值 |
|---|---|
| n_eval | 24,772 |
| test_recall@5 | 0.064912 |
| **test_recall@10** | **0.075650** |
| test_ndcg@5 | 0.058110 |
| test_ndcg@10 | 0.061557 |
| stage3_world_size / completed_epochs | 1 / 150 |
| stage3_checkpoint_sha256 | `64d2b7658d39f3cf321a11f70209a40d203c9817c74bb443289b460a20279a42` |
| SID SHA-256 | `bcc77243657b37dd76d4c1222941d2f008749ff6e99056a1ff5dd5d93e53f2f4` |

同轮 in-test trace:`decode_trace.npz` 24,772 行,`hit` 求和 1,874(= 0.075650),`rank_mismatches=0`;
`decode_trace_table.csv` 与 manifest 同源生成。未做 Stage4、未上传 R2(按本 Issue 边界)。

## 6. 三列对照
| 来源 | test_R@10 |
|---|---|
| legacy DIGER(旧 SID) | 0.078839 |
| 新基线 | 0.070400 |
| 本次重跑(新 SID) | **0.075650** |

本次重跑高于新基线 0.00525,低于 legacy 0.00319;SID 与 legacy 不同,属新 Stage2 产物的独立结果。
