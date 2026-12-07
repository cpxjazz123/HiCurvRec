# Issue #845 — ReSID GAOQ 完整 Stage2 + Stage3(单次、单种子、冻结协议)

## 执行身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq` |
| 候选提交 | `d4f26d8a138542bc52796527690cd327574ab212` |
| 配置 SHA-256 | `10a410e1de5a747c4dd77d5dd6fc8b8e262449f3a3317cdfab68e3ba744b4c2f` |
| 对齐证据 | `.../TIGER_2018_resid_rq/alignment/d4f26d8a1385__10a410e1de5a__issue842.json`(ALIGNED,9/9) |
| Stage2 run_id | `stage2_9da6884491a44f538ec2f9cec28a1276` |
| SID | `item_sids.json` sha256 `33e81daf5e7352410303fbd63c41504251f4c9ff9151517d33072766d743fa45` |
| Stage2 checkpoint | `rqvae_best.pth` sha256 `d3115aab5feeb49f6c33d587d3cf6df490b17162d05137f9b8d0a472258ef8b1` |
| Stage3 generation | `results/stage3_T5Train/TIGER_2018_resid_rq/logs/Amazon_2018_Instruments/Dec-08-2026_02-23-27` |
| Stage3 trainer SHA-256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf` |
| Stage3 checkpoint SHA-256 | `fc9b6cad44cbfa6038bdfaeb4b9a0dd3e266d8662e51fbf678d2378e51370fe4` |

## Stage2(离线 GAOQ 单次拟合 + 框架预算,总墙钟 80.3 s)

| 指标 | 值 |
|---|---|
| 真实入口 | `EPOCHS=1000`;GAOQ 拟合一次(约 59 s),epoch 循环按预算重记同一拟合状态 |
| 碰撞率 | **0.0**(9922/9922 三码唯一) |
| 逐层占用 | **32 / 64 / 5**(b1=32、g2=64、b3=5) |
| perplexity | 32.00 / 63.99 / 5.00 |
| `O_π` | 0.031250 / 0.015629 / 0.200003 |
| `K_eff` | **32.00 / 63.98 / 5.00** |
| `σ²`(逐层 Var(Z)) | 1.478e-4 / 7.431e-5 / 7.431e-5 |
| 量化畸变 | 0.057069 |
| 导出 | 框架 export_check:`differing_items=0`,`rewritten_from_checkpoint=false` |
| checkpoint 重载 | vs npy/JSON **differing_items = 0**,raw collision 0.0 = reported |
| 分层指标(§63) | L1 Hard ER **4.95900**;L1 正前缀命中率 0.15421;不同 L2 前缀 **2048**;不同三码 **9922**;L3 Collision 0.0;L3 Refinement Gain **2.28066 bit**;entropy 5.000 / 10.996 / 13.276 bit |

## Stage3(150 epoch,冻结协议,in-test trace)

实际协议:单卡 `world_size=1`、per-process `batch_size=1024`(global 1024)、`infer_size=512`、150 epochs、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False`、`torch.compile`。与 Issue 模板差异:trainer SHA `83618216…`(非 `a0780aa6…`),单卡 batch **1024**(非 4096)。

| 指标 | ReSID GAOQ(本次) |
|---|---|
| test_R@5 | **0.083239** |
| **test_R@10** | **0.097772** |
| test_NDCG@5 | 0.072542 |
| test_NDCG@10 | 0.077205 |
| n_eval | 24772 |

`test_R@10 = 0.097772`,显著高于 §25 的 0.065 门槛;也是目前十机制复现中的最高 Stage3 结果(此前 MME-SID 0.088326)。

## in-test decode trace(`RECORD_DECODE_TRACE=True`,final test 同轮)

| 项 | 值 |
|---|---|
| `decode_trace.npz` | 24772 行 |
| manifest | world_size=1、batch 1024、global 1024、epochs 150、seed 42、beam 20;rank0 shard sha256 `6f0e80d3…` |
| `decode_trace_table.csv` | 24772 行,含 checkpoint/SID SHA 列 |
| `rank_mismatches` | **0** |
| 轨迹统计 | `sid_in_final` 0.11929;summary r10 = 0.097772 |

## 基础设施修复(运行中发现,均已回归测试)

1. `k_means_constrained` 0.7.3 的 PyPI wheel 与 numpy 2.0.2 ABI 不兼容 → 用 `--no-build-isolation --no-binary :all:` 在 `genrec_env_v2` 重建(GAOQ 依赖)。
2. `stage2_start` 的单卡检查只认 `SINGLE_GPU_ENV` 字面量;离线 GAOQ 入口永不 fork torchrun,应视为单卡安全 → `_single_card_capable_text` 同时接受“launcher 无 torchrun/subprocess”的入口(start 侧与队列侧共用)。
3. 不可变 run 快照的 `execution_entry.py` 只重定向了 RESULT/LOG 等路径,未绑定 `EMBEDDING_FILE`/`REPO_ROOT`;snapshot 位于 `results/` 下且仓库存在 `results/results`,导致 `REPO_ROOT` 解析成 `results/` → 入口现在用 `launcher.embeddings_of` + 真实 `contract.resolve_root` 绑定两者。
4. `sid_quality` 原先只认 `encoder.mlp` 检查点;新增离线 GAOQ 分支(Level-1/2 中心 + maps),碰撞率仍是硬门槛;quant_error 0.211、effective rank 107.82 如实记录为 warning。
5. `export_check` 在 `get_indices(item_ids=<cuda tensor>)` 上兼容 host-index 离线表面(TypeError 时退回 CPU item_ids,不吞真实错误)。

回归测试:`tools/research/stage2/tests/test_single_card_contract.py`(3)、`test_run_workspace_embeddings.py`(2)、`test_export_check_item_ids.py`(2)、`test_sid_quality_gaoq.py`(2)全部通过。

## 归档与审计

- Stage4 audit:`results/research/stage4/audits/audit_20261207T154927Z.json` → **PASS**,`archive_ready=true`。
- R2:`r2:genrec/434/`,35 文件,六件套齐全;逐文件 SHA-256 见 `results/research/issue139/r2_ledger.json`。

## 结论

- 机制对齐(GAOQ,ALIGNED)的离线 ReSID 在冻结 Stage3 协议下取得 **test_R@10 = 0.097772**,通过 0.065 门槛并为当前最高。
- 碰撞率为 0,Level-3 有效容量受 `b3=5` 限制,但下游 Recall 未受影响。
- 按 §19g 单次运行即定论;未重跑、未调参、未换种子。
