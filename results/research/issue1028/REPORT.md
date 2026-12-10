# Issue #1028 报告:ReSID 离线 tokenizer 入口补齐与全量重跑

日期:2026-12-10。ARM `TIGER_2018_resid_rq`;机制数学/`config/train_config.json`/seed 未改
(配置 SHA-256 `10a410e1de5a747c4dd77d5dd6fc8b8e262449f3a3317cdfab68e3ba744b4c2f`);未做 Stage4、未上传 R2。

## 1. 框架入口补齐(仅入口与声明)
- 新入口 `stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq/scripts/run_stage2_fit.py`:
  `SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"`、`POST_HOC_ENTRYPOINT = True`、
  `DETERMINISM_NO_BATCH_CAPTURE = True`;只 `import train_rqvae` 并调用 `main()`,不 fork torchrun/DDP。
- `tools/genrec-mcp/server.py::tree_entrypoint`:被接受且显式声明的 `scripts/run_stage2*.py` 优先于
  通用 trainer;未声明的树行为不变(仍 fail-closed)。
- 回归:`tools/genrec-mcp/tests/test_determinism_gate.py` **19 passed**(含“声明脚本优先”与“未声明脚本不改变入口”两条新用例)。
- 提交 `a60b62bbf` 已推送。

## 2. 确定性门禁(接受证据)
run_id `stage2_8b054ba1536f43ffaf13b8738b768179`;两次探针均 `exit_code=0`,比较:

```json
{"first_batch_sha": null, "init_sha": null, "epoch_loss_sha": true, "sid_sha": true}
```

`post_hoc=true`、`no_batch_capture=true`;`epoch_loss_sha` 与 `sid_sha` 两次一致 → 门禁 passed。
未声明 N/A 的其他树仍按 `False` 处理(fail-closed)。

## 3. Stage2(离线 GAOQ 全量拟合 + 1000 epoch 等价记录)
- status `completed`,epoch 1000,wall 81.55 s。
- SID `item_sids.json` SHA-256 `33e81daf5e7352410303fbd63c41504251f4c9ff9151517d33072766d743fa45`。
- 层占用:**L1 32 / L2 2,048 / L3 9,922**;L3 collision `0.0`(每商品唯一三码)。
- 导出:`export_manifest.json` `differing_items=0`、`original_differing_items=0`、`same_l1=same_l3=1.0`、
  `tokens_match=true`;`item_sids.json` 与 `sids_for_hgrec.npy` 同序逐行一致(9,922/9,922)。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq/stage2_metrics/<sid_sha>.json`。

## 4. Stage3(150 epoch、beam 20、seed 42、单卡 batch 1024 / infer 512)
生成目录 `results/stage3_T5Train/TIGER_2018_resid_rq/logs/Amazon_2018_Instruments/Dec-10-2026_22-38-06/`;
trainer SHA 全程 `c7b4e0d3cb17…`,provenance 通过。

| 指标 | 值 |
|---|---|
| n_eval | 24,772 |
| test_recall@5 | 0.082593 |
| **test_recall@10** | **0.099144** |
| test_ndcg@5 | 0.071997 |
| test_ndcg@10 | 0.077295 |
| stage3_world_size / completed_epochs | 1 / 150 |
| stage3_checkpoint_sha256 | `affee7f39a4bd89815162b872552efd735b6aa7b7694c361b7b70901dde004af` |
| SID SHA-256 | `33e81daf5e7352410303fbd63c41504251f4c9ff9151517d33072766d743fa45` |

同轮 in-test trace:24,772 行,`hit` 求和 2,456(= 0.099144),`rank_mismatches=0`。

## 5. 三列对照
| 来源 | test_R@10 | 差值 |
|---|---|---|
| legacy ReSID | 无(#842 未产正式全链结果) | 不可计算 |
| 新基线 | 0.070400 | 本次 **+0.028744** |
| 本次重跑 | **0.099144** | — |

高于新基线 0.028744;单次运行、无调参、无多种子。
