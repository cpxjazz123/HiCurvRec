# Issue #1024 报告:HiD-VAE 全量重跑(Stage2 + Stage3)

日期:2026-12-10。ARM `TIGER_2018_hidvae_rq`;候选提交 `93d22cdc1dbb`;该树无
`config/train_config.json`,常量固化在 `train_rqvae.py`,以候选提交 + `source_digest` 锁定
`source_digest = 83f5fe5e4be192357b03837a11f0a43f16ebd94762484c6c6980621e6eaa45d2`;未改机制代码/配置/seed;未做 Stage4、未上传 R2。

## 1. Stage2(1000 epoch,单卡)
- run_id `stage2_7c4533e4348945948933ca9c687bdcd1`;status `completed`,epoch 1000,wall 1897.1 s。
- 确定性门禁:passed(2×10 epoch probe)。
- `source_digest = 83f5fe5e4be192357b03837a11f0a43f16ebd94762484c6c6980621e6eaa45d2`。
- SID `item_sids.json` SHA-256 `cbe4b6076826c7c21b44a6f5b368bff00d3378eb93880b53f87919e33104a777`。
- 层占用:L1 24 / L2 389 / L3 4,698;L3 collision `1 - 4698/9922 = 0.526507`。
- 重载:该树不写 `export_manifest.json`;`item_sids.json` 与 `sids_for_hgrec.npy` 同序逐行一致
  (9,922/9,922),无重写差异。
- 指标记录:`results/stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq/stage2_metrics/<sid_sha>.json`。

## 2. Stage3:被 MCP export gate 拒绝(未启动)
`stage3_start` 返回 `started:false`:

```
export gate: the export check wrote no manifest: checkpoint does not fit this tree's model:
missing=['encoder.mlp.1.weight', 'encoder.mlp.1.bias', 'encoder.mlp.4.weight', 'encoder.mlp.4.bias', 'encoder.mlp.7.weight']
unexpected=['tokenizer.encoder.mlp.1.weight', 'tokenizer.encoder.mlp.1.bias', 'tokenizer.encoder.mlp.4.weight', 'tokenizer.encoder.mlp.4.bias', 'tokenizer.encoder.mlp.7.weight']
```

`export_gate`: `allow=false`、`state=REFUSED`、`ran_check=true`、manifest 未生成。
即 checkpoint 的 state_dict 以 `tokenizer.` 前缀保存,而 export check 使用的模型没有该前缀,无法重载核对。

此外,SID 的 L3 collision `0.526507` 也已高于 Stage3 的硬门槛 `0.40`;即使 export gate 通过,SID gate 仍会拒绝。
按 Issue 规则未绕过、未启动 150 epoch,因此没有新的 `test_R@10`/`R@5`/NDCG。

## 3. 三列对照
| 来源 | test_R@10 | Δ vs 新基线 0.070400 |
|---|---|---|
| legacy HiD-VAE | 无(未跑正式 Stage2/Stage3) | 不可计算 |
| 新基线 | 0.070400 | 0 |
| 本次重跑 | **无(export gate + collision 双重拒绝)** | 不可计算 |
