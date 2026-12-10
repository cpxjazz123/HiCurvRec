# Issue #1024 报告:HiD-VAE 全量重跑(Stage2 + Stage3)

日期:2026-12-10。ARM `TIGER_2018_hidvae_rq`;候选提交 `93d22cdc1dbb`;该树无
`config/train_config.json`,常量固化在 `train_rqvae.py`,以候选提交 + `source_digest` 锁定
`source_digest = 83f5fe5e4be192357b03837a11f0a43f16ebd94762484c6c6980621e6eaa45d2`;未改机制代码/配置/seed;未做 Stage4、未上传 R2。

## 1. Stage2(1000 epoch)
- run_id `stage2_7c4533e4348945948933ca9c687bdcd1`;确定性门禁:passed。
- (SID 指标与导出记录待 Stage2 结束后填写。)

## 2. Stage3(150 epoch、beam 20、seed 42、单卡 batch 1024 / infer 512)
(待完成。)

## 3. 三列对照
| 来源 | test_R@10 |
|---|---|
| legacy HiD-VAE | 无(未跑正式 Stage2/Stage3) |
| 新基线 | 0.070400 |
| 本次重跑 | 待填 |
