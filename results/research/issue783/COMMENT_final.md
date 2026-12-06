@cpxjazz123 已完成 HyperVQ 固定版本的完整 Stage2 + Stage3 运行、记录与归档；按本 Issue 完成条件关闭。

- 固定身份：`stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq` @ `e4ca3ed8707f`（授权 HEAD `feaed30098f5`），config SHA-256 `49ada7707108…`；Stage3 trainer `a0780aa6892b…`，world_size=1、batch=4096、infer=512、150 epochs、seed=42、beam=20。
- Stage2：run `stage2_85db9927761946b7a8a624e07db0cd6e`，4 ranks，1000 epochs，exit 0。SID SHA-256 `a19be80fa599…`；checkpoint SHA-256 `2578e47b46f8…`；官方 checkpoint 重导出 `differing_items=0`（原始差异 614）。
- **坍缩结果**：三码碰撞率 `0.542935`；占用 `[1, 253, 253]`；L1 前缀熵 `0`；distinct trigrams `4,535`；L2/L3 的 `r_k` 收缩到约 `±1.5e-4`，代表点范数约 `1.6e-5/2.0e-5`；quant_error `0.001522`、effective rank `13.943`。按 Issue 要求保留退化指标，未改机制、未调参、未重跑 Stage2。
- Stage3：由于碰撞率超过既有 `0.40` 线，按 Issue 的越闸流程带 `collision_gate_waived=true` 执行一次，generation `Amazon_2018_Instruments/Dec-07-2026_03-22-52`；n_eval `24,772`，R@5 `0.065558`、R@10 **`0.074641`**、NDCG@5 `0.059355`、NDCG@10 `0.062272`。R@10 低于 `0.0845`；该成绩属于坍缩 SID 的越闸诊断，不是健康机制分数。
- 归档：`r2:genrec/406/`，六件齐全（Stage2 source+`archive_binding.json`、`item_sids.json`、`rqvae_best.pth`、`recall.json`、`decode_trace.npz`、`decode_trace_table.csv`）；decode trace 重放 `rank_mismatches=0`。
- 证据：`results/research/issue783/REPORT.md`、`results/research/issue783/STAGE2.json`、`results/research/issue783/STAGE3.json`、`results/stage2_RQ-VAE/TIGER_2018_hypervq_rq/stage2_metrics/a19be80fa599….json`。机制对齐仍为 ALIGNED（12/12 行为），本次坍缩是固定实现的实验结果。
