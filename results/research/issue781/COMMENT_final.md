@cpxjazz123 已完成 RQ-OPQ 固定版本的 Stage2 + Stage3 完整运行、记录与归档，按本 Issue 完成条件关闭。

- 固定身份：`stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq` @ `7a0d90897180`（授权 HEAD `a54ea48ed9`），config SHA-256 `b401e967386c…`；Stage3 trainer SHA-256 `a0780aa6892b…`，world_size=1、batch=4096、infer=512、150 epochs、seed=42、beam=20。
- Stage2：run `stage2_0d911a1988e04b3c821864cd552111bf`，4×L40S（官方 `stage2_start` + 4-rank launcher），1000 epochs，exit 0。SID SHA-256 `1af7957df896…`；checkpoint SHA-256 `7af7abb0170c…`；三码碰撞率 `0.153699`、distinct trigrams `8,397`、占用 `[97, 241, 219]`；重载 `differing_items=0`（原始差异 40）；`R` 正交误差 `3.099e-7`。
- 门禁：RQ-OPQ 的 1 个粗 RQ 码本 + 2 个 OPQ 子码本此前被 `sid_quality.py` 误判为“1 level cannot encode 3-code SID”；已加入 OPQ 重建支持（`rq.opq.R/center/codebooks`）与回归测试，实测 quant_error `0.037437`、effective rank `7.688`、no warning。候选树与 config 未改。
- Stage3：generation `Amazon_2018_Instruments/Dec-07-2026_02-02-20`，n_eval `24,772`，R@5 `0.068020`、R@10 `0.081301`、NDCG@5 `0.059762`、NDCG@10 `0.064012`。R@10 低于十机制复现门槛 `0.0845`（约 -79 hits）；按 §19g 未重训、未换 seed，如实记录。
- 归档：`r2:genrec/405/`，六件齐全（Stage2 source+`archive_binding.json`、`item_sids.json`、`rqvae_best.pth`、`recall.json`、`decode_trace.npz`、`decode_trace_table.csv`）；decode trace 重放 `rank_mismatches=0`，R@10 逐样本复现。
- 证据：`results/research/issue781/REPORT.md`、`results/research/issue354/mechanism_evidence/TIGER_2018_rqopq_rq/alignment/7a0d90897180__b401e967386c__arXiv_2509_03236.json`（20/20 ALIGNED）、`results/stage2_RQ-VAE/TIGER_2018_rqopq_rq/stage2_metrics/1af7957df896….json`。
