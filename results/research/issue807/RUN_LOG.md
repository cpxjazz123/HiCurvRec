# Issue #807 Run Log

- 2026-12-07: read issue #807, confirmed DRQCL tree at `8a60a46b0dfbd337ca69360e30fdbb611d32d968`, clean working tree, alignment evidence `ALIGNED` 7/7.
- 2026-12-07: current host exposes one A100-SXM4-40GB; the tree declares the `GENREC_SINGLE_GPU` contract, so Stage2 will run its single-card branch (global batch 4096) and the deviation will be recorded.
- Next: `stage2_start` on `stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq`.
- 2026-12-07 17:10: fixed-version first epoch took 282.264 s; stopped after epoch 1 to avoid a ~78 h run. Vectorized the known-positive mask (commit `ed665fdb`), verified the first-epoch loss/recon/info-NCE exactly match (`2.85658345 / 0.38810945 / 8.228247`), and regenerated `ALIGNED` evidence (`287c6927...`, audit 19/19).
- 2026-12-07 17:13: Stage2 run `stage2_56cdbbd1e2be4f96bb5baf66b662bb96` completed 1000 epochs in 144.5 s; L3 collision `0.07851239669421484`, reload `differing_items=0`.
- 2026-12-07 17:15: Stage3 started for the SID; single-card branch `train_batch=1024/process`, `infer_batch=512`, 150 epochs, beam 20.
- 2026-12-07 17:40: final test finished for generation `Dec-07-2026_17-16-44`: `test_R@5=0.05825125`, `test_R@10=0.07003875`, `test_NDCG@5=0.05000590`, `test_NDCG@10=0.05378245`; in-test `decode_trace.npz` 24,772 rows, `rank_mismatches=0`; `stage3_completed_epochs=150`.
- 2026-12-07 18:15: Stage4 audit `PASS` (archive_ready=true); R2 six-piece archive uploaded to `r2:genrec/419/`; ledger key `TIGER_2018_drqcl_rq/4490bda3f103@logs__Amazon_2018_Instruments__Dec-07-2026_17-16-44`.
