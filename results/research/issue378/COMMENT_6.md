## Formal four-card Stage3 result — R@10 0.09426, archived as R2 162

- Generation `results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-26-19`, `stage3_world_size=4`, 150 epochs, seed 42, beam 20.
- `test_R@10 = 0.09425964798966575`, `test_R@5 = 0.07556919102212176`, `test_ndcg@10 = 0.06974600066251266`, n=24,772.
- References: base 0.084491, beh 0.103585, hop2diff 0.079525. The candidate is above the frozen floor (>0.065), base and hop2diff; below beh.
- Stage2 SID `a391f88c…`: collision 0.073272, occupancy L1/L2/L3 110/253/256, max bucket 491/127/65; coverage 0.999093.
- The actual test-beam trace was produced by the run itself: `decode_trace.npz`, `rank_mismatches=0`, `r10=0.09425964798966575`.
- R2 archive **162** contains the five required pieces: Stage2 source, `item_sids.json`, `rqvae_best.pth`, `recall.json`, `decode_trace.npz`; ledger `results/research/issue139/r2_ledger.json`.
- Structure: L1 first dropout 15,895 (64.2%), L2 5,393, L3 1,079, full 70; L2 given L1 0.3925, L3 given L2 0.6903. Fine retention improved over R2 159 (0.439), but 110 coarse codes leave L1 as the dominant first-loss layer.

Evidence: `results/research/issue378/ANALYSIS_378.json`, `VERDICT.md`, `INFRA_FINAL.json`. The single-card diagnostic remains explicitly non-formal in `RUN_LOG.md`.
