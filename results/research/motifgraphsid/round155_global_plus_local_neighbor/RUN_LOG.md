# Round 155 RUN_LOG

- Task: Round 155 adaptive fusion optimization; combine G3 global full-pair JSD Pearson correlation with G6 local top-10 neighbor contrastive loss normalized by `log(N-1)` at fixed equal weight (`G7`, uniform init, frozen projections).
- Added spec `G7` and `continuous_combined_relation_loss` in `tools/stage5_runtime/target_worker.py` / `service.py`; TDD red `tdd_red.log` 3 failed; green `tdd_green.log` 17 passed; full Stage5 runtime suite 34 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G7 --name rq2_G7_global_plus_local_neighbor --verify-repeat` completed RC=0; two independent processes bitwise identical.
  - target sha256 `9982a29ce528f99f44d618b6337c949fb2b24438076d3f7a265c68347bbd748d`; content_digest `c01585637bdfacee291b979bc7b3b6e932ee93a7312053cdbd2433fecf6614ec`.
  - uniform reference exact equal `true` (max_abs_diff 0.0), adaptive init exact equal `true` (max_abs_diff 0.0), projection weights unchanged `true`.
  - uniform replay final loss 0.5582904632; G7 initial loss 1.2457881707; final loss 1.2422111401; effective attention means C4 0.327151 / K1,3 0.320884 / P4 0.351965.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G7_global_plus_local_neighbor_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_33d42d010dbc4e71b2c2b05be3775008`, 4-card 1000 epochs seed 42, SID sha256 `4b9b07c4d111c037099ffe6b4a89bef51d65463b3239f3b3e318796c1812c918`; L1 distinct 59, L2 prefixes 4290, L3 triples 9414, L3 collision 0.051199, L1 hard ER 0.784071, conditional G3 bits 1.697174. Section-63 metrics written before Stage4 (`metrics_G7.log`).
- Stage4 T5 via MCP `stage4_start` completed: 4-card 150 epochs, count-only result, R@5 0.079889, R@10 0.100153, NDCG@5 0.066840, NDCG@10 0.073358, checkpoint sha256 `4aecea6c8951d46e35a10b2ec8d9297cdf5bfc0b1db05120121bc6f303901b27`.
- Stage5 collect via MCP completed for G7 vs G_uniform; validation paired target top-10 delta +0.2022 pp (p=9.50e-5), target neighbor overlap at 10 vs baseline 0.809706; test R@10 -0.0969 pp vs uniform and +0.2180 pp vs G3.
- Decision: G7 retained as best adaptive variant; next G8 tests item-shared global view weights to remove per-item coarse SID fragmentation.
