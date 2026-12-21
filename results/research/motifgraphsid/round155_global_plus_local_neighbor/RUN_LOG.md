# Round 155 RUN_LOG

- Task: Round 155 adaptive fusion optimization; combine G3 global full-pair JSD Pearson correlation with G6 local top-10 neighbor contrastive loss normalized by `log(N-1)` at fixed equal weight (`G7`, uniform init, frozen projections).
- Added spec `G7` and `continuous_combined_relation_loss` in `tools/stage5_runtime/target_worker.py` / `service.py`; TDD red `tdd_red.log` 3 failed; green `tdd_green.log` 17 passed; full Stage5 runtime suite 34 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G7 --name rq2_G7_global_plus_local_neighbor --verify-repeat` completed RC=0; two independent processes bitwise identical.
  - target sha256 `9982a29ce528f99f44d618b6337c949fb2b24438076d3f7a265c68347bbd748d`; content_digest `c01585637bdfacee291b979bc7b3b6e932ee93a7312053cdbd2433fecf6614ec`.
  - uniform reference exact equal `true` (max_abs_diff 0.0), adaptive init exact equal `true` (max_abs_diff 0.0), projection weights unchanged `true`.
  - uniform replay final loss 0.5582904632; G7 initial loss 1.2457881707; final loss 1.2422111401; effective attention means C4 0.327151 / K1,3 0.320884 / P4 0.351965.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G7_global_plus_local_neighbor_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).
