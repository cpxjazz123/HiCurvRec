# Round 156 RUN_LOG

- Task: Round 156 adaptive fusion optimization; replace per-item attention scorers with item-shared global 3-view logits initialized uniform, projections frozen, trained with the same G7 global+normalized-local objective (`G8`).
- Added `GlobalViewFusion` and spec `G8` in `tools/stage5_runtime/target_worker.py` / `service.py`; TDD red `tdd_red.log` 3 failed; green `tdd_green.log` 19 passed; full Stage5 runtime suite 36 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G8 --name rq2_G8_global_view_attention --verify-repeat` completed RC=0; two independent processes bitwise identical.
  - target sha256 `c052168a905690d8e0b3042578e8197c75a6848fdc9c23802ec588bb4c83fa85`; content_digest `c5855e6cf62dca94fd46fa8b468c45d2d4b1cdfe827f3f6eab1b6b1486609884`.
  - uniform reference exact equal `true` (max_abs_diff 0.0), adaptive init exact equal `true` (max_abs_diff 0.0), projection weights unchanged `true`.
  - uniform replay final loss 0.5582904632; G8 initial loss 1.2461216266; final loss 1.2461166565; global logits C4 +0.004721 / K1,3 -0.003625 / P4 -0.001565; effective attention means C4 0.319069 / K1,3 0.340014 / P4 0.340917.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G8_global_view_attention_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).
