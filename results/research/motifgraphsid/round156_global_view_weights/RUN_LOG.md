# Round 156 RUN_LOG

- Task: Round 156 adaptive fusion optimization; replace per-item attention scorers with item-shared global 3-view logits initialized uniform, projections frozen, trained with the same G7 global+normalized-local objective (`G8`).
- Added `GlobalViewFusion` and spec `G8` in `tools/stage5_runtime/target_worker.py` / `service.py`; TDD red `tdd_red.log` 3 failed; green `tdd_green.log` 19 passed; full Stage5 runtime suite 36 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G8 --name rq2_G8_global_view_attention --verify-repeat` completed RC=0; two independent processes bitwise identical.
  - target sha256 `c052168a905690d8e0b3042578e8197c75a6848fdc9c23802ec588bb4c83fa85`; content_digest `c5855e6cf62dca94fd46fa8b468c45d2d4b1cdfe827f3f6eab1b6b1486609884`.
  - uniform reference exact equal `true` (max_abs_diff 0.0), adaptive init exact equal `true` (max_abs_diff 0.0), projection weights unchanged `true`.
  - uniform replay final loss 0.5582904632; G8 initial loss 1.2461216266; final loss 1.2461166565; global logits C4 +0.004721 / K1,3 -0.003625 / P4 -0.001565; effective attention means C4 0.319069 / K1,3 0.340014 / P4 0.340917.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G8_global_view_attention_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_5dae0afb92e14ef6ab836d719cfb40f4`, 4-card 1000 epochs seed 42, SID sha256 `aa1b716a77d321c7a07674e724f69caab294337cdf18d0cfeb30bc9b52de3e03`; L1 distinct 48, L2 prefixes 3984, L3 triples 9395, L3 collision 0.053114, L1 hard ER 0.784555, conditional G3 bits 1.820786. Section-63 metrics written before Stage4 (`metrics_G8.log`).
- Stage4 T5 via MCP `stage4_start` completed: 4-card 150 epochs, count-only result, R@5 0.078112, R@10 0.096601, NDCG@5 0.064922, NDCG@10 0.070885, checkpoint sha256 `c6f2cdce4676304e8e3d06469efc37bb1b7b542dbeb2caa2703b16daf6d2731b`.
- Stage5 collect via MCP completed for G8 vs G_uniform; validation paired target top-10 delta -0.0243 pp (p=0.3915), target neighbor overlap at 10 vs baseline 0.992774; test R@10 -0.4521 pp vs uniform and -0.3552 pp vs G7.
- Decision: G8 rejected; G7 remains best adaptive variant; next G9 tests explicit KL attention regularization toward uniform on G7 objective.
