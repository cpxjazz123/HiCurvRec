# Round 154 RUN_LOG

- Task: Round 154 adaptive fusion optimization; one-variable extension of G3: replace global full-pair JSD correlation with train-only local top-10 JSD neighbor listwise contrastive supervision (`G6`, frozen uniform projections, uniform init).
- Added spec `G6` and local neighbor helpers in `tools/stage5_runtime/target_worker.py` / `service.py`; TDD red `tdd_red.log` 3 failed; green `tdd_green.log` 15 passed; full Stage5 runtime suite 32 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G6 --name rq2_G6_local_top10_neighbor_contrastive --verify-repeat` completed RC=0; two independent processes bitwise identical.
  - target sha256 `ea34186ccaaa379911c54ebae8687271595eab7b2e66e27e7ec60c9c730f535b`; content_digest `6759d0bd961d9b66d2e566451d489fe816f026adfd1f9f94df3ea0c538609f99`.
  - uniform reference exact equal `true` (max_abs_diff 0.0), adaptive init exact equal `true` (max_abs_diff 0.0), projection weights unchanged `true`.
  - uniform replay final loss 0.5582904632; G6 local initial loss 5.5234950873; final loss 5.4123148918; effective attention means C4 0.745692 / K1,3 0.053938 / P4 0.200370.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G6_local_top10_neighbor_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_cbc5dbd0f73142e1a2fd659cce02aa13`, 4-card 1000 epochs seed 42, SID sha256 `548fd384121be0d8a93117d4b995b5cd6deec9404964b5ffaf9671eaf7c1a26c`; L1 distinct 109, L2 prefixes 6005, L3 triples 9603, L3 collision 0.032151, L1 hard ER 0.875464, conditional G3 bits 1.045084. Section-63 metrics written before Stage4 (`metrics_G6.log`).
- Stage4 T5 via MCP `stage4_start` completed: 4-card 150 epochs, count-only result, R@5 0.078920, R@10 0.096964, NDCG@5 0.066808, NDCG@10 0.072604, checkpoint sha256 `c6c455d2455e8f2442b0864f4316bbbc929f60d35224cf03bffb765ae923ed14`.
- Stage5 collect via MCP completed for G6 vs G_uniform; validation paired target top-10 delta +1.8840 pp (p=4.69e-38), target neighbor overlap at 10 vs baseline 0.137311; test R@10 -0.4158 pp vs uniform and -0.1009 pp vs G3.
- Decision: G6 rejected; pure local contrastive collapsed target geometry (effrank 8.53) despite positive validation target hits; next G7 should combine normalized global and local objectives.
