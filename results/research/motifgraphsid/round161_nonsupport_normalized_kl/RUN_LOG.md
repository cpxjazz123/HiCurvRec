# Round 161 RUN_LOG

- Task: Round 161 adaptive fusion optimization; G13 = G9 per-item adaptive attention + unit KL anchor mean over relation non-support valid rows only.
- Code: `kl_anchor_non_support_only` in `tools/stage5_runtime/target_worker.py` using existing `row_mask=~support_rows`; spec `G13` added to target worker and Stage2 MCP service. TDD: red 2 failed (`tdd_red.log`), green focused 28 passed (`tdd_green.log`), full Stage5 suite 45 passed (`stage5_suite.log`).
- Implementation commit `c39ac02072`; Stage2 MCP server reloaded.
- Target MCP `mcp__stage2_generate_target --spec G13 --name rq2_G13_nonsupport_normalized_kl --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `f117b12d9897fb86e51d0296c37fff9c24ecce8c1aebeb31590a0baa9d7ea9c4`; content_digest `d3fa32bc22cbc4bc4d84f9a47dbbbf46e66f772ad148c64ab2b11ae4d83863da`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`; kl_anchor_non_support_only `true`, kl_anchor_support_only `false`, attention_kl_weight `1.0`, KL initial `0.0`, final `0.0007485373420282626`.
  - initial loss `1.2458234933706431`, final `1.2441454759010901`; valid attention means C4 `0.319816`, K1,3 `0.337345`, P4 `0.342839`; support means C4 `0.335562`, K1,3 `0.336156`, P4 `0.328283`; support std C4 `0.008388`, K1,3 `0.013812`, P4 `0.008798`; non-support std C4 `0.085653`, K1,3 `0.043909`, P4 `0.046719`; scorer norms C4 `1.095402`, K1,3 `6.328710`, P4 `0.689343`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G13_nonsupport_normalized_kl_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_35e1be78901d4ec79c42d14d80d75083`, SID sha256 `2610c343b98235df6b951ecf9b5aa9bb1a4b2f2e75eac7ce93ffabcac96d733d`; L1 distinct 49, L2 prefixes 3971, L3 triples 9370, L3 collision 0.055634, L1 hard ER 0.789399, conditional G3 bits 1.801228. Section-63 metrics recorded before Stage4 (`metrics_G13.log`).
- Stage4 T5 via MCP `stage4_start` completed: R@5 0.077507, R@10 0.096762, NDCG@5 0.064972, NDCG@10 0.071129, checkpoint sha256 `3bba2215c0fd06f31fdb6911cb667d0af75b0567916c8f385bb8a4c2d6941435`.
- Stage5 collect via MCP completed for G13 vs G_uniform; validation top-1 +0.0243 pp (p=0.4966), top-5 +0.2062 pp (p=8.63e-09), top-10 -0.0081 pp (p=0.9036), target overlap@10 0.915168; test R@10 -0.4360 pp vs uniform and -0.3552 pp vs G9.
- Decision: G13 rejected; H161-1 refuted, H161-2 supported. G9 remains best adaptive at 0.100315; four consecutive post-G9 variants failed; loop paused with bottleneck report.
