# Round 159 RUN_LOG

- Task: Round 159 adaptive fusion optimization; G11 = G9 KL anchor + adaptive attention gated to relation-support rows, uniform available-view weights for non-support rows.
- Code: `Stage5ViewFusion(support_rows=...)` in `tools/stage5_runtime/target_worker.py`; spec `G11` added to target worker and Stage2 MCP service. TDD: red 3 failed (`tdd_red.log`), green focused 25 passed (`tdd_green.log`), full Stage5 suite 42 passed (`stage5_suite.log`).
- Implementation commit `d499694b76`; Stage2 MCP server reloaded.
- Target MCP `mcp__stage2_generate_target --spec G11 --name rq2_G11_support_gated_attention --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `dfdfcbbfd233b1df91b80464a4320047814d5241a893a94813dfb770f78d143f`; content_digest `2dc44f7244a48a4a391c5f68a57713841be67b5b5947bbb192ca0e700f513e4c`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`; support_gated_attention `true`, attention_kl_weight `1.0`, KL initial `0.0`, final `0.0005353010358073964`.
  - initial loss `1.2458017330903273`, final `1.2429612966684194`; valid attention means C4 `0.319656`, K1,3 `0.340398`, P4 `0.339946`; support means C4 `0.340179`, K1,3 `0.330959`, P4 `0.328862`; support std C4 `0.016149`, K1,3 `0.023946`, P4 `0.014410`; scorer norms C4 `2.092760`, K1,3 `7.583672`, P4 `1.236744`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G11_support_gated_attention_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_fa1107f3e1a04f9f91ec1db6d07a739e`, SID sha256 `33d2557b711b65dd6cbe4ebfc0ec427b5aad501d52e9cdd535f0011e5340bc77`; L1 distinct 53, L2 prefixes 4147, L3 triples 9404, L3 collision 0.052207, L1 hard ER 0.806233, conditional G3 bits 1.740522. Section-63 metrics recorded before Stage4 (`metrics_G11.log`).
- Stage4 T5 via MCP `stage4_start` completed: R@5 0.079041, R@10 0.098014, NDCG@5 0.066348, NDCG@10 0.072467, checkpoint sha256 `a1fab1419f15a7266a4ca9c07ab0c5ea3fc0ed951a6877947fe7c5da3b50fe9f`.
- Stage5 collect via MCP completed for G11 vs G_uniform; validation top-1 +0.1132 pp (p=4.06e-05), top-5 +0.3396 pp (p=1.25e-14), top-10 +0.1455 pp (p=2.02e-03), target overlap@10 0.928522; test R@10 -0.3108 pp vs uniform and -0.2301 pp vs G9.
- Decision: G11 rejected; H159-1 refuted, H159-2 supported. G9 remains best adaptive; next G12 normalizes KL anchor over relation-support rows only.
