# Round 160 RUN_LOG

- Task: Round 160 adaptive fusion optimization; G12 = G9 per-item adaptive attention + unit KL anchor mean over relation-support valid rows only.
- Code: `attention_uniform_kl_penalty(row_mask=...)` and `kl_anchor_support_only` in `tools/stage5_runtime/target_worker.py`; spec `G12` added. TDD: red 3 failed (`tdd_red.log`); bug found where support mask accidentally gated non-support rows, regression test confirmed red (`tdd_regression_red.log`), fixed in commit `b016749db8`, green focused 27 passed (`tdd_green.log`), full Stage5 suite 44 passed (`stage5_suite.log`).
- Implementation commits `299e47ef5a` + fix `b016749db8`; Stage2 MCP server reloaded after fix. Erroneous pre-fix target `rq2_G12_support_normalized_kl` deleted; corrected target `rq2_G12_support_normalized_kl_v2` generated.
- Target MCP `mcp__stage2_generate_target --spec G12 --name rq2_G12_support_normalized_kl_v2 --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `1b9e9b4a81bb8697b33594438f96c6d8363d9f1597512295e4266ce557cddc19`; content_digest `a47cd5c85a800d623f10aa62eaa4705f1db2d964250366b11c5bc6289990b051`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`; kl_anchor_support_only `true`, support_gated_attention `false`, attention_kl_weight `1.0`, KL initial `0.0`, final `0.0007173219659867195`.
  - initial loss `1.2458268770804772`, final `1.2436998807466948`; valid attention means C4 `0.320486`, K1,3 `0.331552`, P4 `0.347963`; support means C4 `0.336790`, K1,3 `0.332670`, P4 `0.330540`; non-support std C4 `0.086125`, K1,3 `0.044082`, P4 `0.048697`; scorer norms C4 `1.223990`, K1,3 `7.526283`, P4 `0.904734`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G12_support_normalized_kl_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_b3020ac622af46089ca5adc7367c7f9c`, SID sha256 `066b3210e3cffa14097de97dbdcfaef3fc02315465dfb33bfa9cbe3e98d6f5ed`; L1 distinct 56, L2 prefixes 4353, L3 triples 9444, L3 collision 0.04817577, L1 hard ER 0.809664, conditional G3 bits 1.666242. Section-63 metrics recorded before Stage4 (`metrics_G12.log`).
- Stage4 T5 via MCP `stage4_start` completed: R@5 0.079727, R@10 0.098296, NDCG@5 0.067362, NDCG@10 0.073342, checkpoint sha256 `e92e977dd0e720add0ee928c058ad0152f8cba2a8f67d222d363ffbee5957432`.
- Stage5 collect via MCP completed for G12 vs G_uniform; validation top-1 +0.0970 pp (p=1.93e-05), top-5 +0.3234 pp (p=9.68e-14), top-10 +0.1496 pp (p=6.41e-04), target overlap@10 0.891433; test R@10 -0.2826 pp vs uniform and -0.2019 pp vs G9.
- Decision: G12 rejected; H160-1 refuted, H160-2 supported. G9 remains best adaptive; next G13 soft KL only on non-support rows if continued.
