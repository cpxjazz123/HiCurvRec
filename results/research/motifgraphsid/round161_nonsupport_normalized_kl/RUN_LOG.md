# Round 161 RUN_LOG

- Task: Round 161 adaptive fusion optimization; G13 = G9 per-item adaptive attention + unit KL anchor mean over relation non-support valid rows only.
- Code: `kl_anchor_non_support_only` in `tools/stage5_runtime/target_worker.py` using existing `row_mask=~support_rows`; spec `G13` added to target worker and Stage2 MCP service. TDD: red 2 failed (`tdd_red.log`), green focused 28 passed (`tdd_green.log`), full Stage5 suite 45 passed (`stage5_suite.log`).
- Implementation commit `c39ac02072`; Stage2 MCP server reloaded.
- Target MCP `mcp__stage2_generate_target --spec G13 --name rq2_G13_nonsupport_normalized_kl --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `f117b12d9897fb86e51d0296c37fff9c24ecce8c1aebeb31590a0baa9d7ea9c4`; content_digest `d3fa32bc22cbc4bc4d84f9a47dbbbf46e66f772ad148c64ab2b11ae4d83863da`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`; kl_anchor_non_support_only `true`, kl_anchor_support_only `false`, attention_kl_weight `1.0`, KL initial `0.0`, final `0.0007485373420282626`.
  - initial loss `1.2458234933706431`, final `1.2441454759010901`; valid attention means C4 `0.319816`, K1,3 `0.337345`, P4 `0.342839`; support means C4 `0.335562`, K1,3 `0.336156`, P4 `0.328283`; support std C4 `0.008388`, K1,3 `0.013812`, P4 `0.008798`; non-support std C4 `0.085653`, K1,3 `0.043909`, P4 `0.046719`; scorer norms C4 `1.095402`, K1,3 `6.328710`, P4 `0.689343`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G13_nonsupport_normalized_kl_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).
