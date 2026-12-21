# Round 158 RUN_LOG

- Task: Round 158 adaptive fusion optimization; G10 = G7 objective + hard per-view mean centering of attention logits (G9 KL removal).
- Code: `Stage5ViewFusion(center_logits_per_view=True)` in `tools/stage5_runtime/target_worker.py`; spec `G10` added to target worker and Stage2 MCP service. TDD: red 3 failed (`tdd_red.log`), green focused 23 passed (`tdd_green.log`), full Stage5 suite 40 passed (`stage5_suite.log`).
- Implementation commit `4f4fda87a0`; Stage2 MCP server reloaded.
- Target MCP `mcp__stage2_generate_target --spec G10 --name rq2_G10_logit_centering --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `2a04ecb06aec8d193324a09b9f66471e7f62e44b49c6deb0a22370d1a59752c9`; content_digest `130f6f4ffb2547801169bd2326e02452cb2c41bc58bc567655680ca1df805bf8`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`; center_logits_per_view `true`, attention_kl_weight `0.0`.
  - initial loss `1.2458166434214666`, final loss `1.2429602237848134`; attention means C4 `0.317379`, K1,3 `0.341560`, P4 `0.341061`; support means C4 `0.333013`, K1,3 `0.342022`, P4 `0.324965`; scorer norms C4 `3.601622`, K1,3 `6.479033`, P4 `2.339877`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G10_logit_centering_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).
