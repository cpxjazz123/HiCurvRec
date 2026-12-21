# Round 157 RUN_LOG

- Task: Round 157 adaptive fusion optimization; G9 = G7 objective + explicit unit-weight KL(uniform_available || attention) anchor.
- Code: `attention_uniform_kl_penalty` in `tools/stage5_runtime/target_worker.py`; spec `G9` added to target worker and Stage2 MCP service. TDD: red 3 failed (`tdd_red.log`), green focused 21 passed (`tdd_green.log`), full Stage5 suite 38 passed (`stage5_suite.log`).
- Implementation commit `fbb0ff0600`; Stage2 MCP server reloaded.
- Target MCP `mcp__stage2_generate_target --spec G9 --name rq2_G9_attention_kl_anchor --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `f3bed08d61ffe214c185a42ba06b4afa532ba91e480ab4acfb3a7c9a7cb979ff`; content_digest `339df2128d85f261cd37c96d916337373f34cea83cba8ed24d4845bc2ec2fe31`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`.
  - KL initial `0.0`, KL final `0.000771652392219179`; initial loss `1.2458248321826642`, final loss `1.2440642576951246`; attention means C4 `0.320092`, K1,3 `0.336075`, P4 `0.343833`; scorer norms C4 `1.105708`, K1,3 `6.582016`, P4 `0.735253`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G9_attention_kl_anchor_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).
