# Round 157 RUN_LOG

- Task: Round 157 adaptive fusion optimization; G9 = G7 objective + explicit unit-weight KL(uniform_available || attention) anchor.
- Code: `attention_uniform_kl_penalty` in `tools/stage5_runtime/target_worker.py`; spec `G9` added to target worker and Stage2 MCP service. TDD: red 3 failed (`tdd_red.log`), green focused 21 passed (`tdd_green.log`), full Stage5 suite 38 passed (`stage5_suite.log`).
- Implementation commit `fbb0ff0600`; Stage2 MCP server reloaded.
- Target MCP `mcp__stage2_generate_target --spec G9 --name rq2_G9_attention_kl_anchor --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `f3bed08d61ffe214c185a42ba06b4afa532ba91e480ab4acfb3a7c9a7cb979ff`; content_digest `339df2128d85f261cd37c96d916337373f34cea83cba8ed24d4845bc2ec2fe31`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`.
  - KL initial `0.0`, KL final `0.000771652392219179`; initial loss `1.2458248321826642`, final loss `1.2440642576951246`; attention means C4 `0.320092`, K1,3 `0.336075`, P4 `0.343833`; scorer norms C4 `1.105708`, K1,3 `6.582016`, P4 `0.735253`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G9_attention_kl_anchor_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_ff98359c1e784ff588aa14a668e42387`, 4-card 1000 epochs seed 42, SID sha256 `72e633b5d959e906c9ac56d8c8f245c8f0e1e2d5bbadfd48aedfa36db61c286b`; L1 distinct 54, L2 prefixes 4235, L3 triples 9424, L3 collision 0.050191, L1 hard ER 0.796706, conditional G3 bits 1.686215. Section-63 metrics recorded before Stage4 (`metrics_G9.log`).
- Stage4 T5 via MCP `stage4_start` completed: 4-card 150 epochs, count-only, R@5 0.081180, R@10 0.100315, NDCG@5 0.067826, NDCG@10 0.073987, checkpoint sha256 `a924d5ed2e649e0e850899000515ddb58874d903b691c491de608bf6e6e71344`.
- Stage5 collect via MCP completed for G9 vs G_uniform; validation paired target top-5 +0.1941 pp (p=8.95e-08), top-10 -0.0081 pp (p=0.9063), target overlap@10 vs uniform 0.911409; test R@10 -0.0807 pp vs uniform and +0.0162 pp vs G7.
- Decision: G9 is new best adaptive variant; H157-1 supported, H157-2 refuted. Next G10 tests hard per-view logit centering on the G7 objective.
