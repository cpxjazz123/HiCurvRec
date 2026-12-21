# Round 151 RUN_LOG

- Task: adaptive motif fusion optimization, priority direction: initialize adaptive fusion from trained uniform fusion model, inherit projection matrices, equal initial weights; verify representation equality; freeze projections, train only fusion weights.
- Added Stage2 MCP target spec `G3` in `tools/stage5_runtime/target_worker.py` and `service.py`; TDD red captured in `tdd_red.log` (2 failed), green in `tdd_green.log` (11 passed), full `tools/stage5_runtime/tests` suite `stage5_suite.log` 28 passed.
- Target generation via Stage2 MCP: `mcp__stage2_generate_target --spec G3 --name rq2_G3_uniform_init_frozen_proj --verify-repeat` completed RC=0 in 94s; two independent processes bitwise identical (`target_sha256_equal=true`, `content_digest_equal=true`, `arrays_equal=true`).
  - target sha256 `36782034d4c1beb14189610ff6ed0d8514e5f57a266b5c42d23f212f6ecf554b`
  - content_digest `88c4bebdc8710e6abdcfe1aaf9252e5b82df610e609f81e2eaeeab7887b34bb7`
  - `uniform_reference_exact_equal=true` (G_uniform target replay max_abs_diff=0.0), `adaptive_init_exact_equal=true` (max_abs_diff=0.0), `projection_weights_unchanged=true`
  - uniform reference loss 0.5582904632; adaptive init loss 0.5584441423; G3 final loss 0.5550984694; scorer norms P4/K1,3/C4 = 1.723/7.693/2.773; projection norms unchanged P4/K1,3/C4 = 6.264/5.765/18.145
- Created candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq` copied from `stage2_RQ-VAE/baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed. Tree tests: 18 passed (`tree_tests.log`), wiring 6 passed (`tree_wiring.log`).
