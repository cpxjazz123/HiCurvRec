# Round 152 RUN_LOG

- Task: Round 152 adaptive fusion optimization; one-variable extension of G3: residual uniform-anchored attention alpha=0.5 with same uniform-initialized frozen projections and continuous supervision.
- Added spec `G4` in `tools/stage5_runtime/target_worker.py`/`service.py`; TDD red `tdd_red.log` 2 failed; green `tdd_green.log` 12 passed; full Stage5 runtime suite 29 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G4 --name rq2_G4_residual_uniform_init_frozen_proj --verify-repeat` completed RC=0 in 106s; two independent processes bitwise identical (`target_sha256_equal=true`, `content_digest_equal=true`, `arrays_equal=true`).
  - target sha256 `09ec303f8aa4a3143aef8d38ebd7f40ac0625b0ad401eff93593da6b10cc8c89`; content_digest `2d197364e718db3f3f63383c24ae275133771e52eba02775e39c7e4159f994db`.
  - `uniform_reference_exact_equal=true` (max_abs_diff=0.0), `adaptive_init_exact_equal=true` (max_abs_diff=0.0), `projection_weights_unchanged=true`.
  - uniform ref final loss 0.5582904632; adaptive init loss 0.5584441423; G4 final loss 0.5552745141; residual_alpha=0.5; effective attention mean P4 0.3626 / K1,3 0.3120 / C4 0.3254; scorer norms P4 3.406 / K1,3 9.914 / C4 5.176; projection norms unchanged.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G4_residual_uniform_init_frozen_proj_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).
