# Round 153 RUN_LOG

- Task: Round 153 adaptive fusion optimization; one-variable extension of G3: uniform-initialized joint projection+attention co-adaptation (G5, `freeze_projections=False`).
- Added spec `G5` in `tools/stage5_runtime/target_worker.py`/`service.py`; TDD red `tdd_red.log` 2 failed; green `tdd_green.log` 13 passed; full Stage5 runtime suite 30 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G5 --name rq2_G5_uniform_init_joint_coadaptation --verify-repeat` completed RC=0 in 100s; two independent processes bitwise identical.
  - target sha256 `b93d087f7ca75f84ee82b07ef80d66c3504d28850cd0b6526fda226b84c3fea8`; content_digest `db8ae54b67af260c9fdb470a9ccfc06ff20bd84f4a2fba45270fb46668c6295a`.
  - `uniform_reference_exact_equal=true` (max_abs_diff=0.0), `adaptive_init_exact_equal=true` (max_abs_diff=0.0), `projection_weights_unchanged=false`.
  - uniform ref final loss 0.5582904632; G5 initial loss 0.5580352407; G5 final loss 0.5260628920; attention means C4 0.468799 / K1,3 0.285019 / P4 0.246182; projection norms C4 37.908 / K1,3 6.608 / P4 6.493.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G5_uniform_init_joint_coadaptation_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).
