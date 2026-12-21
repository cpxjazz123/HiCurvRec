# Round 153 RUN_LOG

- Task: Round 153 adaptive fusion optimization; one-variable extension of G3: uniform-initialized joint projection+attention co-adaptation (G5, `freeze_projections=False`).
- Added spec `G5` in `tools/stage5_runtime/target_worker.py`/`service.py`; TDD red `tdd_red.log` 2 failed; green `tdd_green.log` 13 passed; full Stage5 runtime suite 30 passed.
- Stage2 target MCP `mcp__stage2_generate_target --spec G5 --name rq2_G5_uniform_init_joint_coadaptation --verify-repeat` completed RC=0 in 100s; two independent processes bitwise identical.
  - target sha256 `b93d087f7ca75f84ee82b07ef80d66c3504d28850cd0b6526fda226b84c3fea8`; content_digest `db8ae54b67af260c9fdb470a9ccfc06ff20bd84f4a2fba45270fb46668c6295a`.
  - `uniform_reference_exact_equal=true` (max_abs_diff=0.0), `adaptive_init_exact_equal=true` (max_abs_diff=0.0), `projection_weights_unchanged=false`.
  - uniform ref final loss 0.5582904632; G5 initial loss 0.5580352407; G5 final loss 0.5260628920; attention means C4 0.468799 / K1,3 0.285019 / P4 0.246182; projection norms C4 37.908 / K1,3 6.608 / P4 6.493.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G5_uniform_init_joint_coadaptation_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_6ba597b5cbe14c6cb6acf40939e05611`, 4-card 1000 epochs seed 42, SID sha256 `ccf9b96215d3c36d25fc7143e7c5530fc1f5c7b446a01dc32dca8785d632e9bf`; L1 distinct 83, L2 prefixes 5525, L3 triples 9603, L3 collision 0.032151, L1 hard ER 0.854594, conditional G3 bits 1.179679. Section-63 metrics written before Stage4 (`metrics_G5.log`).
- Stage4 T5 via MCP `stage4_start` completed: 4-card 150 epochs, count-only result, R@5 0.073712, R@10 0.092645, NDCG@5 0.061409, NDCG@10 0.067480, checkpoint sha256 `8ee1384c124fa23b8ae227629ec494bfc4c0ee8f2cca269dc2bc041fa8716072`.
- Stage5 collect via MCP completed for G5 vs G_uniform; validation paired target top-10 delta +3.4285 pp (p=1.62e-104), target neighbor overlap at 10 vs baseline 0.326164; test R@10 -0.8477 pp vs uniform and -0.5329 pp vs G3.
- Decision: G5 rejected; 3-run evidence (G3/G4/G5) shows stronger global continuous JSD fit tracks worse SID/T5. See `REPORT.md` and `VERDICT.md`.
