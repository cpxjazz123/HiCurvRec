# Issue #1206 RUN_LOG

- 2026-12-21: Read issue #1206; determined `INFRA_MODE=FROZEN` (mechanism target-generation extension + candidate tree bindings only; no public runtime/admission/asset/Stage3-trainer/CLAUDE/Skill changes).
- 2026-12-21: Recorded starting public-sha snapshot `INFRA_START.sha256` (105 files).
- 2026-12-21: Diagnosis and hypotheses recorded in `DIAGNOSIS.md`, `HYPOTHESES.json`; contract in `CONTRACT.md`.
- TDD red captured in `tdd_red.log` (10 failed before implementation).
- Implemented `Stage5ViewFusion`, `freeze_attention_scorers`, decomposition/masking diagnostics, and new specs `G1_uniform`, `G1`, `G2`, `G1_G2`; Stage2 target service supports them.
- TDD green: `tdd_green.log` 10 passed; Stage2 target runtime suite + view contract: `stage5_suite.log` 32 passed.
- Frozen full-view projection-normalization equivalence covered by unit test; frozen-cache empirical check pending.
- Frozen full-view equivalence: `full_view_equivalence.json` max_abs_diff=1.19e-7, mean_cosine=1.0 over 9885 valid rows (same valid mask; roundoff only).
- Stage2 MCP target generation with verify_repeat=true completed for four specs (each two independent worker processes bitwise equal):
  - G1_uniform: `rq2_G1_uniform`, sha256 `27b687f88593259eb35ae0c5809687053146b501656702671e48cc60dfeaaefe`, digest `3d06386489f98c3ccc4ed00fc50f3df0bcc2afcff2f0ca9cef9f841e853a3aea`, final_loss 0.530548, effective_rank 25.8138.
  - G1: `rq2_G1`, sha256 `85738421e96fe5744c88260b89c894aeee16732a62982f86dae865198c8577f2`, digest `03bc13472e16cf3f87f3b93e6a19cccf22141aad4f60b4d18080f3dbc7966864`, final_loss 0.521111, effective_rank 27.9405.
  - G2: `rq2_G2`, sha256 `aa102139803cda954ca51ef986aa4a95a49c90ca34ea6a2311dee7772b2c807f`, digest `e59d450791d3f0c42c943f074b0d12eb1329f40f609387f37dc21b7d442e7b46`, final_loss 0.524768, effective_rank 28.0181.
  - G1_G2: `rq2_G1_G2`, sha256 `3237d60989cc160306ac0d916bbf3f9254d50423f9d7f0f6cde180ad5f906795`, digest `11ddca600a742eda567f4d563e0d90fb737a16054f76186a64812ec677b88317`, final_loss 0.523698, effective_rank 27.8497.
- Four candidate trees copied from `stage2_RQ-VAE/baseline/TIGER_2018_motifgraphsid_G_continuous_rq` with only ARM_NAME/target binding changes; candidate tests: each 18 passed.
- Public-infra fingerprint `INFRA_PRE_DISPATCH.sha256` matches `INFRA_START.sha256`.
- Next: commit trees/targets/pre-dispatch evidence, then start formal Stage3 SID runs via `stage3_start` for four arms.
- Next: commit mechanism/tests, verify frozen full-view equivalence, then generate four targets via Stage2 MCP with verify_repeat.
