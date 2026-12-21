# Round 158 RUN_LOG

- Task: Round 158 adaptive fusion optimization; G10 = G7 objective + hard per-view mean centering of attention logits (G9 KL removal).
- Code: `Stage5ViewFusion(center_logits_per_view=True)` in `tools/stage5_runtime/target_worker.py`; spec `G10` added to target worker and Stage2 MCP service. TDD: red 3 failed (`tdd_red.log`), green focused 23 passed (`tdd_green.log`), full Stage5 suite 40 passed (`stage5_suite.log`).
- Implementation commit `4f4fda87a0`; Stage2 MCP server reloaded.
- Target MCP `mcp__stage2_generate_target --spec G10 --name rq2_G10_logit_centering --verify-repeat` RC=0; two independent processes bitwise identical.
  - target sha256 `2a04ecb06aec8d193324a09b9f66471e7f62e44b49c6deb0a22370d1a59752c9`; content_digest `130f6f4ffb2547801169bd2326e02452cb2c41bc58bc567655680ca1df805bf8`.
  - uniform reference exact equal `true`, adaptive init exact equal `true`, projections unchanged `true`; center_logits_per_view `true`, attention_kl_weight `0.0`.
  - initial loss `1.2458166434214666`, final loss `1.2429602237848134`; attention means C4 `0.317379`, K1,3 `0.341560`, P4 `0.341061`; support means C4 `0.333013`, K1,3 `0.342022`, P4 `0.324965`; scorer norms C4 `3.601622`, K1,3 `6.479033`, P4 `2.339877`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G10_logit_centering_rq` copied from `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`; only ARM_NAME/guard/test assertions and motif target binding changed; tree tests 18 passed (`tree_tests.log`).

- Stage3 RQ-VAE via MCP `stage3_start` completed: run_id `stage2_b539ff5125ce4de5a07cd5deda426337`, SID sha256 `6820ee3aa457fcf39f856594b76e6e0ee9211cc491934476f5b01dbbb90bb5e9`; L1 distinct 64, L2 prefixes 4380, L3 triples 9474, L3 collision 0.045152, L1 hard ER 0.799814, conditional G3 bits 1.632713. Section-63 metrics recorded before Stage4 (`metrics_G10.log`).
- Stage4 T5 via MCP `stage4_start` completed: R@5 0.079202, R@10 0.099346, NDCG@5 0.066560, NDCG@10 0.073046, checkpoint sha256 `c598ee75948cd8929664baa84c5e9fbcb3125c4fdd5049547c5a3c7712b79b0e`.
- Stage5 collect via MCP completed for G10 vs G_uniform; validation top-1 +0.1051 pp (p=1.06e-04), top-5 +0.2830 pp (p=5.42e-10), top-10 +0.1738 pp (p=1.50e-04), target overlap@10 0.848095; test R@10 -0.1776 pp vs uniform and -0.0969 pp vs G9.
- Decision: G10 rejected; H158-1 refuted, H158-2 supported. G9 remains best adaptive; next G11 gates adaptive attention to relation-support rows only.
