# MotifGraphSID v40 Logit-Mean Euclidean Reverse Consensus Dual-Geometry Target

## Base
- Four motif diffusion views (P4, K1,3, C4), truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,734 events (38 dropped), candidate table weight decay 0.1.
- Exact v38 objective except teacher aggregation: v3-exact full-catalog 9913 Euclidean CE (no self mask) + valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE + unit-weight Euclidean reverse consensus KL.

## Mechanism Change
- Keep v38's Euclidean reverse consensus between single motif views and fused anchor, but aggregate the detached single-view distributions in **logit space** instead of probability space:
  - `teacher_logits = mean_v(detach(view_dir_v[anchor] @ detached_candidate_table.T))` over all 9913 items;
  - `teacher_probs = softmax(teacher_logits)`, `teacher_log_probs = log_softmax(teacher_logits)`;
  - `student_probs = softmax(fused_anchor @ detached_candidate_table.T)`;
  - loss = `KL(teacher_probs || student_probs)` averaged over fused anchors; gradients only through fused anchor rows.
- Total loss: `CE_euclid + CE_prototype + 1.0 * KL_logit_mean`. No new tunable hyperparameter and no hyperbolic reverse consensus term.
- Rationale: v39 added hyperbolic reverse consensus and degraded Stage3 by 0.505pp while changing all SID L3 assignments (stage4 same_fraction 0.0); v40 isolates whether sharper logit-mean consensus improves over v38 (teacher top10 0.2647 vs v38 0.2572; val top10 0.09520 vs 0.09584).
- Target sha256 `05e00754...`, digest `11edb6fd...`; target unit rank 26.31, mean pairwise cos 0.0304, top1 variance 0.0690.

## Verification
- Test `test_logit_mean_reverse_consensus_uses_mean_view_logits_teacher`: checks exact logit-mean teacher KL formula and asserts it differs from probability-mean teacher.
- Copied v38 detachment/gradient and training tests run against the renamed v40 helper/trainer; full v40 suite run after hash binding. One formal Stage2/Stage3 run, no seed rerun or ablation.
