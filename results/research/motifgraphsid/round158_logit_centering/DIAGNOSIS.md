# Round 158 diagnosis: G10 per-view logit centering

## Problem
G9 attention KL anchor is the best adaptive variant (R@10 0.100315, -0.0807 pp vs G_uniform) and improved target geometry/shrunk scorer norms, but global attention means still drifted from uniform (P4 0.3438, C4 0.3201) and conditional G3/L1 hard ER remain below uniform.

## Hypothesis
Replace the soft unit-weight KL loss with a hard structural constraint: per-view mean-center the attention scorer logits over items where each view is valid before masked softmax. This removes global view-shift bias exactly while retaining per-item relative view preferences, adding no loss weight or hyperparameter.

## Implementation
- `Stage5ViewFusion` gains `center_logits_per_view`: subtracts per-view mean over valid rows from scorer logits, masks invalid views, emits centered `logits` for diagnostics.
- `train_continuous_relation_fusion` adds `center_logits_per_view`; requires uniform init + frozen projections, incompatible with global_attention.
- Spec `G10` = G7 objective + uniform init + frozen projections + local top-10 + global Pearson + centered logits, no KL weight.
- Tests verify zero valid-row logit mean per view, mask handling, deterministic training, exact uniform replay, frozen projections, and output difference from G7.
