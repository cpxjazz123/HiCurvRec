# Round 160 diagnosis: G12 support-normalized KL anchor

## Problem
G9 KL anchor (R@10 0.100315, best adaptive) averages KL over all 9,913 valid rows, diluting supervision on the 3,087 relation-support rows. G11 support gating diluted KL further (0.000535 vs G9 0.000772) and hurt T5, showing non-support rows need adaptive attention as smoothing.

## Hypothesis
Keep G9 per-item adaptive attention on every item, but compute the unit-weight KL anchor mean only over relation-support valid rows (valid rows from relation_item_ids). This amplifies support-row regularization without restricting or zeroing non-support adaptive attention, no new hyperparameter.

## Implementation
- `attention_uniform_kl_penalty(..., row_mask=None)` supports an active-row mask; denominator counts valid & selected rows, zero when none selected.
- `train_continuous_relation_fusion(kl_anchor_support_only=True)` builds support mask from relation_item_ids and passes it to the KL penalty.
- Spec `G12` = G9 config + `kl_anchor_support_only=True`.
- Tests verify masked KL mean matches manual support-row mean, empty valid support gives finite zero, deterministic training, exact uniform replay, frozen projections, and difference from G9.
