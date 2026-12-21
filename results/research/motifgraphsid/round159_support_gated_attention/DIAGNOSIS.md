# Round 159 diagnosis: G11 support-gated attention

## Problem
G9 KL anchor is the best adaptive variant (R@10 0.100315, -0.0807 pp vs G_uniform) but still has L1 distinct 54 vs uniform 52 and conditional G3 1.686 vs uniform 1.758. 68.9% (6,826/9,913) of items have no relation supervision; their per-item attention is driven only by shared scorer generalization.

## Hypothesis
Gate adaptive attention to relation-support items only: 3,087 support rows keep G7 objective + G9 unit-weight KL anchor with learned per-item attention; 6,826 non-support rows use uniform available-view weights. This removes unsupervised attention drift on most catalog items while preserving supervised adaptive signal, with no new hyperparameter.

## Implementation
- `Stage5ViewFusion` gains optional `support_rows`; after normalized masked softmax, non-support rows are replaced by uniform weights over available views (zero for unavailable views).
- Training builds support mask from `relation_item_ids`; spec `G11` = G9 config plus `support_gated_attention=True`.
- Attention KL penalty remains unit weight on valid rows; gated non-support rows have zero KL contribution.
- Tests verify non-support rows exactly uniform under non-zero scorers, missing views masked, deterministic training, exact uniform replay, frozen projections, and metadata.
