# Round 161 diagnosis: G13 non-support-normalized KL anchor

## Problem
G9 (global KL over all valid rows) is best adaptive R@10 0.100315. G11 hard uniform non-support hurt (0.098014) and G12 strong support-only KL hurt (0.098296), while G9's soft smoothness over all rows remains best.

## Hypothesis
Keep G9 per-item adaptive attention on every item and unit KL weight, but normalize the KL anchor mean over relation non-support valid rows only; support rows remain unanchored. Soft KL on unsupervised rows may smooth them without hard gating (G11) and without over-constraining support rows (G12).

## Implementation
- New flag `kl_anchor_non_support_only`; masks KL to `~support_rows` via existing `attention_uniform_kl_penalty(row_mask=...)`.
- Spec `G13` = G9 config + non-support-only KL; flags mutually exclusive with support-only.
- Tests verify complement-mask KL mean, deterministic training, exact uniform replay, frozen projections, support attention remains adaptive, and difference from G9.
