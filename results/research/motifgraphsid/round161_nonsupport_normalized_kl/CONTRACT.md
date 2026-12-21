# Round 161 contract: G13 non-support-normalized KL anchor

## Mechanism
- Keep G9 per-item adaptive attention on all items, uniform-init frozen projections, G7 objective, unit KL weight.
- KL anchor mean normalized over relation non-support valid rows only; support rows unanchored.
- No support gating. All other settings unchanged.

## Hypothesis
- H161-1: Soft KL anchor on non-support rows only improves test R@10 over G9 (0.100315), combining G11's smoothing motivation without hard uniform gating and G12's support over-anchoring avoidance.
- H161-2: If G13 trails G9, the global all-row KL mean itself is necessary and neither support- nor non-support-only subset suffices.
