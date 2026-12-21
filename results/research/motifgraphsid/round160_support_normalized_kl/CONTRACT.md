# Round 160 contract: G12 support-normalized KL anchor

## Mechanism
- Keep G9 per-item adaptive attention on all items, uniform-init frozen projections, and G7 objective.
- KL anchor weight stays 1.0, but its mean is normalized over relation-support valid rows only (3,087 support items), not all 9,913 valid rows.
- Non-support rows remain adaptive (no support gating). All other settings unchanged.

## Hypothesis
- H160-1: Support-normalized KL restores/strengthens supervised-row anchoring without restricting non-support adaptation and improves test R@10 over G9 (0.100315).
- H160-2: If G12 still trails G9, support-row anchor strength is not the limiting factor and the remaining gap is not caused by diluted support KL.
