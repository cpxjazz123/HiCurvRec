# Round 157 contract: G9 attention KL anchor

## Mechanism
- Keep G7 exactly: uniform-initialized frozen-projection adaptation (bitwise G_uniform replay), per-item attention scorers, global full-pair Pearson + log(N-1)-normalized local top-10 JSD contrastive objective.
- Add explicit unit-weight attention distribution anchor: `L_KL = mean_i KL(uniform_available_i || attention_i)` over valid items, masked to available views, excluding items with no view. Total loss = G7 relation loss + 1.0 * L_KL.
- All other structural inputs, epochs=500, batch=2048, lr=1e-3, wd=1e-4, seed=42, RQ-VAE and T5 configurations remain unchanged.

## Hypothesis
- H157-1: Explicit simplex anchoring constrains scorer drift better than G4 residual blend, reducing L1 distinct codes / improving conditional G3 without breaking target geometry, and improves R@10 over G7 (0.100153).
- H157-2: If G9 still trails G7 or fails to improve T5, probability-level anchoring alone is insufficient and the bottleneck is not merely attention deviation magnitude.

## Outcome metric
Primary test R@10; secondary validation paired hits, target geometry, effective rank, L1 hard ER, conditional G3, L3 collision, dynamic-vocab T5.
