# Round 157 diagnosis: G9 attention KL anchor

## Problem
G7 (R@10 0.100153) is the best adaptive variant but still trails G_uniform (0.101122) by 0.0969 pp. G4 residual blend failed because scorer norms could still drift; G8 item-shared global weights failed (-0.3552 pp vs G7), showing per-item attention itself is needed.

## Hypothesis
Keep G7 exactly (uniform init, frozen projections, global Pearson + log(N-1)-normalized local top-10 contrastive objective), and add explicit unit-weight distribution-level anchor mean_i KL(uniform_available || attention_i) over valid items. This directly bounds attention deviation at the probability-simplex level rather than through G4's output-space residual alpha, while preserving G7's relation terms.

## Test
Implement `attention_uniform_kl_penalty` on `Stage5ViewFusion.decompose` attention, mask-aware uniform over available views, excluding rows with no available view. Add `attention_kl_weight` config flag (G9=1.0, all others 0). Verify:
- token KL is zero at uniform init, positive under deviation, mask-aware and excludes invalid rows;
- G9 training is deterministic, exact uniform-init replay, frozen projections unchanged, KL metadata recorded;
- G9 coords differ from G7 under same seed/data (penalty has active gradients);
- existing G3-G8 suite unaffected.

## Outcome criteria
G9 accepted only if R@10 improves over G7 and moves toward G_uniform without harmful L3 collision or T5 loss; otherwise reject and record.
