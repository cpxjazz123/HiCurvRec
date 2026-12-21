# Round 151 diagnosis: adaptive fusion warm-start from trained uniform fusion

## Observation
Existing adaptive-fusion variants achieve lower continuous relation correlation loss than uniform fusion but fail to improve downstream recommendation:
- G_uniform: R@10 0.101122
- G (adaptive): R@10 0.096359
- G1_uniform: 0.094219; G1: 0.094017; G2: 0.095148; G1_G2: 0.094421

## Competing explanations
- H1 (projection-attention co-adaptation / initialization): training projections and attention jointly from random initialization allows attention to exploit transient projection scales and converge to a distorted structural representation, even when relation loss is lower.
- H2 (attention-only refinement is sufficient): if the uniform projection representation is preserved and only attention weights are trained from equal weights, the model should improve or at least not degrade relative to uniform fusion.
- H3 (supervision/quantization bottleneck): adaptive attention over the same global continuous relation objective remains misaligned with SID/T5 even when projected from the trained uniform model.

## Round 151 hypothesis
Warm-start adaptive fusion from the deterministic trained G_uniform model (inherited projection matrices, zero attention scorers = equal initial weights), verify initial fused coordinates are exactly identical to G_uniform, then freeze projections and train only attention scorers. This isolates attention-weight learning from projection co-adaptation. If R@10 remains below uniform, the bottleneck is not projection co-adaptation/initialization but the attention learning/supervision-to-quantization pathway.

## Six pre-training questions
1. Problem: adaptive fusion underperforms uniform fusion despite lower continuous relation loss.
2. Evidence: Stage4 R@10 differences and prior loss values in issue #1206 report.
3. Mechanism: start from exact uniform projections and equal initial attention; freeze projections; adapt only attention weights, removing projection drift and symmetry-breaking from random init.
4. Difference from prior variants: G/G1/G2/G1_G2 trained projections from scratch; G3 inherits trained uniform projections and isolates attention learning.
5. Metrics: initial structure equality to G_uniform, final relation loss/fidelity, effective rank, attention/contribution diagnostics, SID metrics, T5 R@10 (primary) / R@5 / NDCG@5 / NDCG@10.
6. If negative: rules out projection co-adaptation/init as the main cause and points to objective/quantization mismatch.
