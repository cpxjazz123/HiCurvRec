# Round 158 contract: G10 per-view logit centering

## Mechanism
- Keep G7 objective, uniform-init frozen projections, per-item attention, local top-10 + global Pearson.
- Replace G9's soft KL loss with hard per-view mean-centering of scorer logits over valid items before masked softmax; no extra loss term.
- All structural inputs, epochs, batch, lr, seeds, RQ-VAE and T5 configurations unchanged.

## Hypothesis
- H158-1: Hard per-view logit centering removes global view-shift bias without shrinking scorer freedom, improving target relation fidelity and R@10 over G9 (0.100315).
- H158-2: If G10 trails G9, the KL anchor's norm shrinkage (not global mean shift alone) drives G9's gain and constrained optimization must operate on scorer magnitude rather than logit location.
