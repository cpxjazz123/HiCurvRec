# Round 154 diagnosis: G6 local top-10 JSD neighbor preservation

## Evidence from Rounds 151-153
- G_uniform R@10 `0.101122`, L1 distinct `52`, L1 hard ER `0.796989`, conditional G3 `1.758423`.
- G3 (uniform init, frozen projections, global full-pair JSD correlation) R@10 `0.097974`; G4 residual alpha=0.5 R@10 `0.095592`; G5 joint projection+attention co-adaptation R@10 `0.092645`.
- Across G3/G4/G5, stronger global continuous JSD fit tracks worse SID/T5: target Pearson `0.4131 -> 0.4159 -> 0.4159 -> 0.4441`, R@10 `0.1011 -> 0.0980 -> 0.0956 -> 0.0926`; G5 target top-10 neighbor overlap vs G_uniform collapsed to `0.326164`.

## Hypothesis for Round 154
The global full-pair Pearson objective rewards broad correlation with JSD while allowing local top-10 neighbor membership to drift, which fragments coarse SID prefix sharing. Preserving train-only top-10 JSD neighbor membership with a listwise contrastive loss over the 3087 support items should keep local geometry aligned and recover SID coarse structure/T5 relative to G3/G5.

## One-variable change vs G3
- Keep exact G_uniform initialization, frozen projections, attention-only training, views/32D, AdamW lr=1e-3/wd=1e-4, 500 epochs x 13 updates, seed 42, clip 1.0, Euclidean only, RQ-VAE/T5 configs, and native dynamic vocabulary.
- Phase 1 remains exact bitwise G_uniform replay with global correlation loss.
- Phase 2 replaces global Pearson correlation with a train-only local top-10 JSD neighbor listwise contrastive loss over the same 3087 support items: `k=10` fixed from the existing top-10 neighbor diagnostic (no test tuning), unit cosine logits with fixed temperature `1.0`, positives = deterministic row top-10 target JSD neighbors, denominator = all other support items (self excluded).

## Falsifiable prediction
G6 should raise valid JSD top-10 neighbor overlap and coarse SID sharing (lower L1 Hard ER / distinct L1) relative to G3 while retaining relation information. If G6 recovers or exceeds G_uniform R@10 `0.101122` (or at least beats G3 `0.097974`), local preservation is supported as the misalignment fix. If G6 still falls below uniform, local top-10 neighbor preservation on frozen uniform projections is insufficient.
