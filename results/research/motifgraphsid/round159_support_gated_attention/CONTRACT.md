# Round 159 contract: G11 support-gated attention

## Mechanism
- Keep G9 configuration: G7 objective, uniform-init frozen projections, unit-weight attention KL anchor.
- Gate adaptive attention to relation-support rows only (3,087 items from relation supervision); non-support rows (6,826) use uniform available-view weights exactly.
- All other settings unchanged.

## Hypothesis
- H159-1: Removing unsupervised attention drift on non-support rows recovers uniform-like SID geometry (L1 distinct near 52) while retaining supervised adaptive signal, improving test R@10 over G9 (0.100315).
- H159-2: If G11 trails G9, the adaptive gain requires per-item attention on unsupervised items as a smoothing/generalization prior, not only supervised support rows.
