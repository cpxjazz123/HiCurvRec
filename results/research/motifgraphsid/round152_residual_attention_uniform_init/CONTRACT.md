# Round 152 contract: G4 residual-attention anchored at uniform

## Mechanism
- One-variable extension of G3: inherit exact trained G_uniform projections; initialize attention scorers to zero; verify initial adaptive coordinates equal frozen G_uniform target bitwise (`max_abs_diff=0`); freeze projections.
- Attention weights use fixed residual blend toward uniform:
  `w_i^(m) = 0.5 / |M_i| + 0.5 * softmax(s_i^(m))` (alpha=0.5, fixed from issue #1206 design, no tuning).
- Train only attention scorers with identical continuous full-pair JSD Pearson objective, AdamW lr=1e-3/wd=1e-4, 500 epochs x 13 updates, seed 42, clip 1.0; Euclidean only; same views/32D/RQ-VAE/T5 and dynamic vocab per SID.

## Target
- Spec: `G4`; name: `rq2_G4_residual_uniform_init_frozen_proj`
- target sha256 `09ec303f8aa4a3143aef8d38ebd7f40ac0625b0ad401eff93593da6b10cc8c89`
- content_digest `2d197364e718db3f3f63383c24ae275133771e52eba02775e39c7e4159f994db`
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G4_residual_uniform_init_frozen_proj_rq`

## Falsifiable prediction
If unconstrained attention deviation amplitude causes the SID/T5 degradation, G4 should preserve more coarse SID prefix sharing and improve over G3 (R@10 0.097974), potentially approaching/exceeding G_uniform (0.101122). If G4 remains significantly below uniform, attention deviation amplitude is not the bottleneck; supervision/quantization alignment remains the main issue.
