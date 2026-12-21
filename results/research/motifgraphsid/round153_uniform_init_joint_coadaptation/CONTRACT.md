# Round 153 contract: G5 uniform-initialized joint projection-attention co-adaptation

## Mechanism
- One-variable extension of G3: replay G_uniform projections bitwise (max abs diff 0), initialize attention scorers to zero, verify adaptive init coordinates equal uniform target bitwise, then unfreeze both projections and attention scorers (`freeze_projections=False`).
- Train jointly from the uniform basin with identical continuous full-pair JSD Pearson objective, AdamW lr=1e-3/wd=1e-4, 500 epochs x 13 updates, seed 42, clip 1.0; Euclidean only; same views/32D/RQ-VAE/T5 and dynamic vocab per SID.
- Optimization direction: joint co-adaptation can reconfigure per-view projections as attention weights move away from uniform, removing the frozen-projection mismatch observed in G3/G4.

## Target
- Spec: `G5`; name: `rq2_G5_uniform_init_joint_coadaptation`
- target sha256 `b93d087f7ca75f84ee82b07ef80d66c3504d28850cd0b6526fda226b84c3fea8`
- content_digest `db8ae54b67af260c9fdb470a9ccfc06ff20bd84f4a2fba45270fb46668c6295a`
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G5_uniform_init_joint_coadaptation_rq`
- Target manifest checks: uniform reference exact equal `true`, adaptive init exact equal `true`, projection weights unchanged `false`, initial loss `0.5580352`, final loss `0.5260629`; attention means C4 `0.468799`, K1,3 `0.285019`, P4 `0.246182`; two independent processes bitwise identical.

## Falsifiable prediction
If unfreezing projections with uniform initialization resolves the frozen-projection mismatch, G5 should preserve coarse SID sharing better than G3 and improve test R@10 over G3 (0.097974), approaching or exceeding G_uniform (0.101122). If G5 also loses to uniform, projection co-adaptation/continuous relation fitting itself is misaligned with SID/T5.
