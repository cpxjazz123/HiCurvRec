# Round 154 contract: G6 local top-10 JSD neighbor preservation

## Mechanism
- One-variable extension of G3: exact G_uniform projection replay (bitwise target init max abs diff 0), frozen projections, attention-only training; same views/32D, AdamW lr=1e-3/wd=1e-4, 500 epochs x 13 updates, seed 42, clip 1.0, Euclidean only, dynamic vocab per SID.
- Phase 2 replaces global full-pair Pearson correlation with a train-only local top-10 JSD neighbor listwise contrastive loss over the 3087 train-support items:
  - positives: deterministic row top-10 JSD neighbors (self excluded, stable argsort);
  - logits: unit-cosine cosine matrix / fixed temperature 1.0;
  - denominator: all other support items (self excluded);
  - loss: mean over anchors of `logsumexp(all others) - logsumexp(top-10 positives)`.

## Target
- Spec: `G6`; name: `rq2_G6_local_top10_neighbor_contrastive`
- target sha256 `ea34186ccaaa379911c54ebae8687271595eab7b2e66e27e7ec60c9c730f535b`
- content_digest `6759d0bd961d9b66d2e566451d489fe816f026adfd1f9f94df3ea0c538609f99`
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G6_local_top10_neighbor_rq`
- Target checks: uniform reference exact equal `true`, adaptive init exact equal `true`, projection weights unchanged `true`; repeat verification bitwise identical across two processes; uniform replay final loss `0.5582905`, G6 initial local loss `5.5234951`, final local loss `5.4123149`; effective attention means C4 `0.745692`, K1,3 `0.053938`, P4 `0.200370`.

## Falsifiable prediction
If local top-10 neighbor preservation fixes the supervision/quantization misalignment, G6 should raise valid JSD top-10 overlap and coarse SID sharing (lower L1 hard ER / fewer L1 distinct codes) relative to G3 and recover test R@10 toward/exceed G_uniform `0.101122`. If G6 still falls below uniform, local neighbor contrastive supervision on frozen uniform projections is insufficient.
