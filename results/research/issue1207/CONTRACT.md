# Issue 1207 contract: G_direct_uniform

## Mechanism (frozen)

Reuse canonical `P4`, `K1,3`, `C4` 2-hop diffusion truncated-SVD 32d coordinates, valid masks, item IDs and cache hashes. For item i with available motif set M_i:

```
u_i^(m) = x_i^(m) / max(||x_i^(m)||_2, 1e-12)
a_i = sum_{m in M_i} u_i^(m) / |M_i|
z_i = a_i / max(||a_i||_2, 1e-12)
```

No learnable projections, attention network, random projection, modal alignment, relation supervision loss, optimizer step or training loop in target construction. No projection weights from G_uniform are imported. Valid=false and zero output for no available motif; existing epsilon/has_any semantics for zero/cancellation with diagnostics.

## Targeted root cause / causal path

- Root: G_uniform is not an untrained average because its projections are trained with continuous JSD supervision.
- Path: remove all learnable parameters/training; test whether raw normalized equal averaging produces a usable frozen 32d target for the unchanged RQ-VAE structural supervision and T5 pipeline.
- Prediction: H1207-1 predicts lower T5 R@10 if independent SVD bases require projection alignment; H1207-2 predicts parity/improvement. H1207-0 remains as basis-alignment limitation.

## In-scope frozen execution

- Stage2 MCP target: `G_direct_uniform`; verify two independent worker builds bitwise identical.
- Stage3 RQ-VAE: copy locked `baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq` only changing ARM_NAME/target path/hash/digest; 4-card 1000 epochs seed 42, structure weight 0.05, 3x256 codes, native dynamic vocabulary.
- Stage4 T5: 150 epochs, beam 20, deterministic seed/config, dynamic vocab from SID; full test_final.
- Stage5 diagnostics and paired evaluation against frozen G_uniform/G_full; no config tuning after results.
