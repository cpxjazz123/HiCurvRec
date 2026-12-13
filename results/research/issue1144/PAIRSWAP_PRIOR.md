# Issue #1144 v59c aligned signed pair-swap pre-check

Protocol `0a4823017bf39280d998d6135ee8c8a4c6359d0a8c559734251fcbe33fd6d6d1`; no training.

- graph: 3578 edges, 2052 nodes; `rho(c,degree)=0.051238`.
- split: fit 1026, eval 1026; eta `0.067688`.
- observed: cut 3874.618947 -> 3866.127604 (0.002192); reassigned 38 (0.037037).
- controls: global max `0.018031`, degree max `0.004948`; advantage `-0.015840`.
- p pooled `0.784346` (global `0.925125`, degree `0.643927`); degree distinct moved sets `28`.
- Jaccard moved: global `1.000000`, degree `1.000000`.

| gate | value | pass |
|---|---:|---|
| reassigned_in_window | 0.037037 | yes |
| advantage_ge_0.02 | -0.015840 | no |
| p_lt_0.05 | 0.784346 | no |
| degree_jaccard_le_0.80 | 1.000000 | no |
| degree_controls_nondegenerate | 28 sets | yes |

**PREFIX_CHANNEL_CLOSED**
