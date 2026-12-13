# Issue #1143 v59b pair-swap pre-check

Protocol `9ffdbed0ba69808faab990ba4561a0fdd0a8ec72d6406c44362059fa69f896bf`; no training.

- graph: 3578 edges, 2052 nodes; `rho(c,degree)=0.320686`.
- split: fit 1026, eval 1026; eta `0.023657`.
- observed: cut 946.880647 -> 953.715148 (-0.007218); reassigned 150 (0.146199).
- controls: global max `0.003867`, degree max `-0.003557`; advantage `-0.011084`.
- p pooled `0.726062` (global `0.903494`, degree `0.549085`).
- Jaccard moved: global `1.000000`, degree `1.000000`.

| gate | value | pass |
|---|---:|---|
| reassigned_in_window | | no |
| advantage_ge_0.02 | | no |
| p_lt_0.05 | | no |
| degree_jaccard_le_0.80 | | no |

**PREFIX_CHANNEL_CLOSED**
